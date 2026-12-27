"""Reproducible paired matches; statistics/SPRT are delegated to Fastchess.

Requires python-chess (the NNUE venv already contains it). No engine Elo claim
is inferred from a small match. Every completed PGN is independently replayed.

The default book is Stefan Pohl's UHO_Lichess_4852_v1.epd (data/books/README.md):
each match plays a seeded sample of distinct start positions from it. The legacy
family book data/openings.txt (`--book data/openings.txt`) still works.

A match cut short (power loss, reboot) continues with `--resume MATCH_DIR`:
the recorded binaries, networks and openings must be unchanged.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import subprocess
import sys
import time

import chess
import chess.engine
import chess.pgn
from nnue.awake_time import awake_seconds

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BOOK = ROOT / "data/books/UHO_Lichess_4852_v1.epd"
FAULT = re.compile(r"^.*(?:loses on time|disconnect|illegal move|stalls|crash|connection stalls|does not respond).*$", re.M | re.I)


def terminate_tree(process):
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True)
    else:
        process.terminate()
    process.wait()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sprt_decision(log_text, enabled):
    decisions = re.findall(r"\b(H[01]) was accepted\b", log_text)
    # The sequential test stops at the FIRST boundary crossing. Later games
    # already in flight do not restart the test or change its decision.
    return decisions[0] if decisions else "inconclusive" if enabled else "fixed_length"


def options(items):
    result = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key.strip() or key in result:
            raise ValueError(f"expected a unique Name=value: {item!r}")
        if key.lower() in {"threads", "hash", "syzygypath", "move overhead"}:
            raise ValueError(f"use the dedicated argument for {key}")
        result[key] = value
    return result


def preflight(binary, settings, external=False):
    with chess.engine.SimpleEngine.popen_uci(str(binary), timeout=15) as engine:
        parsed, omitted = {}, {}
        for key, value in settings.items():
            if key not in engine.options:
                # Older single-thread engines often advertise only Hash.
                # Opt-in portability never hides typos or a memory mismatch.
                allowed = ((key == "Threads" and value == 1)
                           or key == "Move Overhead"
                           or (key == "SyzygyPath" and value == "<empty>"))
                if external and allowed:
                    omitted[key] = value
                    continue
                raise ValueError(f"{binary.name}: unknown option {key}")
            option = engine.options[key]
            # python-chess Option.parse treats a nonempty string 'false' as true.
            if option.type == "check":
                if str(value).lower() not in {"true", "false"}:
                    raise ValueError(f"{key}: expected true or false")
                value = str(value).lower() == "true"
            parsed[key] = option.parse(value)
        engine.configure(parsed)
        engine.ping()
        return {"id": engine.id, "options": parsed, "omitted_options": omitted}


def opening_book(source, output, split):
    seen = set()
    count = 0
    with output.open("w", encoding="utf-8", newline="\n") as target:
        for line in source.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            family, moves = line.split("|", 1)
            number = int(family.removeprefix("F"))
            if (split == "calibration" and number > 16) or (split == "holdout" and number <= 16):
                continue
            game = chess.pgn.Game()
            game.headers["Event"] = family
            node = game
            board = game.board()
            for token in moves.split():
                move = board.parse_uci(token)
                board.push(move)
                node = node.add_variation(move)
            if board.ply() != 8 or board.is_game_over(claim_draw=True):
                raise ValueError("opening must have exactly eight nonterminal legal plies")
            key = board.fen(en_passant="legal").rsplit(" ", 2)[0]
            if key in seen:
                raise ValueError("duplicate opening root")
            seen.add(key)
            target.write(str(game) + "\n\n")
            count += 1
    if not count:
        raise ValueError("empty opening book")
    return count


def epd_board(line):
    """Board of one EPD line; full FEN lines with move counters are accepted."""
    fields = line.split(";", 1)[0].split()
    if len(fields) >= 6 and fields[4].isdigit() and fields[5].isdigit():
        return chess.Board(" ".join(fields[:6]))
    return chess.Board.from_epd(line)[0]


def epd_book(source, output, count, seed):
    """Write COUNT distinct start positions drawn from SOURCE with SEED.

    The positions are written in their (seeded) drawing order. A match plays
    them sequentially, so no opening repeats inside it, and Fastchess never
    loads the millions of lines of the whole book.
    """
    if count < 1:
        raise ValueError("opening count must be positive")

    def entries(stream):
        for line in stream:
            line = line.strip()
            if line and not line.startswith("#"):
                yield line

    with source.open(encoding="utf-8-sig") as stream:
        total = sum(1 for _ in entries(stream))
    # A few spares cover duplicate or unusable lines of the source.
    order = random.Random(seed).sample(range(total), min(total, count + count // 8 + 16))
    wanted = set(order)
    lines = {}
    with source.open(encoding="utf-8-sig") as stream:
        for index, line in enumerate(entries(stream)):
            if index in wanted:
                lines[index] = line
    seen = set()
    written = []
    for index in order:
        board = epd_board(lines[index])
        key = board.fen(en_passant="legal").rsplit(" ", 2)[0]
        if not board.is_valid() or board.is_game_over() or key in seen:
            continue
        seen.add(key)
        written.append(board.fen())
        if len(written) == count:
            break
    if not written:
        raise ValueError("empty opening book")
    output.write_text("\n".join(written) + "\n", encoding="utf-8", newline="\n")
    return len(written)


def prepare_openings(book, directory, count, seed, split="all", order=None):
    """Write the openings of one run into DIRECTORY.

    Returns (path, openings written, Fastchess -openings arguments, book plies).
    An EPD sample is already shuffled and is played in order unless ORDER says
    otherwise; the legacy family book is shuffled by Fastchess.
    """
    if book.suffix.lower() == ".epd":
        if split != "all":
            raise ValueError("--split selects families of the legacy book; an EPD book has none")
        path = directory / "openings.epd"
        written = epd_book(book, path, count, seed)
        return path, written, ["-openings", f"file={path}", "format=epd", f"order={order or 'sequential'}"], 0
    path = directory / "openings.pgn"
    written = opening_book(book, path, split)
    return path, written, ["-openings", f"file={path}", "format=pgn", f"order={order or 'random'}", "plies=8"], 8


def validate_pgn(path, allow_singletons=False, book_plies=8):
    """Fail closed: faults, incomplete/color-mismatched pairs are not evidence.

    Both games of a pair start from the same position (FEN tag) and replay the
    same BOOK_PLIES book moves (8 for the legacy family book, 0 for EPD books).
    """
    pairs = defaultdict(list)
    reasons = Counter()
    wdl = Counter()
    errors = []
    games = 0
    with Path(path).open(encoding="utf-8-sig") as source:
        while (game := chess.pgn.read_game(source)) is not None:
            games += 1
            if game.errors:
                errors.append(f"game {games}: PGN errors {game.errors}")
                continue
            board = game.board()
            opening = []
            for ply, move in enumerate(game.mainline_moves()):
                if move not in board.legal_moves:
                    errors.append(f"game {games}: illegal move {move}")
                    break
                board.push(move)
                if ply < book_plies:
                    opening.append(move.uci())
            headers = game.headers
            reason = headers.get("Termination", "missing")
            reasons[reason] += 1
            outcome = board.outcome(claim_draw=True)
            result = headers.get("Result")
            # No resignation/adjudication enabled: terminal board must explain result.
            if outcome is None or outcome.result() != result:
                errors.append(f"game {games}: unexplained result {result}, termination={reason}")
            white, black = headers.get("White"), headers.get("Black")
            if {white, black} != {"candidate", "baseline"} or result not in {"1-0", "0-1", "1/2-1/2"}:
                errors.append(f"game {games}: bad players/result")
                continue
            score = 1 if result == "1/2-1/2" else 2 * int((result == "1-0") == (white == "candidate"))
            wdl[{2: "wins", 1: "draws", 0: "losses"}[score]] += 1
            # Fastchess Round is the pair ID; arrival order is concurrent.
            start = headers.get("FEN", chess.STARTING_FEN)
            pairs[headers.get("Round")].append((white, (start, tuple(opening)), score))
    penta = [0] * 5
    unpaired = []
    paired_wdl = Counter()
    for round_id, pair in pairs.items():
        # A normal SPRT stop cancels games already in flight. Keep their
        # completed partners visible, but only COMPLETE pairs enter evidence.
        if allow_singletons and len(pair) == 1 and len(pair[0][1][1]) == book_plies:
            unpaired.append({"round": round_id, "candidate_white": pair[0][0] == "candidate", "score_halfpoints": pair[0][2]})
            continue
        if len(pair) != 2 or {g[0] for g in pair} != {"candidate", "baseline"} or pair[0][1] != pair[1][1] or len(pair[0][1][1]) != book_plies:
            errors.append(f"round {round_id}: missing or mismatched color pair")
            continue
        penta[pair[0][2] + pair[1][2]] += 1
        for game in pair:
            paired_wdl[{2: "wins", 1: "draws", 0: "losses"}[game[2]]] += 1
    if not games:
        errors.append("no completed games")
    return {"games": games, "pairs": sum(penta), "wdl": dict(wdl), "paired_wdl": dict(paired_wdl),
            "unpaired_games": unpaired, "pentanomial": penta,
            "terminations": dict(reasons), "errors": errors, "valid": not errors}


def complete_rounds(text):
    """Split a possibly truncated PGN into what a resumed match may keep.

    Returns (kept text, rounds kept, Fastchess statistics, games dropped).
    Fastchess restarts at the round after the number of counted pairs, so only
    rounds 1..K with both games finished are kept. The cut depends on round
    numbers alone, never on results.
    """
    starts = [match.start() for match in re.finditer(r"^\[Event ", text, re.M)]
    rounds = defaultdict(list)
    for begin, end in zip(starts, starts[1:] + [len(text)]):
        game = text[begin:end].strip()
        headers = dict(re.findall(r'^\[(\w+) "([^"]*)"\]', game, re.M))
        result = headers.get("Result")
        if (result in {"1-0", "0-1", "1/2-1/2"} and game.split()[-1] == result
                and headers.get("Round", "").isdigit() and "\0" not in game):
            score = 1 if result == "1/2-1/2" else 2 * int((result == "1-0") == (headers.get("White") == "candidate"))
            rounds[int(headers["Round"])].append((score, begin, game))
    kept = 0
    while len(rounds.get(kept + 1, ())) == 2:
        kept += 1
    names = {(2, 2): "WW", (1, 2): "WD", (0, 2): "WL", (1, 1): "DD", (0, 1): "LD", (0, 0): "LL"}
    stats = {"wins": 0, "losses": 0, "draws": 0} | {f"penta_{name}": 0 for name in names.values()}
    games = []
    for number in range(1, kept + 1):
        pair = rounds[number]
        stats["penta_" + names[tuple(sorted(game[0] for game in pair))]] += 1
        for score, begin, game in pair:
            stats[{2: "wins", 1: "draws", 0: "losses"}[score]] += 1
            games.append((begin, game))
    kept_text = "".join(game + "\n\n" for _, game in sorted(games))
    return kept_text, kept, stats, len(starts) - len(games)


def write_durably(path, text):
    """Replace PATH in one step, so a power cut leaves the old or the new file."""
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as target:
        target.write(text)
        target.flush()
        os.fsync(target.fileno())
    os.replace(temporary, path)


def resume(directory):
    """Continue an interrupted match in its own directory."""
    output = Path(directory).resolve(strict=True)
    if (output / "summary.json").exists():
        raise ValueError(f"{output} already has a summary; the match is over")
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    changed = [path for path, digest in manifest["sha256"].items() if not Path(path).exists() or sha256(path) != digest]
    if changed:
        raise ValueError(f"changed since the match started: {changed}")
    args = argparse.Namespace(**manifest["args"])
    config_path, pgn_path = output / "fastchess.json", output / "games.pgn"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config["opening"]["order"] != 1:
        raise ValueError("only matches that play their openings in order can be resumed")
    log_path = output / "fastchess.log"
    if (decided := sprt_decision(log_path.read_text(encoding="utf-8", errors="replace"), True)) != "inconclusive":
        raise ValueError(f"the interrupted match had already accepted {decided}")
    original = pgn_path.read_bytes()
    text, kept, stats, dropped = complete_rounds(original.decode("utf-8-sig", errors="replace"))
    resumes = manifest.setdefault("resumes", [])
    (output / f"games-before-resume-{len(resumes) + 1}.pgn").write_bytes(original)
    # Windows refuses to replace a file Fastchess still has open, so a match
    # that is in fact running stops here.
    write_durably(pgn_path, text)
    # A game lost on time or by a crash is unexplained by its final board. Games
    # that are dropped are played again, so a fault of the shutdown itself in
    # the old log does not matter.
    if kept and not (checked := validate_pgn(pgn_path, book_plies=manifest["book_plies"]))["valid"]:
        raise ValueError(f"the games played so far are not valid evidence: {checked['errors'][:3]}")
    config["stats"] = {"candidate vs baseline": stats}
    write_durably(config_path, json.dumps(config, indent=4))
    resumes.append({"utc": datetime.now(timezone.utc).isoformat(), "pairs_kept": kept,
                    "games_dropped": dropped, "runner_sha256": sha256(__file__)})
    write_durably(output / "manifest.json", json.dumps(manifest, indent=2))
    os.environ["ZENITH_SYZYGY_PATH"] = "<empty>"
    print(f"Resuming after {kept} pairs ({dropped} unpaired or unfinished games dropped): {output}", flush=True)
    argv = [args.fastchess, "-config", f"file={config_path}", f"outname={config_path}", "stats=true"]
    return play(args, argv, output, manifest["book_plies"], log_start=log_path.stat().st_size)


def run(args):
    if args.pairs < 1 or args.threads < 1 or args.concurrency < 1 or args.hash < 1:
        raise ValueError("pairs/threads/concurrency/hash must be positive")
    if args.timeout < 1 or (args.nodes is not None and args.nodes < 1):
        raise ValueError("timeout/nodes must be positive")
    if args.threads * args.concurrency > (os.cpu_count() or 1):
        raise ValueError("Threads * concurrency exceeds logical CPU count")
    if args.sprt and (not all(math.isfinite(n) for n in args.sprt) or args.sprt[0] >= args.sprt[1]):
        raise ValueError("SPRT elo0 must be less than elo1")
    if not Path(args.book).exists():
        raise ValueError(f"opening book {args.book} is missing; see data/books/README.md")
    if Path(args.book).suffix.lower() == ".epd" and args.split != "all":
        raise ValueError("--split selects families of the legacy book; an EPD book has none")
    binaries = [Path(p).resolve(strict=True) for p in (args.candidate, args.baseline, args.fastchess)]
    book = Path(args.book).resolve(strict=True)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    # Same tablebase policy even when Zenith discovers its local installation.
    os.environ["ZENITH_SYZYGY_PATH"] = "<empty>"
    common = {"Threads": args.threads, "Hash": args.hash, "Move Overhead": args.overhead,
              "SyzygyPath": "<empty>"}
    settings = [common | options(args.candidate_option), common | options(args.baseline_option)]
    preflights = [preflight(binary, setting, getattr(args, "external_engines", False)) for binary, setting in zip(binaries, settings)]
    openings, count, opening_args, book_plies = prepare_openings(book, output, args.pairs, args.seed, args.split)
    argv = [str(binaries[2])]
    for name, binary, prechecked in zip(("candidate", "baseline"), binaries, preflights):
        argv += ["-engine", f"cmd={binary}", f"name={name}"]
        setting = prechecked["options"]
        # Fastchess expects literal true/false, not Python's title-case spelling.
        setting = {k: str(v).lower() if isinstance(v, bool) else v for k,v in setting.items()}
        argv += [f"option.{key}={value}" for key, value in setting.items()]
    argv += ["-each", f"tc={args.tc}", "timemargin=100", "proto=uci",
             "-rounds", str(args.pairs), "-repeat", "-concurrency", str(args.concurrency),
             *opening_args, "-srand", str(args.seed), "-output", "format=fastchess", "-report", "penta=true",
             "-pgnout", f"file={output / 'games.pgn'}", "notation=san", "nodes=true", "append=false",
             "-config", f"outname={output / 'fastchess.json'}", "-scoreinterval", "8", "-ratinginterval", "8"]
    if args.nodes:
        argv += ["-each", f"nodes={args.nodes}"]
    if args.sprt:
        argv += ["-sprt", f"elo0={args.sprt[0]}", f"elo1={args.sprt[1]}", "alpha=0.05", "beta=0.05", "model=normalized"]
    if args.engine_log:
        argv += ["-log", f"file={output / 'protocol.log'}", "level=trace", "engine=true", "append=false"]
    source_files = sorted((ROOT / "src").rglob("*.rs")) + [ROOT / "Cargo.toml", ROOT / "Cargo.lock"]
    manifest = {"started_utc": datetime.now(timezone.utc).isoformat(), "argv": argv,
                "args": vars(args), "engines": preflights, "logical_cpus": os.cpu_count(),
                "platform": platform.platform(), "processor": platform.processor(),
                "python_version": platform.python_version(),
                "sha256": {str(p): sha256(p) for p in [*binaries, book, openings]},
                "openings": count, "book_plies": book_plies, "python_chess": chess.__version__,
                "runner_sha256": sha256(__file__), "tablebases": "disabled",
                "workspace_source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in source_files},
                "source_note": "Workspace snapshot for provenance; binary hashes identify the actual tested engines."}
    (output / "runner.py").write_bytes(Path(__file__).read_bytes())
    if book_plies:
        # The small family book is kept whole; an EPD book is identified by its
        # hash above and its sample is the openings file itself.
        (output / "openings-source.txt").write_bytes(book.read_bytes())
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Running {args.pairs} pairs, Threads={args.threads}, concurrency={args.concurrency}: {output}", flush=True)
    return play(args, argv, output, book_plies)


def play(args, argv, output, book_plies, log_start=0):
    """Run Fastchess to its end, then check the PGN and write summary.json.

    LOG_START is the length of the log a resumed match already has; faults and
    the decision are read from what Fastchess writes after it.
    """
    log_path = output / "fastchess.log"

    def read_log():
        with log_path.open("rb") as source:
            source.seek(log_start)
            return source.read().decode("utf-8", errors="replace").replace("\r\n", "\n")

    start = awake_seconds()
    wall_start = time.monotonic()
    aborted = None
    with log_path.open("ab" if log_start else "wb") as log:
        process = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
        try:
            while process.poll() is None:
                time.sleep(1)
                elapsed = int(awake_seconds() - start)
                current_log = read_log()
                if FAULT.search(current_log) or elapsed >= args.timeout:
                    aborted = "engine/protocol fault" if FAULT.search(current_log) else "wall-clock limit"
                    terminate_tree(process)
                    break
                if elapsed and elapsed % 30 == 0:
                    print(f"Match running: {elapsed}s", flush=True)
        except BaseException:
            # Terminate the tournament and both engine children on Windows.
            terminate_tree(process)
            raise
    log_text = read_log()
    decision = sprt_decision(log_text, bool(args.sprt))
    faults = FAULT.findall(log_text)
    normal_sprt_stop = bool(args.sprt) and decision in {"H0", "H1"} and process.returncode == 0 and not faults and aborted is None
    validation = validate_pgn(output / "games.pgn", allow_singletons=normal_sprt_stop, book_plies=book_plies) if (output / "games.pgn").exists() else {"valid": False, "errors": ["no PGN"]}
    valid = validation["valid"] and process.returncode == 0 and not faults and aborted is None
    reported_penta = re.findall(r"Ptnml\(0-2\): \[([\d, ]+)\]", log_text)
    if not reported_penta or [int(n) for n in reported_penta[-1].split(",")] != validation.get("pentanomial"):
        valid = False
        validation["errors"].append("PGN pentanomial disagrees with Fastchess final statistics")
    if not normal_sprt_stop and validation.get("pairs") != args.pairs:
        valid = False
        validation["errors"].append("match did not finish its requested pairs or accept a hypothesis")
    validation["valid"] = not validation["errors"]
    summary = {"valid": valid, "exit_code": process.returncode, "aborted": aborted, "seconds": awake_seconds() - start,
               "wall_seconds": time.monotonic() - wall_start, "time_budget_clock": "system-awake",
               "sprt_decision": decision if valid else "invalid", "faults": faults, "pgn": validation}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0 if valid else 1


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--resume":
        return resume(sys.argv[2])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate")
    parser.add_argument("baseline")
    parser.add_argument("output")
    parser.add_argument("--fastchess", default=str(ROOT / "target/fastchess/fastchess-windows-x86-64/fastchess.exe"))
    parser.add_argument("--book", default=str(DEFAULT_BOOK),
                        help="EPD book (default UHO, a seeded sample per match) or the legacy data/openings.txt")
    parser.add_argument("--pairs", type=int, default=128, help="hard cap, two games per pair")
    parser.add_argument("--tc", default="0:02+0.05")
    parser.add_argument("--nodes", type=int, help="optional fixed nodes per move in addition to clocks")
    parser.add_argument("--threads", type=int, choices=range(1, 65), default=1)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--hash", type=int, choices=range(1, 1025), default=16)
    parser.add_argument("--overhead", type=int, choices=range(0, 5001), default=30)
    parser.add_argument("--timeout", type=int, default=3600, help="hard system-awake cap in seconds; interrupted runs are invalid")
    parser.add_argument("--external-engines", action="store_true",
                        help="allow missing Threads=1, Move Overhead and disabled SyzygyPath; Hash and explicit engine options remain required")
    parser.add_argument("--seed", type=int, default=20261026)
    parser.add_argument("--split", choices=["all", "calibration", "holdout"], default="all",
                        help="families of the legacy book only")
    parser.add_argument("--candidate-option", action="append", default=[])
    parser.add_argument("--baseline-option", action="append", default=[])
    parser.add_argument("--sprt", type=float, nargs=2, metavar=("ELO0", "ELO1"))
    parser.add_argument("--engine-log", action="store_true", help="save full UCI trace (can be large)")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
