#!/usr/bin/env python3
"""SPSA tuning of Zenith search parameters with fastchess mini-matches.

Every iteration draws a random sign vector delta, plays ``--pairs`` game pairs
between theta + c_k*delta ("plus") and theta - c_k*delta ("minus") and moves
theta by r_k * c_k * (wins - losses) * delta. The gain schedule follows the
OpenBench convention: each parameter has C_end (perturbation at the last
iteration) and R_end (learning rate at the last iteration), with
c_k = c / (k+1)^0.101 and a_k = a / (A+k+1)^0.602, A = 0.1 * iterations.

The engine must list the parameters as UCI spin options: build it with
``cargo build --release --features tune``. State is written after every
iteration to ``OUT/state.json``; ``--resume`` continues an interrupted run.
Openings: a seeded pool drawn once from the same UHO EPD book as
tools/engine_test.py, shuffled differently for every iteration.

    .venv-nnue/Scripts/python.exe tools/spsa.py ENGINE OUT --iterations 3000 \
        --tc 0:05+0.05 --concurrency 3 --option EvalFile=ABS_NET
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from engine_test import DEFAULT_BOOK, prepare_openings  # noqa: E402

ALPHA, GAMMA = 0.602, 0.101
RESULT = re.compile(r"Wins: (\d+), Losses: (\d+), Draws: (\d+)")
# Parameters that predate the table; they are tuned like every other one.
SPIN = re.compile(r"^option name (.+?) type spin default (-?\d+) min (-?\d+) max (-?\d+)$")
NOT_TUNED = {"Threads", "Hash", "MultiPV", "Move Overhead", "SyzygyProbeDepth",
             "SyzygyProbeLimit"}


def uci_parameters(engine: Path) -> dict[str, dict]:
    """Spin options the engine reports, minus resource and protocol options."""
    out = subprocess.run([str(engine)], input="uci\nquit\n", capture_output=True,
                         text=True, timeout=60).stdout
    params = {}
    for line in out.splitlines():
        match = SPIN.match(line.strip())
        if match and match[1] not in NOT_TUNED:
            name, default, low, high = match[1], *map(int, match.groups()[1:])
            params[name] = dict(value=float(default), min=low, max=high,
                                c_end=max(1.0, (high - low) / 20), r_end=0.002)
    return params


def schedule(param: dict, iterations: int) -> tuple[float, float]:
    """(c, a) constants of one parameter for a run of ``iterations``."""
    big_a = 0.1 * iterations
    c = param["c_end"] * iterations ** GAMMA
    a_end = param["r_end"] * param["c_end"] ** 2
    return c, a_end * (big_a + iterations) ** ALPHA


def play(args, plus: dict[str, int], minus: dict[str, int], seed: int, workdir: Path) -> tuple[int, int, int]:
    engines = []
    for name, values in (("plus", plus), ("minus", minus)):
        engines += ["-engine", f"cmd={args.engine}", f"name={name}"]
        engines += [f"option.{key}={value}" for key, value in values.items()]
    each = ["-each", f"tc={args.tc}", "timemargin=100", "proto=uci", "option.Threads=1",
            f"option.Hash={args.hash}", "option.Move Overhead=30", "option.SyzygyPath=<empty>"]
    each += [f"option.{option}" for option in args.option]
    command = [args.fastchess, *engines, *each, "-rounds", str(args.pairs), "-games", "2", "-repeat",
               "-concurrency", str(min(args.concurrency, 2 * args.pairs)),
               *args.opening_args, "-srand", str(seed), "-output", "format=fastchess"]
    result = subprocess.run(command, capture_output=True, text=True, timeout=args.timeout,
                            cwd=workdir)
    found = RESULT.findall(result.stdout)
    if result.returncode or not found:
        tail = "\n".join(result.stdout.splitlines()[-20:])
        raise RuntimeError(f"fastchess failed ({result.returncode}):\n{tail}\n{result.stderr[-2000:]}")
    wins, losses, draws = map(int, found[-1])
    if wins + losses + draws != 2 * args.pairs:
        raise RuntimeError(f"expected {2 * args.pairs} games, got {wins + losses + draws}")
    if re.search(r"disconnect|illegal", result.stdout, re.IGNORECASE):
        raise RuntimeError("disconnect or illegal move; inspect the engine")
    if re.search(r"loses on time", result.stdout, re.IGNORECASE):
        print("warning: time loss in this iteration", flush=True)
    return wins, losses, draws


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("engine", type=Path, help="engine built with --features tune")
    parser.add_argument("out", type=Path)
    parser.add_argument("--iterations", type=int, default=3000)
    parser.add_argument("--pairs", type=int, default=3, help="game pairs per iteration")
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument("--tc", default="0:05+0.05")
    parser.add_argument("--hash", type=int, default=16)
    parser.add_argument("--option", action="append", default=[],
                        help="NAME=VALUE for both sides, e.g. EvalFile=D:/net.znnue")
    parser.add_argument("--params", type=Path, help="JSON with value/min/max/c_end/r_end per parameter")
    parser.add_argument("--only", nargs="*", help="tune only these parameter names")
    parser.add_argument("--fastchess", default=str(ROOT / "target/fastchess/fastchess-windows-x86-64/fastchess.exe"))
    parser.add_argument("--book", type=Path, default=DEFAULT_BOOK)
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.engine = args.engine.resolve(strict=True)
    # Fastchess runs inside OUT, so every path handed to it must be absolute.
    args.out = args.out.resolve()
    state_path = args.out / "state.json"

    if args.resume:
        state = json.loads(state_path.read_text())
        if state["iterations"] != args.iterations:
            parser.error("--iterations must match the interrupted run")
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        params = json.loads(args.params.read_text()) if args.params else uci_parameters(args.engine)
        if args.only:
            missing = set(args.only) - params.keys()
            if missing:
                parser.error(f"unknown parameters: {sorted(missing)}")
            params = {name: params[name] for name in args.only}
        if not params:
            parser.error("no tunable spin options; build the engine with --features tune")
        state = dict(iterations=args.iterations, iteration=0, params=params, wins=0, losses=0,
                     draws=0, args={k: str(v) for k, v in vars(args).items()}, started=time.time())
        # Every iteration shuffles this pool with its own seed.
        pool = max(10_000, args.iterations * args.pairs)
        _, _, opening_args, _ = prepare_openings(args.book, args.out, pool, args.seed, order="random")
        state["opening_args"] = opening_args
    params = state["params"]
    # Runs started before EPD support used the family book's PGN.
    args.opening_args = state.get("opening_args") or [
        "-openings", f"file={args.out / 'openings.pgn'}", "format=pgn", "order=random", "plies=8"]
    rng = random.Random(f"{args.seed}:{state['iteration']}")
    log = (args.out / "iterations.jsonl").open("a", encoding="utf-8")

    while state["iteration"] < args.iterations:
        k = state["iteration"]
        delta = {name: rng.choice((-1, 1)) for name in params}
        plus, minus, steps = {}, {}, {}
        for name, p in params.items():
            c, a = schedule(p, args.iterations)
            c_k = c / (k + 1) ** GAMMA
            a_k = a / (0.1 * args.iterations + k + 1) ** ALPHA
            steps[name] = (c_k, a_k / c_k ** 2)
            plus[name] = min(p["max"], max(p["min"], round(p["value"] + c_k * delta[name])))
            minus[name] = min(p["max"], max(p["min"], round(p["value"] - c_k * delta[name])))
        wins, losses, draws = play(args, plus, minus, args.seed + k, args.out)
        for name, p in params.items():
            c_k, r_k = steps[name]
            p["value"] = min(p["max"], max(p["min"], p["value"] + r_k * c_k * (wins - losses) * delta[name]))
        state["iteration"] = k + 1
        state["wins"] += wins
        state["losses"] += losses
        state["draws"] += draws
        log.write(json.dumps(dict(iteration=k + 1, wins=wins, losses=losses, draws=draws,
                                  values={n: round(p["value"], 3) for n, p in params.items()})) + "\n")
        log.flush()
        tmp = state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=1))
        os.replace(tmp, state_path)
        if (k + 1) % 10 == 0 or k + 1 == args.iterations:
            games = state["wins"] + state["losses"] + state["draws"]
            print(f"iteration {k + 1}/{args.iterations} games {games} "
                  + " ".join(f"{n}={round(p['value'])}" for n, p in params.items()), flush=True)

    final = {name: round(p["value"]) for name, p in params.items()}
    (args.out / "final.json").write_text(json.dumps(final, indent=1))
    print("final", json.dumps(final))


if __name__ == "__main__":
    main()
