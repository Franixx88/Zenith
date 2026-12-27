"""Watch engine matches in the browser: SPRT progress and the games themselves.

    .venv-nnue/Scripts/python.exe tools/match_viewer.py --open

Serves http://127.0.0.1:8765 to this computer only. It reads the files that
engine_test.py and Fastchess write below target/matches and changes nothing.
Fastchess writes a game when it ends, so the board replays finished games.
"""
from __future__ import annotations

import argparse
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import re
import threading
import time
from urllib.parse import parse_qs, urlsplit
import webbrowser

import chess
import chess.pgn
import chess.svg

ROOT = Path(__file__).resolve().parents[1]
PAGE = Path(__file__).with_name("match_viewer.html")
NUMBER = r"[-+]?(?:\d+(?:\.\d+)?|inf|nan)"
ELO = re.compile(rf"^Elo: ({NUMBER}) \+/- ({NUMBER})")
GAMES = re.compile(r"^Games: (\d+), Wins: (\d+), Losses: (\d+), Draws: (\d+)")
PENTA = re.compile(r"^Ptnml\(0-2\): \[([\d, ]+)\]")
LLR = re.compile(rf"^LLR: ({NUMBER}).*?\(({NUMBER}), ({NUMBER})\) \[({NUMBER}), ({NUMBER})\]")
HEADER = re.compile(rb'^\[(\w+) "([^"]*)"\]', re.M)
RESULTS = {b"1-0", b"0-1", b"1/2-1/2"}
REASON = re.compile(rb", ([A-Z][^{},]*)\}\s*\S+\s*$")
COMMENT = re.compile(r"^\s*([+-]?(?:M\d+|\d+\.\d+))/(\d+)\s+([\d.]+)s(?:.*?n=(\d+))?")
QUIET_SECONDS = 180  # no output for this long: the match is not running
SESSION_GAP = 600    # a pause between games longer than this is an outage


def finite(text):
    value = float(text)
    return value if abs(value) < 1e9 else None


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def when(text):
    try:
        return datetime.strptime(text, "%Y-%m-%dT%H:%M:%S %z").timestamp()
    except ValueError:
        return None


class Match:
    """One match directory; files are read incrementally as they grow."""

    def __init__(self, directory):
        self.directory = directory
        self.lock = threading.Lock()
        self.manifest = {}
        self.log_at = self.pgn_at = 0
        self.grew = 0.0
        self.history, self.block, self.games = [], {}, []

    def _tail(self, name, start):
        """New bytes of a file; a file that shrank was replaced: start over."""
        try:
            with (self.directory / name).open("rb") as source:
                size = source.seek(0, os.SEEK_END)
                restarted = size < start
                source.seek(0 if restarted else start)
                return source.read(), restarted
        except OSError:
            return b"", False

    def refresh(self):
        self.manifest = read_json(self.directory / "manifest.json")
        seen_before = self.log_at > 0
        data, restarted = self._tail("fastchess.log", self.log_at)
        if restarted:
            self.log_at, self.history, self.block = 0, [], {}
        data = data[:data.rfind(b"\n") + 1]
        self.log_at += len(data)
        for line in data.decode("utf-8", errors="replace").splitlines():
            self._log_line(line)
        games, restarted = self._tail("games.pgn", self.pgn_at)
        if restarted:
            self.pgn_at, self.games = 0, []
        self._index(games)
        if data and seen_before:  # the first read of an old match is not growth
            self.grew = time.time()

    def _log_line(self, line):
        if line.startswith("Results of "):
            self.block = {}
        elif found := ELO.match(line):
            self.block.update(elo=finite(found[1]), error=finite(found[2]))
        elif found := GAMES.match(line):
            games, wins, losses, draws = map(int, found.groups())
            self.block.update(games=games, wins=wins, losses=losses, draws=draws)
        elif found := PENTA.match(line):
            self.block["penta"] = [int(n) for n in found[1].split(",")]
        elif found := LLR.match(line):
            llr, low, high, elo0, elo1 = map(finite, found.groups())
            self.block.update(llr=llr, low=low, high=high, elo0=elo0, elo1=elo1)
        elif line.startswith("-----") and "games" in self.block:
            # A resumed match counts on from the games it kept.
            while self.history and self.history[-1]["games"] >= self.block["games"]:
                self.history.pop()
            self.history.append(self.block)
            self.block = {}

    def _index(self, data):
        starts = [found.start() for found in re.finditer(rb"^\[Event ", data, re.M)]
        base = self.pgn_at
        for begin, end in zip(starts, starts[1:] + [len(data)]):
            text = data[begin:end]
            headers = dict(HEADER.findall(text))
            result = headers.get(b"Result")
            if result not in RESULTS or not text.rstrip().endswith(result):
                break  # still being written
            reason = REASON.search(text)
            draw = result == b"1/2-1/2"
            candidate_white = headers.get(b"White") == b"candidate"
            self.games.append({
                "at": (base + begin, len(text)),
                "round": headers.get(b"Round", b"").decode(), "candidateWhite": candidate_white,
                "result": result.decode(),
                "outcome": "draw" if draw else "win" if (result == b"1-0") == candidate_white else "loss",
                "reason": reason[1].decode(errors="replace") if reason else "",
                "plies": text.count(b"{"),
                "ended": when(headers.get(b"GameEndTime", b"").decode()),
            })
            self.pgn_at = base + end

    def status(self):
        summary = read_json(self.directory / "summary.json")
        if summary:
            return summary.get("sprt_decision") or "unknown"
        try:
            touched = max((self.directory / name).stat().st_mtime for name in ("fastchess.log", "manifest.json"))
        except OSError:
            touched = 0
        return "running" if time.time() - max(touched, self.grew) < QUIET_SECONDS else "cut"

    def speed(self):
        """Games per hour over the last stretch without an outage."""
        ends = [game["ended"] for game in self.games[-90:] if game["ended"]]
        first = len(ends) - 1
        while first > 0 and abs(ends[first] - ends[first - 1]) < SESSION_GAP:
            first -= 1
        span = ends[-1] - ends[first] if ends else 0
        return round((len(ends) - 1 - first) * 3600 / span) if span > 30 else None

    def players(self):
        args = self.manifest.get("args") or {}
        def player(side):
            binary = Path(str(args.get(side, side))).stem
            net = next((Path(option.partition("=")[2]).stem for option in args.get(f"{side}_option") or []
                        if option.startswith("EvalFile=")), "")
            return binary.removesuffix("-base"), net
        (engine, net), (base_engine, base_net) = player("candidate"), player("baseline")
        if engine == base_engine and net != base_net:
            return {"candidate": net, "baseline": base_net}
        return {"candidate": engine, "baseline": base_engine}

    def brief(self):
        with self.lock:
            self.refresh()
            last = self.history[-1] if self.history else {}
            return {"name": self.directory.name, "status": self.status(), "games": last.get("games", len(self.games)),
                    "started": self.manifest.get("started_utc", ""), **self.players()}

    def full(self):
        brief = self.brief()
        with self.lock:
            args = self.manifest.get("args") or {}
            games = [{key: value for key, value in game.items() if key != "at"} | {"id": number}
                     for number, game in enumerate(self.games)][-300:]
            return brief | {
                "history": self.history, "list": games, "finished": len(self.games), "speed": self.speed(),
                "tc": args.get("tc", ""), "cap": 2 * (args.get("pairs") or 0),
                "outages": [2 * item["pairs_kept"] for item in self.manifest.get("resumes", [])]}

    def game(self, number):
        with self.lock:
            begin, length = self.games[number]["at"]
            info = {key: value for key, value in self.games[number].items() if key != "at"}
            with (self.directory / "games.pgn").open("rb") as source:
                source.seek(begin)
                text = source.read(length).decode("utf-8", errors="replace")
        game = chess.pgn.read_game(io.StringIO(text))
        board = game.board()
        plies = []
        first = {"fen": board.board_fen(), "white": board.turn, "number": board.fullmove_number}
        for node in game.mainline():
            white = board.turn
            ply = {"san": board.san(node.move), "uci": node.move.uci(), "white": white, "number": board.fullmove_number}
            board.push(node.move)
            ply.update(fen=board.board_fen(), check=board.is_check())
            if found := COMMENT.match(node.comment or ""):
                score, depth, seconds, nodes = found.groups()
                sign = 1 if white else -1  # Fastchess scores are the mover's
                if "M" in score:
                    sign *= -1 if score.startswith("-") else 1
                    ply.update(eval=100 * sign, text=("+" if sign > 0 else "−") + "M" + score.lstrip("+-M"))
                else:
                    value = sign * float(score)
                    ply.update(eval=value, text=f"{value:+.2f}".replace("-", "−"))
                ply.update(depth=int(depth), seconds=float(seconds), nodes=int(nodes or 0))
            plies.append(ply)
        return info | {"id": number, "start": first, "moves": plies}


class Viewer:
    def __init__(self, directory):
        self.directory = directory
        self.matches = {}
        self.lock = threading.Lock()

    def scan(self):
        with self.lock:
            found = {path.parent.name for path in self.directory.glob("*/fastchess.log")}
            self.matches = {name: self.matches.get(name) or Match(self.directory / name) for name in found}
            return dict(self.matches)

    def answer(self, path, query):
        if path == "/api/matches":
            titles = read_json(self.directory / "titles.json")
            briefs = [match.brief() for match in self.scan().values()]
            briefs.sort(key=lambda item: (item["status"] == "running", item["started"]), reverse=True)
            return [item | {"title": titles.get(item["name"], "")} for item in briefs]
        match = self.scan()[query["name"][0]]
        if path == "/api/match":
            return match.full()
        if path == "/api/game":
            number = int(query["id"][0])
            if number < 0:
                raise KeyError(number)
            return match.game(number)
        raise KeyError(path)


def handler(viewer):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            # Another site must not read this through a rebound host name.
            if (self.headers.get("Host") or "").split(":")[0] not in {"127.0.0.1", "localhost"}:
                return self.send(403, "text/plain", b"local only")
            url = urlsplit(self.path)
            try:
                if url.path == "/":
                    return self.send(200, "text/html; charset=utf-8", PAGE.read_bytes())
                if found := re.fullmatch(r"/piece/([PNBRQKpnbrqk])\.svg", url.path):
                    image = ('<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
                             f'viewBox="0 0 45 45">{chess.svg.PIECES[found[1]]}</svg>')
                    return self.send(200, "image/svg+xml", image.encode(), "max-age=86400")
                if url.path.startswith("/api/"):
                    body = json.dumps(viewer.answer(url.path, parse_qs(url.query)), ensure_ascii=False)
                    return self.send(200, "application/json; charset=utf-8", body.encode())
                self.send(404, "text/plain", b"not found")
            except (KeyError, IndexError, ValueError):
                self.send(404, "text/plain", b"not found")

        def send(self, code, kind, body, cache="no-store"):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    return Handler


def step_aside():
    """Never take CPU time from the engines being tested."""
    if os.name == "nt":
        import ctypes
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass(ctypes.c_void_p(kernel.GetCurrentProcess()), 0x40)  # IDLE_PRIORITY_CLASS


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False  # on Windows reuse would let two viewers share the port


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--matches", type=Path, default=ROOT / "target/matches")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="open the page in the default browser")
    args = parser.parse_args()
    address = f"http://127.0.0.1:{args.port}"
    step_aside()
    try:
        server = Server(("127.0.0.1", args.port), handler(Viewer(args.matches.resolve())))
    except OSError:
        print(f"port {args.port} is taken; the viewer is probably already running: {address}")
        if args.open:
            webbrowser.open(address)
        return
    print(f"Matches: {address}  (Ctrl+C to stop)", flush=True)
    if args.open:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
