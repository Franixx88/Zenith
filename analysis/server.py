"""Local, single-session analysis board backed by the native Zenith UCI engine."""
from __future__ import annotations

import argparse
import copy
import functools
import io
import http.client
import json
import logging
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit
import webbrowser

import chess
import chess.engine
import chess.pgn
from process_guard import EngineJob
from review import OPENINGS, Openings, final_score, judge, summary

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).resolve().parent / "static"
MAX_NODES = 4096
MAX_PLIES = 2048
MAX_BODY = 512 * 1024
OPTION_NAMES = ("Threads", "Hash", "MultiPV", "Null Move Pruning", "Selective Pruning",
                "Search Enhancements", "Modern Search", "Singular Extensions", "SMP Voting",
                "RFP Margin", "Futility Margin", "NMP Base Reduction", "LMR Divisor",
                "SyzygyPath", "SyzygyProbeLimit", "SyzygyProbeDepth")
ALWAYS_SAVED = {"Threads", "Hash", "MultiPV"}
# Seconds of thinking: "think" per position on the board (0: no limit), "review" per position of a game.
LIMITS = {"think": 30, "review": 0.5}
LIMIT_RANGES = {"think": (0.1, 3600), "review": (0.1, 60)}
REVIEW_LINES = 2    # the second line shows whether the best move was the only good one
BROWSER_LEASE = 15  # seconds without a browser before the engine stops
MATCH_QUIET = 180   # a match that has not written its log for this long is over
NETWORK = re.compile(r"^evaluation (?:(classical)|NNUE .*EvalFile (?:<internal> )?(.+))$")


class Conflict(ValueError):
    pass


def match_running(directory):
    """An engine match writes its Fastchess log after every few games."""
    def touched(log):
        try:
            return log.stat().st_mtime
        except OSError:
            return 0
    return any(time.time() - touched(log) < MATCH_QUIET for log in directory.glob("*/fastchess.log"))


def private_copy(binary, directory, port):
    """Windows locks a running program: play from a copy, so a build can replace the original."""
    copied = directory / f"engine-{port}{binary.suffix}"
    try:
        directory.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(binary, copied)
        copied.chmod(0o755)
        return copied
    except OSError as error:
        logging.warning("Running the engine in place: %s", error)
        return binary


@functools.cache
def openings():
    return Openings(OPENINGS)


def checked_limits(supplied):
    if not isinstance(supplied, dict) or not set(supplied) <= set(LIMITS):
        raise ValueError("Некорректное время на размышление.")
    for name, value in supplied.items():
        low, high = LIMIT_RANGES[name]
        if type(value) not in (int, float) or not math.isfinite(value) \
                or not (low <= value <= high or (name == "think" and value == 0)):
            raise ValueError(f"Время на размышление: от {str(low).replace('.', ',')} до {high} с.")
    return dict(supplied)


def checked_game(text: str, kind: str) -> chess.pgn.Game:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Вставь FEN или PGN.")
    if len(text.encode("utf-8")) > MAX_BODY:
        raise ValueError("Слишком большой файл; предел — 512 КБ.")
    if kind == "fen":
        try:
            board = chess.Board(text.strip())
        except ValueError as error:
            raise ValueError("Не удалось прочитать FEN: нужны расстановка, очередь хода, рокировки и счётчики.") from error
        if not board.is_valid():
            raise ValueError("Некорректная позиция: проверь королей, шах, пешки и рокировки.")
        game = chess.pgn.Game()
        game.setup(board)
        return game
    stream = io.StringIO(text)
    game = chess.pgn.read_game(stream)
    if game is None or game.errors:
        raise ValueError("PGN содержит некорректные или нелегальные ходы.")
    if not game.variations and "[" not in text and text.strip() not in {"*", "1-0", "0-1", "1/2-1/2"}:
        raise ValueError("Не удалось распознать PGN.")
    if chess.pgn.read_game(stream) is not None:
        raise ValueError("Импортируй одну партию за раз.")
    board = game.board()
    if board.chess960 or not board.is_valid():
        raise ValueError("Поддерживаются корректные позиции стандартных шахмат.")
    stack = [(game, board, 0)]
    count = 0
    while stack:
        node, board, ply = stack.pop()
        count += 1
        if count > MAX_NODES or ply > MAX_PLIES:
            raise ValueError("Слишком большое дерево вариантов.")
        for child in node.variations:
            if child.move not in board.legal_moves:
                raise ValueError("В PGN найден нелегальный ход.")
            following = board.copy(stack=False)
            following.push(child.move)
            stack.append((child, following, ply + 1))
    return game


class Study:
    """All document changes are atomic under the enclosing session lock."""
    def __init__(self):
        self.install(chess.pgn.Game())

    def install(self, game):
        self.game = game
        self.nodes = {}
        self.ids = {}
        stack = [game]
        while stack:
            node = stack.pop()
            index = len(self.nodes)
            self.nodes[index] = node
            self.ids[id(node)] = index
            stack.extend(reversed(node.variations))
        self.current = 0
        self.tree_cache = None

    @property
    def node(self):
        return self.nodes[self.current]

    def board(self):
        # Retains the entire move stack, including imported FEN and variations.
        return self.node.board()

    def line(self):
        result = []
        node = self.node
        while node.parent is not None:
            result.append(self.ids[id(node)])
            node = node.parent
        return [0, *reversed(result)]

    def mainline(self):
        node, result = self.game, [0]
        while node.variations:
            node = node.variations[0]
            result.append(self.ids[id(node)])
        return result

    def add_moves(self, tokens):
        if not isinstance(tokens, list) or not 1 <= len(tokens) <= 128:
            raise ValueError("Ожидалась последовательность ходов UCI.")
        board = self.board()
        if len(board.move_stack) + len(tokens) > MAX_PLIES or len(self.nodes) + len(tokens) > MAX_NODES:
            raise ValueError("Достигнут предел дерева вариантов.")
        moves = []
        for token in tokens:
            move = board.parse_uci(token)
            if move not in board.legal_moves:
                raise ValueError("Нелегальный ход.")
            board.push(move)
            moves.append(move)
        # Validate the whole PV BEFORE publishing any part of it.
        node = self.node
        for move in moves:
            found = next((child for child in node.variations if child.move == move), None)
            node = found if found is not None else node.add_variation(move)
            if id(node) not in self.ids:
                index = len(self.nodes)
                self.ids[id(node)] = index
                self.nodes[index] = node
        self.current = self.ids[id(node)]
        self.tree_cache = None
        if node.is_mainline():
            self.sync_result()

    def sync_result(self):
        outcome = self.game.end().board().outcome(claim_draw=True)
        self.game.headers["Result"] = outcome.result() if outcome else "*"

    def navigate(self, destination):
        node = self.node
        if isinstance(destination, int) and not isinstance(destination, bool):
            if destination not in self.nodes:
                raise ValueError("Этот ход больше не существует.")
            self.current = destination
        elif destination == "first":
            self.current = 0
        elif destination == "previous":
            self.current = self.ids[id(node.parent)] if node.parent else 0
        elif destination == "next":
            if node.variations:
                self.current = self.ids[id(node.variations[0])]
        elif destination == "last":
            while node.variations:
                node = node.variations[0]
            self.current = self.ids[id(node)]
        else:
            raise ValueError("Неизвестное направление.")

    def tree(self):
        if self.tree_cache is not None:
            return self.tree_cache
        result = []
        stack = [(self.game, self.game.board())]
        while stack:
            node, board = stack.pop()
            index = self.ids[id(node)]
            result.append({"id": index, "parent": self.ids.get(id(node.parent)),
                           "san": node.san() if node.parent else "Начальная позиция",
                           "uci": node.move.uci() if node.move else None,
                           "ply": board.ply(), "children": [self.ids[id(n)] for n in node.variations]})
            for child in reversed(node.variations):
                following = board.copy(stack=False)
                following.push(child.move)
                stack.append((child, following))
        self.tree_cache = result
        return result

    def pgn(self):
        exporter = chess.pgn.StringExporter(headers=True, variations=True, comments=True)
        return self.game.accept(exporter)


class Batch:
    """Collects the lines of one MultiPV depth; a partial or mixed set is never returned."""

    def __init__(self, expected):
        self.expected = expected
        self.depth = None
        self.lines = {}

    def add(self, info, board):
        rank = info.get("multipv", 1)
        if "score" not in info or not 1 <= rank <= self.expected:
            return None
        depth = info.get("depth", 0)
        if rank == 1:
            self.lines, self.depth = {}, depth
        elif self.depth != depth:
            return None
        white = info["score"].white()
        line = {name: info[name] for name in ("depth", "seldepth", "nodes", "nps", "time", "tbhits") if name in info}
        line.update(cp=white.score(), mate=white.mate(), pv=[],
                    bound="lower" if info.get("lowerbound") else "upper" if info.get("upperbound") else None)
        position = board.copy()
        for move in info.get("pv", []):
            if move not in position.legal_moves:
                break
            line["pv"].append({"uci": move.uci(), "san": position.san(move),
                               "number": position.fullmove_number, "turn": "w" if position.turn else "b"})
            position.push(move)
        if not line["pv"]:
            return None
        self.lines[rank] = line
        lines = [self.lines[index] for index in sorted(self.lines)]
        if len({line["pv"][0]["uci"] for line in lines}) != self.expected:
            return None
        return copy.deepcopy(lines)


class AnalysisSession:
    def __init__(self, binary: Path, state_path: Path | None = None, start_engine=True, *,
                 net: Path | None = None, background=True, matches: Path | None = None):
        self.binary = binary
        self.net = net
        self.background = background
        self.matches = matches
        self.state_path = state_path
        self.lock = threading.RLock()
        self.changed = threading.Condition(self.lock)
        self.wake = threading.Event()
        self.closed = threading.Event()
        self.token = secrets.token_urlsafe(32)
        self.study = Study()
        self.revision = 0
        self.sequence = 0
        self.game_id = 0
        self.enabled = True
        self.last_seen = 0.0
        self.current_analysis = None
        self.analysis = {"status": "waiting", "pv": [], "nodes": 0}
        self.batch = None
        self.evaluations = {}
        self.review = None          # {"line": node ids, "status": running / stopped / done, "opening": name}
        self.review_results = {}    # node id -> score and lines
        self.review_verdicts = {}   # node id -> label of the move that led there
        self.review_search = None
        self.review_sequence = 0
        self.options = {}
        self.limits = LIMITS.copy()
        self.saved_settings = {}
        self.network = None
        self.settings = {"Threads": min(8, os.cpu_count() or 1), "Hash": 128}
        self.engine_name = "Zenith"
        self.engine_pid = None
        self.error = None
        self._restore()
        # A match loses games on time when the board takes its processor: begin paused.
        self.busy = matches is not None and match_running(matches)
        self.held = self.busy and self.enabled
        if self.held:
            self.enabled = False
        self.worker = None
        self.watchdog = None
        if start_engine:
            self.start()

    def start(self):
        self.worker = threading.Thread(target=self._worker, name="zenith-uci-bridge", daemon=True)
        self.watchdog = threading.Thread(target=self._watchdog, name="zenith-browser-lease", daemon=True)
        self.worker.start()
        self.watchdog.start()

    def _restore(self):
        if self.state_path is None or not self.state_path.exists():
            return
        try:
            if self.state_path.stat().st_size > MAX_BODY * 2:
                raise ValueError("saved session is too large")
            saved = json.loads(self.state_path.read_text(encoding="utf-8"))
            self.study.install(checked_game(saved["pgn"], "pgn"))
            for index in saved.get("path", []):
                if not isinstance(index, int) or index < 0:
                    raise ValueError("bad cursor")
                node = self.study.node.variations[index]
                self.study.current = self.study.ids[id(node)]
            # Untrusted saved options are checked against the real UCI schema later.
            settings = saved.get("settings", {})
            if saved.get("version") != 2:
                # Old files also stored the search defaults of the engine of that day.
                settings = {name: value for name, value in settings.items()
                            if name in ALWAYS_SAVED or name.startswith("Syzygy")}
            self.saved_settings = settings
            for name, value in saved.get("limits", {}).items():
                try:
                    self.limits.update(checked_limits({name: value}))
                except ValueError:
                    logging.warning("Ignoring the saved time %s", name)
            self.enabled = saved.get("enabled", True) if type(saved.get("enabled", True)) is bool else True
        except (ValueError, KeyError, IndexError, TypeError, AttributeError, OSError) as error:
            logging.warning("Cannot restore analysis session: %s", error)
            self.study = Study()

    def _save(self):
        if self.state_path is None:
            return
        path = []
        node = self.study.node
        while node.parent is not None:
            path.append(node.parent.variations.index(node))
            node = node.parent
        # Search parameters are saved only where the user changed them, so a newer engine brings its own.
        settings = {name: value for name, value in self.settings.items() if name in ALWAYS_SAVED
                    or value != self.options.get(name, {}).get("default")}
        payload = {"version": 2, "pgn": self.study.pgn(), "path": list(reversed(path)),
                   "settings": self.saved_settings | settings, "limits": self.limits,
                   "enabled": self.enabled or self.held}
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.state_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            temporary.replace(self.state_path)
        except OSError:
            logging.exception("Cannot save analysis session")

    def _notify(self):
        self.sequence += 1
        self.changed.notify_all()

    def touch(self):
        with self.lock:
            inactive = self._browser_gone()
            self.last_seen = time.monotonic()
            if inactive:
                self.wake.set()

    def _browser_gone(self):
        return time.monotonic() - self.last_seen > BROWSER_LEASE

    def adopt_options(self, options):
        """The engine's UCI options and the settings saved for them, each checked on its own."""
        with self.lock:
            self.options = options
            for name, value in self.saved_settings.items():
                try:
                    self.settings.update(self._parse_settings({name: value}))
                except ValueError as error:
                    logging.warning("Ignoring a saved engine setting: %s", error)
            self.saved_settings = {}
            for name, option in options.items():
                self.settings.setdefault(name, option["default"])
            self._notify()

    def status_fields(self):
        """What can change without a new position on the board."""
        return {"revision": self.revision, "sequence": self.sequence, "analysis": copy.deepcopy(self.analysis),
                "error": self.error, "options": copy.deepcopy(self.options), "settings": self.settings.copy(),
                "limits": self.limits.copy(), "engine": self.engine_name, "network": self.network,
                "busy": self.busy, "cpus": os.cpu_count()}

    def review_state(self):
        if self.review is None:
            return None
        line = self.review["line"]
        moves = {node: self.review_verdicts[node] for node in line if node in self.review_verdicts}
        scores = {node: {name: self.review_results[node].get(name) for name in ("cp", "mate", "winner")}
                  for node in line if node in self.review_results}
        return {**self.review, "done": len(scores), "total": len(line), "scores": scores, "moves": moves,
                **summary(moves.values())}

    def snapshot(self):
        with self.lock:
            board = self.study.board()
            outcome = board.outcome(claim_draw=True)
            pieces = {chess.square_name(sq): piece.symbol() for sq, piece in board.piece_map().items()}
            return {**self.status_fields(), "token": self.token,
                    "node": self.study.current, "fen": board.fen(en_passant="fen"), "pieces": pieces,
                    "turn": "w" if board.turn else "b", "check": board.is_check(),
                    "king": chess.square_name(board.king(board.turn)) if board.is_check() else None,
                    "legal": [move.uci() for move in board.legal_moves],
                    "lastMove": board.peek().uci() if board.move_stack else None,
                    "result": outcome.result() if outcome else None,
                    "termination": outcome.termination.name if outcome else None,
                    "headers": dict(self.study.game.headers), "tree": self.study.tree(),
                    "path": self.study.line(), "enabled": self.enabled, "review": self.review_state(),
                    "evaluations": {node: {"cp": found["cp"], "mate": found["mate"]}
                                    for node, found in self.evaluations.items()}}

    def _invalidate(self):
        self.revision += 1
        self.error = None
        self.batch = None
        self.analysis = copy.deepcopy(self.evaluations.get(self.study.current, {"pv": [], "nodes": 0}))
        self.analysis["status"] = "review" if self._reviewing() else "starting" if self.enabled else "paused"
        outcome = self.study.board().outcome(claim_draw=True)
        if outcome is not None:  # known without the engine
            self.analysis = {"status": "terminal", "pv": [], "nodes": 0,
                             "cp": 0 if outcome.winner is None else None,
                             "mate": None if outcome.winner is None else 0,
                             "winner": None if outcome.winner is None else "w" if outcome.winner else "b"}
        if self.current_analysis is not None:
            self.current_analysis.stop()
        self.wake.set()
        self._notify()

    def _reviewing(self):
        return self.review is not None and self.review["status"] == "running"

    def _touch_review(self):
        self.review_sequence += 1

    def _stop_review(self, status="stopped"):
        if self._reviewing():
            self.review["status"] = status
            self._touch_review()
        if self.review_search is not None:
            self.review_search.stop()

    def _forget_review(self):
        self._stop_review()
        self.review, self.review_results, self.review_verdicts = None, {}, {}
        self._touch_review()

    def _start_review(self, fresh):
        line = self.study.mainline()
        if len(line) < 2:
            raise ValueError("Сначала сделай ходы или загрузи партию.")
        self._stop_review()
        if fresh:
            self._forget_review()
        boards = [self.study.game.board()]
        for node in line[1:]:
            board = boards[-1].copy(stack=False)
            board.push(self.study.nodes[node].move)
            boards.append(board)
        waiting = any(node not in self.review_results for node in line)
        self.review = {"line": line, "status": "running" if waiting else "done", "opening": openings().name(boards)}
        self._touch_review()

    def _parse_settings(self, supplied):
        if not isinstance(supplied, dict) or len(supplied) > len(OPTION_NAMES):
            raise ValueError("Некорректные настройки.")
        result = {}
        for name, value in supplied.items():
            if name not in self.options:
                raise ValueError(f"Недоступная опция: {name}")
            option = self.options[name]
            if option["type"] == "check":
                if type(value) is not bool:
                    raise ValueError(f"{name}: требуется переключатель.")
            elif option["type"] == "spin":
                if type(value) is not int or not option["min"] <= value <= option["max"]:
                    raise ValueError(f"{name}: допустимо {option['min']}–{option['max']}.")
            elif not isinstance(value, str) or len(value) > 4096 or any(c in value for c in "\r\n\0"):
                raise ValueError(f"{name}: некорректная строка.")
            if name == "SyzygyPath" and value.strip() not in {"", "<empty>"}:
                paths = value.strip().strip('"').split(os.pathsep)
                if any(not Path(path).is_dir() for path in paths):
                    raise ValueError("Папка Syzygy не найдена.")
                if not any(any(Path(path).glob("*.rtbw")) or any(Path(path).glob("*.rtbz")) for path in paths):
                    raise ValueError("В папках Syzygy не найдены .rtbw/.rtbz таблицы.")
            result[name] = value
        return result

    def action(self, request):
        if not isinstance(request, dict):
            raise ValueError("Ожидался JSON-объект.")
        with self.lock:
            # Mutations from a stale tab cannot overwrite a newer position.
            if request.get("revision") != self.revision:
                raise Conflict("Позиция уже изменилась. Попробуй ещё раз.")
            action = request.get("action")
            if action == "move":
                self.study.add_moves([request.get("move")])
            elif action == "pv":
                before = self.study.current
                try:
                    if "from" in request:
                        if type(request["from"]) is not int:
                            raise ValueError("Неизвестная позиция.")
                        self.study.navigate(request["from"])
                    self.study.add_moves(request.get("moves"))
                except (ValueError, TypeError):
                    self.study.current = before
                    raise
            elif action == "navigate":
                self.study.navigate(request.get("to"))
            elif action in {"fen", "pgn", "new"}:
                game = chess.pgn.Game() if action == "new" else checked_game(request.get("text"), action)
                self.study.install(game)
                if action == "pgn":
                    self.study.navigate("last")
                self.evaluations.clear()
                self._forget_review()
                self.game_id += 1
            elif action == "promote":
                if self.study.node.parent:
                    self.study.node.parent.promote_to_main(self.study.node)
                    self.study.tree_cache = None
                    self.study.sync_result()
                    if self.review and self.review["line"] != self.study.mainline()[:len(self.review["line"])]:
                        self._stop_review()  # another game now; positions in common stay reviewed
                        self.review = None
                        self._touch_review()
            elif action == "settings":
                if not {"settings", "limits"} & set(request):
                    raise ValueError("Некорректные настройки.")
                settings = self._parse_settings(request.get("settings", {}))
                self.limits.update(checked_limits(request.get("limits", {})))
                if any(self.settings.get(name) != value for name, value in settings.items()):
                    self.settings.update(settings)
                    self.evaluations.clear()
            elif action == "review":
                if type(request.get("run")) is not bool:
                    raise ValueError("Требуется run=true/false.")
                if request["run"]:
                    self._start_review(fresh=request.get("fresh") is True)
                else:
                    self._stop_review()
            elif action == "clear":
                self.evaluations.clear()
                self.game_id += 1
            elif action == "analysis":
                if type(request.get("enabled")) is not bool:
                    raise ValueError("Требуется enabled=true/false.")
                self.enabled, self.held = request["enabled"], False
            else:
                raise ValueError("Неизвестное действие.")
            self.last_seen = time.monotonic()
            self._invalidate()
            self._save()
            return self.snapshot()

    def _watchdog(self):
        checked = time.monotonic()
        while not self.closed.wait(1):
            if self.matches is not None and time.monotonic() - checked > 10:
                checked, busy = time.monotonic(), match_running(self.matches)
                with self.lock:
                    if busy != self.busy:
                        self.busy = busy
                        self._notify()
            with self.lock:
                if self.current_analysis is not None and self._browser_gone():
                    self.current_analysis.stop()
                    self.analysis["status"] = "waiting"
                    self._notify()

    def _note_network(self, info):
        if found := NETWORK.match(info.get("string", "")):
            self.network = "классическая оценка" if found[1] else Path(found[2]).stem

    def _publish(self, info, board, revision, node):
        with self.lock:
            if revision != self.revision:
                return
            self._note_network(info)
            if info.get("string", "").startswith("search complete"):
                self.analysis["status"] = "complete"
                self._notify()
                return
            if self.batch is None:
                self.batch = Batch(min(self.settings.get("MultiPV", 1), board.legal_moves.count()))
            lines = self.batch.add(info, board)
            if lines is None:
                return
            self.analysis = {**lines[0], "variations": lines, "status": "running", "node": node}
            self.evaluations[node] = copy.deepcopy(self.analysis)
            self._notify()

    def review_step(self, engine):
        """Look at one more position of the reviewed game; False when there is nothing to do now."""
        with self.lock:
            review = self.review
            if self.closed.is_set() or not self._reviewing() or self._browser_gone():
                return False
            # From the end: the hash already knows what follows, so neighbouring scores agree better.
            node = next(node for node in reversed(review["line"]) if node not in self.review_results)
            board = self.study.nodes[node].board()
        result = final_score(board, last=node == review["line"][-1])
        if result is None:
            lines = self._look(engine, review, board)
            result = lines and {"cp": lines[0]["cp"], "mate": lines[0]["mate"], "lines": lines}
        with self.lock:
            if result is None or self.review is not review or not self._reviewing():
                return False
            self.review_results[node] = result
            at = review["line"].index(node)
            for child in review["line"][max(at, 1):at + 2]:
                self._judge(child)
            if "lines" in result and self.evaluations.get(node, {}).get("depth", 0) <= result["lines"][0].get("depth", 0):
                self.evaluations[node] = {**result["lines"][0], "variations": result["lines"], "node": node}
                if node == self.study.current:
                    self.analysis = {**copy.deepcopy(self.evaluations[node]), "status": "review"}
            if all(node in self.review_results for node in review["line"]):
                review["status"] = "done"
            self._touch_review()
            self._notify()
            return True

    def _look(self, engine, review, board):
        """The best lines of a position after the chosen time; None if the review was stopped."""
        # A busy computer may not finish even one depth in a very short time: depth 2 always ends.
        with self.lock:
            limits = [chess.engine.Limit(time=self.limits["review"]), chess.engine.Limit(depth=2)]
        for limit in limits:
            with self.lock:
                settings, game_id = self.settings.copy(), self.game_id
            engine.configure({name: value for name, value in settings.items() if name != "MultiPV"})
            count = REVIEW_LINES if "MultiPV" in engine.options else None
            search = engine.analysis(board, limit=limit, multipv=count, game=game_id, info=chess.engine.INFO_ALL)
            with self.lock:
                self.review_search = search
                if self.closed.is_set() or self.review is not review or not self._reviewing():
                    search.stop()
            batch, lines = Batch(min(count or 1, board.legal_moves.count())), None
            try:
                for info in search:
                    self._note_network(info)
                    lines = batch.add(info, board) or lines
                search.wait()
            finally:
                with self.lock:
                    self.review_search = None
            with self.lock:
                if self.closed.is_set() or self.review is not review or not self._reviewing():
                    return None
            if lines:
                return lines
        raise RuntimeError("движок не вернул оценку позиции")

    def _judge(self, child):
        """Label the move that led to this node once both of its positions are known."""
        node = self.study.nodes[child]
        before = self.review_results.get(self.study.ids[id(node.parent)])
        after = self.review_results.get(child)
        if after is None or not before or "lines" not in before:
            return
        board, best = node.parent.board(), before["lines"][0]
        self.review_verdicts[child] = {
            **judge(board, node.move, before["lines"], after, previous=node.parent.move, openings=openings()),
            "turn": "w" if board.turn else "b",
            "best": {"cp": best["cp"], "mate": best["mate"], "san": best["pv"][0]["san"],
                     "moves": [move["uci"] for move in best["pv"][:12]]}}

    def _worker(self):
        engine = None
        job = None
        try:
            job = EngineJob()
            # No console window; idle priority gives way to everything else on the computer.
            flags = 0x08000000 | (0x40 if self.background else 0) if os.name == "nt" else 0
            engine = chess.engine.SimpleEngine.popen_uci(str(self.binary), timeout=10, cwd=str(ROOT), creationflags=flags)
            self.engine_pid = engine.transport.get_pid()
            job.assign(self.engine_pid)
            if self.net is not None:
                engine.configure({"EvalFile": str(self.net)})
            self.engine_name = engine.id.get("name", "Zenith")
            self.adopt_options({name: {"type": option.type, "default": option.default,
                                       "min": option.min, "max": option.max}
                                for name, option in engine.options.items() if name in OPTION_NAMES})
            self.wake.set()
            while not self.closed.is_set():
                self.wake.wait()
                self.wake.clear()
                while self.review_step(engine):
                    pass
                with self.lock:
                    if self.closed.is_set():
                        break
                    if self._browser_gone():
                        continue
                    if self._reviewing():
                        self.wake.set()
                        continue
                    if not self.enabled:
                        if self.analysis["status"] == "review":
                            self.analysis["status"] = "paused"
                            self._notify()
                        continue
                    revision, node, game_id = self.revision, self.study.current, self.game_id
                    board = self.study.board()
                    settings = self.settings.copy()
                    limit = chess.engine.Limit(time=self.limits["think"]) if self.limits["think"] else None
                    if board.is_game_over(claim_draw=True):
                        continue
                # python-chess manages MultiPV via analysis(), not configure().
                engine.configure({name: value for name, value in settings.items() if name != "MultiPV"})
                count = settings.get("MultiPV", 1) if "MultiPV" in engine.options else None
                analysis = engine.analysis(board, limit=limit, multipv=count, game=game_id, info=chess.engine.INFO_ALL)
                with self.lock:
                    self.current_analysis = analysis
                    if revision != self.revision or not self.enabled or self.closed.is_set():
                        analysis.stop()
                try:
                    for info in analysis:
                        self._publish(info, board, revision, node)
                    analysis.wait()
                finally:
                    with self.lock:
                        self.current_analysis = None
        except Exception as error:
            logging.exception("Zenith analysis failed")
            with self.lock:
                self.error = f"Не удалось запустить анализ: {error}"
                self.analysis["status"] = "error"
                self._notify()
        finally:
            if engine:
                try:
                    engine.quit()
                except (chess.engine.EngineError, TimeoutError):
                    engine.close()
            if job:
                job.close()

    def close(self):
        self.closed.set()
        with self.lock:
            for search in (self.current_analysis, self.review_search):
                if search is not None:
                    search.stop()
            self.wake.set()
            self._notify()
        if self.worker:
            self.worker.join(timeout=12)
        if self.watchdog:
            self.watchdog.join(timeout=2)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = os.name != "nt"  # on Windows reuse would let two servers share the port

    def __init__(self, port, session):
        self.session = session
        self.allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        super().__init__(("127.0.0.1", port), Handler)
        if port == 0:
            self.allowed_hosts = {f"127.0.0.1:{self.server_port}", f"localhost:{self.server_port}"}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def handle(self):
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError):
            # Closing/reloading the board is a normal stream disconnect.
            pass

    def log_message(self, *args):
        pass

    def _headers(self, status, content_type, size=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; script-src 'self'; frame-ancestors 'none'")
        if size is not None:
            self.send_header("Content-Length", str(size))
        self.end_headers()

    def _json(self, data, status=200):
        body = json.dumps(data, ensure_ascii=False).encode()
        self._headers(status, "application/json; charset=utf-8", len(body))
        self.wfile.write(body)

    def _local(self):
        if self.headers.get("Host") not in self.server.allowed_hosts:
            self._json({"error": "Local connections only"}, 403)
            self.close_connection = True
            return False
        if self.headers.get("Sec-Fetch-Site") == "cross-site" and self.headers.get("Sec-Fetch-Mode") != "navigate":
            self._json({"error": "Foreign request rejected"}, 403)
            self.close_connection = True
            return False
        origin = self.headers.get("Origin")
        if origin and origin not in {f"http://{host}" for host in self.server.allowed_hosts}:
            self._json({"error": "Foreign origin rejected"}, 403)
            self.close_connection = True
            return False
        return True

    def do_GET(self):
        if not self._local():
            return
        path = urlsplit(self.path).path
        session = self.server.session
        try:
            if path == "/api/state":
                session.touch()
                self._json(session.snapshot())
            elif path == "/api/health":
                self._json({"app": "zenith-analysis", "api": 1, "engine": session.engine_name,
                            "engine_pid": session.engine_pid, "pid": os.getpid(),
                            "persistent": session.state_path is not None})
            elif path == "/api/events":
                self._events()
            elif path == "/api/pgn":
                with session.lock:
                    pgn = session.study.pgn().encode()
                self._headers(200, "application/x-chess-pgn; charset=utf-8", len(pgn))
                self.wfile.write(pgn)
            else:
                relative = "index.html" if path == "/" else path.lstrip("/")
                file = (STATIC / relative).resolve()
                if not file.is_relative_to(STATIC.resolve()) or not file.is_file():
                    self._json({"error": "Not found"}, 404)
                    return
                types = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                         ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml"}
                body = file.read_bytes()
                self._headers(200, types.get(file.suffix, "application/octet-stream"), len(body))
                self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def do_POST(self):
        if not self._local():
            return
        session = self.server.session
        if not secrets.compare_digest(self.headers.get("X-Zenith-Token", ""), session.token):
            self._json({"error": "Invalid session token"}, 403)
            self.close_connection = True
            return
        if urlsplit(self.path).path != "/api/action":
            self._json({"error": "Not found"}, 404)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_BODY:
                raise ValueError("Слишком большой или пустой запрос.")
            request = json.loads(self.rfile.read(size))
            self._json(session.action(request))
        except Conflict as error:
            self._json({"error": str(error)}, 409)
        except (json.JSONDecodeError, UnicodeDecodeError, TypeError, KeyError, IndexError, AttributeError, RecursionError):
            self._json({"error": "Некорректный запрос."}, 400)
        except ValueError as error:
            self._json({"error": str(error)}, 400)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def _events(self):
        session = self.server.session
        self._headers(200, "text/event-stream; charset=utf-8")
        sequence = revision = reviewed = -1
        self.connection.settimeout(15)
        try:
            while not session.closed.is_set():
                session.touch()
                with session.changed:
                    if session.sequence == sequence:
                        session.changed.wait(timeout=5)
                    next_sequence, next_revision = session.sequence, session.revision
                    if next_revision != revision:
                        event, payload = "state", session.snapshot()
                    elif next_sequence != sequence:
                        event, payload = "analysis", session.status_fields()
                        if session.review_sequence != reviewed:
                            payload["review"] = session.review_state()
                    else:
                        event = None
                    reviewed = session.review_sequence
                if event:
                    message = f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
                    self.wfile.write(message.encode())
                else:
                    self.wfile.write(b": heartbeat\n\n")
                self.wfile.flush()
                sequence, revision = next_sequence, next_revision
                # UI updates are capped; this never slows the native search.
                session.closed.wait(0.15)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError):
            pass


def already_running(port):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=1)
    try:
        connection.request("GET", "/api/health")
        response = connection.getresponse()
        health = json.loads(response.read())
        return response.status == 200 and health.get("app") == "zenith-analysis" and health.get("api") == 1
    except (OSError, ValueError, AttributeError, http.client.HTTPException):
        return False
    finally:
        connection.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--engine", type=Path, default=ROOT / "target/release" / ("zenith.exe" if os.name == "nt" else "zenith"))
    parser.add_argument("--net", type=Path, help="NNUE file (.znnue) instead of the network inside the engine")
    parser.add_argument("--normal-priority", action="store_true",
                        help="let the engine compete with other programs; an engine match may lose games on time")
    parser.add_argument("--open", action="store_true", help="open the board in the default browser")
    parser.add_argument("--no-save", action="store_true", help="neither restore nor save the game and the settings")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port must be 1..65535")
    if not args.engine.is_file():
        parser.error("Build the engine first: cargo build --release --bin zenith")
    if args.net is not None and not args.net.is_file():
        parser.error(f"no such network: {args.net}")
    url = f"http://127.0.0.1:{args.port}"
    if already_running(args.port):
        print(f"Already running: {url}", flush=True)
        if args.open:
            webbrowser.open(url)
        return
    logging.basicConfig(level=logging.WARNING)
    runs = ROOT / "runs/analysis"
    session = AnalysisSession(args.engine.resolve(), None if args.no_save else runs / "session.json", start_engine=False,
                              net=args.net and args.net.resolve(), background=not args.normal_priority,
                              matches=ROOT / "target/matches")
    try:
        server = Server(args.port, session)
    except OSError:
        parser.exit(1, f"Port {args.port} is taken by another program; choose one with --port.\n")
    session.binary = private_copy(session.binary, runs, args.port)
    session.start()
    print(f"Zenith analysis board: {url}", flush=True)
    print("Ctrl+C stops the server and the engine.", flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        session.close()
        server.server_close()


if __name__ == "__main__":
    main()
