import copy
import http.client
import json
import logging
import os
from pathlib import Path
import tempfile
import threading
import subprocess
import sys
import time
import unittest
from unittest import mock

import chess
import chess.engine
from server import AnalysisSession, Conflict, Server, Study, checked_game, match_running, private_copy, ROOT, main

# While engine matches run on this computer: ZENITH_TEST_THREADS=1 and an idle-priority shell.
THREADS = int(os.environ.get("ZENITH_TEST_THREADS", "2"))
SPIN = {"Threads": (8, 1, 64), "Hash": (16, 1, 1024), "MultiPV": (1, 1, 32), "RFP Margin": (120, 40, 300)}
CHECK = {"Singular Extensions": True}


def schema():
    options = {name: {"type": "spin", "default": d, "min": low, "max": high} for name, (d, low, high) in SPIN.items()}
    return options | {name: {"type": "check", "default": d, "min": None, "max": None} for name, d in CHECK.items()}


class DocumentTests(unittest.TestCase):
    def test_branches_keep_mainline_and_full_history(self):
        study = Study()
        study.add_moves(["e2e4", "e7e5", "g1f3"])
        main = study.current
        study.navigate("first")
        study.add_moves(["d2d4", "d7d5"])
        branch = study.current
        self.assertEqual(study.game.variations[0].move.uci(), "e2e4")
        self.assertEqual([m.uci() for m in study.board().move_stack], ["d2d4", "d7d5"])
        self.assertIn("( 1. d4 d5 )", study.pgn())
        study.install(checked_game(study.pgn(), "pgn"))
        self.assertEqual(len(study.nodes), 6)
        self.assertNotEqual(main, branch)

    def test_illegal_pv_is_atomic_and_null_moves_are_rejected(self):
        study = Study()
        for moves in [["e2e4", "e7e4"], ["0000"], [None]]:
            with self.assertRaises((ValueError, TypeError)):
                study.add_moves(moves)
            self.assertEqual(len(study.nodes), 1)
            self.assertEqual(study.current, 0)

    def test_special_moves_and_underpromotion(self):
        for fen, moves in [
            ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", ["e1g1", "e8c8"]),
            ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", ["e5d6"]),
            ("7k/P7/8/8/8/8/8/7K w - - 0 1", ["a7a8n"]),
        ]:
            study = Study()
            study.install(checked_game(fen, "fen"))
            study.add_moves(moves)
            expected = chess.Board(fen)
            for move in moves:
                expected.push_uci(move)
            self.assertEqual(study.board().fen(), expected.fen())
            self.assertEqual(study.board().root().fen(), chess.Board(fen).fen())
            if moves == ["a7a8n"]:
                self.assertEqual(study.game.headers["Result"], "1/2-1/2")

    def test_bad_import_does_not_replace_document_and_stale_actions_conflict(self):
        session = AnalysisSession(Path("unused"), start_engine=False)
        session.action({"revision": 0, "action": "move", "move": "e2e4"})
        with self.assertRaises(Conflict):
            session.action({"revision": 0, "action": "new"})
        before = session.study.pgn()
        for text in ["8/8/8/8/8/8/8/8 w - - 0 1", "invalid"]:
            with self.assertRaises(ValueError):
                session.action({"revision": 1, "action": "fen", "text": text})
        self.assertEqual(session.study.pgn(), before)
        with self.assertRaises(ValueError):
            checked_game("1. e4 e5 2. Ke3 *", "pgn")
        with self.assertRaises(ValueError):
            checked_game("this is not a chess game", "pgn")

    def test_saved_variation_and_cursor_restore(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "session.json"
            session = AnalysisSession(Path("unused"), path, start_engine=False)
            session.action({"revision": 0, "action": "move", "move": "e2e4"})
            session.action({"revision": 1, "action": "navigate", "to": "first"})
            session.action({"revision": 2, "action": "move", "move": "d2d4"})
            restored = AnalysisSession(Path("unused"), path, start_engine=False)
            self.assertEqual(restored.study.board().fen(), session.study.board().fen())
            self.assertEqual(restored.study.pgn(), session.study.pgn())

    def test_stale_engine_info_cannot_replace_new_position(self):
        session = AnalysisSession(Path("unused"), start_engine=False)
        session.action({"revision": 0, "action": "move", "move": "e2e4"})
        before = copy.deepcopy(session.analysis)
        session._publish({"score": chess.engine.PovScore(chess.engine.Cp(123), chess.WHITE)}, chess.Board(), 0, 0)
        self.assertEqual(session.analysis, before)

    def test_score_is_normalized_to_white_and_pv_to_san(self):
        session = AnalysisSession(Path("unused"), start_engine=False)
        board = chess.Board()
        board.push_uci("e2e4")
        move = board.parse_uci("e7e5")
        session._publish({"score": chess.engine.PovScore(chess.engine.Cp(75), chess.BLACK),
                          "pv": [move], "depth": 5}, board, 0, 0)
        self.assertEqual(session.analysis["cp"], -75)
        self.assertEqual(session.analysis["pv"][0]["san"], "e5")
        self.assertEqual(session.analysis["pv"][0]["turn"], "b")

    def test_multipv_publishes_only_a_complete_same_depth_batch(self):
        session = AnalysisSession(Path("unused"), start_engine=False)
        session.settings["MultiPV"] = 3
        board = chess.Board()
        def feed(rank, depth, uci, score):
            session._publish({"multipv": rank, "depth": depth, "nodes": 1000,
                "score": chess.engine.PovScore(chess.engine.Cp(score), chess.WHITE),
                "pv": [board.parse_uci(uci)]}, board, session.revision, 0)
        feed(1, 4, "e2e4", 50)
        feed(2, 4, "d2d4", 30)
        self.assertFalse(session.analysis["pv"])
        feed(3, 4, "g1f3", 10)
        self.assertEqual(len(session.analysis["variations"]), 3)
        self.assertEqual(session.analysis["cp"], 50)
        feed(1, 5, "e2e4", 45)
        feed(2, 4, "d2d4", 29)
        feed(3, 5, "g1f3", 10)
        self.assertEqual(session.analysis["depth"], 4)
        feed(2, 5, "d2d4", 28)
        self.assertEqual(session.analysis["depth"], 5)
        self.assertEqual([line["cp"] for line in session.analysis["variations"]], [45, 28, 10])


    def test_unreadable_fen_is_explained(self):
        for text in ["8/8/8/8/8/8/8/8 w - - 0 1", "rnbqkbnr/pppppppp/8/8 w KQkq - 0 1", "e4 e5"]:
            with self.assertRaisesRegex(ValueError, "[а-я]"):
                checked_game(text, "fen")

    def test_better_line_opens_from_the_position_before_the_mistake(self):
        session = AnalysisSession(Path("unused"), start_engine=False)
        session.action({"revision": 0, "action": "pv", "moves": ["e2e4", "e7e5", "g1f3"]})
        session.action({"revision": 1, "action": "pv", "from": 1, "moves": ["c7c5"]})
        self.assertEqual([move.uci() for move in session.study.board().move_stack], ["e2e4", "c7c5"])
        self.assertEqual(session.study.game.variations[0].variations[0].move.uci(), "e7e5")
        with self.assertRaises(ValueError):
            session.action({"revision": 2, "action": "pv", "from": 1, "moves": ["e2e4"]})
        with self.assertRaises(ValueError):
            session.action({"revision": 2, "action": "pv", "from": 99, "moves": ["c7c5"]})
        self.assertEqual([move.uci() for move in session.study.board().move_stack], ["e2e4", "c7c5"])


class SettingsTests(unittest.TestCase):
    def session(self, path=None, **more):
        session = AnalysisSession(Path("unused"), path, start_engine=False, **more)
        session.adopt_options(schema())
        return session

    def test_threads_and_times_survive_a_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "session.json"
            session = self.session(path)
            state = session.action({"revision": 0, "action": "settings", "settings": {"Threads": 3, "RFP Margin": 90},
                                    "limits": {"think": 12.5, "review": 0.3}})
            self.assertEqual(state["limits"], {"think": 12.5, "review": 0.3})
            restored = self.session(path)
            self.assertEqual((restored.settings["Threads"], restored.settings["RFP Margin"]), (3, 90))
            self.assertEqual(restored.limits, {"think": 12.5, "review": 0.3})

    def test_only_changed_search_parameters_are_saved(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "session.json"
            self.session(path).action({"revision": 0, "action": "settings", "settings": {"Threads": 3}})
            self.assertEqual(set(json.loads(path.read_text(encoding="utf-8"))["settings"]), {"Threads", "Hash", "MultiPV"})

    def test_old_session_keeps_resources_but_not_the_old_search_defaults(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "session.json"
            path.write_text(json.dumps({"pgn": "1. e4 *", "path": [0], "enabled": True, "settings": {
                "Threads": 4, "Hash": 512, "MultiPV": 5, "Singular Extensions": False, "RFP Margin": 100}}), encoding="utf-8")
            restored = self.session(path)
            self.assertEqual([restored.settings[name] for name in ("Threads", "Hash", "MultiPV")], [4, 512, 5])
            self.assertEqual((restored.settings["Singular Extensions"], restored.settings["RFP Margin"]), (True, 120))

    def test_one_bad_saved_value_does_not_lose_the_others(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "session.json"
            path.write_text(json.dumps({"version": 2, "pgn": "1. e4 *", "path": [0], "limits": {"think": "x", "review": 2},
                "settings": {"Threads": 4, "Hash": 99999, "Gone Option": 1}}), encoding="utf-8")
            restored = self.session(path)
            self.assertEqual((restored.settings["Threads"], restored.settings["Hash"]), (4, 128))
            self.assertEqual(restored.limits["review"], 2)

    def test_bad_settings_change_nothing(self):
        session = self.session()
        before = (session.settings.copy(), session.limits.copy())
        for request in [{"settings": {"Threads": 0}}, {"settings": {"Threads": 65}}, {"settings": {"Threads": "4"}},
                        {"settings": {"Threads": True}}, {"settings": {"EvalFile": "x"}}, {"settings": []},
                        {"settings": {"Threads": 2}, "limits": {"think": -1}}, {"limits": {"review": 0}},
                        {"limits": {"review": float("nan")}}, {"limits": {"review": True}}, {"limits": {"depth": 3}},
                        {"limits": {"think": 1e9}}, {}]:
            with self.assertRaises(ValueError, msg=str(request)):
                session.action({"revision": session.revision, "action": "settings", **request})
        self.assertEqual((session.settings, session.limits), before)

    def test_board_waits_while_an_engine_match_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            matches, state = Path(directory) / "matches", Path(directory) / "session.json"
            self.assertFalse(match_running(matches))
            log = matches / "a-vs-b" / "fastchess.log"
            log.parent.mkdir(parents=True)
            log.write_text("Results of a vs b")
            self.assertTrue(match_running(matches))
            session = self.session(state, matches=matches)
            self.assertTrue(session.snapshot()["busy"])
            self.assertFalse(session.enabled)
            session.action({"revision": 0, "action": "move", "move": "e2e4"})
            os.utime(log, (time.time() - 3600,) * 2)
            self.assertFalse(match_running(matches))
            # The pause was the board's own idea, so it is not remembered.
            self.assertTrue(self.session(state, matches=matches).enabled)

    def test_engine_runs_from_a_copy_so_a_build_can_replace_the_original(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "zenith.exe"
            source.write_bytes(b"first")
            copy = private_copy(source, Path(directory) / "run", 8766)
            source.write_bytes(b"second")
            self.assertEqual(copy.read_bytes(), b"first")
            self.assertEqual(private_copy(source, Path(directory) / "run", 8766).read_bytes(), b"second")


class FakeEngine:
    """Answers every search at once from a table {move stack: [(cp or "#n", moves), ...]} for White."""
    def __init__(self, table):
        self.table, self.calls, self.configured, self.options = table, [], [], schema()

    def configure(self, settings):
        self.configured.append(settings)

    def analysis(self, board, limit=None, multipv=None, game=None, info=None):
        self.calls.append((" ".join(move.uci() for move in board.move_stack), limit, multipv))
        rows = self.table.get(self.calls[-1][0], [(0, [move.uci()]) for move in list(board.legal_moves)[:multipv]])
        infos = []
        for rank, (value, moves) in enumerate(rows, 1):
            score = chess.engine.Mate(int(value[1:])) if isinstance(value, str) else chess.engine.Cp(value)
            infos.append({"multipv": rank, "depth": 9, "nodes": 10, "pv": [chess.Move.from_uci(move) for move in moves],
                          "score": chess.engine.PovScore(score, chess.WHITE)})
        class Search(list):
            stop = wait = lambda self: None
        return Search(infos)


class ReviewTests(unittest.TestCase):
    # 1. e4 e5 2. Qh5 Ke7?? 3. Qxe5#
    TABLE = {
        "": [(20, ["e2e4"]), (15, ["d2d4"])],
        "e2e4": [(20, ["e7e5"]), (30, ["c7c5"])],
        "e2e4 e7e5": [(25, ["g1f3"]), (10, ["b1c3"])],
        "e2e4 e7e5 d1h5": [(-10, ["b8c6"]), (40, ["d8e7"])],
        "e2e4 e7e5 d1h5 e8e7": [("#1", ["h5e5"]), (100, ["g1f3"])],
    }

    def setUp(self):
        self.session = AnalysisSession(Path("unused"), start_engine=False)
        self.session.adopt_options(schema())
        self.engine = FakeEngine(self.TABLE)
        self.act("pgn", text="1. e4 e5 2. Qh5 Ke7 3. Qxe5# 1-0")

    def act(self, name, **payload):
        return self.session.action({"revision": self.session.revision, "action": name, **payload})

    def run_review(self, steps=99):
        for _ in range(steps):
            if not self.session.review_step(self.engine):
                break
        return self.session.snapshot()["review"]

    def labels(self, review):
        return [review["moves"].get(node, {}).get("label") for node in review["line"][1:]]

    def test_whole_game_is_judged(self):
        self.act("settings", settings={"Threads": 3}, limits={"review": 0.7})
        self.act("review", run=True)
        review = self.run_review()
        self.assertEqual((review["status"], review["done"], review["total"]), ("done", 6, 6))
        self.assertEqual(self.labels(review), ["book", "book", "good", "blunder", "best"])
        self.assertEqual(review["b"]["counts"]["blunder"], 1)
        self.assertLess(review["b"]["accuracy"], review["w"]["accuracy"])
        blunder = review["moves"][review["line"][4]]
        self.assertEqual((blunder["best"]["san"], blunder["best"]["cp"], blunder["best"]["moves"]), ("Nc6", -10, ["b8c6"]))
        self.assertEqual(review["scores"][review["line"][5]]["winner"], "w")
        self.assertEqual(review["opening"], "Открытая игра")
        # Mate on the board needs no search; the others get the chosen time and threads, two lines each.
        self.assertEqual(len(self.engine.calls), 5)
        self.assertEqual({(limit.time, count) for _, limit, count in self.engine.calls}, {(0.7, 2)})
        self.assertEqual({settings["Threads"] for settings in self.engine.configured}, {3})
        self.assertNotIn("MultiPV", self.engine.configured[0])

    def test_stop_keeps_what_is_done_and_continue_does_only_the_rest(self):
        self.act("review", run=True)
        self.assertEqual(self.run_review(steps=3)["done"], 3)
        self.act("review", run=False)
        self.assertFalse(self.session.review_step(self.engine))
        self.assertEqual(self.session.snapshot()["review"]["status"], "stopped")
        calls = len(self.engine.calls)
        self.act("review", run=True)
        self.assertEqual(self.run_review()["status"], "done")
        self.assertEqual(len(self.engine.calls) - calls, 3)
        self.act("review", run=True, fresh=True)
        self.assertEqual(self.session.snapshot()["review"]["done"], 0)

    def test_browsing_does_not_disturb_the_review_but_a_new_game_ends_it(self):
        self.act("review", run=True)
        self.run_review(steps=2)
        self.act("navigate", to="first")
        self.act("move", move="d2d4")
        review = self.run_review()
        self.assertEqual((review["status"], review["total"]), ("done", 6))
        self.act("review", run=True, fresh=True)
        self.act("new")
        self.assertIsNone(self.session.snapshot()["review"])
        self.assertFalse(self.session.review_step(self.engine))

    def test_result_that_arrives_after_stop_is_dropped(self):
        self.act("review", run=True)
        search = self.engine.analysis
        def stopped(*args, **kwargs):
            self.act("new")
            return search(*args, **kwargs)
        self.engine.analysis = stopped
        self.run_review(steps=2)  # the first position is mate and needs no search
        self.assertEqual((self.session.snapshot()["review"], self.session.review_results), (None, {}))

    def test_review_waits_for_the_browser(self):
        self.act("review", run=True)
        self.session.last_seen = time.monotonic() - 60
        self.assertFalse(self.session.review_step(self.engine))
        self.assertEqual(self.session.snapshot()["review"]["status"], "running")

    def test_nothing_to_review_and_bad_requests(self):
        with self.assertRaises(ValueError):
            self.act("review")
        with self.assertRaises(ValueError):
            self.act("review", run="yes")
        self.act("new")
        with self.assertRaises(ValueError):
            self.act("review", run=True)


class HTTPTests(unittest.TestCase):
    def setUp(self):
        self.session = AnalysisSession(Path("unused"), start_engine=False)
        self.server = Server(0, self.session)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.session.close()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def request(self, method, path, data=None, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=3)
        connection.request(method, path, json.dumps(data) if data is not None else None, headers or {})
        response = connection.getresponse()
        status, body = response.status, response.read()
        connection.close()
        return status, body

    def test_real_state_move_and_static_page(self):
        status, body = self.request("GET", "/api/state")
        state = json.loads(body)
        self.assertEqual(status, 200)
        self.assertEqual(len(state["legal"]), 20)
        status, body = self.request("POST", "/api/action", {"action": "move", "revision": 0, "move": "e2e4"}, {"X-Zenith-Token": state["token"]})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["turn"], "b")
        self.assertEqual(self.request("GET", "/")[0], 200)
        self.assertEqual(self.request("GET", "/pieces/wN.svg")[0], 200)

    def test_reject_foreign_origin_csrf_and_path_traversal(self):
        self.assertEqual(self.request("POST", "/api/action", {"action": "new", "revision": 0})[0], 403)
        headers = {"X-Zenith-Token": self.session.token, "Origin": "https://example.org"}
        self.assertEqual(self.request("POST", "/api/action", {"action": "new", "revision": 0}, headers)[0], 403)
        self.assertEqual(self.request("GET", "/api/state", headers={"Host": "evil.invalid"})[0], 403)
        self.assertEqual(self.request("GET", "/../server.py")[0], 404)

    def test_bad_requests_are_answered_and_change_nothing(self):
        headers = {"X-Zenith-Token": self.session.token}
        revision = self.session.revision
        for data in [[], 5, None, {}, {"revision": revision}, {"revision": revision, "action": "quit"},
                     {"revision": revision, "action": ["move"]}, {"revision": revision, "action": "move"},
                     {"revision": revision, "action": "move", "move": "e2e5"},
                     {"revision": revision, "action": "engine", "path": "C:/Windows/System32/cmd.exe"},
                     {"revision": revision, "action": "settings", "settings": {"EvalFile": "x"}},
                     {"revision": revision, "action": "navigate", "to": 7}, {"revision": revision, "action": "pgn", "text": 7},
                     {"revision": revision, "action": "review", "run": True}]:
            status, body = self.request("POST", "/api/action", data, headers)
            self.assertIn(status, {400, 409}, data)
            self.assertTrue(json.loads(body)["error"], data)
        self.assertEqual(self.session.revision, revision)
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=3)
        for body in ["{", "[" * 100000, b"\xff\xfe", ""]:
            connection.request("POST", "/api/action", body, headers)
            response = connection.getresponse()
            self.assertEqual((response.status, bool(response.read())), (400, True))
            connection.close()
        self.assertEqual(self.request("POST", "/api/other", {}, headers)[0], 404)

    def test_review_must_also_come_from_this_page(self):
        self.session.action({"revision": 0, "action": "move", "move": "e2e4"})
        data = {"action": "review", "run": True, "revision": 1}
        for headers in [{}, {"X-Zenith-Token": "guess"}, {"X-Zenith-Token": self.session.token, "Host": "evil.invalid"},
                        {"X-Zenith-Token": self.session.token, "Origin": "http://127.0.0.1:1"}]:
            self.assertEqual(self.request("POST", "/api/action", data, headers)[0], 403)
        self.assertIsNone(self.session.review)

    def test_second_launch_opens_existing_board_without_another_engine(self):
        argv = ["server.py", "--port", str(self.server.server_port), "--open"]
        with mock.patch.object(sys, "argv", argv), mock.patch("server.webbrowser.open") as browser, mock.patch("server.AnalysisSession") as constructor:
            main()
            constructor.assert_not_called()
            browser.assert_called_once_with(f"http://127.0.0.1:{self.server.server_port}")


class NativeEngineTests(unittest.TestCase):
    def test_real_native_multipv_batches_and_rapid_position_change(self):
        binary = Path(os.environ.get("ZENITH_TEST_ENGINE", str(ROOT / "target/release/zenith.exe")))
        if not binary.exists():
            self.skipTest("native release binary missing")
        session = AnalysisSession(binary)
        def wait(predicate):
            end = time.monotonic() + 15
            while time.monotonic() < end:
                with session.lock:
                    self.assertFalse(session.error, session.error)
                    if predicate():
                        return
                time.sleep(0.01)
            self.fail("timed out waiting for native MultiPV")
        try:
            wait(lambda: bool(session.options))
            if "MultiPV" not in session.options:
                self.skipTest("engine predates MultiPV")
            session.action({"revision": session.revision, "action": "settings",
                "settings": {"Threads": THREADS, "Hash": 16, "MultiPV": 3, "SyzygyPath": "<empty>"}})
            wait(lambda: len(session.analysis.get("variations", [])) == 3)
            for move in ["e2e4", "e7e5"]:
                session.action({"revision": session.revision, "action": "move", "move": move})
            wait(lambda: session.analysis.get("node") == session.study.current and len(session.analysis.get("variations", [])) == 3)
            lines = session.analysis["variations"]
            self.assertEqual(len({line["pv"][0]["uci"] for line in lines}), 3)
            self.assertEqual(len({line["depth"] for line in lines}), 1)
            for line in lines:
                board = session.study.board()
                for move in line["pv"]:
                    parsed = board.parse_uci(move["uci"])
                    self.assertIn(parsed, board.legal_moves)
                    board.push(parsed)
        finally:
            session.close()

    def test_live_analysis_cancellation_settings_and_repetition(self):
        binary = Path(os.environ.get("ZENITH_TEST_ENGINE", str(ROOT / "target/release/zenith.exe")))
        if not binary.exists():
            self.skipTest("native release binary missing")
        session = AnalysisSession(binary)
        def wait(predicate, label):
            end = time.monotonic() + 12
            while time.monotonic() < end:
                with session.lock:
                    if session.error:
                        self.fail(session.error)
                    if predicate():
                        return
                time.sleep(0.01)
            self.fail(f"timed out: {label}")
        def act(**payload):
            return session.action({"revision": session.revision, **payload})
        try:
            wait(lambda: bool(session.options), "engine handshake")
            act(action="settings", settings={"Threads": THREADS, "Hash": 16, "SyzygyPath": "<empty>"})
            wait(lambda: session.analysis.get("depth", 0) >= 3, "initial depth")
            with session.lock:
                session.last_seen = time.monotonic() - 20
            wait(lambda: session.current_analysis is None, "idle browser lease cancellation")
            session.touch()
            wait(lambda: session.current_analysis is not None, "resume after browser returns")
            act(action="move", move="e2e4")
            act(action="move", move="e7e5")
            wait(lambda: session.analysis.get("node") == session.study.current and bool(session.analysis.get("pv")), "new PV")
            board = session.study.board()
            for move in session.analysis["pv"]:
                parsed = board.parse_uci(move["uci"])
                self.assertIn(parsed, board.legal_moves)
                board.push(parsed)
            act(action="analysis", enabled=False)
            wait(lambda: session.current_analysis is None, "stop acknowledgement")
            self.assertEqual(session.analysis["status"], "paused")
            act(action="new")
            for token in ["g1f3", "g8f6", "f3g1", "f6g8"] * 2:
                act(action="move", move=token)
            act(action="analysis", enabled=True)
            wait(lambda: session.analysis.get("status") == "terminal", "threefold draw")
            self.assertEqual(session.snapshot()["termination"], "THREEFOLD_REPETITION")
            self.assertEqual(session.analysis["cp"], 0)
        finally:
            session.close()
        self.assertFalse(session.worker.is_alive())

    def test_threads_and_time_reach_the_engine_and_a_game_is_reviewed(self):
        binary = Path(os.environ.get("ZENITH_TEST_ENGINE", str(ROOT / "target/release/zenith.exe")))
        if not binary.exists():
            self.skipTest("native release binary missing")
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "uci.log"
            handler = logging.FileHandler(log, encoding="utf-8")
            logger = logging.getLogger("chess.engine")
            level, logger.propagate = logger.level, False
            logger.setLevel(logging.DEBUG)
            logger.addHandler(handler)
            session = AnalysisSession(binary)
            def wait(predicate, seconds=20):
                end = time.monotonic() + seconds
                while time.monotonic() < end:
                    session.touch()
                    with session.lock:
                        self.assertFalse(session.error, session.error)
                        if predicate():
                            return
                    time.sleep(0.02)
                self.fail("timed out")
            def act(**payload):
                return session.action({"revision": session.revision, **payload})
            try:
                wait(lambda: bool(session.options))
                started = time.monotonic()
                act(action="settings", settings={"Threads": THREADS, "Hash": 16}, limits={"think": 0.4, "review": 0.1})
                wait(lambda: session.analysis.get("status") == "complete")
                self.assertLess(time.monotonic() - started, 5)
                act(action="analysis", enabled=False)
                act(action="pgn", text="1. e4 e5 2. Bc4 Nc6 3. Qh5 Nf6 4. Qxf7# 1-0")
                act(action="review", run=True)
                wait(lambda: session.review["status"] == "done")
                review = session.snapshot()["review"]
                self.assertEqual(review["moves"][review["line"][6]]["label"], "blunder")
                self.assertGreater(review["w"]["accuracy"], review["b"]["accuracy"])
            finally:
                session.close()
                logger.removeHandler(handler)
                handler.close()
                logger.setLevel(level)
                logger.propagate = True
            sent = log.read_text(encoding="utf-8")
            self.assertIn(f"setoption name Threads value {THREADS}", sent)
            self.assertIn("go movetime 400", sent)
            self.assertIn("go movetime 100", sent)

    @unittest.skipUnless(os.name == "nt", "Windows Job Objects")
    def test_killed_bridge_does_not_orphan_engine_process(self):
        import ctypes as c
        from ctypes import wintypes as w
        code = ("from process_guard import EngineJob; import subprocess,sys,time; "
                "job=EngineJob(); child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)']); "
                "job.assign(child.pid); print(child.pid,flush=True); time.sleep(60)")
        parent = subprocess.Popen([sys._base_executable, "-u", "-c", code],
                                  cwd=Path(__file__).parent, stdout=subprocess.PIPE, text=True)
        kernel = c.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [w.DWORD, w.BOOL, w.DWORD]
        kernel.OpenProcess.restype = w.HANDLE
        kernel.WaitForSingleObject.argtypes = [w.HANDLE, w.DWORD]
        kernel.WaitForSingleObject.restype = w.DWORD
        kernel.TerminateProcess.argtypes = [w.HANDLE, w.UINT]
        kernel.CloseHandle.argtypes = [w.HANDLE]
        child = None
        try:
            pid = int(parent.stdout.readline().strip())
            child = kernel.OpenProcess(0x101001, False, pid)
            self.assertTrue(child)
            parent.kill()
            parent.wait(timeout=3)
            self.assertEqual(kernel.WaitForSingleObject(child, 5000), 0)
        finally:
            if parent.poll() is None:
                parent.kill()
                parent.wait(timeout=3)
            parent.stdout.close()
            if child:
                kernel.TerminateProcess(child, 1)
                kernel.CloseHandle(child)


if __name__ == "__main__":
    unittest.main()
