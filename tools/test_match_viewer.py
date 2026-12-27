"""The viewer reads growing, truncated and resumed match files."""
import tempfile
import unittest
from pathlib import Path

from match_viewer import Match

BLOCK = """Results of candidate vs baseline (8+0.08, 1t, 16MB, openings.epd):
Elo: {elo} +/- 13.76, nElo: 46.29 +/- 18.69
LOS: 100.00 %, DrawRatio: 36.45 %, PairsRatio: 1.60
Games: {games}, Wins: 3, Losses: 2, Draws: 3, Points: 4.5 (56.25 %)
Ptnml(0-2): [0, 1, 1, 2, 0], WL/DD Ratio: 1.14
LLR: 0.36 (12.0%) (-2.94, 2.94) [0.00, 5.00]
--------------------------------------------------
"""


def game(number, white, result, end="White mates"):
    black = "baseline" if white == "candidate" else "candidate"
    return (f'[Event "x"]\n[Round "{number}"]\n[White "{white}"]\n[Black "{black}"]\n[Result "{result}"]\n'
            f'[GameEndTime "2026-12-20T11:03:13 +0200"]\n\n'
            f'1. e4 {{+0.10/8 0.130s, n=77659}} e5 {{-M3/9 0.1s, n=5, {end}}} {result}\n\n')


class ViewerFiles(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.match = Match(self.directory)

    def test_log_is_read_as_it_grows_and_a_resumed_count_replaces_the_tail(self):
        log = self.directory / "fastchess.log"
        log.write_text(BLOCK.format(elo="nan", games=8) + BLOCK.format(elo=30.5, games=16) + "Results of cand")
        self.match.refresh()
        self.assertEqual([(p["games"], p["elo"]) for p in self.match.history], [(8, None), (16, 30.5)])
        with log.open("a") as stream:
            stream.write("idate\n" + BLOCK.format(elo=28, games=16))
        self.match.refresh()
        self.assertEqual([(p["games"], p["elo"]) for p in self.match.history], [(8, None), (16, 28.0)])
        self.assertEqual(self.match.history[-1]["penta"], [0, 1, 1, 2, 0])

    def test_a_game_appears_once_it_is_complete(self):
        pgn = self.directory / "games.pgn"
        second = game(1, "baseline", "1-0")
        pgn.write_text(game(1, "candidate", "1-0") + second[:-20])
        self.match.refresh()
        self.assertEqual([g["outcome"] for g in self.match.games], ["win"])
        with pgn.open("a") as stream:
            stream.write(second[-20:])
        self.match.refresh()
        self.assertEqual([g["outcome"] for g in self.match.games], ["win", "loss"])
        shown = self.match.game(1)
        self.assertEqual([(m["san"], m["text"]) for m in shown["moves"]], [("e4", "+0.10"), ("e5", "+M3")])
        self.assertEqual(shown["reason"], "White mates")

    def test_a_replaced_shorter_pgn_is_read_again(self):
        pgn = self.directory / "games.pgn"
        pgn.write_text(game(1, "candidate", "1-0") + game(1, "baseline", "0-1"))
        self.match.refresh()
        pgn.write_text(game(1, "candidate", "0-1"))
        self.match.refresh()
        self.assertEqual([g["outcome"] for g in self.match.games], ["loss"])


if __name__ == "__main__":
    unittest.main()
