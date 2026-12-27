"""Winning chances, accuracy and move labels, without an engine."""
import unittest

import chess

from review import (LABELS, OPENINGS, Openings, chance, exchange, final_score, game_accuracy, judge,
                    move_accuracy, offered, summary)


def cp(value):
    return {"cp": value, "mate": None}


def mate(value):
    return {"cp": None, "mate": value}


def line(score, *moves):
    return {**score, "pv": [{"uci": move} for move in moves]}


class Chances(unittest.TestCase):
    def test_equal_position_is_even_and_the_curve_is_symmetric(self):
        self.assertEqual(chance(cp(0)), 50)
        self.assertAlmostEqual(chance(cp(170)) + chance(cp(-170)), 100)
        self.assertAlmostEqual(chance(cp(100)), 62.2, places=1)
        self.assertGreater(chance(cp(300)), chance(cp(200)))

    def test_mates_and_finished_games_are_certain(self):
        self.assertEqual(chance(mate(3)), 100)
        self.assertEqual(chance(mate(-12)), 0)
        self.assertEqual(chance({"cp": None, "mate": 0, "winner": "w"}), 100)
        self.assertEqual(chance({"cp": None, "mate": 0, "winner": "b"}), 0)
        self.assertAlmostEqual(chance(cp(28990)), 100)  # tablebase win, no overflow
        self.assertAlmostEqual(chance(cp(-28990)), 0)

    def test_final_score_knows_who_won(self):
        fool = chess.Board()
        for san in ["f3", "e5", "g4", "Qh4#"]:
            fool.push_san(san)
        self.assertEqual(final_score(fool, last=True)["winner"], "b")
        stalemate = chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
        self.assertEqual(final_score(stalemate, last=True), {"cp": 0, "mate": None, "winner": None})
        self.assertIsNone(final_score(chess.Board(), last=True))

    def test_repetition_ends_the_game_only_where_the_game_ended(self):
        board = chess.Board()
        for san in ["Nf3", "Nf6", "Ng1", "Ng8"] * 2:
            board.push_san(san)
        self.assertEqual(final_score(board, last=True)["cp"], 0)
        self.assertIsNone(final_score(board, last=False))


class Accuracy(unittest.TestCase):
    def test_a_move_loses_half_of_its_accuracy_every_fifteen_points(self):
        self.assertEqual(move_accuracy(0), 100)
        self.assertAlmostEqual(move_accuracy(15), 50)
        self.assertAlmostEqual(move_accuracy(30), 25)
        self.assertGreater(move_accuracy(100), 0)

    def test_one_blunder_costs_more_than_its_share_but_does_not_erase_the_game(self):
        self.assertIsNone(game_accuracy([]))
        self.assertEqual(game_accuracy([100, 100]), 100)
        game = game_accuracy([100] * 29 + [move_accuracy(60)])
        self.assertLess(game, 97)
        self.assertGreater(game, 80)


class Labels(unittest.TestCase):
    def label(self, board, move, before, after, **more):
        return judge(board, board.parse_san(move), before, after, **more)

    def test_labels_follow_the_lost_winning_chances(self):
        board = chess.Board("r3k2r/ppp2ppp/8/8/8/8/PPP2PPP/R3K2R w KQkq - 0 1")
        before = [line(cp(0), "e1g1"), line(cp(-5), "e1c1")]
        for score, expected in [(-10, "excellent"), (-30, "good"), (-60, "inaccuracy"),
                                (-120, "mistake"), (-250, "blunder")]:
            self.assertEqual(self.label(board, "Rd1", before, cp(score))["label"], expected, score)
        best = self.label(board, "O-O", before, cp(-60))
        self.assertEqual((best["label"], best["loss"], best["accuracy"]), ("best", 0, 100))

    def test_black_losses_are_measured_from_the_black_side(self):
        board = chess.Board("r3k2r/ppp2ppp/8/8/8/8/PPP2PPP/R3K2R b KQkq - 0 1")
        before = [line(cp(-100), "e8g8")]
        self.assertEqual(self.label(board, "Rd8", before, cp(200))["label"], "blunder")
        self.assertEqual(self.label(board, "Rd8", before, cp(-300))["loss"], 0)

    def test_same_centipawns_matter_less_in_a_won_position(self):
        board = chess.Board("r3k2r/ppp2ppp/8/8/8/8/PPP2PPP/R3K2R w KQkq - 0 1")
        level = self.label(board, "Rd1", [line(cp(50), "e1g1")], cp(-150))
        winning = self.label(board, "Rd1", [line(cp(1200), "e1g1")], cp(1000))
        self.assertEqual((level["label"], winning["label"]), ("blunder", "excellent"))

    def test_mates(self):
        board = chess.Board("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1")
        won = [line(mate(1), "d1d8")]
        self.assertEqual(self.label(board, "Rd8#", won, {"cp": None, "mate": 0, "winner": "w"})["label"], "best")
        # Still winning, but a short forced mate is gone.
        self.assertEqual(self.label(board, "Rd7", won, cp(1500))["label"], "inaccuracy")
        # A slower mate is still a mate.
        self.assertEqual(self.label(board, "Rd7", won, mate(4))["label"], "excellent")
        # Walking into a mate from a level position.
        self.assertEqual(self.label(board, "Rd7", [line(cp(0), "d1d8")], mate(-2))["label"], "blunder")

    def test_only_legal_move_is_forced_and_does_not_count(self):
        board = chess.Board("7k/8/8/8/8/8/1q6/K7 w - - 0 1")
        result = self.label(board, "Kxb2", [line(cp(0), "a1b2")], cp(0))
        self.assertEqual(result["label"], "forced")
        self.assertIsNone(result["accuracy"])

    def test_the_only_good_move_must_not_be_an_obvious_capture(self):
        board = chess.Board("r3k2r/ppp2ppp/8/8/8/8/PPP2PPP/R3K2R w KQkq - 0 1")
        lines = [line(cp(0), "e1g1"), line(cp(-200), "e1c1")]
        self.assertEqual(self.label(board, "O-O", lines, cp(0))["label"], "only")
        hanging = chess.Board("4k3/8/8/3q4/8/2N5/8/4K3 w - - 0 1")
        lines = [line(cp(400), "c3d5"), line(cp(-600), "e1f2")]
        self.assertEqual(self.label(hanging, "Nxd5", lines, cp(400))["label"], "best")
        corner = chess.Board("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1")
        lines = [line(mate(1), "d1d8"), line(cp(300), "d1d7")]
        self.assertEqual(self.label(corner, "Rd8#", lines, {"cp": None, "mate": 0, "winner": "w"})["label"], "best")

    def test_brilliant_is_the_best_move_that_gives_up_a_piece(self):
        # Morphy, Opera game: 16. Qb8+!! Nxb8 17. Rd8#
        board = chess.Board("4kb1r/p2n1ppp/4q3/4p1B1/4P3/1Q6/PPP2PPP/2KR4 w k - 1 16")
        lines = [line(mate(2), "b3b8", "d7b8", "d1d8"), line(cp(150), "b3e6")]
        self.assertEqual(self.label(board, "Qb8+", lines, mate(1))["label"], "brilliant")
        # In a position that is won in every way nothing is brilliant.
        lines[1] = line(cp(1500), "b3e6")
        self.assertEqual(self.label(board, "Qb8+", lines, mate(1))["label"], "best")

    def test_book_moves_do_not_count_unless_they_lose(self):
        openings = Openings(OPENINGS)
        board = chess.Board()
        before = [line(cp(20), "d2d4"), line(cp(15), "e2e4")]
        result = self.label(board, "e4", before, cp(15), openings=openings)
        self.assertEqual((result["label"], result["accuracy"]), ("book", None))
        self.assertEqual(self.label(board, "e4", before, cp(-120), openings=openings)["label"], "mistake")
        self.assertEqual(self.label(board, "h4", before, cp(-20), openings=openings)["label"], "good")


class Sacrifices(unittest.TestCase):
    def test_exchange_counts_defenders(self):
        self.assertEqual(exchange(chess.Board("4k3/8/8/3q4/8/2N5/8/4K3 w - - 0 1"), chess.D5), 9)
        self.assertEqual(exchange(chess.Board("4k3/8/4p3/3p4/8/2N5/8/4K3 w - - 0 1"), chess.D5), 0)

    def test_offered_is_net_of_what_the_move_takes(self):
        bishop = chess.Board("6k1/5ppp/8/8/8/3B4/8/6K1 w - - 0 1")
        self.assertEqual(offered(bishop, bishop.parse_san("Bxh7+")), 2)
        quiet = chess.Board("6k1/5ppp/8/8/8/3B4/8/6K1 w - - 0 1")
        self.assertLessEqual(offered(quiet, quiet.parse_san("Be4")), 0)

    def test_a_piece_won_back_at_once_elsewhere_is_a_trade(self):
        # ...Nxg3 Bxg3 Qxf1: the knight is gone, but so is the rook.
        board = chess.Board("6k1/8/8/8/8/3q2P1/4nB1K/5R2 b - - 0 1")
        self.assertLess(offered(board, board.parse_san("Nxg3")), 2)

    def test_a_piece_that_was_already_lost_is_not_an_offer(self):
        board = chess.Board("4k3/8/8/3p4/4N3/8/7P/4K3 w - - 0 1")  # the knight already hangs
        self.assertLessEqual(offered(board, board.parse_san("h4")), 0)


class OpeningBook(unittest.TestCase):
    def test_every_line_is_legal_and_named(self):
        openings = Openings(OPENINGS)
        self.assertGreater(len(openings.names), 90)
        self.assertTrue(all(name.strip() for name in openings.names.values()))

    def test_name_is_the_deepest_known_one_and_transpositions_count(self):
        openings = Openings(OPENINGS)
        def name(*moves):
            board, boards = chess.Board(), [chess.Board()]
            for san in moves:
                board.push_san(san)
                boards.append(board.copy())
            return openings.name(boards)
        self.assertEqual(name("e4", "c5"), "Сицилианская защита")
        self.assertIn("Найдорф", name("e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4", "Nf6", "Nc3", "a6", "h3"))
        self.assertEqual(name("d4", "e6", "c4", "d5"), name("d4", "d5", "c4", "e6"))
        self.assertIsNone(name("h4", "a5"))


class Summary(unittest.TestCase):
    def test_counts_and_accuracy_are_per_side(self):
        moves = [{"turn": "w", "label": "book", "accuracy": None}, {"turn": "b", "label": "best", "accuracy": 100},
                 {"turn": "w", "label": "blunder", "accuracy": 25}, {"turn": "b", "label": "good", "accuracy": 84}]
        result = summary(moves)
        self.assertEqual(result["w"]["accuracy"], 25)
        self.assertEqual(result["w"]["counts"]["blunder"], 1)
        self.assertEqual(result["b"]["counts"]["blunder"], 0)
        self.assertEqual(set(result["b"]["counts"]), set(LABELS))
        self.assertIsNone(summary([])["w"]["accuracy"])


if __name__ == "__main__":
    unittest.main()
