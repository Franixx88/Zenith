"""Winning chances, accuracy and move labels of a reviewed game.

Everything here is a pure function of engine scores, so it is tested without
an engine. docs/analysis-board.md explains the formulas to the reader.
Scores are dicts with "cp" and "mate" for White; a finished game has "winner".
"""
from __future__ import annotations

import math
from pathlib import Path

import chess

OPENINGS = Path(__file__).with_name("openings.tsv")

# Centipawns to chances: sigmoid(cp / 200), the curve Zenith's networks are trained with.
WIN_SCALE = 200
# A move that loses this many points of winning chances keeps half of its accuracy.
HALF_LOSS = 15
# One hopeless move must not decide the harmonic mean of a whole game alone.
ACCURACY_FLOOR = 10

LABELS = ("brilliant", "only", "best", "excellent", "good", "book", "forced", "inaccuracy", "mistake", "blunder")
# Lost points of winning chances from which a label starts, worst first.
LOSSES = ((20, "blunder"), (10, "mistake"), (5, "inaccuracy"), (2, "good"))
ONLY_GAP = 10       # the second line is this much worse: there was only one good move
SHORT_MATE = 8      # losing a longer mate is usually noise of a short search
SACRIFICE = 2       # pawns given up, e.g. a rook for a knight
DECIDED = 95        # nothing is brilliant if the second line wins this surely too
PIECES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}


def chance(score):
    """White's winning chances in percent; a draw counts as half a win."""
    if score.get("winner"):
        return 100.0 if score["winner"] == "w" else 0.0
    if score.get("mate"):
        return 100.0 if score["mate"] > 0 else 0.0
    return 100 / (1 + math.exp(-score["cp"] / WIN_SCALE))


def move_accuracy(loss):
    return 100 * 2 ** (-loss / HALF_LOSS)


def game_accuracy(moves):
    """Between the arithmetic and the harmonic mean: a blunder outweighs one good move."""
    if not moves:
        return None
    mean = sum(moves) / len(moves)
    harmonic = len(moves) / sum(1 / max(value, ACCURACY_FLOOR) for value in moves)
    return (mean + min(mean, harmonic)) / 2


def final_score(board, last):
    """The score of a finished game, or None if the engine has to look.

    A repetition or the 50-move rule must be claimed, so they end the game
    only in the last position of the record.
    """
    outcome = board.outcome()
    if outcome is None and not (last and (board.is_repetition(3) or board.is_fifty_moves())):
        return None
    if outcome is None or outcome.winner is None:
        return {"cp": 0, "mate": None, "winner": None}
    return {"cp": None, "mate": 0, "winner": "w" if outcome.winner else "b"}


def gained(board, move):
    """Material the move itself wins, in pawns."""
    value = 1 if board.is_en_passant(move) else PIECES[board.piece_type_at(move.to_square) or chess.KING]
    return value + (PIECES[move.promotion] - 1 if move.promotion else 0)


def exchange(board, square):
    """What the side to move wins at most by capturing on this square."""
    def cost(move):
        piece = board.piece_type_at(move.from_square)
        return (100 if piece == chess.KING else PIECES[piece]) - PIECES[move.promotion or chess.KING] / 10
    captures = [move for move in board.generate_legal_captures(to_mask=chess.BB_SQUARES[square])
                if move.to_square == square]
    if not captures:
        return 0
    move = min(captures, key=cost)
    after = board.copy(stack=False)
    after.push(move)
    return max(0, gained(board, move) - exchange(after, square))


def pieces_of(board, color):
    return chess.scan_forward(board.occupied_co[color] & ~board.pawns & ~board.kings)


def threatened(board):
    """What the side to move wins by taking a piece, after the best capture in reply anywhere."""
    best = 0
    for move in board.generate_legal_captures(to_mask=chess.BB_ALL):
        if board.piece_type_at(move.to_square) in (None, chess.PAWN):
            continue
        after = board.copy(stack=False)
        after.push(move)
        won = gained(board, move)
        if won > best:
            replies = [exchange(after, square) for square in (*pieces_of(after, not after.turn), move.to_square)]
            best = max(best, won - max(replies))
    return best


def offered(board, move):
    """Pawns' worth of material the move newly lets the opponent take, net."""
    after = board.copy(stack=False)
    after.push(move)
    given = threatened(after)
    if given and not board.is_check():
        waited = board.copy(stack=False)
        waited.push(chess.Move.null())
        if threatened(waited) >= given:
            return 0  # it was hanging before the move
    return given - gained(board, move)


def judge(board, move, lines, after, previous=None, openings=None):
    """Label one move: lines are the engine's best ones before it, after is the score it led to."""
    def mine(score):
        return chance(score) if board.turn else 100 - chance(score)
    top = mine(lines[0])
    best = lines[0]["pv"][0]["uci"] == move.uci()
    loss = 0.0 if best else max(0.0, top - mine(after))
    label = next((name for limit, name in LOSSES if loss >= limit), "excellent")
    played = board.copy(stack=False)
    played.push(move)

    mate = (lines[0].get("mate") or 0) * (1 if board.turn else -1)
    kept = mine(after) == 100
    if not best and 0 < mate <= SHORT_MATE and not kept and label in {"excellent", "good"}:
        label = "inaccuracy"
    if board.legal_moves.count() == 1:
        label = "forced"
    elif openings and loss < LOSSES[1][0] and openings.known(board) and openings.known(played):
        label = "book"
    elif best:
        label = "best"
        second = mine(lines[1]) if len(lines) > 1 else None
        recapture = previous is not None and previous.to_square == move.to_square and board.is_capture(move)
        obvious = recapture or played.is_checkmate() or gained(board, move) - exchange(played, move.to_square) >= 1
        if second is not None and second < DECIDED and top >= 45 and offered(board, move) >= SACRIFICE:
            label = "brilliant"
        elif second is not None and top - second >= ONLY_GAP and not obvious:
            label = "only"
    counts = label not in {"book", "forced"}
    return {"label": label, "loss": round(loss, 1), "accuracy": round(move_accuracy(loss), 1) if counts else None}


def summary(moves):
    result = {}
    for side in "wb":
        own = [move for move in moves if move["turn"] == side]
        accuracy = game_accuracy([move["accuracy"] for move in own if move["accuracy"] is not None])
        result[side] = {"accuracy": None if accuracy is None else round(accuracy, 1),
                        "counts": {label: sum(move["label"] == label for move in own) for label in LABELS}}
    return result


class Openings:
    """Known positions from openings.tsv; a transposition is as good as the main order."""

    def __init__(self, path):
        self.names, self.positions = {}, {chess.Board().epd()}
        for row in path.read_text(encoding="utf-8").splitlines():
            if not row or row.startswith("#"):
                continue
            name, moves = row.split("\t")
            board = chess.Board()
            for san in moves.split():
                board.push_san(san)
                self.positions.add(board.epd())
            self.names[board.epd()] = name

    def known(self, board):
        return board.epd() in self.positions

    def name(self, boards):
        """The deepest named opening among the positions of a game."""
        return next((self.names[epd] for epd in (board.epd() for board in reversed(boards)) if epd in self.names), None)
