//! Cuckoo tables of reversible moves, after Marcel van Kervinck's method for
//! detecting upcoming repetitions.
//!
//! A quiet move of a knight, bishop, rook, queen or king between two squares
//! changes `Board::hash` by a fixed value: the piece key on both squares and
//! the side key. There are 3,668 such square pairs over both colours. Two hash
//! functions place every value in an 8,192-slot table, so two probes answer
//! "is this key difference exactly one reversible move?". The search uses it
//! to see that the side to move can return to an earlier position before it
//! trusts a transposition table entry that knows nothing of the game's history.

use super::{Board, Color, PIECES, Piece, ZOBRIST, bit};

const SLOTS: usize = 8192;
const REVERSIBLE_MOVES: usize = 3668;
/// Packs from, to and the moving piece; zero marks an empty slot, which no
/// real entry can produce because its destination is above its origin.
const EMPTY: u16 = 0;

struct Tables {
    keys: [u64; SLOTS],
    moves: [u16; SLOTS],
}

static TABLES: Tables = build();

const fn first_slot(key: u64) -> usize {
    (key & 0x1fff) as usize
}

const fn second_slot(key: u64) -> usize {
    ((key >> 16) & 0x1fff) as usize
}

/// Squares a piece reaches from `square` on an empty board.
const fn empty_board_reach(piece: usize, square: usize) -> u64 {
    const KNIGHT: [(i8, i8); 8] = [
        (1, 2),
        (2, 1),
        (2, -1),
        (1, -2),
        (-1, -2),
        (-2, -1),
        (-2, 1),
        (-1, 2),
    ];
    const KING: [(i8, i8); 8] = [
        (1, 1),
        (1, 0),
        (1, -1),
        (0, -1),
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, 1),
    ];
    const DIAGONAL: [(i8, i8); 4] = [(1, 1), (1, -1), (-1, -1), (-1, 1)];
    const ORTHOGONAL: [(i8, i8); 4] = [(1, 0), (0, -1), (-1, 0), (0, 1)];
    match piece {
        1 => reach(square, &KNIGHT, false),
        2 => reach(square, &DIAGONAL, true),
        3 => reach(square, &ORTHOGONAL, true),
        4 => reach(square, &DIAGONAL, true) | reach(square, &ORTHOGONAL, true),
        5 => reach(square, &KING, false),
        _ => 0,
    }
}

const fn reach(square: usize, deltas: &[(i8, i8)], slides: bool) -> u64 {
    let mut squares = 0;
    let mut direction = 0;
    while direction < deltas.len() {
        let (df, dr) = deltas[direction];
        let mut file = (square % 8) as i8 + df;
        let mut rank = (square / 8) as i8 + dr;
        while file >= 0 && file < 8 && rank >= 0 && rank < 8 {
            squares |= 1u64 << (rank * 8 + file);
            if !slides {
                break;
            }
            file += df;
            rank += dr;
        }
        direction += 1;
    }
    squares
}

const fn build() -> Tables {
    let mut keys = [0u64; SLOTS];
    let mut moves = [EMPTY; SLOTS];
    let mut count = 0;
    let mut code = 0;
    while code < 12 {
        let piece = code % 6;
        let mut from = 0;
        while piece != 0 && from < 64 {
            // Each unordered pair once: destinations above the origin.
            let above = if from == 63 {
                0
            } else {
                u64::MAX << (from + 1)
            };
            let mut targets = empty_board_reach(piece, from) & above;
            while targets != 0 {
                let to = targets.trailing_zeros() as usize;
                targets &= targets - 1;
                let mut key = ZOBRIST[code * 64 + from] ^ ZOBRIST[code * 64 + to] ^ ZOBRIST[768];
                let mut entry = (from | to << 6 | code << 12) as u16;
                let mut slot = first_slot(key);
                let mut evictions = 0;
                loop {
                    let held_key = keys[slot];
                    let held_entry = moves[slot];
                    keys[slot] = key;
                    moves[slot] = entry;
                    if held_entry == EMPTY {
                        break;
                    }
                    key = held_key;
                    entry = held_entry;
                    slot = if slot == first_slot(key) {
                        second_slot(key)
                    } else {
                        first_slot(key)
                    };
                    evictions += 1;
                    assert!(evictions < SLOTS, "cuckoo insertion cycles");
                }
                count += 1;
            }
            from += 1;
        }
        code += 1;
    }
    assert!(count == REVERSIBLE_MOVES);
    Tables { keys, moves }
}

/// The reversible move whose key change is exactly `difference`, as
/// (one square, the other square, colour, piece); the squares are unordered.
fn lookup(difference: u64) -> Option<(u8, u8, Color, Piece)> {
    let slot = if TABLES.keys[first_slot(difference)] == difference {
        first_slot(difference)
    } else if TABLES.keys[second_slot(difference)] == difference {
        second_slot(difference)
    } else {
        return None;
    };
    let entry = usize::from(TABLES.moves[slot]);
    let code = entry >> 12;
    let color = if code < 6 { Color::White } else { Color::Black };
    Some((
        (entry & 63) as u8,
        (entry >> 6 & 63) as u8,
        color,
        PIECES[code % 6],
    ))
}

/// Squares strictly between two squares on one line; empty for any other pair.
fn between(a: u8, b: u8) -> u64 {
    let (file_a, rank_a) = (i8::try_from(a % 8).unwrap(), i8::try_from(a / 8).unwrap());
    let (file_b, rank_b) = (i8::try_from(b % 8).unwrap(), i8::try_from(b / 8).unwrap());
    let (df, dr) = (file_b - file_a, rank_b - rank_a);
    if !(df == 0 || dr == 0 || df.abs() == dr.abs()) {
        return 0;
    }
    let (step_file, step_rank) = (df.signum(), dr.signum());
    let mut squares = 0;
    let (mut file, mut rank) = (file_a + step_file, rank_a + step_rank);
    while (file, rank) != (file_b, rank_b) {
        squares |= bit((rank * 8 + file) as u8);
        file += step_file;
        rank += step_rank;
    }
    squares
}

impl Board {
    /// Whether one quiet non-pawn move of the side to move changes `hash()`
    /// by exactly `difference`: the piece stands on one of the squares, the
    /// other is empty and nothing lies between. Legality is the caller's
    /// guarantee: the reached key is a real earlier position with the
    /// opponent to move, so the mover's king was safe there.
    pub(crate) fn reversible_move_changes_key_by(&self, difference: u64) -> bool {
        let Some((a, b, color, piece)) = lookup(difference) else {
            return false;
        };
        if color != self.side_to_move {
            return false;
        }
        let (from, to) = match (self.piece_at(a), self.piece_at(b)) {
            (Some(found), None) if found == (color, piece) => (a, b),
            (None, Some(found)) if found == (color, piece) => (b, a),
            _ => return false,
        };
        between(from, to) & self.occupied() == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_reversible_move_is_found_and_nothing_else_is() {
        let mut found = 0;
        for code in 0..12 {
            for from in 0..64usize {
                for to in 0..64usize {
                    let key = ZOBRIST[code * 64 + from] ^ ZOBRIST[code * 64 + to] ^ ZOBRIST[768];
                    let reachable =
                        from != to && empty_board_reach(code % 6, from) & (1 << to) != 0;
                    let hit = lookup(key);
                    assert_eq!(hit.is_some(), reachable, "piece {code} {from}->{to}");
                    if let Some((a, b, color, piece)) = hit {
                        let squares = [a as usize, b as usize];
                        assert!(squares.contains(&from) && squares.contains(&to));
                        assert_eq!(color.index() * 6 + piece.index(), code);
                        found += 1;
                    }
                }
            }
        }
        // Each unordered pair is reached from both of its squares.
        assert_eq!(found, 2 * REVERSIBLE_MOVES);
        // Pawn pushes and keys without the side component are not moves.
        assert!(lookup(ZOBRIST[8] ^ ZOBRIST[16] ^ ZOBRIST[768]).is_none());
        assert!(lookup(ZOBRIST[64 + 1] ^ ZOBRIST[64 + 18]).is_none());
    }

    #[test]
    fn between_covers_lines_only() {
        assert_eq!(between(0, 63).count_ones(), 6);
        assert_eq!(between(7, 0), 0x7e);
        assert_eq!(between(4, 6), bit(5));
        assert_eq!(between(1, 18), 0);
        assert_eq!(between(0, 1), 0);
    }

    #[test]
    fn a_rook_can_step_back_only_along_a_clear_line() {
        let before = Board::from_fen("4k3/8/8/8/8/8/8/R3K3 w - - 0 1").unwrap();
        let after = Board::from_fen("4k3/8/8/8/R7/8/8/4K3 b - - 1 1").unwrap();
        let difference = before.hash() ^ after.hash();
        assert!(before.reversible_move_changes_key_by(difference));
        // Black to move in the same placement cannot use White's rook.
        let wrong_side = Board::from_fen("4k3/8/8/8/8/8/8/R3K3 b - - 0 1").unwrap();
        assert!(!wrong_side.reversible_move_changes_key_by(difference));
        // A blocker on a2 closes the file.
        let blocked = Board::from_fen("4k3/8/8/8/8/8/N7/R3K3 w - - 0 1").unwrap();
        assert!(!blocked.reversible_move_changes_key_by(difference));
    }
}
