//! Rough per-call costs of the primitives a search node is built from.
//! Timing is noisy; use it to find the order of magnitude, not to rank ties.
use std::hint::black_box;
use std::time::Instant;
use zenith::board::Board;

fn collect(root: Board, out: &mut Vec<Board>, depth: u8) {
    out.push(root);
    if depth == 0 {
        return;
    }
    for (index, mv) in root.legal_moves().into_iter().enumerate() {
        if index % 3 == 0 {
            collect(root.make_move(mv), out, depth - 1);
        }
    }
}

fn time(name: &str, calls: usize, mut work: impl FnMut() -> u64) {
    let start = Instant::now();
    let mut sink = 0;
    for _ in 0..5 {
        sink ^= work();
    }
    let ns = start.elapsed().as_nanos() as f64 / (5 * calls) as f64;
    println!("{name:<28} {ns:8.1} ns/call  ({sink:x})");
}

fn main() {
    let mut boards = Vec::new();
    for (_, fen) in zenith::bench::POSITIONS {
        collect(Board::from_fen(fen).unwrap(), &mut boards, 3);
    }
    boards.truncate(20_000);
    let moves: Vec<_> = boards.iter().map(|b| b.legal_moves()).collect();
    let pairs: usize = moves.iter().map(Vec::len).sum();
    println!("positions={} moves={pairs}", boards.len());
    time("hash", boards.len(), || {
        boards.iter().fold(0, |a, b| a ^ black_box(b).hash())
    });
    time("in_check", boards.len(), || {
        boards.iter().fold(0, |a, b| {
            a + u64::from(black_box(b).in_check(b.side_to_move))
        })
    });
    time("has_legal_move", boards.len(), || {
        boards
            .iter()
            .fold(0, |a, b| a + u64::from(black_box(b).has_legal_move()))
    });
    time("legal_moves (per position)", boards.len(), || {
        boards
            .iter()
            .fold(0, |a, b| a + black_box(b).legal_moves().len() as u64)
    });
    time("legal_tactical (per pos)", boards.len(), || {
        boards.iter().fold(0, |a, b| {
            a + black_box(b).legal_tactical_moves().len() as u64
        })
    });
    time("make_move", pairs, || {
        let mut sum = 0;
        for (b, list) in boards.iter().zip(&moves) {
            for &mv in list {
                sum ^= black_box(b.make_move(mv)).halfmove_clock as u64;
            }
        }
        sum
    });
    time("make_move + hash + check", pairs, || {
        let mut sum = 0;
        for (b, list) in boards.iter().zip(&moves) {
            for &mv in list {
                let next = b.make_move(mv);
                sum ^= next.hash() ^ u64::from(next.in_check(next.side_to_move));
            }
        }
        sum
    });
    time("see_ge(0)", pairs, || {
        let mut sum = 0;
        for (b, list) in boards.iter().zip(&moves) {
            for &mv in list {
                sum += u64::from(b.see_ge(mv, 0));
            }
        }
        sum
    });
    time("classical evaluate", boards.len(), || {
        boards
            .iter()
            .fold(0, |a, b| a ^ zenith::eval::evaluate(black_box(b)) as u64)
    });
    if let Some(path) = std::env::args().nth(1) {
        let bytes = std::fs::read(path).expect("network file");
        let network = zenith::nnue::Network::from_bytes(&bytes).expect("valid network");
        time("nnue refresh + evaluate", boards.len(), || {
            boards.iter().fold(0, |a, b| {
                a ^ network.accumulator(black_box(b)).evaluate() as u64
            })
        });
        time("nnue clone+update+evaluate", pairs, || {
            let mut sum = 0;
            for (b, list) in boards.iter().zip(&moves) {
                let base = network.accumulator(b);
                for &mv in list {
                    let mut child = base.clone();
                    child.update(&b.make_move(mv));
                    sum ^= child.evaluate() as u64;
                }
            }
            sum
        });
    }
}
