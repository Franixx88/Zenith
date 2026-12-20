//! Iterative deepening, PVS, quiescence, and a bounded transposition table.
//!
//! TT entries match on the position key alone, so a stored score knows
//! nothing of the history that leads to a repetition. Before the table is
//! read, `upcoming_repetition` asks whether the side to move can step back
//! into an earlier position; if so the node is worth at least a draw. Stored
//! scores are not used once the fifty-move clock reaches 90.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::board::{Board, EMPTY_MOVE, Move, MoveList, Piece};
use crate::eval::evaluate;
use crate::movepick::{MovePicker, is_capture};
use crate::nnue::Network;
mod context_history;
mod evaluation;
use context_history::ContextHistory;
use evaluation::NnueStack;
mod multipv;
#[cfg(test)]
mod nnue_tests;
mod params;
mod smp;
mod tt;
pub use params::SearchParameters;
use params::Selectivity;
use tt::Table;

pub const MATE_SCORE: i32 = 30_000;
pub const DEFAULT_NULL_PRUNING: bool = true;
pub const DEFAULT_MODERN_SEARCH: bool = true;
pub const DEFAULT_SINGULAR: bool = true;
pub const DEFAULT_SMP_VOTING: bool = false;
/// Penalise tried quiets and captures that failed to cut; capture history.
pub const DEFAULT_ADVANCED_HISTORY: bool = true;
pub const MAX_MULTI_PV: usize = 32;
const INFINITY: i32 = 32_000;
const MAX_PLY: usize = 128;
const MAX_DEPTH: u8 = 120;
const ORDER_VALUES: [i32; 6] = [100, 320, 335, 500, 950, 20_000];
const HISTORY_MAX: i32 = 16_384;
const MAX_EXTENSIONS: u8 = 2;
/// Per-line budget of the modern group; the real bound is the ply cap of
/// twice the iteration depth, so this only stops runaway double extensions.
const MODERN_EXTENSIONS: u8 = 16;
const PIECE_SQUARES: usize = 6 * 64;

#[derive(Clone)]
struct PvLine {
    moves: [Move; MAX_PLY],
    len: usize,
}
impl Default for PvLine {
    fn default() -> Self {
        Self {
            moves: [EMPTY_MOVE; MAX_PLY],
            len: 0,
        }
    }
}
impl PvLine {
    fn clear(&mut self) {
        self.len = 0;
    }
    fn push(&mut self, mv: Move) {
        assert!(self.len < MAX_PLY);
        self.moves[self.len] = mv;
        self.len += 1;
    }
    fn extend_from_slice(&mut self, moves: &[Move]) {
        for &mv in moves.iter().take(MAX_PLY - self.len) {
            self.push(mv);
        }
    }
}
impl std::ops::Deref for PvLine {
    type Target = [Move];
    fn deref(&self) -> &[Move] {
        &self.moves[..self.len]
    }
}
impl<'a> IntoIterator for &'a PvLine {
    type Item = &'a Move;
    type IntoIter = std::slice::Iter<'a, Move>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

#[derive(Clone, Copy)]
struct NodeState {
    extensions_left: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Played {
    piece: Piece,
    to: u8,
}
impl Played {
    fn index(self) -> usize {
        self.piece.index() * 64 + self.to as usize
    }
    fn new(board: &Board, mv: Move) -> Self {
        Self {
            piece: mv
                .promotion
                .unwrap_or(board.piece_at(mv.from).expect("legal origin").1),
            to: mv.to,
        }
    }
}

fn update_history(entry: &mut i32, bonus: i32) {
    let bonus = bonus.clamp(-HISTORY_MAX, HISTORY_MAX);
    *entry += bonus - *entry * bonus.abs() / HISTORY_MAX;
}

pub fn is_mate_score(score: i32) -> bool {
    score.unsigned_abs() >= (MATE_SCORE - MAX_PLY as i32) as u32
}

#[derive(Clone, Debug, Default)]
pub struct Limits {
    pub depth: Option<u8>,
    pub nodes: Option<u64>,
    pub movetime: Option<Duration>,
    /// UCI receipt time, so worker creation and search preparation consume the
    /// same budget as searching. Library callers can leave this unset.
    pub started_at: Option<Instant>,
    /// Clock allocation: stop between iterations; movetime remains the hard cap.
    pub soft_time: Option<Duration>,
    pub infinite: bool,
    /// `Some` restricts the root to these legal moves, including an empty list.
    pub searchmoves: Option<Vec<Move>>,
}

#[derive(Clone, Debug)]
pub struct SearchInfo {
    /// UCI rank, starting at one. A batch contains only one completed depth.
    pub multipv: usize,
    pub depth: u8,
    pub score: i32,
    pub nodes: u64,
    pub elapsed: Duration,
    pub pv: Vec<Move>,
    pub tbhits: u64,
}

#[derive(Clone, Debug)]
pub struct RootVariation {
    pub score: i32,
    pub pv: Vec<Move>,
}

#[derive(Clone, Debug)]
pub struct SearchResult {
    /// Completed MultiPV batch. Empty in the allocation-free single-PV mode,
    /// or when cancellation precedes the first completed batch.
    pub variations: Vec<RootVariation>,
    pub best_move: Option<Move>,
    pub score: i32,
    pub depth: u8,
    pub nodes: u64,
    pub pv: Vec<Move>,
    pub null_probes: u64,
    pub null_cutoffs: u64,
    pub stats: SearchStats,
}

#[derive(Clone, Debug, Default)]
pub struct SearchStats {
    pub nnue_refreshes: u64,
    pub nnue_bucket_refreshes: u64,
    pub nnue_updates: u64,
    pub nnue_evaluations: u64,
    pub nnue_cache_hits: u64,
    pub nnue_cache_misses: u64,
    pub singular_probes: u64,
    pub singular_extensions: u64,
    pub singular_double_extensions: u64,
    pub singular_multicuts: u64,
    pub singular_reductions: u64,
    pub singular_verification_nodes: u64,
    pub smp_selected_worker: usize,
    pub tb_probes: u64,
    pub tb_hits: u64,
    pub tb_errors: u64,
    pub helper_nodes: u64,
    pub helper_failures: u64,
    pub qnodes: u64,
    pub q_pruned: u64,
    pub reverse_cutoffs: u64,
    pub eval_calls: u64,
    pub eval_hits: u64,
    pub tt_probes: u64,
    pub tt_key_hits: u64,
    pub q_tt_probes: u64,
    pub q_tt_cutoffs: u64,
    pub tt_cutoffs: u64,
    pub tt_collisions: u64,
    pub tt_replacements: u64,
    pub extensions: u64,
    pub reductions: u64,
    pub reduction_researches: u64,
    pub lmp_pruned: u64,
    pub futility_pruned: u64,
    pub history_pruned: u64,
    pub quiet_see_pruned: u64,
    pub iir: u64,
    pub correction_updates: u64,
    pub probcut_probes: u64,
    pub probcut_cutoffs: u64,
    pub max_main_ply: usize,
}

#[derive(Clone, Copy, Default)]
struct EvalEntry {
    key: u64,
    score: i32,
    valid: bool,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum Bound {
    #[default]
    Exact,
    Lower,
    Upper,
}

#[derive(Clone, Copy, Default)]
struct Entry {
    key: u64,
    depth: i16,
    score: i32,
    best: Option<Move>,
    bound: Bound,
    generation: u8,
    valid: bool,
    pv: bool,
}

pub struct Search {
    network: Option<Arc<Network>>,
    #[cfg(test)]
    reference_nnue: bool,
    multi_pv: usize,
    singular: bool,
    smp_voting: bool,
    parameters: SearchParameters,
    threads: usize,
    worker_id: usize,
    workers: Vec<Search>,
    control: Option<Arc<Control>>,
    syzygy: Option<Arc<crate::syzygy::Syzygy>>,
    probe_limit: usize,
    probe_depth: i16,
    lmr: bool,
    see_ordering: bool,
    advanced_history: bool,
    null_pruning: bool,
    pruning: bool,
    enhancements: bool,
    modern: bool,
    correction: Vec<i16>,
    context_history: Option<ContextHistory>,
    continuation: [Vec<i16>; 3],
    counters: [[Option<Move>; PIECE_SQUARES]; 2],
    reductions: Vec<i16>,
    eval_cache: Vec<EvalEntry>,
    table: Table,
    generation: u8,
    killers: [[Option<Move>; 2]; MAX_PLY],
    history: [[[i32; 64]; 64]; 2],
    captures: [[[[i32; 6]; 64]; 6]; 2],
}

impl Search {
    pub fn new(hash_mb: usize) -> Self {
        let bytes = hash_mb.clamp(1, 1024) * 1024 * 1024;
        let eval_length = ((bytes / 8) / std::mem::size_of::<EvalEntry>())
            .min(65536)
            .next_power_of_two();
        let table_bytes = bytes - eval_length * std::mem::size_of::<EvalEntry>();
        let parameters = SearchParameters::default();
        let reductions = parameters.reductions();
        Self {
            network: None,
            #[cfg(test)]
            reference_nnue: false,
            multi_pv: 1,
            singular: DEFAULT_SINGULAR,
            smp_voting: DEFAULT_SMP_VOTING,
            parameters,
            threads: 1,
            worker_id: 0,
            workers: Vec::new(),
            control: None,
            syzygy: None,
            probe_limit: 7,
            probe_depth: 1,
            lmr: true,
            see_ordering: true,
            advanced_history: DEFAULT_ADVANCED_HISTORY,
            null_pruning: DEFAULT_NULL_PRUNING,
            pruning: true,
            enhancements: true,
            modern: DEFAULT_MODERN_SEARCH,
            correction: vec![0; 2 * 16384],
            context_history: None,
            continuation: std::array::from_fn(|_| vec![0; 2 * PIECE_SQUARES * PIECE_SQUARES]),
            counters: [[None; PIECE_SQUARES]; 2],
            reductions,
            eval_cache: vec![EvalEntry::default(); eval_length],
            table: Table::new(table_bytes),
            generation: 0,
            killers: [[None; 2]; MAX_PLY],
            history: [[[0; 64]; 64]; 2],
            captures: [[[[0; 6]; 64]; 6]; 2],
        }
    }

    /// Select validated immutable weights, or None for classical evaluation.
    /// Model changes invalidate every score cache and learned search history.
    pub fn set_network(&mut self, network: Option<Arc<Network>>) {
        let unchanged = match (&self.network, &network) {
            (None, None) => true,
            (Some(old), Some(new)) => Arc::ptr_eq(old, new),
            _ => false,
        };
        if !unchanged {
            self.clear();
            self.network = network;
        }
    }

    pub fn clear(&mut self) {
        self.control = None;
        self.workers.clear();
        self.correction.fill(0);
        if let Some(h) = &mut self.context_history {
            h.clear();
        }
        self.eval_cache.fill(EvalEntry::default());
        self.table.clear();
        for history in &mut self.continuation {
            history.fill(0);
        }
        self.counters = [[None; PIECE_SQUARES]; 2];
        self.killers = [[None; 2]; MAX_PLY];
        self.history = [[[0; 64]; 64]; 2];
        self.captures = [[[[0; 6]; 64]; 6]; 2];
        self.generation = 0;
    }

    pub fn set_singular_extensions(&mut self, enabled: bool) {
        if self.singular != enabled {
            self.clear();
            self.singular = enabled;
        }
    }

    pub fn set_multi_pv(&mut self, count: usize) {
        let count = count.clamp(1, MAX_MULTI_PV);
        if self.multi_pv != count {
            self.clear();
            self.multi_pv = count;
        }
    }
    pub fn set_smp_voting(&mut self, enabled: bool) {
        if self.smp_voting != enabled {
            self.clear();
            self.smp_voting = enabled;
        }
    }
    pub fn set_parameters(&mut self, parameters: SearchParameters) -> Result<(), String> {
        let parameters = parameters.validate()?;
        if self.parameters != parameters {
            self.clear();
            self.reductions = parameters.reductions();
            self.parameters = parameters;
        }
        Ok(())
    }

    /// Experimental selectivity/correction group; cache and learning isolation
    /// make the switch reproducible independently of move generation and SIMD.
    pub fn set_modern_search(&mut self, enabled: bool) {
        if self.modern != enabled {
            self.clear();
            self.modern = enabled;
        }
    }

    /// Independent experimental switch; reset all caches and workers on toggle.
    pub fn set_context_histories(&mut self, enabled: bool) {
        if enabled != self.context_history.is_some() {
            self.clear();
            self.context_history = enabled.then(ContextHistory::new);
        }
    }

    /// Toggle selective search for reproducible comparisons. Cached scores must
    /// not cross configurations because reductions change the searched tree.
    pub fn set_lmr(&mut self, enabled: bool) {
        if self.lmr != enabled {
            self.clear();
            self.lmr = enabled;
        }
    }

    /// Switch ordering for ablation. Ordering also affects selective reductions.
    pub fn set_see_ordering(&mut self, enabled: bool) {
        if self.see_ordering != enabled {
            self.clear();
            self.see_ordering = enabled;
        }
    }

    pub fn set_advanced_history(&mut self, enabled: bool) {
        if self.advanced_history != enabled {
            self.clear();
            self.advanced_history = enabled;
        }
    }

    pub fn set_null_pruning(&mut self, enabled: bool) {
        if self.null_pruning != enabled {
            self.clear();
            self.null_pruning = enabled;
        }
    }

    pub fn set_pruning(&mut self, enabled: bool) {
        if self.pruning != enabled {
            self.clear();
            self.pruning = enabled;
        }
    }

    /// Continuation/countermove ordering, adaptive LMR and bounded extensions.
    pub fn set_enhancements(&mut self, enabled: bool) {
        if self.enhancements != enabled {
            self.clear();
            self.enhancements = enabled;
        }
    }

    fn capture_entry(&self, board: &Board, mv: Move) -> i32 {
        let attacker = board.piece_at(mv.from).expect("legal origin").1.index();
        let victim = board
            .piece_at(mv.to)
            .map_or(Piece::Pawn, |(_, p)| p)
            .index();
        self.captures[board.side_to_move.index()][attacker][mv.to as usize][victim]
    }

    fn update_capture(&mut self, board: &Board, mv: Move, bonus: i32) {
        let attacker = board.piece_at(mv.from).expect("legal origin").1.index();
        let victim = board
            .piece_at(mv.to)
            .map_or(Piece::Pawn, |(_, p)| p)
            .index();
        update_history(
            &mut self.captures[board.side_to_move.index()][attacker][mv.to as usize][victim],
            bonus,
        );
    }

    fn reward_cutoff(
        &mut self,
        board: &Board,
        mv: Move,
        depth: i16,
        quiets: &[Move],
        captures: &[Move],
    ) {
        let bonus = (i32::from(depth).pow(2) * self.parameters.history_bonus_scale)
            .min(self.parameters.history_bonus_max);
        let penalty = bonus / 2;
        let color = board.side_to_move.index();
        if is_capture(board, mv) {
            if self.advanced_history {
                self.update_capture(board, mv, bonus);
            }
        } else if mv.promotion.is_none() {
            update_history(
                &mut self.history[color][mv.from as usize][mv.to as usize],
                bonus,
            );
            if self.advanced_history {
                for tried in quiets {
                    update_history(
                        &mut self.history[color][tried.from as usize][tried.to as usize],
                        -penalty,
                    );
                }
            }
        }
        if self.advanced_history {
            for tried in captures {
                self.update_capture(board, *tried, -penalty);
            }
        }
    }

    /// Search a board. `history` contains position hashes through the root.
    /// Cancellation always leaves a legal fallback if an allowed move exists.
    pub fn search(
        &mut self,
        board: Board,
        history: &[u64],
        limits: Limits,
        stop: Arc<AtomicBool>,
        on_info: impl FnMut(SearchInfo),
    ) -> SearchResult {
        if self.threads == 1 {
            return self.search_single(board, history, limits, stop, on_info);
        }
        let start = limits.started_at.unwrap_or_else(Instant::now);
        // Creating helpers or converting a cold TT can cost more than a tiny
        // clock allocation. Keep the legal fallback path cheap in time trouble.
        if stop.load(Ordering::Relaxed)
            || limits.movetime.is_some_and(|budget| {
                budget.saturating_sub(start.elapsed()) <= Duration::from_millis(100)
            })
        {
            return self.search_single(board, history, limits, stop, on_info);
        }
        let control = Arc::new(Control {
            done: AtomicBool::new(false),
            nodes: AtomicU64::new(0),
            tbhits: AtomicU64::new(0),
            limit: limits.nodes,
            start,
            deadline: limits.movetime.and_then(|time| start.checked_add(time)),
        });
        self.control = Some(Arc::clone(&control));
        let mut idle = std::mem::take(&mut self.workers).into_iter();
        // A voted single line cannot replace one member of a coherent MultiPV
        // batch: it might duplicate another root or belong to a different depth.
        let voting = self.smp_voting && self.multi_pv == 1;
        std::thread::scope(|scope| {
            let guard = FinishGuard(Arc::clone(&control));
            let mut handles = Vec::new();
            let mut failures = 0;
            for id in 1..self.threads {
                let mut worker = idle.next().unwrap_or_else(|| Self::new(1));
                worker.table = self.table.shared_clone();
                worker.network = self.network.clone();
                #[cfg(test)]
                {
                    worker.reference_nnue = self.reference_nnue;
                }
                worker.worker_id = id;
                worker.multi_pv = self.multi_pv;
                worker.generation = self.generation;
                worker.lmr = self.lmr;
                worker.see_ordering = self.see_ordering;
                worker.advanced_history = self.advanced_history;
                worker.null_pruning = self.null_pruning;
                worker.pruning = self.pruning;
                worker.enhancements = self.enhancements;
                worker.modern = self.modern;
                worker.set_context_histories(self.context_history.is_some());
                worker.singular = self.singular;
                worker.smp_voting = self.smp_voting;
                if worker.parameters != self.parameters {
                    worker.parameters = self.parameters;
                    worker.reductions = self.reductions.clone();
                }
                worker.syzygy = self.syzygy.clone();
                worker.probe_limit = self.probe_limit;
                worker.probe_depth = self.probe_depth;
                worker.control = Some(Arc::clone(&control));
                let history = history.to_vec();
                let mut limits = limits.clone();
                limits.soft_time = None;
                let stop = Arc::clone(&stop);
                match std::thread::Builder::new()
                    .name(format!("zenith-helper-{id}"))
                    .stack_size(16 * 1024 * 1024)
                    .spawn_scoped(scope, move || {
                        let result = worker.search_single(board, &history, limits, stop, |_| {});
                        worker.control = None;
                        (worker, result)
                    }) {
                    Ok(handle) => handles.push(handle),
                    Err(_) => failures += 1,
                }
            }
            // The guard also cancels helpers if a caller's info callback unwinds.
            let allowed = limits.searchmoves.clone();
            let mut result = self.search_single(board, history, limits, stop, on_info);
            let mut choices = if voting { vec![result.clone()] } else { vec![] };
            let mut choice_ids = if voting { vec![0] } else { vec![] };
            drop(guard);
            for handle in handles {
                match handle.join() {
                    Ok((worker, helper)) => {
                        if voting {
                            choices.push(helper.clone());
                            choice_ids.push(worker.worker_id);
                        }
                        result.stats.helper_nodes += helper.nodes;
                        result.stats.add(&helper.stats);
                        result.null_probes += helper.null_probes;
                        result.null_cutoffs += helper.null_cutoffs;
                        self.workers.push(worker);
                    }
                    Err(_) => failures += 1,
                }
            }
            result.nodes = control.nodes.load(Ordering::Relaxed);
            result.stats.helper_failures += failures;
            if voting {
                let selected = smp::select(board, allowed.as_deref(), &choices);
                result.stats.smp_selected_worker = choice_ids[selected];
                if selected != 0 {
                    let chosen = &choices[selected];
                    result.best_move = chosen.best_move;
                    result.score = chosen.score;
                    result.depth = chosen.depth;
                    result.pv = chosen.pv.clone();
                }
            }
            self.control = None;
            result
        })
    }

    pub fn set_threads(&mut self, threads: usize) {
        let threads = threads.clamp(1, 64);
        if self.threads != threads {
            self.clear();
            self.threads = threads;
        }
    }

    pub fn set_syzygy(
        &mut self,
        tables: Option<Arc<crate::syzygy::Syzygy>>,
        limit: usize,
        depth: i16,
    ) {
        self.clear();
        self.syzygy = tables;
        self.probe_limit = limit.min(7);
        self.probe_depth = depth.clamp(1, 120);
    }

    fn search_single(
        &mut self,
        board: Board,
        history: &[u64],
        limits: Limits,
        stop: Arc<AtomicBool>,
        mut on_info: impl FnMut(SearchInfo),
    ) -> SearchResult {
        let start = self.control.as_ref().map_or_else(
            || limits.started_at.unwrap_or_else(Instant::now),
            |c| c.start,
        );
        let deadline = self.control.as_ref().map_or_else(
            || limits.movetime.and_then(|time| start.checked_add(time)),
            |c| c.deadline,
        );
        self.generation = self.generation.wrapping_add(1);
        if self.generation & 15 == 0 {
            for history in &mut self.continuation {
                for score in history {
                    *score /= 2;
                }
            }
        }
        self.killers = [[None; 2]; MAX_PLY];
        for color in &mut self.history {
            for from in color {
                for value in from {
                    *value /= 2;
                }
            }
        }
        for color in &mut self.captures {
            for piece in color {
                for target in piece {
                    for entry in target {
                        *entry /= 2;
                    }
                }
            }
        }
        let mut root_moves = board.legal_moves();
        let terminal = root_moves.is_empty();
        if let Some(allowed) = &limits.searchmoves {
            root_moves.retain(|mv| allowed.contains(mv));
        }
        if self.worker_id != 0 && !root_moves.is_empty() {
            let offset = self.worker_id % root_moves.len();
            root_moves.rotate_left(offset);
        }
        let fallback = root_moves.first().copied();
        // Clone the Arc before borrowing Search mutably into Context. Every
        // worker owns its frames; only the validated model allocation is shared.
        let network = self.network.clone();
        let mut nnue = network
            .as_deref()
            .filter(|_| !root_moves.is_empty())
            .map(|network| NnueStack::new(network, &board));
        #[cfg(test)]
        if let Some(stack) = &mut nnue {
            stack.refresh_on_evaluate = self.reference_nnue;
        }
        let mut result = SearchResult {
            variations: Vec::new(),
            best_move: fallback,
            score: if terminal && board.in_check(board.side_to_move) {
                -MATE_SCORE
            } else if root_moves.is_empty() {
                0
            } else {
                nnue.as_mut()
                    .map_or_else(|| evaluate(&board), |stack| stack.evaluate(0))
            },
            depth: 0,
            nodes: 0,
            pv: fallback.into_iter().collect(),
            null_probes: 0,
            null_cutoffs: 0,
            stats: SearchStats::default(),
        };
        if root_moves.is_empty() {
            return result;
        }
        let root_key = board.hash();
        let mut path = history.to_vec();
        path.reserve(MAX_PLY + 1);
        if path.last() != Some(&root_key) {
            path.push(root_key);
        }
        let mut context = Context {
            nnue,
            null_child: None,
            nmp_min_ply: 0,
            root_depth: MAX_PLY,
            pruning_suppressed: false,
            repetition_floor: 0,
            null_probes: 0,
            null_cutoffs: 0,
            stats: SearchStats::default(),
            search: self,
            limits: &limits,
            stop,
            start,
            deadline,
            nodes: 0,
            pending_nodes: 0,
            path,
            root_moves,
            pv: (0..MAX_PLY).map(|_| PvLine::default()).collect(),
            prior: [None; MAX_PLY],
            excluded: [None; MAX_PLY],
            static_evals: [None; MAX_PLY],
            threat_cache: std::array::from_fn(|_| std::cell::Cell::new(None)),
        };
        if context.is_draw(&board, root_key, 0) {
            result.score = 0;
            if context.search.multi_pv > 1 {
                result.variations = context
                    .root_moves
                    .iter()
                    .take(context.search.multi_pv)
                    .map(|&mv| RootVariation {
                        score: 0,
                        pv: vec![mv],
                    })
                    .collect();
            }
            result.stats = context.snapshot_stats();
            return result;
        }
        // DTZ has no knowledge of old positions. Fall back to normal search if
        // a reversible position already repeated, even before the third visit.
        let reversible: Vec<_> = context
            .path
            .iter()
            .rev()
            .take(usize::from(board.halfmove_clock) + 1)
            .copied()
            .collect();
        let repeated = reversible
            .iter()
            .enumerate()
            .any(|(i, key)| reversible[..i].contains(key));
        if context.search.worker_id == 0
            && context.search.multi_pv == 1
            && !repeated
            && !context.should_stop(true)
            && let Some(tb) = context.search.syzygy.clone()
            && tb.eligible(&board, context.search.probe_limit)
        {
            context.stats.tb_probes += 1;
            match tb.root(&board, &context.root_moves) {
                Ok(Some((mv, score))) => {
                    context.record_tb_hit();
                    result.best_move = Some(mv);
                    result.pv = vec![mv];
                    result.score = score;
                    on_info(SearchInfo {
                        multipv: 1,
                        depth: 0,
                        score,
                        nodes: context.total_nodes(),
                        elapsed: start.elapsed(),
                        pv: result.pv.clone(),
                        tbhits: context.total_tbhits(),
                    });
                    result.stats = context.snapshot_stats();
                    return result;
                }
                Err(_) => context.stats.tb_errors += 1,
                Ok(None) => {}
            }
        }
        if context.search.multi_pv > 1 {
            result = context.search_multiple(&board, repeated, result, &mut on_info);
            context.flush_nodes();
            result.nodes = context.nodes;
            result.null_probes = context.null_probes;
            result.null_cutoffs = context.null_cutoffs;
            result.stats = context.snapshot_stats();
            return result;
        }
        let max_depth = limits.depth.unwrap_or(MAX_DEPTH).clamp(1, MAX_DEPTH);
        let mut stable_iterations = 0;
        for depth in (1 + (context.search.worker_id % 2) as u8).min(max_depth)..=max_depth {
            if context.should_stop(true) {
                break;
            }
            context.root_depth = usize::from(depth);
            let mut window = if depth >= 4 {
                context.search.parameters.aspiration_window
            } else {
                INFINITY
            };
            let mut alpha = if window == INFINITY {
                -INFINITY
            } else {
                result.score - window
            };
            let mut beta = if window == INFINITY {
                INFINITY
            } else {
                result.score + window
            };
            let completed_score = loop {
                let Some(score) = context.negamax(&board, i16::from(depth), 0, alpha, beta) else {
                    break None;
                };
                if score <= alpha || score >= beta {
                    window = (window * 2).min(INFINITY);
                    if window == INFINITY {
                        alpha = -INFINITY;
                        beta = INFINITY;
                    } else {
                        alpha = score - window;
                        beta = score + window;
                    }
                    continue;
                }
                break Some(score);
            };
            let Some(score) = completed_score else { break };
            let pv = context.pv[0].to_vec();
            let best = pv.first().copied().or(fallback);
            stable_iterations = if best == result.best_move {
                stable_iterations + 1
            } else {
                0
            };
            let score_drop = result.score - score;
            result = SearchResult {
                variations: Vec::new(),
                best_move: best,
                score,
                depth,
                nodes: context.nodes,
                pv,
                null_probes: context.null_probes,
                null_cutoffs: context.null_cutoffs,
                stats: context.snapshot_stats(),
            };
            context.flush_nodes();
            on_info(SearchInfo {
                multipv: 1,
                depth,
                score,
                nodes: context.total_nodes(),
                elapsed: context.start.elapsed(),
                pv: result.pv.clone(),
                tbhits: context.total_tbhits(),
            });
            if is_mate_score(score) && (MATE_SCORE - score.abs()) <= i32::from(depth) {
                break;
            }
            if depth >= 3
                && let Some(soft) = limits.soft_time
            {
                let adjusted = soft_budget(
                    soft,
                    stable_iterations,
                    score_drop,
                    context.root_moves.len() == 1,
                );
                if context.start.elapsed() >= adjusted {
                    break;
                }
            }
        }
        context.flush_nodes();
        result.nodes = context.nodes;
        result.null_probes = context.null_probes;
        result.null_cutoffs = context.null_cutoffs;
        result.stats = context.snapshot_stats();
        result
    }
}

struct Control {
    done: AtomicBool,
    nodes: AtomicU64,
    tbhits: AtomicU64,
    limit: Option<u64>,
    start: Instant,
    deadline: Option<Instant>,
}
struct FinishGuard(Arc<Control>);
impl Drop for FinishGuard {
    fn drop(&mut self) {
        self.0.done.store(true, Ordering::Relaxed);
    }
}

impl SearchStats {
    fn add(&mut self, other: &Self) {
        macro_rules! sum { ($($field:ident),*) => {$(self.$field += other.$field;)*}; }
        sum!(
            nnue_refreshes,
            nnue_bucket_refreshes,
            nnue_updates,
            nnue_evaluations,
            nnue_cache_hits,
            nnue_cache_misses,
            singular_probes,
            singular_extensions,
            singular_double_extensions,
            singular_multicuts,
            singular_reductions,
            singular_verification_nodes,
            tb_probes,
            tb_hits,
            tb_errors,
            qnodes,
            q_pruned,
            reverse_cutoffs,
            eval_calls,
            eval_hits,
            tt_probes,
            tt_key_hits,
            q_tt_probes,
            q_tt_cutoffs,
            tt_cutoffs,
            tt_collisions,
            tt_replacements,
            extensions,
            reductions,
            reduction_researches,
            lmp_pruned,
            futility_pruned,
            history_pruned,
            quiet_see_pruned,
            iir,
            correction_updates,
            probcut_probes,
            probcut_cutoffs
        );
        self.max_main_ply = self.max_main_ply.max(other.max_main_ply);
    }
}

struct Context<'a> {
    nnue: Option<NnueStack<'a>>,
    /// The singular probe's excluded move, per ply. A node with one is not a
    /// full search of its position: no TT cutoff or store, no whole-node
    /// shortcut. Its descendants are ordinary nodes.
    excluded: [Option<Move>; MAX_PLY],
    /// Ply of the node reached by the most recent null move. Only that node
    /// may not pass again; deeper nodes of its subtree search normally.
    null_child: Option<usize>,
    /// Null-move verification bans further null moves above this ply.
    nmp_min_ply: usize,
    /// Depth of the current iteration; extensions stop at twice this ply.
    root_depth: usize,
    // Classic null probes and verification must not recursively prune or
    // publish artificial scores/history into the normal search caches.
    pruning_suppressed: bool,
    repetition_floor: usize,
    null_probes: u64,
    null_cutoffs: u64,
    stats: SearchStats,
    search: &'a mut Search,
    limits: &'a Limits,
    stop: Arc<AtomicBool>,
    start: Instant,
    deadline: Option<Instant>,
    nodes: u64,
    pending_nodes: u64,
    path: Vec<u64>,
    root_moves: Vec<Move>,
    pv: Vec<PvLine>,
    prior: [Option<Played>; MAX_PLY],
    static_evals: [Option<i32>; MAX_PLY],
    threat_cache: [std::cell::Cell<Option<(u64, u64)>>; MAX_PLY],
}

impl Context<'_> {
    /// Whole-node shortcuts (tablebases, static fail-high, null move,
    /// ProbCut, IIR). Move-loop pruning and reductions only need
    /// `!pruning_suppressed`: they also apply while a move is excluded.
    fn pruning_allowed(&self, ply: usize) -> bool {
        !self.pruning_suppressed && self.excluded[ply].is_none()
    }
    /// Stored results are keyed by placement only. The excluded-move node of a
    /// singular probe is not a full search of its position; descendants are.
    fn tt_writes_allowed(&self, ply: usize) -> bool {
        !self.pruning_suppressed && self.excluded[ply].is_none()
    }
    /// Near the fifty-move boundary a stored score may ignore a forced draw.
    fn tt_scores_allowed(&self, board: &Board, ply: usize) -> bool {
        self.tt_writes_allowed(ply) && board.halfmove_clock < 90
    }
    fn snapshot_stats(&self) -> SearchStats {
        let mut stats = self.stats.clone();
        if let Some(nnue) = &self.nnue {
            nnue.record(&mut stats);
        }
        stats
    }

    fn enter_evaluation(&mut self, board: &Board, ply: usize) {
        if let Some(nnue) = &mut self.nnue {
            nnue.enter(board, ply);
        }
    }

    fn raw_evaluate(&mut self, board: &Board, ply: usize) -> i32 {
        if let Some(nnue) = &mut self.nnue {
            nnue.enter(board, ply);
            nnue.evaluate(ply)
        } else {
            evaluate(board)
        }
    }
    fn is_countermove(&self, board: &Board, mv: Move, ply: usize) -> bool {
        self.search.enhancements
            && !self.pruning_suppressed
            && ply
                .checked_sub(1)
                .and_then(|i| self.prior[i])
                .is_some_and(|previous| {
                    self.search.counters[board.side_to_move.index()][previous.index()] == Some(mv)
                })
    }
    fn continuation_index(
        &self,
        board: &Board,
        mv: Move,
        ply: usize,
        back: usize,
    ) -> Option<usize> {
        let previous = ply.checked_sub(back).and_then(|i| self.prior[i])?;
        Some(
            (board.side_to_move.index() * PIECE_SQUARES + previous.index()) * PIECE_SQUARES
                + Played::new(board, mv).index(),
        )
    }

    fn quiet_history(&self, board: &Board, mv: Move, ply: usize) -> i32 {
        let mut value =
            self.search.history[board.side_to_move.index()][mv.from as usize][mv.to as usize];
        if self.search.enhancements && !self.pruning_suppressed {
            let current = Played::new(board, mv).index();
            let base = board.side_to_move.index() * PIECE_SQUARES * PIECE_SQUARES;
            for (table, back) in [1, 2, 4].into_iter().enumerate() {
                if back == 4 && !self.search.modern {
                    continue;
                }
                if let Some(previous) = ply.checked_sub(back).and_then(|i| self.prior[i]) {
                    let index = base + previous.index() * PIECE_SQUARES + current;
                    value += i32::from(self.search.continuation[table][index])
                        / if back == 4 { 2 } else { 1 };
                }
            }
        }
        if !self.pruning_suppressed
            && let Some(h) = &self.search.context_history
        {
            value += h.score(board, mv, self.threat_bits(board, ply));
        }
        value
    }

    fn threat_bits(&self, board: &Board, ply: usize) -> u64 {
        let key = board.hash();
        if let Some((old, attacks)) = self.threat_cache[ply].get()
            && old == key
        {
            return attacks;
        }
        let mut attacks = 0;
        let enemy = board.side_to_move.other();
        for piece in [
            Piece::Pawn,
            Piece::Knight,
            Piece::Bishop,
            Piece::Rook,
            Piece::Queen,
            Piece::King,
        ] {
            let mut bits = board.bitboard(enemy, piece);
            while bits != 0 {
                let square = bits.trailing_zeros() as u8;
                bits &= bits - 1;
                attacks |= board.piece_attacks(piece, enemy, square);
            }
        }
        self.threat_cache[ply].set(Some((key, attacks)));
        attacks
    }

    fn reward_continuation(
        &mut self,
        board: &Board,
        mv: Move,
        depth: i16,
        quiets: &[Move],
        ply: usize,
    ) {
        if is_capture(board, mv) || mv.promotion.is_some() {
            return;
        }
        let p = self.search.parameters;
        let bonus =
            (i32::from(depth).pow(2) * p.continuation_bonus_scale).min(p.continuation_bonus_max);
        for (candidate, change) in
            std::iter::once((mv, bonus)).chain(quiets.iter().map(|&m| (m, -bonus / 2)))
        {
            for (table, back) in [1, 2, 4].into_iter().enumerate() {
                if back == 4 && !self.search.modern {
                    continue;
                }
                if let Some(index) = self.continuation_index(board, candidate, ply, back) {
                    let entry = &mut self.search.continuation[table][index];
                    let mut value = i32::from(*entry);
                    update_history(&mut value, change);
                    *entry = value as i16;
                }
            }
        }
        if let Some(previous) = ply.checked_sub(1).and_then(|i| self.prior[i]) {
            self.search.counters[board.side_to_move.index()][previous.index()] = Some(mv);
        }
    }

    fn evaluate(&mut self, board: &Board, ply: usize) -> i32 {
        self.stats.eval_calls += 1;
        let key = board.hash();
        let slot = key as usize & (self.search.eval_cache.len() - 1);
        let entry = self.search.eval_cache[slot];
        if entry.valid && entry.key == key {
            self.stats.eval_hits += 1;
            return entry.score + self.correction_value(board);
        }
        let score = self.raw_evaluate(board, ply);
        self.search.eval_cache[slot] = EvalEntry {
            key,
            score,
            valid: true,
        };
        score + self.correction_value(board)
    }

    fn correction_index(board: &Board) -> usize {
        let pawns = board
            .bitboard(crate::board::Color::White, Piece::Pawn)
            .rotate_left(13)
            ^ board
                .bitboard(crate::board::Color::Black, Piece::Pawn)
                .rotate_right(7);
        board.side_to_move.index() * 16384
            + ((pawns.wrapping_mul(0x9e3779b97f4a7c15) >> 50) as usize)
    }
    fn correction_value(&self, board: &Board) -> i32 {
        if self.search.modern {
            let pawn = i32::from(self.search.correction[Self::correction_index(board)]);
            self.search
                .context_history
                .as_ref()
                .map_or(pawn, |h| h.corrected(board, pawn))
                / 64
        } else {
            0
        }
    }
    fn dangerous_pawn(board: &Board, mv: Move) -> bool {
        if board
            .piece_at(mv.from)
            .is_none_or(|(_, p)| p != Piece::Pawn)
        {
            return false;
        }
        let relative = if board.side_to_move == crate::board::Color::White {
            mv.to
        } else {
            mv.to ^ 56
        };
        if relative / 8 >= 5 {
            return true;
        }
        let mut enemy = board.bitboard(board.side_to_move.other(), Piece::Pawn);
        while enemy != 0 {
            let square = enemy.trailing_zeros() as u8;
            enemy &= enemy - 1;
            if (square % 8).abs_diff(mv.to % 8) <= 1
                && if board.side_to_move == crate::board::Color::White {
                    square / 8 > mv.to / 8
                } else {
                    square / 8 < mv.to / 8
                }
            {
                return false;
            }
        }
        true
    }
    fn should_stop(&self, check_time: bool) -> bool {
        self.stop.load(Ordering::Relaxed)
            || self.search.control.as_ref().is_some_and(|c| {
                c.done.load(Ordering::Relaxed)
                    || c.limit
                        .is_some_and(|limit| c.nodes.load(Ordering::Relaxed) >= limit)
            })
            || (self.search.control.is_none()
                && self.limits.nodes.is_some_and(|limit| self.nodes >= limit))
            || (check_time && self.deadline.is_some_and(|end| Instant::now() >= end))
    }

    fn visit(&mut self, ply: usize) -> Option<()> {
        // Under tiny clocks an expensive handful of nodes must not postpone
        // the hard stop for a full 64-node batch.
        let time_mask = if self
            .limits
            .movetime
            .is_some_and(|t| t <= Duration::from_millis(100))
        {
            7
        } else {
            63
        };
        if self.should_stop(self.nodes & time_mask == 0) {
            return None;
        }
        if let Some(control) = &self.search.control {
            if let Some(limit) = control.limit {
                control
                    .nodes
                    .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |nodes| {
                        (nodes < limit).then(|| nodes + 1)
                    })
                    .ok()?;
            } else {
                self.pending_nodes += 1;
                if self.pending_nodes == 64 {
                    control.nodes.fetch_add(64, Ordering::Relaxed);
                    self.pending_nodes = 0;
                }
            }
        }
        self.nodes += 1;
        self.pv[ply].clear();
        Some(())
    }

    fn flush_nodes(&mut self) {
        if self.pending_nodes != 0 {
            if let Some(c) = &self.search.control {
                c.nodes.fetch_add(self.pending_nodes, Ordering::Relaxed);
            }
            self.pending_nodes = 0;
        }
    }
    fn total_nodes(&self) -> u64 {
        self.search
            .control
            .as_ref()
            .map_or(self.nodes, |c| c.nodes.load(Ordering::Relaxed))
    }
    fn total_tbhits(&self) -> u64 {
        self.search
            .control
            .as_ref()
            .map_or(self.stats.tb_hits, |c| c.tbhits.load(Ordering::Relaxed))
    }
    fn record_tb_hit(&mut self) {
        self.stats.tb_hits += 1;
        if let Some(control) = &self.search.control {
            control.tbhits.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Fifty moves, dead material or repetition. `path` ends with `key`, and
    /// the root sits `ply` entries earlier. One earlier occurrence strictly
    /// after the root is already a draw: whoever could repeat once can repeat
    /// again, so searching the cycle further only wastes depth. At or before
    /// the root the game needs two earlier occurrences, a claimable threefold.
    fn is_draw(&self, board: &Board, key: u64, ply: usize) -> bool {
        if board.halfmove_clock >= 100 || board.is_insufficient_material() {
            return true;
        }
        let current = self.path.len() - 1;
        let root = current.saturating_sub(ply);
        let floor = self
            .repetition_floor
            .max(current.saturating_sub(usize::from(board.halfmove_clock)));
        let mut earlier = 0;
        let mut index = current;
        while index >= floor + 2 {
            index -= 2;
            if self.path[index] == key {
                if index > root {
                    return true;
                }
                earlier += 1;
                if earlier == 2 {
                    return true;
                }
            }
        }
        false
    }

    /// Records a child's key on the path and starts loading its TT bucket,
    /// which the child probes after its draw checks and evaluation update.
    fn push_child(&mut self, key: u64) {
        self.search.table.prefetch(key);
        self.path.push(key);
    }

    /// Whether the side to move has one quiet move back into a position of
    /// this game or line, a draw under the rules of `is_draw`: inside the
    /// tree one earlier occurrence suffices, at or before the root the
    /// position must already have occurred twice. A stored score cannot see
    /// this, because table entries do not depend on how the position arose.
    /// Positions reached by one reversible move differ from the current one
    /// by an odd number of plies, during which the opponent's moves cancel.
    fn upcoming_repetition(&self, board: &Board, key: u64, ply: usize) -> bool {
        let current = self.path.len() - 1;
        let floor = self
            .repetition_floor
            .max(current.saturating_sub(usize::from(board.halfmove_clock)));
        if current < floor + 3 {
            return false;
        }
        let side = Board::side_key();
        // Key change of the opponent's moves since `index`, side keys removed.
        let mut opponent = key ^ self.path[current - 1] ^ side;
        let mut index = current - 1;
        while index >= floor + 2 {
            opponent ^= self.path[index - 1] ^ self.path[index - 2] ^ side;
            index -= 2;
            if opponent != 0 || !board.reversible_move_changes_key_by(key ^ self.path[index]) {
                continue;
            }
            if index > current - ply {
                return true;
            }
            let target = self.path[index];
            let mut earlier = index;
            while earlier >= floor + 2 {
                earlier -= 2;
                if self.path[earlier] == target {
                    return true;
                }
            }
        }
        false
    }

    fn negamax(
        &mut self,
        board: &Board,
        depth: i16,
        ply: usize,
        alpha: i32,
        beta: i32,
    ) -> Option<i32> {
        let extensions_left = if !self.search.enhancements {
            0
        } else if self.search.modern {
            MODERN_EXTENSIONS
        } else {
            MAX_EXTENSIONS
        };
        self.node(
            board,
            depth,
            ply,
            alpha,
            beta,
            NodeState { extensions_left },
        )
    }

    fn node(
        &mut self,
        board: &Board,
        depth: i16,
        ply: usize,
        alpha: i32,
        beta: i32,
        state: NodeState,
    ) -> Option<i32> {
        self.node_typed(board, depth, ply, alpha, beta, state, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn node_typed(
        &mut self,
        board: &Board,
        mut depth: i16,
        ply: usize,
        mut alpha: i32,
        mut beta: i32,
        mut state: NodeState,
        cut_node: bool,
    ) -> Option<i32> {
        if depth <= 0 {
            return self.quiescence(board, ply, alpha, beta);
        }
        self.visit(ply)?;
        self.enter_evaluation(board, ply);
        self.stats.max_main_ply = self.stats.max_main_ply.max(ply);
        let key = board.hash();
        let in_check = board.in_check(board.side_to_move);
        if self.is_draw(board, key, ply) {
            // Checkmate takes precedence over a draw claim at the boundary.
            return Some(if in_check && !board.has_legal_move() {
                -MATE_SCORE + ply as i32
            } else {
                0
            });
        }
        alpha = alpha.max(-MATE_SCORE + ply as i32);
        beta = beta.min(MATE_SCORE - ply as i32 - 1);
        if alpha >= beta {
            return Some(alpha);
        }
        // With a move back into an earlier position this node is worth at
        // least a draw, whatever the table says. Results below are raised to
        // it; stored bounds keep what the searched moves proved. A singular
        // probe excludes a move, possibly that one, so it does not count.
        let floor = if ply != 0
            && alpha < 0
            && self.excluded[ply].is_none()
            && self.upcoming_repetition(board, key, ply)
        {
            if beta <= 0 {
                return Some(0);
            }
            alpha = 0;
            0
        } else {
            -INFINITY
        };
        let original_alpha = alpha;
        let requested_depth = depth;
        self.stats.tt_probes += 1;
        let probe = self.search.table.probe(key);
        self.stats.tt_key_hits += u64::from(probe.entry.is_some());
        self.stats.tt_collisions += u64::from(probe.collision);
        let tt_pv = beta - alpha > 1 || probe.entry.is_some_and(|entry| entry.pv);
        let hash_move = if ply == 0 && self.search.worker_id % 2 == 1 {
            None
        } else {
            probe.entry.and_then(|entry| entry.best)
        };
        if ply != 0
            && self.tt_scores_allowed(board, ply)
            && let Some(entry) = probe.entry
            && entry.depth >= requested_depth
        {
            let score = score_from_tt(entry.score, ply);
            if entry.bound == Bound::Exact
                || (entry.bound == Bound::Lower && score >= beta)
                || (entry.bound == Bound::Upper && score <= alpha)
            {
                if let Some(mv) = entry.best {
                    self.pv[ply].push(mv);
                }
                self.stats.tt_cutoffs += 1;
                return Some(score.max(floor));
            }
        }
        let hash = hash_move.and_then(|mv| board.hash_child(mv).map(|child| (mv, child)));
        if hash.is_none() && !board.has_legal_move() {
            return Some(if in_check {
                -MATE_SCORE + ply as i32
            } else {
                0
            });
        }
        if ply > 0
            && board.halfmove_clock == 0
            && depth >= self.search.probe_depth
            && self.pruning_allowed(ply)
            && let Some(tb) = self.search.syzygy.clone()
            && tb.eligible(board, self.search.probe_limit)
        {
            self.stats.tb_probes += 1;
            match tb.wdl_zeroing(board, ply) {
                Ok(score) => {
                    self.record_tb_hit();
                    return Some(score);
                }
                Err(_) => self.stats.tb_errors += 1,
            }
        }
        if !self.pruning_suppressed
            && ply > 0
            && state.extensions_left > 0
            && ply < 2 * self.root_depth
            && in_check
            && board.legal_count_up_to(4) <= 3
        {
            depth += 1;
            state.extensions_left -= 1;
            self.stats.extensions += 1;
        }
        self.static_evals[ply] = if in_check {
            None
        } else {
            Some(self.evaluate(board, ply))
        };
        // A stored bound on the correct side of the static evaluation is a
        // better estimate for whole-node pruning. `improving`, futility and
        // correction learning keep the static value.
        let estimate =
            self.static_evals[ply].map(|value| self.tt_refined(board, ply, probe.entry, value));
        let improving = ply >= 2
            && self.static_evals[ply]
                .zip(self.static_evals[ply - 2])
                .is_some_and(|(current, old)| current > old);
        let mut stored_depth = requested_depth;
        if self.search.modern
            && self.search.pruning
            && self.pruning_allowed(ply)
            && ply > 0
            && depth >= 5
            && hash.is_none()
            && !in_check
            && !tt_pv
        {
            depth -= 1;
            stored_depth -= 1;
            self.stats.iir += 1;
        }
        // The ply cap is a safety bound for pathological checking sequences.
        // Legal terminal positions above are still scored exactly at the cap.
        if ply >= MAX_PLY - 1 {
            return Some(self.evaluate(board, ply).max(floor));
        }
        let policy = Selectivity {
            depth,
            tt_pv,
            cut_node,
            improving,
            correction: self.correction_value(board).abs(),
        };
        // A conservative static fail-high in middlegames. Never skip terminal
        // detection, checks, PV nodes, mate windows, or null verification.
        if self.search.pruning
            && self.pruning_allowed(ply)
            && ply > 0
            && i32::from(depth)
                <= if self.search.modern {
                    self.search.parameters.rfp_depth
                } else {
                    3
                }
            && beta - alpha == 1
            && !(self.search.modern && tt_pv)
            && !in_check
            && !is_mate_score(alpha)
            && !is_mate_score(beta)
            && board.halfmove_clock < 80
            && self.has_pruning_material(board)
            && estimate.is_some_and(|eval| {
                let margin = if self.search.modern {
                    policy.rfp_margin(&self.search.parameters)
                } else {
                    self.search.parameters.rfp_margin * i32::from(depth) + 70
                };
                eval - margin >= beta
            })
        {
            self.stats.reverse_cutoffs += 1;
            return Some(beta);
        }
        if self.can_try_null(board, depth, ply, alpha, beta, estimate)
            && !(self.search.modern
                && tt_pv
                && estimate.is_some_and(|v| v < beta + 80 + policy.correction))
        {
            self.null_probes += 1;
            let passed = board.null_move().expect("guard excludes check");
            let saved_floor = self.repetition_floor;
            self.repetition_floor = self.path.len();
            self.push_child(passed.hash());
            self.pruning_suppressed = !self.search.modern;
            let saved_null = self.null_child;
            self.null_child = Some(ply + 1);
            let reduction = if self.search.modern {
                policy.null_reduction(&self.search.parameters, estimate.unwrap_or(beta) - beta)
            } else {
                self.search.parameters.nmp_base_reduction + depth / 6
            };
            let reduced = (depth - reduction).max(1);
            let saved_prior = self.prior[ply];
            self.prior[ply] = None;
            let probe = self.node(
                &passed,
                reduced,
                ply + 1,
                -beta,
                -beta + 1,
                NodeState { extensions_left: 0 },
            );
            self.prior[ply] = saved_prior;
            self.path.pop();
            self.repetition_floor = saved_floor;
            self.pruning_suppressed = false;
            self.null_child = saved_null;
            let score = -probe?;
            if score >= beta && !is_mate_score(score) {
                if self.search.modern && depth < 10 {
                    self.null_cutoffs += 1;
                    self.pv[ply].clear();
                    return Some(beta);
                }
                // Verify with real moves. This is still selective depth, not
                // a proof against every possible zugzwang. The modern group
                // runs an ordinary search and only bans further null moves
                // near this node; the classic one disables NMP, LMR and TT
                // score reuse in the whole verification.
                let verified = if self.search.modern {
                    let saved_min = self.nmp_min_ply;
                    self.nmp_min_ply = ply + 1 + 3 * reduced as usize / 4;
                    let verified = self.node(board, reduced, ply, beta - 1, beta, state);
                    self.nmp_min_ply = saved_min;
                    verified
                } else {
                    self.pruning_suppressed = true;
                    let verified = self.node(
                        board,
                        (depth - self.search.parameters.nmp_base_reduction).max(1),
                        ply,
                        beta - 1,
                        beta,
                        state,
                    );
                    self.pruning_suppressed = false;
                    verified
                };
                let verified = verified?;
                if verified >= beta {
                    self.null_cutoffs += 1;
                    self.pv[ply].clear();
                    return Some(beta);
                }
                self.pv[ply].clear();
            }
        }
        // A high-margin reduced capture search can establish an expected
        // fail-high cheaply. Never publish it as a full-depth TT result.
        if self.search.modern
            && self.search.pruning
            && self.pruning_allowed(ply)
            && cut_node
            && !tt_pv
            && ply > 0
            && depth >= 5
            && beta - alpha == 1
            && !in_check
            && alpha.abs() < crate::syzygy::TB_WIN_SCORE - 512
            && beta.abs() < crate::syzygy::TB_WIN_SCORE - 512
            && board.halfmove_clock < 80
            && board.occupied().count_ones() > 8
            && self.static_evals[ply].is_some_and(|eval| eval >= beta - 200)
        {
            let threshold = beta + self.search.parameters.probcut_margin
                - self.search.parameters.probcut_improving * i32::from(improving);
            // Respect an adequate, contradictory TT bound rather than doing
            // speculative work that the existing search already refuted.
            let contradicted = probe.entry.is_some_and(|entry| {
                entry.depth >= depth - 3
                    && entry.bound != Bound::Lower
                    && score_from_tt(entry.score, ply) < threshold
            });
            if !contradicted {
                let mut tactical = MovePicker::new(board, None, true, true);
                let see_threshold = (threshold - self.static_evals[ply].unwrap()).max(0);
                let mut tried = 0;
                while let Some((mv, next)) = self.next_move(&mut tactical, board, ply) {
                    if !is_capture(board, mv)
                        || mv.promotion.is_some()
                        || !board.see_ge(mv, see_threshold)
                    {
                        continue;
                    }
                    tried += 1;
                    self.stats.probcut_probes += 1;
                    let old_prior = self.prior[ply];
                    self.prior[ply] = Some(Played::new(board, mv));
                    self.push_child(next.hash());
                    let mut score = self
                        .quiescence(&next, ply + 1, -threshold, -threshold + 1)
                        .map(|v| -v);
                    if score.is_some_and(|v| v >= threshold) {
                        score = self
                            .node_typed(
                                &next,
                                depth - 4,
                                ply + 1,
                                -threshold,
                                -threshold + 1,
                                state,
                                false,
                            )
                            .map(|v| -v);
                    }
                    self.path.pop();
                    self.prior[ply] = old_prior;
                    let score = score?;
                    if score >= threshold
                        && score.abs() < crate::syzygy::TB_WIN_SCORE - MAX_PLY as i32
                    {
                        self.stats.probcut_cutoffs += 1;
                        self.pv[ply].clear();
                        return Some(beta + score - threshold);
                    }
                    if tried == 4 {
                        break;
                    }
                }
            }
        }
        let mut singular_move = None;
        let mut singular_extension = 0;
        if self.search.singular
            && self.search.modern
            && self.pruning_allowed(ply)
            && ply > 0
            && ply < 2 * self.root_depth
            && depth >= 6
            && state.extensions_left > 0
            && !in_check
            && let Some(entry) = probe.entry
            && entry.depth >= requested_depth - 3
            && entry.bound != Bound::Upper
            && let Some((mv, _)) = hash
            && entry.best == Some(mv)
        {
            let score = score_from_tt(entry.score, ply);
            if score.abs() < crate::syzygy::TB_WIN_SCORE - MAX_PLY as i32 {
                let threshold = score
                    - self.search.parameters.singular_depth_margin * i32::from(depth)
                    - policy.correction / 4;
                self.stats.singular_probes += 1;
                let before = self.nodes;
                let alternative = self.verify_excluding(board, (depth - 1) / 2, ply, threshold, mv);
                self.stats.singular_verification_nodes += self.nodes - before;
                let alternative = alternative?;
                if alternative < threshold {
                    singular_move = Some(mv);
                    singular_extension = 1 + i16::from(
                        depth >= 8
                            && !tt_pv
                            && state.extensions_left >= 2
                            && alternative
                                < threshold
                                    - self.search.parameters.singular_double_margin
                                    - 4 * i32::from(depth)
                                    - policy.correction / 2,
                    );
                } else if beta - alpha == 1
                    && alternative >= beta
                    && alternative.abs() < crate::syzygy::TB_WIN_SCORE - MAX_PLY as i32
                {
                    // Multi-cut: even without the table move a reduced search
                    // beats beta, so several moves refute this node.
                    self.stats.singular_multicuts += 1;
                    return Some(alternative);
                } else if score >= beta || cut_node {
                    // The table move is not special and the node is expected
                    // to fail high anyway: spend less on it.
                    singular_move = Some(mv);
                    singular_extension = -2;
                    self.stats.singular_reductions += 1;
                }
            }
        }
        let mut moves = MovePicker::new(board, hash, false, self.search.see_ordering);
        let mut best_score = -INFINITY;
        let mut best_move = None;
        let mut quiets_tried = MoveList::default();
        let mut captures_tried = MoveList::default();
        let mut number = 0;
        let mut quiet_count = 0;
        while let Some((mv, next)) = self.next_move(&mut moves, board, ply) {
            if self.excluded[ply] == Some(mv) || (ply == 0 && !self.root_moves.contains(&mv)) {
                continue;
            }
            let quiet = !is_capture(board, mv) && mv.promotion.is_none();
            quiet_count += usize::from(quiet);
            let history = self.quiet_history(board, mv, ply);
            let base_reduction =
                self.search.reductions[(depth as usize).min(127) * 256 + number.min(255)];
            let expected_reduction = if self.search.lmr && depth >= 3 && number >= 3 {
                policy.lmr(&self.search.parameters, base_reduction, history)
            } else {
                0
            };
            let lmr_depth = (depth - 1 - expected_reduction).max(0);
            if self.search.modern
                && self.search.pruning
                && !self.pruning_suppressed
                && ply > 0
                && number > 0
                && beta - alpha == 1
                && depth <= 8
                && !in_check
                && !is_mate_score(alpha)
                && !is_mate_score(beta)
                && !is_mate_score(best_score)
                && board.halfmove_clock < 80
                && board.occupied().count_ones() > 8
                && quiet
                && !Self::dangerous_pawn(board, mv)
                && !next.in_check(next.side_to_move)
                && !self.search.killers[ply].contains(&Some(mv))
                && !self.is_countermove(board, mv, ply)
            {
                if !tt_pv
                    && lmr_depth <= 4
                    && history <= 0
                    && quiet_count > policy.quiet_limit(&self.search.parameters, lmr_depth)
                {
                    self.stats.lmp_pruned += 1;
                    continue;
                }
                if lmr_depth <= 5
                    && history < 2000
                    && self.static_evals[ply].is_some_and(|value| {
                        value + policy.futility_margin(&self.search.parameters, lmr_depth) <= alpha
                    })
                {
                    self.stats.futility_pruned += 1;
                    continue;
                }
                if !tt_pv
                    && lmr_depth <= 3
                    && history
                        < -self.search.parameters.history_prune * i32::from(lmr_depth + 1)
                            - 8 * policy.correction
                {
                    self.stats.history_pruned += 1;
                    continue;
                }
                if !tt_pv
                    && history < 1000
                    && !board.see_ge(
                        mv,
                        -self.search.parameters.quiet_see * i32::from(lmr_depth + 1).pow(2)
                            - 2 * policy.correction,
                    )
                {
                    self.stats.quiet_see_pruned += 1;
                    continue;
                }
            }
            let next_key = next.hash();
            let extension = if singular_move == Some(mv) {
                singular_extension
            } else {
                0
            };
            self.stats.singular_extensions += u64::from(extension > 0);
            self.stats.singular_double_extensions += u64::from(extension == 2);
            self.stats.extensions += u64::from(extension > 0);
            let child_depth = depth - 1 + extension;
            let next_state = NodeState {
                extensions_left: state.extensions_left - extension.max(0) as u8,
            };
            self.prior[ply] = Some(Played::new(board, mv));
            self.push_child(next_key);
            let child = if number == 0 {
                self.node_typed(
                    &next,
                    child_depth,
                    ply + 1,
                    -beta,
                    -alpha,
                    next_state,
                    beta - alpha == 1 && !cut_node,
                )
                .map(|score| -score)
            } else {
                // Alpha improvements ALWAYS receive a full-depth scout before
                // PVS re-search. The modern group reduces every late move
                // that is not a promotion or an evasion: captures, checks,
                // refutation moves and advanced/passed pawns give back one
                // ply each instead of being exempt. The classic group keeps
                // them, and all pawn moves, at full depth.
                let lmr_ready = self.search.lmr
                    && !self.pruning_suppressed
                    && ply > 0
                    && !is_mate_score(alpha)
                    && !is_mate_score(beta)
                    && depth >= 3
                    && !in_check
                    && mv.promotion.is_none();
                let reduction = if !lmr_ready {
                    0
                } else if self.search.modern {
                    let pv_node = beta - alpha > 1;
                    if number >= if pv_node { 4 } else { 2 } && (!pv_node || depth >= 4) {
                        let capture = is_capture(board, mv);
                        let learned = if capture && self.search.advanced_history {
                            self.search.capture_entry(board, mv)
                        } else {
                            history
                        };
                        let notable = i16::from(capture)
                            + i16::from(next.in_check(next.side_to_move))
                            + i16::from(
                                self.search.killers[ply].contains(&Some(mv))
                                    || self.is_countermove(board, mv, ply),
                            )
                            + i16::from(Self::dangerous_pawn(board, mv));
                        (policy.lmr(&self.search.parameters, base_reduction, learned) - notable)
                            .max(0)
                    } else {
                        0
                    }
                } else if beta - alpha == 1
                    && number >= 3
                    && !is_capture(board, mv)
                    && board
                        .piece_at(mv.from)
                        .is_some_and(|(_, p)| p != Piece::Pawn)
                    && !next.in_check(next.side_to_move)
                    && !self.search.killers[ply].contains(&Some(mv))
                    && !self.is_countermove(board, mv, ply)
                    && history < 4000
                {
                    if self.search.enhancements {
                        let base = self.search.reductions
                            [(depth as usize).min(127) * 256 + number.min(255)];
                        (base - i16::from(improving) - (history / 4000) as i16).clamp(
                            1,
                            (1 + i16::from(depth >= 6) + i16::from(depth >= 9)).min(depth - 2),
                        )
                    } else {
                        1 + i16::from(depth >= 6 && number >= 8)
                    }
                } else {
                    0
                };
                self.stats.reductions += u64::from(reduction > 0);
                let mut scout = self
                    .node_typed(
                        &next,
                        child_depth - reduction,
                        ply + 1,
                        -alpha - 1,
                        -alpha,
                        next_state,
                        true,
                    )
                    .map(|score| -score);
                if reduction > 0 && scout.is_some_and(|score| score > alpha) {
                    self.stats.reduction_researches += 1;
                    scout = self
                        .node_typed(
                            &next,
                            child_depth,
                            ply + 1,
                            -alpha - 1,
                            -alpha,
                            next_state,
                            !cut_node,
                        )
                        .map(|score| -score);
                }
                match scout {
                    Some(score) if score > alpha && score < beta => self
                        .node(&next, child_depth, ply + 1, -beta, -alpha, next_state)
                        .map(|score| -score),
                    other => other,
                }
            };
            self.path.pop();
            let score = child?;
            number += 1;
            if score > best_score {
                best_score = score;
                best_move = Some(mv);
            }
            if score > alpha {
                alpha = score;
                self.update_pv(ply, mv);
            }
            if alpha >= beta {
                if !self.pruning_suppressed {
                    if !is_capture(board, mv)
                        && mv.promotion.is_none()
                        && self.search.killers[ply][0] != Some(mv)
                    {
                        self.search.killers[ply][1] = self.search.killers[ply][0];
                        self.search.killers[ply][0] = Some(mv);
                    }
                    if self.search.enhancements {
                        self.reward_continuation(board, mv, depth, &quiets_tried, ply);
                    }
                    self.search
                        .reward_cutoff(board, mv, depth, &quiets_tried, &captures_tried);
                    if self.search.context_history.is_some()
                        && !is_capture(board, mv)
                        && mv.promotion.is_none()
                    {
                        let attacks = self.threat_bits(board, ply);
                        let bonus = (i32::from(depth).pow(2) * 8).min(1024);
                        if let Some(h) = &mut self.search.context_history {
                            h.reward(board, mv, attacks, bonus);
                            for &failed in &quiets_tried {
                                h.reward(board, failed, attacks, -bonus / 2);
                            }
                        }
                    }
                }
                break;
            }
            if self.search.advanced_history
                || self.search.enhancements
                || self.search.context_history.is_some()
            {
                if is_capture(board, mv) {
                    captures_tried.push(mv);
                } else if mv.promotion.is_none() {
                    quiets_tried.push(mv);
                }
            }
        }
        let bound = if best_score <= original_alpha {
            Bound::Upper
        } else if best_score >= beta {
            Bound::Lower
        } else {
            Bound::Exact
        };
        // A root restricted by searchmoves does not describe the whole position.
        if self.tt_writes_allowed(ply)
            && !(ply == 0 && (self.limits.searchmoves.is_some() || self.search.multi_pv > 1))
        {
            self.stats.tt_replacements += u64::from(self.search.table.write(Entry {
                key,
                depth: stored_depth,
                score: score_to_tt(best_score, ply),
                best: best_move,
                bound,
                generation: self.search.generation,
                valid: true,
                pv: tt_pv,
            }));
        }
        if self.search.modern
            && self.pruning_allowed(ply)
            && !in_check
            && !(ply == 0 && (self.limits.searchmoves.is_some() || self.search.multi_pv > 1))
            && !is_mate_score(best_score)
            && board.halfmove_clock < 80
            && board.occupied().count_ones() > 8
            && best_move.is_some_and(|mv| !is_capture(board, mv) && mv.promotion.is_none())
            && self.static_evals[ply].is_some_and(|value| {
                bound == Bound::Exact
                    || (bound == Bound::Lower && best_score > value)
                    || (bound == Bound::Upper && best_score < value)
            })
        {
            let raw = self.raw_evaluate(board, ply);
            let target = ((best_score - raw) * 64).clamp(-8192, 8192);
            let weight = (i32::from(depth) + 1).clamp(1, 16);
            let entry = &mut self.search.correction[Self::correction_index(board)];
            *entry = ((i32::from(*entry) * (256 - weight) + target * weight) / 256) as i16;
            if let Some(h) = &mut self.search.context_history {
                h.learn_correction(board, target, weight);
            }
            self.stats.correction_updates += 1;
        }
        Some(best_score.max(floor))
    }

    /// Same-position excluded-move search. The excluded node neither reads nor
    /// writes TT scores and takes no whole-node shortcut; its move loop and all
    /// descendants search, prune and learn like any other node. Restore state
    /// on cancel.
    fn verify_excluding(
        &mut self,
        board: &Board,
        depth: i16,
        ply: usize,
        beta: i32,
        mv: Move,
    ) -> Option<i32> {
        let old_excluded = self.excluded[ply];
        let old_suppressed = self.pruning_suppressed;
        let old_prior = self.prior[ply];
        let old_eval = self.static_evals[ply];
        let old_pv = self.pv[ply].clone();
        self.excluded[ply] = Some(mv);
        self.pruning_suppressed = old_suppressed || !self.search.modern;
        let score = self.node(
            board,
            depth,
            ply,
            beta - 1,
            beta,
            NodeState { extensions_left: 0 },
        );
        self.excluded[ply] = old_excluded;
        self.pruning_suppressed = old_suppressed;
        self.prior[ply] = old_prior;
        self.static_evals[ply] = old_eval;
        self.pv[ply] = old_pv;
        score
    }

    /// `value` replaced by a usable stored score that bounds it from the
    /// correct side: a lower bound above it or an upper bound below it.
    /// Decisive scores and nodes that may not read TT scores keep `value`.
    fn tt_refined(&self, board: &Board, ply: usize, entry: Option<Entry>, value: i32) -> i32 {
        let Some(entry) = entry.filter(|_| self.tt_scores_allowed(board, ply)) else {
            return value;
        };
        let score = score_from_tt(entry.score, ply);
        let usable = score.abs() < crate::syzygy::TB_WIN_SCORE - MAX_PLY as i32
            && match entry.bound {
                Bound::Exact => true,
                Bound::Lower => score > value,
                Bound::Upper => score < value,
            };
        if usable { score } else { value }
    }

    #[allow(clippy::too_many_arguments)]
    fn can_try_null(
        &mut self,
        board: &Board,
        depth: i16,
        ply: usize,
        alpha: i32,
        beta: i32,
        estimate: Option<i32>,
    ) -> bool {
        if !self.search.null_pruning
            || !self.pruning_allowed(ply)
            || self.null_child == Some(ply)
            || ply < self.nmp_min_ply
            || ply == 0
            || depth < 4
            || beta - alpha != 1
            || is_mate_score(alpha)
            || is_mate_score(beta)
            || board.halfmove_clock >= 80
            || board.in_check(board.side_to_move)
            || board.bitboard(board.side_to_move, Piece::Pawn) == 0
        {
            return false;
        }
        let margin = if self.search.modern { 0 } else { 50 };
        self.has_pruning_material(board)
            && estimate.unwrap_or_else(|| self.evaluate(board, ply)) >= beta + margin
    }

    fn has_pruning_material(&self, board: &Board) -> bool {
        if board.bitboard(board.side_to_move, Piece::Pawn) == 0 {
            return false;
        }
        let mut material = 0;
        let mut pieces = 0;
        for piece in [Piece::Knight, Piece::Bishop, Piece::Rook, Piece::Queen] {
            let count = board.bitboard(board.side_to_move, piece).count_ones() as i32;
            pieces += count;
            material += count * ORDER_VALUES[piece.index()];
        }
        pieces >= 2 && material >= 950
    }

    fn quiescence(&mut self, board: &Board, ply: usize, mut alpha: i32, beta: i32) -> Option<i32> {
        self.visit(ply)?;
        self.enter_evaluation(board, ply);
        self.stats.qnodes += 1;
        let key = board.hash();
        let in_check = board.in_check(board.side_to_move);
        if self.is_draw(board, key, ply) {
            // Checkmate takes precedence over a draw claim at the boundary.
            return Some(if in_check && !board.has_legal_move() {
                -MATE_SCORE + ply as i32
            } else {
                0
            });
        }
        // Quiet moves are not searched here, so a move back into an earlier
        // position is known only from this check; see `node_typed`.
        let floor = if alpha < 0 && self.upcoming_repetition(board, key, ply) {
            if beta <= 0 {
                return Some(0);
            }
            alpha = 0;
            0
        } else {
            -INFINITY
        };
        // Terminal positions return before any store, so a stored bound always
        // belongs to a position with a legal move. Probe before that check.
        self.stats.q_tt_probes += 1;
        let probe = self.search.table.probe(key);
        if let Some(entry) = probe.entry
            && self.tt_scores_allowed(board, ply)
        {
            let score = score_from_tt(entry.score, ply);
            if entry.bound == Bound::Exact
                || (entry.bound == Bound::Lower && score >= beta)
                || (entry.bound == Bound::Upper && score <= alpha)
            {
                self.stats.q_tt_cutoffs += 1;
                return Some(score.max(floor));
            }
        }
        // Check evasions remain complete. Outside check, generate tactics only;
        // if none exist, distinguish a quiet position from stalemate exactly.
        if !board.has_legal_move() {
            return Some(if in_check {
                -MATE_SCORE + ply as i32
            } else {
                0
            });
        }
        if ply >= MAX_PLY - 1 {
            return Some(self.evaluate(board, ply).max(floor));
        }
        let stand_pat = if in_check {
            -INFINITY
        } else {
            self.evaluate(board, ply)
        };
        // Delta pruning below keeps the static value; the stand-pat bound
        // itself uses a stored score that bounds it from the correct side.
        let mut best_score = if in_check {
            stand_pat
        } else {
            self.tt_refined(board, ply, probe.entry, stand_pat)
        };
        let mut best_move = None;
        if !in_check {
            if best_score >= beta {
                self.store_quiescence(key, ply, best_score, None, Bound::Lower);
                return Some(best_score);
            }
            alpha = alpha.max(best_score);
        }
        // Outside check only a tactical hash move belongs to this search.
        let hash = probe
            .entry
            .and_then(|entry| entry.best)
            .filter(|&mv| in_check || mv.promotion.is_some() || is_capture(board, mv))
            .and_then(|mv| board.hash_child(mv).map(|child| (mv, child)));
        let mut moves = MovePicker::new(board, hash, !in_check, self.search.see_ordering);
        while let Some((mv, next)) = self.next_move(&mut moves, board, ply) {
            if self.search.pruning
                && !self.pruning_suppressed
                && !in_check
                && mv.promotion.is_none()
                && !is_mate_score(alpha)
                && !is_mate_score(beta)
                && board.halfmove_clock < 80
                && board.occupied().count_ones() > 6
                && !next.in_check(next.side_to_move)
                && !(board
                    .piece_at(mv.from)
                    .is_some_and(|(_, p)| p == Piece::Pawn)
                    && if board.side_to_move == crate::board::Color::White {
                        mv.to / 8 >= 5
                    } else {
                        mv.to / 8 <= 2
                    })
            {
                let gain = board
                    .piece_at(mv.to)
                    .map_or(100, |(_, p)| ORDER_VALUES[p.index()]);
                if stand_pat + gain + self.search.parameters.qsearch_delta < alpha
                    || !board.see_ge(mv, -self.search.parameters.qsearch_see)
                {
                    self.stats.q_pruned += 1;
                    continue;
                }
            }
            self.prior[ply] = Some(Played::new(board, mv));
            self.push_child(next.hash());
            let score = self
                .quiescence(&next, ply + 1, -beta, -alpha)
                .map(|score| -score);
            self.path.pop();
            let score = score?;
            if score > best_score {
                best_score = score;
                best_move = Some(mv);
            }
            if score > alpha {
                alpha = score;
                self.update_pv(ply, mv);
            }
            if alpha >= beta {
                break;
            }
        }
        // Pruned tactics make a non-failing-high result an upper bound only.
        let bound = if best_score >= beta {
            Bound::Lower
        } else {
            Bound::Upper
        };
        self.store_quiescence(key, ply, best_score, best_move, bound);
        Some(best_score.max(floor))
    }

    fn store_quiescence(
        &mut self,
        key: u64,
        ply: usize,
        score: i32,
        best: Option<Move>,
        bound: Bound,
    ) {
        if self.tt_writes_allowed(ply) {
            self.search.table.write(Entry {
                key,
                depth: 0,
                score: score_to_tt(score, ply),
                best,
                bound,
                generation: self.search.generation,
                valid: true,
                pv: false,
            });
        }
    }

    fn update_pv(&mut self, ply: usize, mv: Move) {
        let (ancestors, descendants) = self.pv.split_at_mut(ply + 1);
        let line = &mut ancestors[ply];
        line.clear();
        line.push(mv);
        line.extend_from_slice(&descendants[0]);
    }

    fn next_move(
        &self,
        picker: &mut MovePicker,
        board: &Board,
        ply: usize,
    ) -> Option<(Move, Board)> {
        picker.next(
            |mv| self.move_priority(board, mv, None, ply),
            |mv| {
                if self.search.advanced_history && is_capture(board, mv) {
                    self.search.capture_entry(board, mv) / 4
                } else {
                    0
                }
            },
        )
    }

    fn move_priority(&self, board: &Board, mv: Move, hash_move: Option<Move>, ply: usize) -> i32 {
        if hash_move == Some(mv) {
            return 2_000_000;
        }
        let promotion = mv.promotion.map_or(0, |piece| ORDER_VALUES[piece.index()]);
        if is_capture(board, mv) {
            let victim = board
                .piece_at(mv.to)
                .map_or(Piece::Pawn, |(_, piece)| piece);
            let attacker = board
                .piece_at(mv.from)
                .map_or(Piece::Pawn, |(_, piece)| piece);
            return 1_000_000 + 16 * ORDER_VALUES[victim.index()] - ORDER_VALUES[attacker.index()]
                + promotion;
        }
        if promotion != 0 {
            return 900_000 + promotion;
        }
        if self.search.killers[ply][0] == Some(mv) {
            return 800_000;
        }
        if self.search.killers[ply][1] == Some(mv) {
            return 700_000;
        }
        if self.is_countermove(board, mv, ply) {
            return 650_000;
        }
        let jitter = if ply == 0 && self.search.worker_id != 0 {
            (context_component(
                u64::from(mv.from) * 64 + u64::from(mv.to) + (self.search.worker_id as u64) * 4096,
            ) % 128) as i32
        } else {
            0
        };
        self.quiet_history(board, mv, ply) + jitter
    }
}

fn context_component(mut key: u64) -> u64 {
    key ^= key >> 30;
    key = key.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    key ^= key >> 27;
    key = key.wrapping_mul(0x94d0_49bb_1331_11eb);
    key ^ (key >> 31)
}

fn soft_budget(base: Duration, stable: u32, score_drop: i32, forced: bool) -> Duration {
    if forced {
        base / 4
    } else if score_drop > 70 {
        base.saturating_mul(2)
    } else if stable == 0 {
        base.saturating_mul(3) / 2
    } else if stable >= 3 {
        base.saturating_mul(3) / 4
    } else {
        base
    }
}

fn score_to_tt(score: i32, ply: usize) -> i32 {
    if score >= crate::syzygy::TB_WIN_SCORE - MAX_PLY as i32 {
        score + ply as i32
    } else if score <= -crate::syzygy::TB_WIN_SCORE + MAX_PLY as i32 {
        score - ply as i32
    } else {
        score
    }
}

fn score_from_tt(score: i32, ply: usize) -> i32 {
    if score >= crate::syzygy::TB_WIN_SCORE - MAX_PLY as i32 {
        score - ply as i32
    } else if score <= -crate::syzygy::TB_WIN_SCORE + MAX_PLY as i32 {
        score + ply as i32
    } else {
        score
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    // These regressions explicitly retain the pre-modern control configuration.
    // Production defaults are exercised by integration/tactics and modern tests.
    fn classic_search(hash_mb: usize) -> Search {
        let mut search = Search::new(hash_mb);
        search.set_modern_search(false);
        search.set_null_pruning(false);
        search
    }

    #[test]
    fn iir_records_only_the_depth_actually_searched() {
        let board = Board::startpos();
        for pv in [false, true] {
            let mut search = classic_search(1);
            search.set_modern_search(true);
            let limits = Limits::default();
            let mut ctx = null_context(&mut search, &limits, board);
            ctx.search.set_null_pruning(false);
            ctx.node(
                &board,
                5,
                1,
                if pv { -INFINITY } else { 999 },
                if pv { INFINITY } else { 1000 },
                NodeState { extensions_left: 0 },
            )
            .unwrap();
            if !pv {
                assert!(ctx.stats.iir > 0);
            }
            let entry = ctx.search.table.probe(board.hash()).entry.unwrap();
            assert_eq!(
                entry.depth,
                if pv { 5 } else { 4 },
                "IIR must not publish an unsearched extra ply"
            );
            assert_eq!(entry.pv, pv);
        }
    }

    #[test]
    fn correction_does_not_contaminate_raw_eval_cache_and_clears_on_toggle() {
        let board = Board::startpos();
        let raw = evaluate(&board);
        let mut search = classic_search(1);
        search.set_modern_search(true);
        let limits = Limits::default();
        let mut ctx = null_context(&mut search, &limits, board);
        let index = Context::correction_index(&board);
        ctx.search.correction[index] = 640;
        assert_eq!(ctx.evaluate(&board, 0), raw + 10);
        ctx.search.correction[index] = -1280;
        assert_eq!(ctx.evaluate(&board, 0), raw - 20);
        let slot = board.hash() as usize & (ctx.search.eval_cache.len() - 1);
        assert_eq!(ctx.search.eval_cache[slot].score, raw);
        ctx.search.set_modern_search(false);
        assert_eq!(ctx.evaluate(&board, 0), raw);
        assert!(ctx.search.correction.iter().all(|&v| v == 0));
    }

    #[test]
    fn context_correction_preserves_raw_cache_and_toggle_clears_learning_and_workers() {
        let board = Board::startpos();
        let raw = evaluate(&board);
        let mut search = Search::new(1);
        search.set_context_histories(true);
        let limits = Limits::default();
        let mut ctx = null_context(&mut search, &limits, board);
        let index = Context::correction_index(&board);
        ctx.search.correction[index] = 640;
        ctx.search
            .context_history
            .as_mut()
            .unwrap()
            .learn_correction(&board, 640, 256);
        assert_eq!(ctx.evaluate(&board, 0), raw + 10);
        let slot = board.hash() as usize & (ctx.search.eval_cache.len() - 1);
        assert_eq!(ctx.search.eval_cache[slot].score, raw);
        let mv = board.parse_uci_move("e2e4").unwrap();
        let attacks = ctx.threat_bits(&board, 0);
        ctx.search
            .context_history
            .as_mut()
            .unwrap()
            .reward(&board, mv, attacks, 1000);
        assert!(ctx.quiet_history(&board, mv, 0) > 0);
        ctx.pruning_suppressed = true;
        assert_eq!(ctx.quiet_history(&board, mv, 0), 0);
        ctx.pruning_suppressed = false;
        ctx.search.set_context_histories(false);
        assert!(ctx.search.context_history.is_none());
        assert!(ctx.search.eval_cache.iter().all(|v| !v.valid));
        ctx.search.set_context_histories(true);
        assert_eq!(ctx.quiet_history(&board, mv, 0), 0);
        assert_eq!(ctx.evaluate(&board, 0), raw);
    }

    #[test]
    fn modern_null_cancellation_restores_all_context_and_cannot_publish_scores() {
        let board = Board::startpos();
        let mut search = classic_search(1);
        search.set_modern_search(true);
        let limits = Limits {
            nodes: Some(2),
            ..Limits::default()
        };
        let mut ctx = null_context(&mut search, &limits, board);
        assert!(
            ctx.node(&board, 6, 1, -101, -100, NodeState { extensions_left: 0 })
                .is_none()
        );
        assert!(ctx.null_probes > 0);
        assert!(ctx.null_child.is_none());
        assert!(!ctx.pruning_suppressed);
        assert_eq!(ctx.repetition_floor, 0);
        assert_eq!(ctx.path, vec![board.hash()]);
        assert!(ctx.search.table.iter().all(|e| !e.valid));
        assert!(ctx.search.correction.iter().all(|&v| v == 0));
    }

    #[test]
    fn signed_history_remains_bounded_and_recovers_from_saturation() {
        let mut entry = 0;
        for _ in 0..10_000 {
            update_history(&mut entry, 2048);
            assert!((-HISTORY_MAX..=HISTORY_MAX).contains(&entry));
        }
        assert!(entry > 15_000);
        for _ in 0..100 {
            update_history(&mut entry, -2048);
        }
        assert!(entry < -15_000);
        update_history(&mut entry, i32::MAX);
        assert_eq!(entry, HISTORY_MAX);
        update_history(&mut entry, i32::MIN);
        assert_eq!(entry, -HISTORY_MAX);
    }

    #[test]
    fn cutoff_history_rewards_winner_and_only_penalizes_tried_alternatives() {
        let board = Board::from_fen("4k3/8/4p3/3p3p/8/8/8/3QK3 w - - 0 1").unwrap();
        let winner = board.parse_uci_move("d1e2").unwrap();
        let failed = board.parse_uci_move("d1c2").unwrap();
        let untouched = board.parse_uci_move("d1a4").unwrap();
        let capture = board.parse_uci_move("d1d5").unwrap();
        let winning_capture = board.parse_uci_move("d1h5").unwrap();
        let mut search = classic_search(1);
        search.set_advanced_history(true);
        search.history[0][untouched.from as usize][untouched.to as usize] = 777;
        search.reward_cutoff(&board, winner, 4, &[failed], &[capture]);
        assert!(search.history[0][winner.from as usize][winner.to as usize] > 0);
        assert!(search.history[0][failed.from as usize][failed.to as usize] < 0);
        assert_eq!(
            search.history[0][untouched.from as usize][untouched.to as usize],
            777
        );
        assert!(search.capture_entry(&board, capture) < 0);
        let quiet_before = search.history[0][failed.from as usize][failed.to as usize];
        search.reward_cutoff(&board, winning_capture, 4, &[failed], &[capture]);
        assert!(search.capture_entry(&board, winning_capture) > 0);
        assert_eq!(
            search.history[0][failed.from as usize][failed.to as usize],
            quiet_before
        );
        search.clear();
        assert_eq!(search.capture_entry(&board, capture), 0);
        assert_eq!(
            search.history[0][failed.from as usize][failed.to as usize],
            0
        );
    }

    #[test]
    fn history_changes_order_but_preserves_unreduced_search_scores() {
        for (_, fen) in crate::bench::POSITIONS {
            let board = Board::from_fen(fen).unwrap();
            let mut old = classic_search(1);
            old.set_advanced_history(false);
            old.set_lmr(false);
            old.set_pruning(false);
            let mut new = classic_search(1);
            new.set_advanced_history(true);
            new.set_lmr(false);
            new.set_pruning(false);
            let limits = Limits {
                depth: Some(3),
                ..Limits::default()
            };
            let expected = old.search(
                board,
                &[],
                limits.clone(),
                Arc::new(AtomicBool::new(false)),
                |_| {},
            );
            let actual = new.search(board, &[], limits, Arc::new(AtomicBool::new(false)), |_| {});
            assert_eq!(actual.score, expected.score, "{fen}");
        }
    }

    fn search_fen(fen: &str, depth: u8) -> (Board, SearchResult) {
        let board = Board::from_fen(fen).unwrap();
        let result = classic_search(1).search(
            board,
            &[board.hash()],
            Limits {
                depth: Some(depth),
                ..Limits::default()
            },
            Arc::new(AtomicBool::new(false)),
            |_| {},
        );
        (board, result)
    }

    fn quiescence_fen(fen: &str) -> (i32, u64, Vec<Move>) {
        let board = Board::from_fen(fen).unwrap();
        let mut search = classic_search(1);
        let limits = Limits::default();
        let mut context = Context {
            nnue: None,
            pruning_suppressed: false,
            null_child: None,
            nmp_min_ply: 0,
            root_depth: MAX_PLY,
            repetition_floor: 0,
            null_probes: 0,
            null_cutoffs: 0,
            stats: SearchStats::default(),
            search: &mut search,
            limits: &limits,
            stop: Arc::new(AtomicBool::new(false)),
            start: Instant::now(),
            deadline: None,
            nodes: 0,
            pending_nodes: 0,
            path: vec![board.hash()],
            root_moves: board.legal_moves(),
            pv: (0..MAX_PLY).map(|_| PvLine::default()).collect(),
            prior: [None; MAX_PLY],
            excluded: [None; MAX_PLY],
            static_evals: [None; MAX_PLY],
            threat_cache: std::array::from_fn(|_| std::cell::Cell::new(None)),
        };
        let score = context.quiescence(&board, 0, -INFINITY, INFINITY).unwrap();
        (score, context.nodes, context.pv[0].to_vec())
    }

    pub(super) fn null_context<'a>(
        search: &'a mut Search,
        limits: &'a Limits,
        board: Board,
    ) -> Context<'a> {
        search.set_null_pruning(true);
        Context {
            nnue: None,
            search,
            null_child: None,
            nmp_min_ply: 0,
            root_depth: MAX_PLY,
            limits,
            stop: Arc::new(AtomicBool::new(false)),
            start: Instant::now(),
            deadline: None,
            nodes: 0,
            pending_nodes: 0,
            path: vec![board.hash()],
            root_moves: board.legal_moves(),
            pv: (0..MAX_PLY).map(|_| PvLine::default()).collect(),
            prior: [None; MAX_PLY],
            excluded: [None; MAX_PLY],
            static_evals: [None; MAX_PLY],
            threat_cache: std::array::from_fn(|_| std::cell::Cell::new(None)),
            pruning_suppressed: false,
            repetition_floor: 0,
            null_probes: 0,
            null_cutoffs: 0,
            stats: SearchStats::default(),
        }
    }

    #[test]
    fn excluded_verification_restores_state_and_never_publishes_its_own_node() {
        let board = Board::startpos();
        for budget in [Some(1), None] {
            let mut search = Search::new(1);
            let limits = Limits {
                nodes: budget,
                ..Limits::default()
            };
            let mut ctx = null_context(&mut search, &limits, board);
            let mv = board.parse_uci_move("e2e4").unwrap();
            ctx.pv[1].push(mv);
            ctx.prior[1] = Some(Played::new(&board, mv));
            ctx.static_evals[1] = Some(123);
            let score = ctx.verify_excluding(&board, 3, 1, 10, mv);
            assert_eq!(score.is_none(), budget.is_some());
            assert_eq!(ctx.excluded[1], None);
            assert!(!ctx.pruning_suppressed);
            assert_eq!(ctx.prior[1], Some(Played::new(&board, mv)));
            assert_eq!(ctx.static_evals[1], Some(123));
            assert_eq!(ctx.pv[1].as_ref(), &[mv]);
            assert_eq!(ctx.path, vec![board.hash()]);
            // The excluded node itself never publishes a score or learns a
            // correction; its descendants are ordinary nodes and may.
            assert!(
                ctx.search
                    .table
                    .iter()
                    .all(|e| !e.valid || e.key != board.hash())
            );
            let index = Context::correction_index(&board);
            assert_eq!(ctx.search.correction[index], 0);
            assert!(ctx.null_child.is_none());
            assert_eq!(ctx.nmp_min_ply, 0);
        }
    }

    #[test]
    fn modern_null_ban_covers_only_the_null_child_excluded_node_and_verification() {
        let board = Board::startpos();
        let mut search = Search::new(1);
        let limits = Limits::default();
        let mut ctx = null_context(&mut search, &limits, board);
        assert!(ctx.can_try_null(&board, 6, 2, -101, -100, None));
        ctx.null_child = Some(2);
        assert!(!ctx.can_try_null(&board, 6, 2, -101, -100, None));
        assert!(
            ctx.can_try_null(&board, 6, 3, -101, -100, None),
            "only the node reached by the null move may not pass again"
        );
        ctx.null_child = None;
        ctx.excluded[2] = board.parse_uci_move("e2e4").ok();
        assert!(!ctx.can_try_null(&board, 6, 2, -101, -100, None));
        assert!(ctx.can_try_null(&board, 6, 3, -101, -100, None));
        ctx.excluded[2] = None;
        ctx.nmp_min_ply = 4;
        assert!(!ctx.can_try_null(&board, 6, 3, -101, -100, None));
        assert!(ctx.can_try_null(&board, 6, 4, -101, -100, None));
    }

    #[test]
    fn modern_null_subtree_passes_again_and_learns_history() {
        let board = Board::startpos();
        let mut search = Search::new(1);
        let limits = Limits::default();
        let mut ctx = null_context(&mut search, &limits, board);
        assert!(ctx.negamax(&board, 12, 1, -101, -100).is_some());
        assert!(ctx.null_probes > 1, "null moves recur below a null move");
        assert!(ctx.null_child.is_none());
        assert_eq!(ctx.repetition_floor, 0);
        assert_eq!(ctx.path, vec![board.hash()]);
        assert!(
            ctx.search
                .history
                .iter()
                .flatten()
                .flatten()
                .any(|&v| v != 0)
        );
    }

    #[test]
    fn several_refutations_cut_without_searching_the_table_move() {
        // Both Qxd5 and Bxd5 win the queen: the table move is not singular
        // and the alternative alone already beats beta.
        let board = Board::from_fen("4k3/8/8/3q4/8/8/6B1/3QK3 w - - 0 1").unwrap();
        let mv = board.parse_uci_move("d1d5").unwrap();
        let mut search = Search::new(1);
        let limits = Limits::default();
        let mut ctx = null_context(&mut search, &limits, board);
        ctx.search.table.write(Entry {
            key: board.hash(),
            depth: 3,
            score: score_to_tt(500, 1),
            best: Some(mv),
            bound: Bound::Lower,
            generation: 0,
            valid: true,
            pv: false,
        });
        let score = ctx
            .node_typed(
                &board,
                6,
                1,
                299,
                300,
                NodeState { extensions_left: 2 },
                true,
            )
            .unwrap();
        assert!(score >= 300);
        assert_eq!(ctx.stats.singular_probes, 1);
        assert_eq!(ctx.stats.singular_multicuts, 1);
        assert_eq!(ctx.stats.singular_extensions, 0);
        assert_eq!(ctx.excluded[1], None);
        // The cut is not a search of this node and is never stored as one.
        assert_eq!(ctx.search.table.probe(board.hash()).entry.unwrap().depth, 3);
    }

    #[test]
    fn ordinary_table_move_at_an_expected_cut_node_is_searched_shallower() {
        let board = Board::startpos();
        let mv = board.parse_uci_move("e2e4").unwrap();
        for cut_node in [false, true] {
            let mut search = Search::new(1);
            let limits = Limits::default();
            let mut ctx = null_context(&mut search, &limits, board);
            ctx.search.table.write(Entry {
                key: board.hash(),
                depth: 3,
                score: 0,
                best: Some(mv),
                bound: Bound::Lower,
                generation: 0,
                valid: true,
                pv: false,
            });
            let state = NodeState { extensions_left: 2 };
            ctx.node_typed(&board, 6, 1, 299, 300, state, cut_node)
                .unwrap();
            assert_eq!(ctx.stats.singular_probes, 1);
            assert_eq!(ctx.stats.singular_extensions, 0);
            assert_eq!(ctx.stats.singular_multicuts, 0);
            assert_eq!(ctx.stats.singular_reductions, u64::from(cut_node));
        }
    }

    #[test]
    fn extensions_stop_at_twice_the_iteration_depth() {
        let board = Board::from_fen("4k3/8/8/3q4/8/8/8/3QK3 w - - 0 1").unwrap();
        let mv = board.parse_uci_move("d1d5").unwrap();
        for (root_depth, extends) in [(1, false), (MAX_PLY, true)] {
            let mut search = Search::new(1);
            search.set_null_pruning(false);
            search.set_pruning(false);
            let limits = Limits::default();
            let mut ctx = null_context(&mut search, &limits, board);
            ctx.search.set_null_pruning(false);
            ctx.root_depth = root_depth;
            ctx.search.table.write(Entry {
                key: board.hash(),
                depth: 3,
                score: score_to_tt(500, 2),
                best: Some(mv),
                bound: Bound::Lower,
                generation: 0,
                valid: true,
                pv: false,
            });
            let state = NodeState { extensions_left: 2 };
            ctx.node(&board, 6, 2, -INFINITY, INFINITY, state).unwrap();
            assert_eq!(ctx.stats.singular_probes > 0, extends);
            assert_eq!(ctx.stats.extensions > 0, extends);
        }
    }

    #[test]
    fn singular_extends_only_a_legal_tt_move_with_remaining_budget() {
        // Qxd5 is the only move that wins the hanging queen. An intentionally
        // shallow lower bound is eligible for verification, not a TT cutoff.
        let board = Board::from_fen("4k3/8/8/3q4/8/8/8/3QK3 w - - 0 1").unwrap();
        let mv = board.parse_uci_move("d1d5").unwrap();
        for budget in [0, 1, 2] {
            let mut search = Search::new(1);
            search.set_singular_extensions(true);
            search.set_null_pruning(false);
            search.set_pruning(false);
            let limits = Limits::default();
            let mut ctx = null_context(&mut search, &limits, board);
            ctx.search.set_null_pruning(false);
            ctx.search.table.write(Entry {
                key: board.hash(),
                depth: 3,
                score: score_to_tt(500, 1),
                best: Some(mv),
                bound: Bound::Lower,
                generation: 0,
                valid: true,
                pv: false,
            });
            ctx.node(
                &board,
                6,
                1,
                -INFINITY,
                INFINITY,
                NodeState {
                    extensions_left: budget,
                },
            )
            .unwrap();
            assert_eq!(ctx.stats.singular_probes > 0, budget > 0);
            assert_eq!(ctx.stats.singular_extensions > 0, budget > 0);
            assert!(ctx.stats.max_main_ply <= 6 + usize::from(budget));
            assert_eq!(ctx.excluded[1], None);
            assert_eq!(ctx.pv[1].first(), Some(&mv));
        }
    }

    #[test]
    fn singular_never_uses_upper_bounds_decisive_scores_or_foreign_moves() {
        let board = Board::from_fen("4k3/8/8/3q4/8/8/8/3QK3 w - - 0 1").unwrap();
        let mv = board.parse_uci_move("d1d5").unwrap();
        for case in 0..3 {
            let mut search = Search::new(1);
            search.set_singular_extensions(true);
            search.set_pruning(false);
            let limits = Limits::default();
            let mut ctx = null_context(&mut search, &limits, board);
            ctx.search.set_null_pruning(false);
            let mut entry = Entry {
                key: board.hash(),
                depth: 3,
                score: 500,
                best: Some(mv),
                bound: Bound::Lower,
                generation: 0,
                valid: true,
                pv: false,
            };
            match case {
                0 => entry.bound = Bound::Upper,
                1 => entry.score = crate::syzygy::TB_WIN_SCORE,
                _ => entry.best = Board::startpos().parse_uci_move("e2e4").ok(),
            }
            ctx.search.table.write(entry);
            ctx.node(
                &board,
                6,
                1,
                -INFINITY,
                INFINITY,
                NodeState { extensions_left: 2 },
            )
            .unwrap();
            assert_eq!(ctx.stats.singular_probes, 0, "case {case}");
        }
    }

    #[test]
    fn null_guards_exclude_check_sparse_material_clocks_and_mate_windows() {
        let mut search = classic_search(1);
        let limits = Limits::default();
        let mut board = Board::startpos();
        let mut ctx = null_context(&mut search, &limits, board);
        assert!(ctx.can_try_null(&board, 6, 1, -101, -100, None));
        assert!(!ctx.can_try_null(&board, 6, 0, -101, -100, None));
        assert!(!ctx.can_try_null(&board, 3, 1, -101, -100, None));
        assert!(!ctx.can_try_null(&board, 6, 1, -200, 100, None));
        assert!(!ctx.can_try_null(&board, 6, 1, 100, 101, None));
        assert!(!ctx.can_try_null(&board, 6, 1, -MATE_SCORE, -MATE_SCORE + 1, None));
        board.halfmove_clock = 80;
        assert!(!ctx.can_try_null(&board, 6, 1, -101, -100, None));
        ctx.pruning_suppressed = true;
        assert!(!ctx.can_try_null(&Board::startpos(), 6, 1, -101, -100, None));
        ctx.pruning_suppressed = false;
        for fen in [
            "4r1k1/8/8/8/8/8/PP6/R2QK2R w KQ - 0 1",
            "8/8/8/8/2k5/8/2P5/2K5 w - - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        ] {
            let board = Board::from_fen(fen).unwrap();
            assert!(!ctx.can_try_null(&board, 6, 1, -1001, -1000, None), "{fen}");
        }
    }

    #[test]
    fn static_cache_is_separate_from_draw_history_and_side() {
        let mut board = Board::startpos();
        let mut search = classic_search(1);
        let limits = Limits::default();
        let mut ctx = null_context(&mut search, &limits, board);
        assert_eq!(ctx.evaluate(&board, 0), evaluate(&board));
        board.halfmove_clock = 99;
        assert_eq!(ctx.evaluate(&board, 0), evaluate(&board));
        assert_eq!(ctx.stats.eval_hits, 1);
        board.side_to_move = board.side_to_move.other();
        assert_eq!(ctx.evaluate(&board, 0), evaluate(&board));
        assert_eq!(ctx.stats.eval_hits, 1, "side is part of the cache key");
        ctx.search.clear();
        ctx.evaluate(&board, 0);
        assert_eq!(ctx.stats.eval_hits, 1);
    }

    #[test]
    fn continuation_and_countermove_depend_on_previous_move_and_only_tried_quiets() {
        let start = Board::startpos();
        let played = start.parse_uci_move("e2e4").unwrap();
        let board = start.make_move(played);
        let winner = board.parse_uci_move("e7e5").unwrap();
        let failed = board.parse_uci_move("d7d5").unwrap();
        let untried = board.parse_uci_move("c7c5").unwrap();
        let mut search = classic_search(1);
        let limits = Limits::default();
        let mut ctx = null_context(&mut search, &limits, board);
        ctx.prior[0] = Some(Played::new(&start, played));
        ctx.reward_continuation(&board, winner, 6, &[failed], 1);
        assert!(ctx.quiet_history(&board, winner, 1) > 0);
        assert!(ctx.quiet_history(&board, failed, 1) < 0);
        assert_eq!(ctx.quiet_history(&board, untried, 1), 0);
        assert_eq!(ctx.move_priority(&board, winner, None, 1), 650_000);
        ctx.prior[0] = Some(Played {
            piece: Piece::Pawn,
            to: 29,
        });
        assert_eq!(ctx.quiet_history(&board, winner, 1), 0);
        assert_eq!(ctx.move_priority(&board, winner, None, 1), 0);
        ctx.search.clear();
        assert!(ctx.search.continuation.iter().flatten().all(|&v| v == 0));
        assert!(ctx.search.counters.iter().flatten().all(Option::is_none));
    }

    #[test]
    fn check_extensions_consume_a_shared_line_budget() {
        let board = Board::from_fen("r6k/8/8/8/8/8/1P6/KB6 w - - 0 1").unwrap();
        for budget in [0, 1, MAX_EXTENSIONS] {
            let mut search = classic_search(1);
            search.set_lmr(false);
            search.set_pruning(false);
            let limits = Limits::default();
            let mut ctx = null_context(&mut search, &limits, board);
            ctx.node(
                &board,
                2,
                1,
                -INFINITY,
                INFINITY,
                NodeState {
                    extensions_left: budget,
                },
            )
            .unwrap();
            assert_eq!(ctx.stats.extensions > 0, budget > 0);
            assert!(ctx.stats.max_main_ply <= 2 + usize::from(budget));
            assert_eq!(ctx.path, vec![board.hash()]);
        }
    }

    #[test]
    fn qsearch_skips_poisoned_capture_but_preserves_score_and_legal_pv() {
        let board = Board::from_fen("4k3/p7/4p3/3p3p/8/8/P7/3QK3 w - - 0 1").unwrap();
        let mut outcomes = Vec::new();
        for enabled in [false, true] {
            let mut search = classic_search(1);
            let limits = Limits::default();
            let mut ctx = null_context(&mut search, &limits, board);
            ctx.search.set_pruning(enabled);
            let score = ctx.quiescence(&board, 0, -2000, 2000).unwrap();
            let mut position = board;
            for &mv in &ctx.pv[0] {
                assert!(position.legal_moves().contains(&mv));
                position = position.make_move(mv);
            }
            outcomes.push((score, ctx.nodes, ctx.stats.q_pruned));
        }
        assert_eq!(outcomes[0].0, outcomes[1].0);
        assert!(outcomes[1].1 < outcomes[0].1);
        assert!(outcomes[1].2 > 0);
    }

    #[test]
    fn reverse_futility_only_cuts_eligible_non_pv_nodes() {
        let board = Board::startpos();
        let mut search = classic_search(1);
        let limits = Limits::default();
        let mut ctx = null_context(&mut search, &limits, board);
        assert_eq!(ctx.negamax(&board, 1, 1, -1000, -999), Some(-999));
        assert_eq!(ctx.stats.reverse_cutoffs, 1);
        ctx.stats.reverse_cutoffs = 0;
        ctx.negamax(&board, 1, 0, -1000, -999).unwrap();
        assert_eq!(ctx.stats.reverse_cutoffs, 0);
        ctx.negamax(&board, 1, 1, -1000, 1000).unwrap();
        assert_eq!(ctx.stats.reverse_cutoffs, 0);
        let sparse = Board::from_fen("8/8/8/8/2k5/8/2P5/2K5 w - - 0 1").unwrap();
        ctx.negamax(&sparse, 1, 1, -1000, -999).unwrap();
        assert_eq!(ctx.stats.reverse_cutoffs, 0);
    }

    #[test]
    fn soft_time_stops_at_completed_iteration_and_keeps_hard_cap() {
        let board = Board::startpos();
        let result = classic_search(1).search(
            board,
            &[],
            Limits {
                depth: Some(9),
                soft_time: Some(Duration::ZERO),
                movetime: Some(Duration::from_secs(5)),
                ..Limits::default()
            },
            Arc::new(AtomicBool::new(false)),
            |_| {},
        );
        assert_eq!(result.depth, 3);
        assert!(board.legal_moves().contains(&result.best_move.unwrap()));
        let base = Duration::from_millis(100);
        assert!(soft_budget(base, 3, 0, false) < base);
        assert!(soft_budget(base, 0, 100, false) > base);
        assert!(soft_budget(base, 0, 0, true) < base);
    }

    #[test]
    fn null_probe_and_verification_do_not_pollute_real_history_or_tt() {
        let board = Board::startpos();
        let mut search = classic_search(1);
        let limits = Limits::default();
        let mut ctx = null_context(&mut search, &limits, board);
        assert_eq!(ctx.negamax(&board, 4, 1, -101, -100), Some(-100));
        assert_eq!(ctx.null_cutoffs, 1);
        assert_eq!(ctx.null_probes, 1, "nested null moves must be suppressed");
        assert_eq!(ctx.path, vec![board.hash()]);
        assert_eq!(ctx.repetition_floor, 0);
        assert!(!ctx.pruning_suppressed);
        assert!(ctx.search.table.iter().all(|e| !e.valid));
        assert!(
            ctx.search
                .history
                .iter()
                .flatten()
                .flatten()
                .all(|&v| v == 0)
        );
        assert!(ctx.search.killers.iter().flatten().all(Option::is_none));
    }

    #[test]
    fn cancelled_null_probe_restores_search_context() {
        let board = Board::startpos();
        let mut search = classic_search(1);
        let limits = Limits {
            nodes: Some(1),
            ..Limits::default()
        };
        let mut ctx = null_context(&mut search, &limits, board);
        assert_eq!(ctx.negamax(&board, 4, 1, -101, -100), None);
        assert_eq!(ctx.null_probes, 1);
        assert_eq!(ctx.path, vec![board.hash()]);
        assert_eq!(ctx.repetition_floor, 0);
        assert!(!ctx.pruning_suppressed);
        assert!(ctx.search.table.iter().all(|e| !e.valid));
    }

    #[test]
    fn cancelled_null_verification_restores_search_context() {
        let board = Board::startpos();
        let mut search = classic_search(1);
        let limits = Limits::default();
        let mut probe = null_context(&mut search, &limits, board);
        probe.pruning_suppressed = true;
        let passed = board.null_move().unwrap();
        probe.path = vec![passed.hash()];
        assert!(probe.negamax(&passed, 1, 2, 100, 101).unwrap() <= 100);
        let budget = 1 + probe.nodes;
        let limits = Limits {
            nodes: Some(budget),
            ..Limits::default()
        };
        // Exhaust the budget after the probe completes, before verification.
        let mut ctx = null_context(&mut search, &limits, board);
        assert_eq!(ctx.negamax(&board, 4, 1, -101, -100), None);
        assert_eq!(ctx.nodes, budget);
        assert_eq!(ctx.null_probes, 1);
        assert_eq!(ctx.null_cutoffs, 0);
        assert_eq!(ctx.path, vec![board.hash()]);
        assert_eq!(ctx.repetition_floor, 0);
        assert!(!ctx.pruning_suppressed);
        assert!(ctx.search.table.iter().all(|e| !e.valid));
    }

    #[test]
    fn null_move_does_not_create_repetition_from_real_game_history() {
        let board =
            Board::from_fen("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 8 5").unwrap();
        let passed = board.null_move().unwrap().hash();
        let mut search = classic_search(1);
        let limits = Limits::default();
        let mut ctx = null_context(&mut search, &limits, board);
        ctx.path = vec![passed, 1, passed, 2, board.hash()];
        let before = ctx.path.clone();
        assert_eq!(ctx.negamax(&board, 4, 1, 199, 200), Some(200));
        assert_eq!(ctx.null_cutoffs, 1);
        assert_eq!(ctx.path, before);
    }

    #[test]
    fn null_pruning_is_inactive_in_pawn_and_rook_endgames() {
        for fen in [
            "8/8/8/8/2k5/8/2P5/2K5 w - - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        ] {
            let board = Board::from_fen(fen).unwrap();
            let limits = Limits {
                depth: Some(5),
                ..Limits::default()
            };
            let mut old = classic_search(1);
            old.set_null_pruning(false);
            let expected = old.search(
                board,
                &[],
                limits.clone(),
                Arc::new(AtomicBool::new(false)),
                |_| {},
            );
            let mut enabled = classic_search(1);
            enabled.set_null_pruning(true);
            let actual =
                enabled.search(board, &[], limits, Arc::new(AtomicBool::new(false)), |_| {});
            assert_eq!(actual.score, expected.score);
            assert_eq!(actual.best_move, expected.best_move);
            assert_eq!(actual.nodes, expected.nodes);
            assert_eq!(actual.null_probes, 0);
        }
    }

    #[test]
    fn finds_mate_in_one_at_depth_one() {
        let (board, result) = search_fen("7k/8/5KQ1/8/8/8/8/8 w - - 0 1", 1);
        let after = board.make_move(result.best_move.unwrap());
        assert!(after.in_check(after.side_to_move));
        assert!(after.legal_moves().is_empty());
        assert_eq!(result.score, MATE_SCORE - 1);
    }

    #[test]
    fn recognizes_terminal_mate_and_stalemate() {
        let (_, mate) = search_fen("7k/6Q1/5K2/8/8/8/8/8 b - - 0 1", 2);
        assert_eq!(mate.best_move, None);
        assert_eq!(mate.score, -MATE_SCORE);
        let (_, stalemate) = search_fen("7k/5K2/6Q1/8/8/8/8/8 b - - 0 1", 2);
        assert_eq!(stalemate.best_move, None);
        assert_eq!(stalemate.score, 0);
    }

    #[test]
    fn takes_a_hanging_queen() {
        let (_, result) = search_fen("4k3/8/8/3q4/8/8/8/3RK3 w - - 0 1", 3);
        assert_eq!(result.best_move.unwrap().to_uci(), "d1d5");
        assert!(result.score > 300);
    }

    #[test]
    fn quiescence_searches_quiet_check_evasions_and_promotions() {
        let (score, nodes, pv) = quiescence_fen("4k3/8/8/8/8/8/8/4R1K1 b - - 0 1");
        assert!(!is_mate_score(score));
        assert!(nodes > 1, "a checked king must make a quiet evasion");
        assert!(!pv.is_empty());
        let (score, _, pv) = quiescence_fen("7k/P7/8/8/8/8/8/4K3 w - - 0 1");
        assert!(score > 800);
        assert_eq!(pv[0].promotion, Some(Piece::Queen));
    }

    #[test]
    fn quiescence_detects_stalemate_before_stand_pat() {
        let (score, nodes, _) = quiescence_fen("7k/5K2/6Q1/8/8/8/8/8 b - - 0 1");
        assert_eq!(score, 0);
        assert_eq!(nodes, 1);
    }

    #[test]
    fn cancelled_search_has_legal_fallback() {
        let board = Board::startpos();
        let result = classic_search(1).search(
            board,
            &[],
            Limits::default(),
            Arc::new(AtomicBool::new(true)),
            |_| {},
        );
        assert!(board.legal_moves().contains(&result.best_move.unwrap()));
        assert_eq!(result.nodes, 0);
        assert_eq!(result.depth, 0);
    }

    #[test]
    fn node_limit_is_respected() {
        let board = Board::startpos();
        let result = classic_search(1).search(
            board,
            &[],
            Limits {
                nodes: Some(100),
                ..Limits::default()
            },
            Arc::new(AtomicBool::new(false)),
            |_| {},
        );
        assert!(result.nodes <= 100);
        assert!(result.best_move.is_some());
    }

    #[test]
    fn repetition_and_fifty_move_are_draws() {
        let board = Board::from_fen("4k3/8/8/8/8/8/8/3QK3 w - - 8 5").unwrap();
        let key = board.hash();
        let result = classic_search(1).search(
            board,
            &[key, 1, key, 1, key],
            Limits {
                depth: Some(2),
                ..Limits::default()
            },
            Arc::new(AtomicBool::new(false)),
            |_| {},
        );
        assert_eq!(result.score, 0);
        let (_, fifty) = search_fen("4k3/8/8/8/8/8/8/3QK3 w - - 100 51", 2);
        assert_eq!(fifty.score, 0);
        let (_, mate) = search_fen("7k/6Q1/5K2/8/8/8/8/8 b - - 100 51", 2);
        assert_eq!(mate.score, -MATE_SCORE);
    }

    #[test]
    fn cached_scores_do_not_hide_an_approaching_fifty_move_draw() {
        // Within a game the clock of one placement only grows. Scores stored
        // with a low clock must not survive into the last ten reversible plies.
        let mut search = classic_search(1);
        let fresh = Board::from_fen("4k3/8/8/8/8/8/8/3QK3 w - - 0 1").unwrap();
        let near_draw = Board::from_fen("4k3/8/8/8/8/8/8/3QK3 w - - 98 50").unwrap();
        assert_eq!(near_draw.hash(), fresh.hash());
        let limits = Limits {
            depth: Some(2),
            ..Limits::default()
        };
        let winning = search.search(
            fresh,
            &[],
            limits.clone(),
            Arc::new(AtomicBool::new(false)),
            |_| {},
        );
        assert!(winning.score > 700);
        assert!(search.table.iter().any(|e| e.valid));
        let drawn = search.search(
            near_draw,
            &[],
            limits,
            Arc::new(AtomicBool::new(false)),
            |_| {},
        );
        assert_eq!(drawn.score, 0);
    }

    #[test]
    fn repetition_after_root_is_a_draw_while_the_root_needs_a_threefold() {
        let board = Board::from_fen("4k3/8/8/8/8/8/8/3QK3 w - - 8 5").unwrap();
        let mut search = classic_search(1);
        let limits = Limits::default();
        let mut ctx = null_context(&mut search, &limits, board);
        let (a, x, y, root) = (11, 12, 13, 14);
        // One earlier occurrence strictly after the root: the cycle is a draw.
        ctx.path = vec![root, x, a, y, a];
        assert!(ctx.is_draw(&board, a, 4));
        // The same single occurrence at or before the root is not yet claimable.
        ctx.path = vec![a, x, a];
        assert!(!ctx.is_draw(&board, a, 2));
        ctx.path = vec![a, x, root, y, a];
        assert!(!ctx.is_draw(&board, a, 2));
        // Two earlier occurrences anywhere in the reversible window: threefold.
        ctx.path = vec![a, x, a, y, a];
        assert!(ctx.is_draw(&board, a, 0));
        // Outside the halfmove window or behind a null move nothing repeats.
        let mut fresh = board;
        fresh.halfmove_clock = 3;
        assert!(!ctx.is_draw(&fresh, a, 0));
        ctx.path = vec![root, x, a, y, a];
        ctx.repetition_floor = 3;
        assert!(!ctx.is_draw(&board, a, 4));
    }

    /// White shuffles Ra2-a4, Black Rh7-g7: A, B, C, D, then A again.
    fn rook_shuffle() -> [Board; 4] {
        [
            "1k6/pp5r/8/8/8/8/R4PPP/1NB3K1 w - - 10 30",
            "1k6/pp5r/8/8/R7/8/5PPP/1NB3K1 b - - 11 30",
            "1k6/pp4r1/8/8/R7/8/5PPP/1NB3K1 w - - 12 31",
            "1k6/pp4r1/8/8/8/8/R4PPP/1NB3K1 b - - 13 31",
        ]
        .map(|fen| Board::from_fen(fen).unwrap())
    }

    #[test]
    fn upcoming_repetition_finds_one_move_back_into_the_game() {
        let [a, b, c, d] = rook_shuffle();
        let [a, c, d, b_key] = [a.hash(), c.hash(), d.hash(), b.hash()];
        let mut search = classic_search(1);
        let limits = Limits::default();
        let mut ctx = null_context(&mut search, &limits, b);
        // Black at B can play Rg7 back into C while White's a2-a4 and a4-a2
        // cancel. Inside the tree once is enough.
        ctx.path = vec![1, c, d, a, b_key];
        assert!(ctx.upcoming_repetition(&b, b_key, 4));
        // C at the root itself would be only its second occurrence.
        assert!(!ctx.upcoming_repetition(&b, b_key, 3));
        // Before the root it needs an earlier occurrence: then Rg7 is threefold.
        ctx.path = vec![c, d, a, b_key, c, d, a, b_key];
        assert!(ctx.upcoming_repetition(&b, b_key, 1));
        ctx.path = vec![1, 2, a, b_key, c, d, a, b_key];
        assert!(!ctx.upcoming_repetition(&b, b_key, 1));
        // White did not come back (D replaced): no single move restores C.
        ctx.path = vec![1, c, 2, a, b_key];
        assert!(!ctx.upcoming_repetition(&b, b_key, 4));
        // A null move or an irreversible move closes the window.
        ctx.path = vec![1, c, d, a, b_key];
        ctx.repetition_floor = 2;
        assert!(!ctx.upcoming_repetition(&b, b_key, 4));
        ctx.repetition_floor = 0;
        let mut fresh = b;
        fresh.halfmove_clock = 2;
        assert!(!ctx.upcoming_repetition(&fresh, b_key, 4));
        // An occupied destination is a capture, not a step back.
        let blocked = Board::from_fen("1k6/pp4Pr/8/8/R7/8/5PPP/1NB3K1 b - - 11 30").unwrap();
        assert!(!ctx.upcoming_repetition(&blocked, b_key, 4));
    }

    #[test]
    fn a_stored_score_does_not_hide_a_threefold_the_opponent_can_claim() {
        // The game Zenith drew at +1.94: a score for B stored without history
        // said White was winning; with this history Black answers a2-a4 with
        // Rg7, the third C. Only that root move is searched.
        let [a, b, c, d] = rook_shuffle();
        let a4 = a.parse_uci_move("a2a4").unwrap();
        let limits = Limits {
            depth: Some(4),
            searchmoves: Some(vec![a4]),
            ..Limits::default()
        };
        let mut search = classic_search(1);
        let fresh = search.search(
            a,
            &[],
            limits.clone(),
            Arc::new(AtomicBool::new(false)),
            |_| {},
        );
        assert!(fresh.score > 300, "{}", fresh.score);
        let history = [c, d, a, b, c, d, a].map(|board| board.hash());
        let repeated = search.search(
            a,
            &history,
            limits,
            Arc::new(AtomicBool::new(false)),
            |_| {},
        );
        assert_eq!(repeated.score, 0);
    }

    #[test]
    fn searchmoves_restricts_root_even_after_cancellation() {
        let board = Board::startpos();
        let allowed = board.parse_uci_move("a2a3").unwrap();
        for cancelled in [false, true] {
            let result = classic_search(1).search(
                board,
                &[],
                Limits {
                    depth: Some(2),
                    searchmoves: Some(vec![allowed]),
                    ..Limits::default()
                },
                Arc::new(AtomicBool::new(cancelled)),
                |_| {},
            );
            assert_eq!(result.best_move, Some(allowed));
        }
    }

    #[test]
    fn mate_scores_round_trip_through_table() {
        for score in [0, 100, -500, MATE_SCORE - 5, -MATE_SCORE + 7] {
            assert_eq!(score_from_tt(score_to_tt(score, 3), 3), score);
        }
        assert_eq!(
            score_from_tt(score_to_tt(MATE_SCORE - 5, 3), 1),
            MATE_SCORE - 3
        );
    }

    #[test]
    fn selective_search_keeps_pv_legal_and_finishes_requested_depth() {
        for (_, fen) in crate::bench::POSITIONS {
            let board = Board::from_fen(fen).unwrap();
            let result = classic_search(1).search(
                board,
                &[board.hash()],
                Limits {
                    depth: Some(4),
                    ..Limits::default()
                },
                Arc::new(AtomicBool::new(false)),
                |_| {},
            );
            assert!(result.depth == 4 || is_mate_score(result.score));
            assert_eq!(result.best_move, result.pv.first().copied());
            let mut position = board;
            for mv in result.pv {
                assert!(position.legal_moves().contains(&mv), "illegal PV: {fen}");
                position = position.make_move(mv);
            }
        }
    }

    #[test]
    fn selective_search_preserves_tactics_against_full_depth_reference() {
        for fen in [
            "4k3/8/8/3q4/8/8/8/3RK3 w - - 0 1",
            "7k/8/5KQ1/8/8/8/8/8 w - - 0 1",
            "7k/P7/8/8/8/8/8/7K w - - 0 1",
        ] {
            let board = Board::from_fen(fen).unwrap();
            let mut reference = classic_search(1);
            reference.set_lmr(false);
            reference.set_pruning(false);
            let limits = Limits {
                depth: Some(4),
                ..Limits::default()
            };
            let full = reference.search(
                board,
                &[],
                limits.clone(),
                Arc::new(AtomicBool::new(false)),
                |_| {},
            );
            let reduced = classic_search(1).search(
                board,
                &[],
                limits,
                Arc::new(AtomicBool::new(false)),
                |_| {},
            );
            assert_eq!(reduced.best_move, full.best_move, "{fen}");
            assert_eq!(reduced.score, full.score, "{fen}");
        }
    }

    #[test]
    fn staged_ordering_preserves_full_depth_scores_without_reductions() {
        for (_, fen) in crate::bench::POSITIONS {
            let board = Board::from_fen(fen).unwrap();
            let mut legacy = classic_search(1);
            legacy.set_lmr(false);
            legacy.set_pruning(false);
            legacy.set_see_ordering(false);
            let mut staged = classic_search(1);
            staged.set_lmr(false);
            staged.set_pruning(false);
            let limits = Limits {
                depth: Some(3),
                ..Limits::default()
            };
            let old = legacy.search(
                board,
                &[],
                limits.clone(),
                Arc::new(AtomicBool::new(false)),
                |_| {},
            );
            let new = staged.search(board, &[], limits, Arc::new(AtomicBool::new(false)), |_| {});
            assert_eq!(new.score, old.score, "{fen}");
            assert!(board.legal_moves().contains(&new.best_move.unwrap()));
        }
    }
}
