//! One search thread.
//!
//! From the root it deepens iteratively, trying every move the rules allow (`root.rs`). Below runs
//! alpha-beta with the usual pruning and reductions (`tree.rs`), until the quiescence search takes
//! over at depth 0 (`quiescence.rs`). A move by a dark piece is a chance node over what the piece
//! turns out to be (`chance.rs`). Moves are ordered by the transposition table, captures by value
//! and exchange, killers and histories (`ordering.rs`).
//!
//! This file has what all of them work with: the position, the line that led to it, what the rules
//! say about them, and the limits.

mod chance;
mod ordering;
mod quiescence;
mod root;
#[cfg(test)]
mod tests;
mod tree;

use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;

use jieqi_core::{
    Bitboard, Game, Layout, MOVE_LIMIT, Move, MoveCode, Position, Undo, Verdict, span_verdict,
};
use jieqi_engine_kit::search::Limits;

use super::Shared;
use super::history::{Corrections, Histories, Played};
use super::pace::Pace;
use super::params::Params;
use crate::nnue::{AccumulatorStack, Network, output_to_score};
use crate::pos::{Pos, PosUndo};
use crate::score::*;

pub use root::{Iteration, Reveal, RootMove};

/// How many nodes a thread searches between two looks at the clock, the shared node count and
/// the signal to stop.
const CHECK_EVERY: u64 = 256;

/// The score of a game won or lost by the repetition rules: certain, but not a kill.
const RULE_WIN: Score = 7_000;

/// What the search notes at a ply of the line it is in.
#[derive(Clone, Copy)]
struct Frame {
    /// The network's evaluation of the position, `NONE` under jiang.
    eval: Score,
    /// The move made from it, `None` for a pass.
    played: Option<Played>,
    /// The last quiet moves that cut off at this ply, the latest first.
    killers: [Option<Move>; 2],
    /// How many of the nodes searched at this ply since the last one two plies up have cut off.
    cutoffs: i32,
    /// The move that this node is being searched without.
    excluded: Option<Move>,
    /// The points the side not to move attacks, for the histories of the quiet moves.
    attacked: Bitboard,
    /// How much better the piece that the move revealed is than one could expect, as a score.
    luck: Score,
}

impl Frame {
    const EMPTY: Frame = Frame {
        eval: NONE,
        played: None,
        killers: [None; 2],
        cutoffs: 0,
        excluded: None,
        attacked: Bitboard::EMPTY,
        luck: 0,
    };
}

/// A search thread.
pub struct Searcher {
    pos: Pos,
    /// The arbiter's layout, if the search is to know it.
    layout: Option<Layout>,
    /// The moves of the game since the last capture or reveal, for the moves the repetition
    /// rules forbid at the root (rule 9.8).
    root_stretch: Vec<Undo>,
    /// The same moves and those of the line searched, `None` for a pass.
    line: Vec<Option<Undo>>,
    net: Arc<Network>,
    acc: AccumulatorStack,

    shared: Arc<Shared>,
    hist: Histories,
    corrections: Corrections,
    frames: Vec<Frame>,
    /// By ply, the best line found from there on.
    best_lines: Vec<Vec<Move>>,
    root_moves: Vec<RootMove>,
    root_depth: i32,
    /// The deepest ply reached.
    seldepth: usize,

    /// The search's numbers.
    p: Params,
    /// Late-move reductions by depth and move count.
    lmr: Vec<[i32; 64]>,
    /// Searches every move to the full depth without pruning, extensions or quiescence, so that
    /// the search can be compared with plain expectimax.
    #[cfg(test)]
    exact: bool,

    limits: Limits,
    /// Whether this is the main thread, which looks at the clock.
    main: bool,
    start: Instant,
    /// What the search has found out about the time it needs, under a clock.
    pace: Pace,
    /// Time is counted in nodes, one for a millisecond, so that a match with a clock does not
    /// depend on how busy the machine is.
    node_time: bool,
    nodes: u64,
    /// How many of the nodes the shared count has.
    published: u64,
    /// The nodes after which this thread stops by itself.
    node_limit: u64,
    /// The node count at which the next check of the limits is due.
    next_check: u64,
    /// While they are wanted ([`Searcher::keep_asked`]): what the network is asked about.
    asked: Option<Asked>,
    stopped: bool,
}

/// Some of the positions that the network is asked about, each with its distance from the root.
struct Asked {
    /// One in this many is kept.
    every: u64,
    /// How many more go by before the next.
    wait: u64,
    kept: Vec<(Pos, u32)>,
}

/// Late-move reductions by depth and move count.
fn lmr_table(p: &Params) -> Vec<[i32; 64]> {
    let mut lmr = vec![[0; 64]; 64];
    let (base, div) = (f64::from(p.lmr_base) / 100.0, f64::from(p.lmr_div.max(1)) / 100.0);
    for (depth, row) in lmr.iter_mut().enumerate().skip(1) {
        for (count, r) in row.iter_mut().enumerate().skip(1) {
            *r = (base + (depth as f64).ln() * (count as f64).ln() / div) as i32;
        }
    }
    lmr
}

impl Searcher {
    /// A search thread with a network and the state it shares with other threads.
    pub fn new(net: Arc<Network>, shared: Arc<Shared>) -> Searcher {
        let p = Params::default();
        Searcher {
            pos: Pos::new(&Position::start()),
            layout: None,
            root_stretch: Vec::new(),
            line: Vec::with_capacity(1024),
            net,
            acc: AccumulatorStack::new(),

            shared,
            hist: Histories::new(),
            corrections: Corrections::new(),
            frames: vec![Frame::EMPTY; MAX_PLY + 8],
            best_lines: vec![Vec::new(); MAX_PLY + 2],
            root_moves: Vec::new(),
            root_depth: 0,
            seldepth: 0,

            p,
            lmr: lmr_table(&p),
            #[cfg(test)]
            exact: false,

            limits: Limits::default(),
            main: true,
            start: Instant::now(),
            pace: Pace::default(),
            node_time: false,
            nodes: 0,
            published: 0,
            node_limit: u64::MAX,
            next_check: CHECK_EVERY,
            asked: None,
            stopped: false,
        }
    }

    /// Searches with these parameters from the next search on.
    pub fn set_params(&mut self, params: Params) {
        self.lmr = lmr_table(&params);
        self.p = params;
    }

    /// Counts time in nodes from the next search on, one for a millisecond, or in milliseconds.
    pub fn set_node_time(&mut self, on: bool) {
        self.node_time = on;
    }

    /// Uses another network from the next search on.
    pub fn set_net(&mut self, net: Arc<Network>) {
        self.net = net;
    }

    /// Forgets everything learned in earlier searches, for a new game.
    pub fn clear(&mut self) {
        self.hist.clear();
        self.corrections.clear();
    }

    /// The next search starts from the position of `game`, as the searching side knows it.
    pub fn set_root(&mut self, game: &Game) {
        self.start_from(Pos::new(game.position()), game.layout(), game.stretch());
    }

    /// The next search starts from this position, whatever led to it.
    pub fn set_root_position(&mut self, pos: Pos) {
        self.start_from(pos, None, &[]);
    }

    /// The next search starts from a position, with the layout if it is the arbiter's, reached by
    /// these moves since the last capture or reveal.
    fn start_from(&mut self, pos: Pos, layout: Option<&Layout>, stretch: &[Undo]) {
        self.pos = pos;
        self.layout = layout.cloned();
        self.root_stretch = stretch.to_vec();
        self.line.clear();
        self.line.extend(stretch.iter().copied().map(Some));
        self.acc.reset();
        // The sums of every position are worked out from the nearest earlier ply that has them.
        // A position whose evaluation the table already holds is never evaluated, so without
        // the root's sums a line of such positions sent nearly every evaluation back to the
        // root, and it summed everything afresh (nine evaluations in ten, the search's speed
        // half what it is).
        self.acc.evaluate(&self.net, &self.pos);
    }

    /// Keeps one in `every` of the positions that the searches from now on ask the network about,
    /// until they are taken.
    pub fn keep_asked(&mut self, every: u64) {
        let every = every.max(1);
        self.asked = Some(Asked { every, wait: every - 1, kept: Vec::new() });
    }

    /// The positions kept, each once and with its distance from the root; no more are kept.
    pub fn take_asked(&mut self) -> Vec<(Pos, u32)> {
        let mut kept = self.asked.take().map(|asked| asked.kept).unwrap_or_default();
        // The same position comes again in later iterations and by other move orders.
        let mut seen = HashSet::new();
        kept.retain(|(pos, _)| seen.insert(pos.key()));
        kept
    }

    /// Whether every move is searched to the full depth: only in tests.
    #[inline(always)]
    fn exact(&self) -> bool {
        #[cfg(test)]
        return self.exact;
        #[cfg(not(test))]
        false
    }

    // --- the limits -------------------------------------------------------------------------

    /// Starts to count the nodes and the time of a search within these limits, of which this
    /// thread alone may take so many nodes.
    fn begin(&mut self, limits: Limits, main: bool, node_limit: Option<u64>) {
        self.limits = limits;
        self.main = main;
        self.node_limit = node_limit.unwrap_or(u64::MAX);
        self.start = Instant::now();
        self.nodes = 0;
        self.published = 0;
        self.next_check = CHECK_EVERY;
        self.seldepth = 0;
        self.stopped = false;
    }

    /// Counts a node and says whether the search has to stop.
    #[inline(always)]
    fn tick(&mut self) -> bool {
        self.nodes += 1;
        if self.nodes >= self.node_limit {
            self.stopped = true;
        }
        if self.nodes >= self.next_check {
            self.check_limits();
        }
        self.stopped
    }

    #[cold]
    fn check_limits(&mut self) {
        self.next_check = self.nodes + CHECK_EVERY;
        self.publish_nodes();
        let reached = |limit: Option<u64>, so_far| limit.is_some_and(|limit| so_far >= limit);
        self.stopped |= self.shared.stop.load(Relaxed)
            || reached(self.limits.nodes, self.shared.nodes.load(Relaxed))
            || self.main && reached(self.limits.hard_ms, self.elapsed());
    }

    /// Adds the nodes searched since the last time to the shared count.
    fn publish_nodes(&mut self) {
        self.shared.nodes.fetch_add(self.nodes - self.published, Relaxed);
        self.published = self.nodes;
    }

    /// The time since the search began, in milliseconds, or in nodes.
    fn elapsed(&self) -> u64 {
        if self.node_time {
            self.shared.nodes.load(Relaxed)
        } else {
            self.start.elapsed().as_millis() as u64
        }
    }

    // --- the position -----------------------------------------------------------------------

    #[inline(always)]
    fn evaluate(&mut self) -> Score {
        if self.asked.is_some() {
            self.note_asked();
        }
        output_to_score(self.acc.evaluate(&self.net, &self.pos))
    }

    /// Counts the position as one that the network is asked about, and keeps it if it is due.
    #[cold]
    fn note_asked(&mut self) {
        let distance = self.line.len() - self.root_stretch.len();
        if let Some(asked) = &mut self.asked {
            if asked.wait > 0 {
                asked.wait -= 1;
            } else {
                asked.wait = asked.every - 1;
                asked.kept.push((self.pos.clone(), distance as u32));
            }
        }
    }

    /// The points on which the side not to move could capture.
    #[inline(always)]
    fn attacks_on_us(&self) -> Bitboard {
        self.pos.board().attacked_by(self.pos.turn().opponent())
    }

    /// Whether what the piece that moves turns out to be is open.
    #[inline(always)]
    fn is_open(&self, mv: Move) -> bool {
        self.layout.is_none() && self.pos.board().is_dark(mv.from())
    }

    /// A move that is not open, with its outcome if the layout is known. Else the piece it
    /// captures, if dark, stays unknown (`chance.rs`).
    #[inline(always)]
    fn known(&self, mv: Move) -> MoveCode {
        match &self.layout {
            Some(layout) => layout.outcome(self.pos.board(), mv),
            None => MoveCode::decision(mv),
        }
    }

    /// The moves one and two plies before `ply`, if they were no passes.
    #[inline(always)]
    fn earlier_moves(&self, ply: usize) -> [Option<Played>; 2] {
        [1, 2].map(|back| self.frames[ply.checked_sub(back)?].played)
    }

    #[inline(always)]
    fn make(&mut self, code: MoveCode, ply: usize) -> PosUndo {
        let key = self.pos.key_after(code);
        self.shared.tt.prefetch(key);
        self.frames[ply].played = Some(Played::new(self.pos.mover(code.mv), code.mv.to()));
        self.acc.push(&self.pos, code);
        let undo = self.pos.make(code);
        debug_assert_eq!(self.pos.key(), key);
        self.line.push(Some(undo.board()));
        undo
    }

    #[inline(always)]
    fn unmake(&mut self, undo: PosUndo) {
        self.pos.unmake(undo);
        self.acc.pop();
        self.line.pop();
    }

    fn make_null(&mut self, ply: usize) {
        self.frames[ply].played = None;
        self.frames[ply].luck = 0;
        self.pos.pass();
        self.acc.push_null();
        self.line.push(None);
    }

    fn unmake_null(&mut self) {
        self.pos.pass();
        self.acc.pop();
        self.line.pop();
    }

    // --- the rules --------------------------------------------------------------------------

    /// The value of a position decided by the rules other than rule 8.1, checked in the order
    /// of rule 8.9: repetition, the natural move limit, bare Generals.
    #[inline(always)]
    fn rule_score(&self, ply: usize) -> Option<Score> {
        let repetition = self.repetition();
        let limit = self.pos.limit() >= MOVE_LIMIT;
        let bare = self.pos.piece_count() == 2;
        if repetition.is_none() && !limit && !bare {
            return None;
        }
        // A side with no legal move has lost, whatever else holds (rule 8.9).
        if !self.pos.board().has_legal_move() {
            return Some(mated_in(ply));
        }
        Some(repetition.unwrap_or(DRAW))
    }

    /// If the position has occurred before since the last irreversible move, what the
    /// repetition rules would make of the cycle if it went on (rules 9.6 to 9.8): a draw, or a
    /// loss for an offender that has just moved round it, which it would have to break. An
    /// offender to move has to change its move, and the search finds out what that is worth.
    fn repetition(&self) -> Option<Score> {
        let key = self.pos.board().key();
        for (back, undo) in (1usize..).zip(self.line.iter().rev()) {
            // Nothing from before a capture, a reveal or a pass comes again.
            let undo = undo.filter(|undo| !undo.is_irreversible())?;
            if back >= 4 && back.is_multiple_of(2) && undo.key() == key {
                let cycle = &self.line[self.line.len() - back..];
                let cycle: Vec<Undo> = cycle.iter().copied().flatten().collect();
                return match span_verdict(self.pos.board(), &cycle) {
                    Verdict::Draw => Some(DRAW),
                    Verdict::Offender(side, _) if side != self.pos.turn() => Some(RULE_WIN),
                    Verdict::Offender(..) => None,
                };
            }
        }
        None
    }
}
