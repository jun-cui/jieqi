//! The main search: alpha-beta from the root's moves down to the quiescence search.

use std::ops::ControlFlow;

use jieqi_core::{JiangPoints, Move, MoveCode};

use super::Searcher;
use super::ordering::Picker;
use crate::score::*;
use crate::search::history::{CorrectionIndex, Corrections};
use crate::search::tt::{Bound, TtEntry};

/// What follows a move.
#[derive(Clone, Copy)]
pub(super) enum Next {
    /// The main search to this depth.
    Search { depth: i32, cut_node: bool },
    /// The quiescence search.
    Quiescence,
    /// Only the static evaluation, for the outcomes of dark moves in the quiescence search.
    Static,
}

/// What a node of the main search knows before it looks at its moves.
struct Node {
    ply: usize,
    depth: i32,
    /// Whether one of its moves is expected to beat beta.
    cut_node: bool,
    in_jiang: bool,
    /// The static evaluation, corrected, `NONE` under jiang.
    eval: Score,
    /// Whether the evaluation is better than two plies before.
    improving: bool,
    /// How many pieces on the board are dark.
    dark: i32,
    /// Whether the side to move has a piece that attacks from afar.
    has_attackers: bool,
}

/// The first `N` moves of a kind that a node has tried: those the histories learn from.
struct Tried<const N: usize> {
    moves: [Option<Move>; N],
    len: usize,
}

impl<const N: usize> Tried<N> {
    const NONE: Tried<N> = Tried { moves: [None; N], len: 0 };

    #[inline(always)]
    fn push(&mut self, mv: Move) {
        if let Some(slot) = self.moves.get_mut(self.len) {
            *slot = Some(mv);
            self.len += 1;
        }
    }

    #[inline(always)]
    fn as_slice(&self) -> &[Option<Move>] {
        &self.moves[..self.len]
    }
}

impl Searcher {
    /// The value of a move for the side making it, from a search of `depth` plies after it.
    #[inline(always)]
    pub(super) fn child<const PV: bool>(
        &mut self,
        mv: Move,
        alpha: Score,
        beta: Score,
        depth: i32,
        ply: usize,
        cut_node: bool,
    ) -> Score {
        let next = Next::Search { depth, cut_node };
        if self.is_open(mv) {
            self.chance(mv, alpha, beta, ply, next, PV)
        } else {
            self.descend(self.known(mv), alpha, beta, ply, next, PV)
        }
    }

    /// Makes a move with a known outcome, searches on, and takes it back.
    #[inline(always)]
    pub(super) fn descend(
        &mut self,
        code: MoveCode,
        alpha: Score,
        beta: Score,
        ply: usize,
        next: Next,
        pv: bool,
    ) -> Score {
        let undo = self.make(code, ply);
        let jiang = self.pos.board().is_under_jiang(self.pos.turn());
        let value = match next {
            Next::Search { depth, cut_node } => {
                // A move that gives jiang is searched a ply deeper, up to a point.
                let extends = jiang && (ply as i32) < 2 * self.root_depth && !self.exact();
                let depth = depth + i32::from(extends);
                if pv {
                    -self.search::<true>(-beta, -alpha, depth, ply + 1, false, jiang)
                } else {
                    -self.search::<false>(-beta, -alpha, depth, ply + 1, cut_node, jiang)
                }
            }
            Next::Quiescence if pv => -self.qsearch::<true>(-beta, -alpha, ply + 1, false, jiang),
            Next::Quiescence => -self.qsearch::<false>(-beta, -alpha, ply + 1, false, jiang),
            Next::Static => {
                self.nodes += 1;
                if self.pos.board().has_legal_move() {
                    -self.evaluate()
                } else {
                    -mated_in(ply + 1)
                }
            }
        };
        self.unmake(undo);
        value
    }

    /// Counts a node, and gives its value if the search has to stop there or the rules decide.
    #[inline(always)]
    pub(super) fn enter<const PV: bool>(&mut self, ply: usize, in_jiang: bool) -> Option<Score> {
        if PV {
            self.best_lines[ply].clear();
            self.seldepth = self.seldepth.max(ply + 1);
        }
        if self.tick() {
            return Some(DRAW);
        }
        // The rules decide in the quiescence search too. A chain of jiang and evasions, which it
        // follows, can go round in a circle; without the repetition rules it was followed to the
        // move limit, billions of nodes in a position self-play once spent hours on.
        if let Some(score) = self.rule_score(ply) {
            return Some(score);
        }
        if ply >= MAX_PLY - 4 {
            return Some(if in_jiang { DRAW } else { self.evaluate() });
        }
        None
    }

    /// What the network says of the position, from the table if it is there.
    #[inline(always)]
    pub(super) fn static_eval(&mut self, entry: Option<TtEntry>) -> Score {
        match entry {
            Some(e) if e.eval != NONE => e.eval,
            _ => self.evaluate(),
        }
    }

    /// The evaluation `raw` of the position at `ply` corrected by how far off such evaluations
    /// have been, and where that is kept. One that is very one-sided, or `NONE`, stays as it is.
    #[inline(always)]
    pub(super) fn corrected(&self, raw: Score, ply: usize) -> (Score, Option<CorrectionIndex>) {
        if raw.abs() >= EVAL_MAX / 2 || self.exact() {
            return (raw, None);
        }
        let [previous, _] = self.earlier_moves(ply);
        let at = Corrections::index(self.pos.board(), previous);
        (raw + self.corrections.get(at, &self.p), Some(at))
    }

    /// Puts a move before the best line of the next ply.
    #[inline(always)]
    pub(super) fn update_line(&mut self, ply: usize, mv: Move) {
        let (lines, rest) = self.best_lines.split_at_mut(ply + 1);
        lines[ply].clear();
        lines[ply].push(mv);
        lines[ply].extend_from_slice(&rest[0]);
    }

    /// The value of the position, from a search of `depth` plies. `in_jiang`: whether the side to
    /// move is under jiang.
    pub(super) fn search<const PV: bool>(
        &mut self,
        mut alpha: Score,
        mut beta: Score,
        depth: i32,
        ply: usize,
        cut_node: bool,
        in_jiang: bool,
    ) -> Score {
        if depth <= 0 && !self.exact() {
            return self.qsearch::<PV>(alpha, beta, ply, self.p.qs_jiang != 0, in_jiang);
        }
        if let Some(score) = self.enter::<PV>(ply, in_jiang) {
            return score;
        }
        if depth <= 0 {
            return if self.pos.board().has_legal_move() { self.evaluate() } else { mated_in(ply) };
        }
        alpha = alpha.max(mated_in(ply));
        beta = beta.min(mate_in(ply + 1));
        if alpha >= beta {
            return alpha;
        }

        let key = self.pos.key();
        let entry = self.shared.tt.probe(key);
        let tt_move = entry.and_then(|e| e.mv);
        let excluded = self.frames[ply].excluded;
        // Whether less than a search of its moves may decide the node.
        let prunes = !PV && excluded.is_none() && !self.exact();
        if prunes
            && let Some(e) = entry
            && e.depth >= depth
            && let Some(score) = e.cutoff(ply, alpha, beta)
        {
            // A quiet move that cuts from the table has earned the same as one that is searched.
            if score >= beta
                && let Some(mv) = tt_move
                && self.pos.board().piece(mv.from()).is_some()
                && self.pos.board().piece(mv.to()).is_none()
            {
                self.frames[ply].attacked = self.attacks_on_us();
                self.reward(ply, mv, depth, &[], &[]);
            }
            return score;
        }

        // From here on the evaluation is a corrected one; the table and the frames keep what the
        // network said.
        let raw = if in_jiang { NONE } else { self.static_eval(entry) };
        let (eval, corrections) = self.corrected(raw, ply);
        self.frames[ply].eval = raw;
        self.frames[ply + 2].killers = [None; 2];
        self.frames[ply + 2].cutoffs = 0;
        let mut node = Node {
            ply,
            depth,
            cut_node,
            in_jiang,
            eval,
            // `NONE` is more than any evaluation.
            improving: !in_jiang && ply >= 2 && raw > self.frames[ply - 2].eval,
            dark: self.pos.board().dark().count() as i32,
            has_attackers: self.pos.has_attackers(self.pos.turn()),
        };
        if prunes
            && !in_jiang
            && let Some(score) = self.prune(&node, beta)
        {
            return score;
        }
        if depth >= self.p.iir_depth && tt_move.is_none() && (PV || cut_node) && !self.exact() {
            node.depth -= 1;
        }

        let mut moves = Picker::new(tt_move.filter(|&mv| self.pos.board().is_legal(mv)), excluded);
        let mut best = -INFINITE;
        let mut best_move = None;
        let mut quiets = Tried::<32>::NONE;
        let mut captures = Tried::<16>::NONE;
        let mut count = 0;
        // Worked out once a move asks for them.
        let mut jiang_points = None;
        while let Some(mv) = self.pick(&mut moves, ply) {
            count += 1;
            let quiet = self.pos.board().piece(mv.to()).is_none();
            let killer = self.frames[ply].killers.contains(&Some(mv));
            let reduces = node.depth >= 3
                && count > 1 + 2 * usize::from(PV)
                && (quiet || cut_node)
                && !self.exact();
            if best > -MATE_BAND
                && quiet
                && !killer
                && self.skips(&node, mv, count, alpha, reduces, &mut jiang_points)
            {
                continue;
            }

            let mut new_depth = node.depth - 1;
            if Some(mv) == tt_move
                && excluded.is_none()
                && let Some(e) = entry
            {
                match self.extension(&node, mv, e, beta) {
                    ControlFlow::Continue(plies) => new_depth += plies,
                    ControlFlow::Break(score) => return score,
                }
            }
            if PV {
                self.best_lines[ply + 1].clear();
            }
            let value = if count == 1 {
                self.child::<PV>(mv, alpha, beta, new_depth, ply, !PV && !cut_node)
            } else {
                let mut r = 0;
                if reduces {
                    r = self.reduction(&node, mv, count);
                    r -= i32::from(PV);
                    r -= i32::from(killer);
                    // Where the positions after this node's moves keep cutting off, no move of
                    // it is likely to be good.
                    r += i32::from(self.frames[ply + 1].cutoffs > self.p.lmr_cutoffs);
                    // A piece that is attacked and gets away is a better bet than most.
                    let attacked = self.frames[ply].attacked;
                    let escapes = attacked.contains(mv.from()) && !attacked.contains(mv.to());
                    r -= i32::from(quiet && escapes) * self.p.lmr_escape;
                    r = r.clamp(0, new_depth - 1);
                }
                let mut v = self.child::<false>(mv, alpha, alpha + 1, new_depth - r, ply, true);
                if v > alpha && r > 0 {
                    v = self.child::<false>(mv, alpha, alpha + 1, new_depth, ply, !cut_node);
                }
                if v > alpha && v < beta {
                    // A chance node can hand a wide window to a node that is not on the main
                    // line; there, too, a move that beats alpha needs an exact value.
                    v = self.child::<PV>(mv, alpha, beta, new_depth, ply, false);
                }
                v
            };
            if self.stopped {
                return DRAW;
            }
            if value > best {
                best = value;
                if value > alpha {
                    best_move = Some(mv);
                    if PV {
                        self.update_line(ply, mv);
                    }
                    if value >= beta {
                        if !moves.generated {
                            self.frames[ply].attacked = self.attacks_on_us();
                        }
                        self.reward(ply, mv, node.depth, quiets.as_slice(), captures.as_slice());
                        self.frames[ply].cutoffs += 1;
                        break;
                    }
                    alpha = value;
                }
            }
            if quiet {
                quiets.push(mv);
            } else {
                captures.push(mv);
            }
        }
        if excluded.is_some() {
            // Every other move may have been skipped, or there may be none.
            return best.max(alpha);
        }
        if count == 0 {
            return mated_in(ply);
        }
        let bound = Bound::of(best, beta, PV && best_move.is_some());
        // The search corrects the evaluation, unless a capture decided it or its score is but a
        // bound that the evaluation lies within.
        if let Some(at) = corrections
            && best.abs() < EVAL_MAX / 2
            && best_move.is_none_or(|mv| self.pos.board().piece(mv.to()).is_none())
            && !(bound == Bound::Lower && best <= eval)
            && !(bound == Bound::Upper && best >= eval)
        {
            self.corrections.learn(at, best - raw, node.depth, &self.p);
        }
        let best_move = best_move.or(tt_move);
        self.shared.tt.store(key, best_move, to_tt(best, ply), raw, node.depth, bound);
        best
    }

    /// The value of a node, not under jiang, whose evaluation is so far above beta that its moves
    /// need no search.
    #[inline(always)]
    fn prune(&mut self, node: &Node, beta: Score) -> Option<Score> {
        let &Node { ply, depth, eval, .. } = node;
        // When beta says the side is being killed, no cut: an evaluation cannot refute a kill, and
        // the cut would hide a quicker one from the side that has it.
        if beta <= -MATE_BAND {
            return None;
        }
        // Reverse futility: far enough above beta that a shallow search will not fall back
        // (`rfp_margin` a ply; 80 rather than 110 was +12 Elo in 12,000 games at 5,000
        // nodes, and tuning with the other margins at 20,000 nodes moved it to 99). Not when the
        // side stands to lose more than its lead, to a trapped piece or to two attacked at once:
        // what an evaluation misjudges most. In a 2026-12-04 game it gave +765 to a side whose
        // Chariot was trapped, and the cut made the best move at the root (General takes
        // Horse, 75%) look lost from depth 11 on. This check: +5 Elo in 6,000 games at 5,000
        // nodes; skipping the cut whenever a piece was attacked lost over 20.
        let lead = eval - self.p.rfp_margin * (depth - i32::from(node.improving)) - beta;
        if depth <= self.p.rfp_depth && lead >= 0 && !self.pos.loses_more_than(lead) {
            return Some(eval);
        }
        // Null move: if passing is still good enough, moving is too. But not twice in a row.
        let passed = self.frames[ply - 1].played.is_none();
        if depth < self.p.nmp_depth || eval < beta || passed || !node.has_attackers {
            return None;
        }
        let r = self.p.nmp_base
            + depth / self.p.nmp_div.max(1)
            + ((eval - beta) / self.p.nmp_eval.max(1)).min(3);
        self.make_null(ply);
        // The move before left the other side out of jiang, and passing changes nothing.
        let v = -self.search::<false>(-beta, -beta + 1, depth - r, ply + 1, !node.cut_node, false);
        self.unmake_null();
        if self.stopped {
            return Some(DRAW);
        }
        (v >= beta).then_some(if v >= MATE_BAND { beta } else { v })
    }

    /// Whether a quiet move, the `count`-th of its node, is not worth a search. `reduces` says
    /// whether it would be searched less deep, and `jiang_points` are the points to give jiang
    /// from, once they are known.
    #[inline(always)]
    fn skips(
        &self,
        node: &Node,
        mv: Move,
        count: usize,
        alpha: Score,
        reduces: bool,
        jiang_points: &mut Option<JiangPoints>,
    ) -> bool {
        if node.in_jiang || !node.has_attackers || self.exact() {
            return false;
        }
        // Late moves at low depth rarely matter.
        let depth = node.depth;
        let enough = self.p.lmp_base + self.p.lmp_dark * node.dark + depth * depth;
        let enough = enough as usize >> usize::from(!node.improving);
        let late = depth <= self.p.lmp_depth && count > enough;
        // Neither do quiet moves that would need a large swing to reach alpha, unless alpha is a
        // kill already found: a quiet move may kill sooner. Nor those that lose the piece that
        // moves, or much of its worth. Both count the plies that the move would be searched to.
        let lacks = |plies: i32| {
            alpha < MATE_BAND && node.eval + self.p.fut_base + self.p.fut_margin * plies <= alpha
        };
        let attacked = self.frames[node.ply].attacked.contains(mv.to());
        let risk = if attacked { self.pos.value_on(mv.from()) } else { 0 };
        let poor = || {
            let r = if reduces { self.reduction(node, mv, count).clamp(0, depth - 1) } else { 0 };
            let plies = depth - r;
            let bearable = self.p.see_quiet * plies * plies;
            (plies <= self.p.fut_depth && lacks(plies))
                || (risk > bearable && self.pos.see(mv) < -bearable)
        };
        // A move that gives jiang is spared all this: it may start a kill that no evaluation
        // sees, and leaves few answers to search.
        let mut gives_jiang = || {
            let board = self.pos.board();
            let points = jiang_points.get_or_insert_with(|| board.jiang_points());
            self.p.spare_jiang != 0 && board.gives_jiang(mv, points)
        };
        (late || (lacks(1) || risk > self.p.see_quiet) && poor()) && !gives_jiang()
    }

    /// By how many plies the table's move is searched deeper: by one if it alone holds its score,
    /// so if in a search half as deep every other move falls short of it by a margin. If instead
    /// another move beats beta by that much as well, the node is cut with the score given.
    #[inline(always)]
    fn extension(
        &mut self,
        node: &Node,
        mv: Move,
        entry: TtEntry,
        beta: Score,
    ) -> ControlFlow<Score, i32> {
        let &Node { ply, depth, .. } = node;
        if depth < self.p.se_depth
            || node.dark > self.p.se_dark
            || ply as i32 >= 2 * self.root_depth
            || self.pos.board().is_dark(mv.from())
            || entry.depth < depth - 3
            || entry.bound == Bound::Upper
            || is_proven(entry.score)
            || self.exact()
        {
            return ControlFlow::Continue(0);
        }
        let bar = entry.score - self.p.se_margin * depth;
        self.frames[ply].excluded = Some(mv);
        let (half, cut_node) = ((depth - 1) / 2, node.cut_node);
        let v = self.search::<false>(bar - 1, bar, half, ply, cut_node, node.in_jiang);
        self.frames[ply].excluded = None;
        if self.stopped {
            ControlFlow::Break(DRAW)
        } else if v < bar {
            ControlFlow::Continue(1)
        } else if bar >= beta {
            ControlFlow::Break(bar)
        } else {
            ControlFlow::Continue(0)
        }
    }

    /// By how many plies the `count`-th move of a node is searched less deep than the first, as
    /// far as that is known before the move is made.
    #[inline(always)]
    fn reduction(&self, node: &Node, mv: Move, count: usize) -> i32 {
        let mut r = self.lmr[(node.depth as usize).min(63)][count.min(63)];
        r += i32::from(node.cut_node) * self.p.lmr_cut;
        r -= i32::from(node.improving) * self.p.lmr_improving;
        if self.pos.board().piece(mv.to()).is_none() {
            let attacked = self.frames[node.ply].attacked;
            let history = self.hist.quiet(self.pos.turn(), mv, attacked);
            r -= (history / self.p.lmr_hist.max(1)).clamp(-2, 2);
        }
        r
    }
}
