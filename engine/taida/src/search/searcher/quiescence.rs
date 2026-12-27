//! The quiescence search: the captures of a position are played out before it is evaluated.

use jieqi_core::{Bitboard, Move, MoveList, Moves};

use super::Searcher;
use super::ordering::Ranked;
use super::tree::Next;
use crate::score::*;
use crate::search::tt::Bound;

impl Searcher {
    /// The value of the position once its captures, and its evasions under jiang, are played out.
    /// `first`: whether this is its first ply, where quiet moves that give jiang are tried too;
    /// `in_jiang` as for [`search`](Self::search).
    pub(super) fn qsearch<const PV: bool>(
        &mut self,
        mut alpha: Score,
        beta: Score,
        ply: usize,
        first: bool,
        in_jiang: bool,
    ) -> Score {
        if let Some(score) = self.enter::<PV>(ply, in_jiang) {
            return score;
        }
        let key = self.pos.key();
        let entry = self.shared.tt.probe(key);
        if !PV
            && let Some(e) = entry
            && let Some(score) = e.cutoff(ply, alpha, beta)
        {
            return score;
        }

        // Under jiang every evasion is searched, and there is no static evaluation to stand on.
        let raw = if in_jiang { NONE } else { self.static_eval(entry) };
        let mut best = if in_jiang { -INFINITE } else { self.corrected(raw, ply).0 };
        if best >= beta {
            if entry.is_none() {
                self.shared.tt.store(key, None, to_tt(best, ply), raw, -1, Bound::Lower);
            }
            return best;
        }
        alpha = alpha.max(best);

        let mut moves = MoveList::new();
        let board = self.pos.board();
        let mut attacked = Bitboard::EMPTY;
        if in_jiang {
            board.generate(Moves::All, &mut moves);
            if moves.is_empty() {
                return mated_in(ply);
            }
            attacked = self.attacks_on_us();
        } else {
            board.generate(Moves::Captures, &mut moves);
            if first {
                board.generate_quiet_jiang(&board.jiang_points(), &mut moves);
            }
        }
        self.frames[ply].attacked = attacked;
        let mut ranked = Ranked::new();
        self.rank_moves(&moves, entry.and_then(|e| e.mv), ply, &mut ranked);
        let mut best_move = None;
        for mv in ranked {
            if !in_jiang && !self.is_worth_a_try(mv) {
                continue;
            }
            if PV {
                self.best_lines[ply + 1].clear();
            }
            let value = if self.is_open(mv) {
                self.chance(mv, alpha, beta, ply, Next::Static, PV)
            } else {
                self.descend(self.known(mv), alpha, beta, ply, Next::Quiescence, PV)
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
                        break;
                    }
                    alpha = value;
                }
            }
        }
        let bound = Bound::of(best, beta, PV && best_move.is_some());
        self.shared.tt.store(key, best_move, to_tt(best, ply), raw, 0, bound);
        best
    }

    /// Whether the quiescence search looks at a move that is no evasion.
    ///
    /// A dark piece only takes a piece worth taking, and its outcomes are scored by evaluation
    /// alone (`qs_dark`). In the opening nearly every position has several such captures, each
    /// with six outcomes: a further quiescence search below each, even only for captures of a
    /// revealed Chariot, Cannon or Horse, cost several times the nodes without winning games at
    /// equal time.
    ///
    /// There is no delta pruning (skipping a capture whose victim's value cannot lift the
    /// evaluation to alpha): scores are logits, so what a piece adds depends on where the
    /// evaluation stands, and no margin bounds it. A Chariot recaptured at -1325 was worth 1965,
    /// not 900 + 260; skipping it made one move at least 33 under one window and at most -1325
    /// under another, and the search lost the best move at the root from depth 7 on. It saved
    /// 0.06% of the nodes; without it, +5 Elo in 10,000 games at 5,000 nodes.
    #[inline(always)]
    fn is_worth_a_try(&self, mv: Move) -> bool {
        let victim = self.pos.value_on(mv.to());
        if self.is_open(mv) && (self.p.qs_dark == 0 || victim < self.p.qs_dark) {
            return false;
        }
        // Taking a piece worth at least the one that takes it cannot lose material.
        victim >= self.pos.value_on(mv.from()) || self.pos.see(mv) >= 0
    }
}
