//! Move ordering: how promising the moves of a node are, and what the histories learn from it.

use std::cmp::Reverse;
use std::mem::MaybeUninit;

use jieqi_core::{Move, MoveList, Moves, Piece, Side};

use super::{Frame, Searcher};
use crate::search::exchange::VALUES;
use crate::search::history::{Played, bonus};

impl Searcher {
    /// The next move to search at `ply` in the main search.
    #[inline(always)]
    pub(super) fn pick(&mut self, moves: &mut Picker, ply: usize) -> Option<Move> {
        if let Some(mv) = moves.first.take() {
            return Some(mv);
        }
        if !moves.generated {
            moves.generated = true;
            self.frames[ply].attacked = self.attacks_on_us();
            let mut all = MoveList::new();
            self.pos.board().generate(Moves::All, &mut all);
            self.rank_moves(&all, moves.tt_move, ply, &mut moves.others);
        }
        let Picker { tt_move, excluded, others, .. } = moves;
        others.find(|&mv| *tt_move != Some(mv) && *excluded != Some(mv))
    }

    /// Fills `ranked` with the moves of `moves`, scored by how likely each is to be the best.
    pub(super) fn rank_moves(
        &self,
        moves: &MoveList,
        tt_move: Option<Move>,
        ply: usize,
        ranked: &mut Ranked,
    ) {
        let board = self.pos.board();
        let us = self.pos.turn();
        let Frame { killers, attacked, .. } = self.frames[ply];
        let [previous, before] = self.earlier_moves(ply);
        let counter = previous.and_then(|previous| self.hist.counter(previous));
        let dark_values = Side::ALL.map(|side| self.pos.dark_value(side));
        let value = |piece: Piece| match piece {
            Piece::Dark(side) => dark_values[side.index()],
            Piece::Revealed(_, piece_type) => VALUES[piece_type.index()],
        };
        for &mv in moves {
            let mover = self.pos.mover(mv);
            let score = if Some(mv) == tt_move {
                1 << 30
            } else if let Some(victim) = board.piece(mv.to()) {
                let history = self.hist.capture(Played::new(mover, mv.to()), victim);
                // A capture that loses material by exchange is tried after the quiet moves (one
                // that takes a piece worth at least its own cannot).
                let losing = value(victim) < value(mover) && self.pos.see(mv) < 0;
                let base = if losing { -(1 << 22) } else { 1 << 26 };
                base + 32 * value(victim) - value(mover) / 8 + history / 16
            } else if killers[0] == Some(mv) {
                (1 << 25) + 2
            } else if killers[1] == Some(mv) {
                (1 << 25) + 1
            } else if counter == Some(mv) {
                1 << 25
            } else {
                let played = Played::new(mover, mv.to());
                let after = |earlier: Option<Played>| {
                    earlier.map_or(0, |earlier| self.hist.continuation(earlier, played))
                };
                self.hist.quiet(us, mv, attacked) + after(previous) + after(before) / 2
            };
            ranked.push(mv, score);
        }
    }

    /// Rewards the move that caused a cutoff at `ply` and punishes the moves tried before it.
    pub(super) fn reward(
        &mut self,
        ply: usize,
        best: Move,
        depth: i32,
        quiets: &[Option<Move>],
        captures: &[Option<Move>],
    ) {
        let us = self.pos.turn();
        let bonus = bonus(depth, &self.p);
        let played = |mv: Move| Played::new(self.pos.mover(mv), mv.to());
        let victim = |mv: Move| self.pos.board().piece(mv.to());
        if let Some(victim) = victim(best) {
            self.hist.update_capture(played(best), victim, bonus);
        } else {
            let [previous, before] = self.earlier_moves(ply);
            let Frame { killers, attacked, .. } = &mut self.frames[ply];
            if killers[0] != Some(best) {
                *killers = [Some(best), killers[0]];
            }
            self.hist.update_quiet(us, best, *attacked, bonus);
            if let Some(previous) = previous {
                self.hist.update_continuation(previous, played(best), bonus);
                self.hist.set_counter(previous, best);
            }
            if let Some(before) = before {
                self.hist.update_continuation(before, played(best), bonus / 2);
            }
            for &mv in quiets.iter().flatten() {
                self.hist.update_quiet(us, mv, *attacked, -bonus);
                if let Some(previous) = previous {
                    self.hist.update_continuation(previous, played(mv), -bonus);
                }
            }
        }
        for &mv in captures.iter().flatten() {
            if let Some(victim) = victim(mv) {
                self.hist.update_capture(played(mv), victim, -bonus);
            }
        }
    }
}

/// The moves of a node of the main search in the order they are searched, which
/// [`Searcher::pick`] takes one by one.
pub(super) struct Picker {
    /// The table's move goes first, before the others are even generated: it often cuts.
    first: Option<Move>,
    tt_move: Option<Move>,
    /// The move that is left out.
    excluded: Option<Move>,
    /// Whether `others` holds the node's moves.
    pub(super) generated: bool,
    others: Ranked,
}

impl Picker {
    /// The moves but `excluded`, of which `tt_move` is a legal one that the table has.
    #[inline(always)]
    pub(super) fn new(tt_move: Option<Move>, excluded: Option<Move>) -> Picker {
        let first = tt_move.filter(|_| tt_move != excluded);
        Picker { first, tt_move, excluded, generated: false, others: Ranked::new() }
    }
}

/// The moves of a node, best first by their scores, of equal ones the first in the list first.
pub(super) struct Ranked {
    /// The move at the bottom, above it its place in the list, counted down, and the score on
    /// top. So the best move is the largest key, which takes one pass to find that compiles to
    /// vector code.
    keys: [MaybeUninit<i64>; MoveList::CAPACITY],
    /// The moves taken so far, and all of them.
    taken: usize,
    len: usize,
}

impl Ranked {
    const PLACE: i64 = 1 << 16;
    const SCORE: i64 = 1 << 24;

    pub(super) const fn new() -> Ranked {
        Ranked { keys: [MaybeUninit::uninit(); MoveList::CAPACITY], taken: 0, len: 0 }
    }

    #[inline(always)]
    fn push(&mut self, mv: Move, score: i32) {
        let place = (MoveList::CAPACITY - 1 - self.len) as i64;
        let key = i64::from(score) * Self::SCORE + place * Self::PLACE + i64::from(mv.bits());
        self.keys[self.len] = MaybeUninit::new(key);
        self.len += 1;
    }

    /// The moves that are left.
    #[inline(always)]
    fn rest(&mut self) -> &mut [i64] {
        // SAFETY: `push` has written the first `len` keys.
        unsafe { &mut *(&raw mut self.keys[self.taken..self.len] as *mut [i64]) }
    }

    #[inline(always)]
    fn mv(key: i64) -> Move {
        // Every key holds the bits of a move.
        Move::from_bits(key as u16).expect("a move")
    }

    /// All the moves that are left, sorted.
    pub(super) fn sorted(&mut self) -> impl Iterator<Item = Move> {
        let rest = self.rest();
        rest.sort_unstable_by_key(|&key| Reverse(key));
        rest.iter().map(|&key| Self::mv(key))
    }
}

impl Iterator for Ranked {
    type Item = Move;

    #[inline(always)]
    fn next(&mut self) -> Option<Move> {
        let taken = self.taken;
        let rest = self.rest();
        let best = rest.iter().copied().max()?;
        let place = (best >> 16) & 0xFF;
        // The first of the rest goes where the best was.
        let at = MoveList::CAPACITY - 1 - place as usize - taken;
        rest[at] = rest[0] - at as i64 * Self::PLACE;
        self.taken += 1;
        Some(Self::mv(best))
    }
}
