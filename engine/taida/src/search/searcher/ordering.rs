//! Move ordering: values of pieces, static exchange, and the histories' rewards.

use std::cmp::Reverse;
use std::mem::MaybeUninit;

use jieqi_core::{Move, MoveList, Moves, Piece, Point, Side};

use super::{Frame, Searcher};
use crate::score::Score;
use crate::search::history::{bonus, kind};

/// Values of pieces for ordering captures and for pruning in the quiescence search, in score
/// units. They only steer the search; the evaluation is the network's.
const VALUE: [Score; 7] = [3000, 220, 220, 420, 900, 450, 120];

/// A move as the continuation histories know it: the kind of piece that made it, and where it
/// went.
type Played = (usize, Point);

impl Searcher {
    /// The value of a piece for ordering: a dark piece is worth the average of what its pool
    /// holds.
    #[inline(always)]
    pub(super) fn value(&self, piece: Piece) -> Score {
        match piece {
            Piece::Revealed(_, piece_type) => VALUE[piece_type.index()],
            Piece::Dark(side) => {
                let pool = self.pos.pool(side);
                let total = pool.size().max(1) as i32;
                pool.iter().map(|(t, c)| VALUE[t.index()] * c as i32).sum::<i32>() / total
            }
        }
    }

    /// The static exchange evaluation of a move: what its side wins or loses on its target
    /// point if both sides then keep capturing there with their least valuable piece, each free
    /// to stop. Dark pieces count as the average of their pool; pins and jiang are not looked at.
    pub(super) fn see(&self, mv: Move) -> Score {
        let board = self.pos.board();
        let to = mv.to();
        let value = |point: Point| board.piece(point).map_or(0, |p| self.value(p));
        // gain[d]: what the side making capture d has won once it is made, if it is.
        let mut gain = [0; 40];
        gain[0] = value(to);
        let mut on_point = value(mv.from());
        let mut from = mv.from();
        let mut occupied = board.occupied();
        let mut side = board.turn();
        let mut d = 0;
        loop {
            d += 1;
            gain[d] = on_point - gain[d - 1];
            // Neither side would go on from here.
            if (-gain[d - 1]).max(gain[d]) < 0 || d == gain.len() - 1 {
                break;
            }
            // Removing the piece that captured can open a line, or a Cannon's screen.
            occupied = occupied.without(from);
            side = side.opponent();
            let mut least: Option<(Point, Score)> = None;
            (board.attackers(to, side, occupied) & occupied).for_each(|point| {
                let v = value(point);
                if least.is_none_or(|(_, lv)| v < lv) {
                    least = Some((point, v));
                }
            });
            let Some((point, v)) = least else { break };
            from = point;
            on_point = v;
        }
        // Each side takes the better of capturing and stopping, from the last capture back.
        while d > 1 {
            d -= 1;
            gain[d - 1] = -(-gain[d - 1]).max(gain[d]);
        }
        gain[0]
    }

    /// Whether the side to move at the root has a capture that wins material by static exchange:
    /// what such a position is worth is for a search to say, not for an evaluation.
    pub fn wins_by_capture(&self) -> bool {
        let board = self.pos.board();
        let mut captures = MoveList::new();
        board.generate(Moves::Captures, &mut captures);
        captures.iter().any(|&mv| self.see(mv) > 0)
    }

    /// Whether `us`, to move, stands to lose more than `margin` to attacks on its pieces other
    /// than the General: two of them would each cost more, and it can save only one, or one
    /// would and has no move that keeps it safe. An attacked piece costs its value if nothing
    /// defends it, else what it is worth above its cheapest attacker. Pins, jiang and other
    /// defences (taking the attacker, blocking it) are not looked at.
    pub(super) fn loses_more_than(&self, us: Side, margin: Score) -> bool {
        let board = self.pos.board();
        let occupied = board.occupied();
        let mut attacked = None;
        for point in board.side(us).without(board.general(us)) {
            let value = self.value(board.piece(point).expect("a piece"));
            if value <= margin {
                continue;
            }
            let attackers = board.attackers(point, us.opponent(), occupied);
            let Some(cheapest) =
                attackers.into_iter().map(|a| self.value(board.piece(a).expect("a piece"))).min()
            else {
                continue;
            };
            if board.attackers(point, us, occupied).any() && value - cheapest <= margin {
                continue;
            }
            if attacked.is_some() {
                return true;
            }
            attacked = Some(point);
        }
        attacked.is_some_and(|point| self.trapped(point))
    }

    /// Whether every legal move of the piece on `point`, which belongs to the side to move,
    /// loses material by static exchange.
    pub(super) fn trapped(&self, point: Point) -> bool {
        let board = self.pos.board();
        // The legal moves of one piece: the points it reaches, where its General stays safe.
        !board.moves_from(point).into_iter().any(|to| {
            let mv = Move::new(point, to);
            board.is_safe(mv) && self.see(mv) >= 0
        })
    }

    /// The moves one and two plies before `ply` in the line searched, if they were moves and
    /// not passes, for the continuation histories.
    #[inline(always)]
    pub(super) fn earlier_moves(&self, ply: usize) -> [Option<Played>; 2] {
        let played = |back: usize| {
            (ply >= back)
                .then(|| self.frames[ply - back])
                .filter(|f| f.mv.is_some())
                .map(|f| (f.piece, f.to))
        };
        [played(1), played(2)]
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
        let counter = previous.and_then(|p| self.hist.counter(p));
        let dark_value = [self.value(Piece::Dark(Side::Red)), self.value(Piece::Dark(Side::Black))];
        let value = |piece: Piece| match piece {
            Piece::Dark(side) => dark_value[side.index()],
            Piece::Revealed(_, t) => VALUE[t.index()],
        };
        for &mv in moves {
            let mover = board.piece(mv.from()).expect("a piece to move");
            let score = if Some(mv) == tt_move {
                1 << 30
            } else if let Some(victim) = board.piece(mv.to()) {
                let history = self.hist.capture(kind(mover), mv.to(), kind(victim));
                // A capture that loses material by exchange is tried after the quiet moves (one
                // that takes a piece worth at least its own cannot).
                let losing = value(victim) < value(mover) && self.see(mv) < 0;
                let base = if losing { -(1 << 22) } else { 1 << 26 };
                base + 32 * value(victim) - value(mover) / 8 + history / 16
            } else if killers[0] == Some(mv) {
                (1 << 25) + 2
            } else if killers[1] == Some(mv) {
                (1 << 25) + 1
            } else if counter == Some(mv) {
                1 << 25
            } else {
                let piece = kind(mover);
                let mut s = self.hist.quiet(us, mv, attacked);
                if let Some(p) = previous {
                    s += self.hist.continuation(p, piece, mv.to());
                }
                if let Some(p) = before {
                    s += self.hist.continuation(p, piece, mv.to()) / 2;
                }
                s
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
        let b = bonus(depth, self.p.hist_mul, self.p.hist_add, self.p.hist_max);
        let [previous, before] = self.earlier_moves(ply);
        let board = self.pos.board();
        let mover = |mv: Move| kind(board.piece(mv.from()).expect("a piece"));
        if let Some(victim) = board.piece(best.to()) {
            let (m, v) = (mover(best), kind(victim));
            self.hist.update_capture(m, best.to(), v, b);
        } else {
            let frame = &mut self.frames[ply];
            if frame.killers[0] != Some(best) {
                frame.killers[1] = frame.killers[0];
                frame.killers[0] = Some(best);
            }
            let attacked = frame.attacked;
            let piece = mover(best);
            self.hist.update_quiet(us, best, attacked, b);
            if let Some(p) = previous {
                self.hist.update_continuation(p, piece, best.to(), b);
                self.hist.set_counter(p, best);
            }
            if let Some(p) = before {
                self.hist.update_continuation(p, piece, best.to(), b / 2);
            }
            for &q in quiets.iter().flatten() {
                let piece = mover(q);
                self.hist.update_quiet(us, q, attacked, -b);
                if let Some(p) = previous {
                    self.hist.update_continuation(p, piece, q.to(), -b);
                }
            }
        }
        for &c in captures.iter().flatten() {
            if let Some(victim) = board.piece(c.to()) {
                let (m, v) = (mover(c), kind(victim));
                self.hist.update_capture(m, c.to(), v, -b);
            }
        }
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
