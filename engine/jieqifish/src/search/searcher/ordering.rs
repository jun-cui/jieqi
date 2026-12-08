//! Move ordering: values of pieces, static exchange, and the histories' rewards.

use jieqi_core::{Move, MoveList, Piece, Point, Side};

use super::Searcher;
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
    fn earlier_moves(&self, ply: usize) -> [Option<Played>; 2] {
        let played = |back: usize| {
            (ply >= back)
                .then(|| self.frames[ply - back])
                .filter(|f| f.mv.is_some())
                .map(|f| (f.piece, f.to))
        };
        [played(1), played(2)]
    }

    pub(super) fn score_moves(
        &self,
        moves: &MoveList,
        tt_move: Option<Move>,
        ply: usize,
        scores: &mut [i32],
    ) {
        let board = self.pos.board();
        let us = self.pos.turn();
        let killers = self.frames[ply].killers;
        let [previous, before] = self.earlier_moves(ply);
        let counter = previous.and_then(|p| self.hist.counter(p));
        let dark_value = [self.value(Piece::Dark(Side::Red)), self.value(Piece::Dark(Side::Black))];
        let value = |piece: Piece| match piece {
            Piece::Dark(side) => dark_value[side.index()],
            Piece::Revealed(_, t) => VALUE[t.index()],
        };
        for (i, &mv) in moves.iter().enumerate() {
            let mover = board.piece(mv.from()).expect("a piece to move");
            scores[i] = if Some(mv) == tt_move {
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
                let mut s = self.hist.quiet(us, mv);
                if let Some(p) = previous {
                    s += self.hist.continuation(p, piece, mv.to());
                }
                if let Some(p) = before {
                    s += self.hist.continuation(p, piece, mv.to()) / 2;
                }
                s
            };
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
        let b = bonus(depth);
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
            let piece = mover(best);
            self.hist.update_quiet(us, best, b);
            if let Some(p) = previous {
                self.hist.update_continuation(p, piece, best.to(), b);
                self.hist.set_counter(p, best);
            }
            if let Some(p) = before {
                self.hist.update_continuation(p, piece, best.to(), b / 2);
            }
            for &q in quiets.iter().flatten() {
                let piece = mover(q);
                self.hist.update_quiet(us, q, -b);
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

/// Moves the best remaining move to `i` and returns it.
#[inline(always)]
pub(super) fn pick(moves: &mut MoveList, scores: &mut [i32], i: usize, len: usize) -> Move {
    let mut best = i;
    for j in i + 1..len {
        if scores[j] > scores[best] {
            best = j;
        }
    }
    moves.swap(i, best);
    scores.swap(i, best);
    moves[i]
}
