//! The feature transformer's output along the line of play, kept up to date move by move.
//!
//! Every ply of the search has an entry. Making a move only records what it changed; the sums
//! are worked out when a position is evaluated, from the nearest earlier entry that has them,
//! by adding and subtracting the rows of the few features that changed.
//!
//! There are two sums for each side's view, added together when a position is evaluated: one
//! of the piece features, which a side whose General moved sees from another bucket and sums
//! afresh, and one of the threat features, which depend only on whether the view is mirrored
//! and are summed afresh only when that changes (or when a move changed too many attacks).

use jieqi_core::{Board, Move, PieceType, Pool, Side};

use super::features::{Delta, MAX_ACTIVE, Orientation, board_features, stack_bucket};
use super::threats::{MAX_CHANGES, MAX_THREATS, ThreatDelta, ThreatList};
use super::{L1, Network, STACKS};
use crate::pos::Pos;

/// The sums of both sides' views at one ply.
#[derive(Clone)]
#[repr(C, align(64))]
struct Entry {
    values: [[i16; L1]; 2],
    threats: [[i16; L1]; 2],
    psqt: [[i32; STACKS]; 2],
    threat_psqt: [[i32; STACKS]; 2],
    computed: [bool; 2],
    threats_computed: [bool; 2],
}

/// What one move changed.
#[derive(Clone, Copy)]
struct Change {
    pieces: Delta,
    threats: ThreatDelta,
    /// The sides whose threat sums have to be computed afresh: the view became mirrored or
    /// stopped being so, or the move changed too many attacks.
    threat_refresh: [bool; 2],
}

impl Change {
    const NONE: Change =
        Change { pieces: Delta::NONE, threats: ThreatDelta::NONE, threat_refresh: [false; 2] };
}

/// How far back an earlier sum is still worth updating from, rather than summing afresh.
const MAX_REPLAY: usize = 12;

/// The entries of every ply, and the changes that lead from one to the next.
pub struct AccumulatorStack {
    entries: Vec<Entry>,
    changes: Vec<Change>,
    top: usize,
}

impl Default for AccumulatorStack {
    fn default() -> AccumulatorStack {
        AccumulatorStack::new()
    }
}

impl AccumulatorStack {
    /// A stack deep enough for any search.
    pub fn new() -> AccumulatorStack {
        let depth = crate::score::MAX_PLY + 16;
        let empty = Entry {
            values: [[0; L1]; 2],
            threats: [[0; L1]; 2],
            psqt: [[0; STACKS]; 2],
            threat_psqt: [[0; STACKS]; 2],
            computed: [false; 2],
            threats_computed: [false; 2],
        };
        AccumulatorStack { entries: vec![empty; depth], changes: vec![Change::NONE; depth], top: 0 }
    }

    /// Starts again from a new position.
    pub fn reset(&mut self) {
        self.top = 0;
        self.entries[0].computed = [false; 2];
        self.entries[0].threats_computed = [false; 2];
        self.changes[0] = Change::NONE;
    }

    /// Records the legal move `mv` about to be made on `board`, with these pools and limit
    /// count. `reveal` and `told` are as for [`crate::pos::Pos::make`].
    #[inline(always)]
    pub fn push(
        &mut self,
        board: &Board,
        pools: [Pool; 2],
        limit: u32,
        mv: Move,
        reveal: Option<PieceType>,
        told: Option<PieceType>,
    ) {
        self.top += 1;
        let change = &mut self.changes[self.top];
        change.pieces = Delta::of_move(board, pools, limit, mv, reveal, told);
        change.threats.compute(board, mv, reveal);
        let overflow = change.threats.overflow;
        change.threat_refresh = [overflow; 2];
        let mover = board.piece(mv.from()).expect("a piece to move");
        if mover == jieqi_core::Piece::Revealed(mover.side(), PieceType::General)
            && (mv.from().column() > 4) != (mv.to().column() > 4)
        {
            change.threat_refresh[mover.side().index()] = true;
        }
        let entry = &mut self.entries[self.top];
        entry.computed = [false; 2];
        entry.threats_computed = [false; 2];
    }

    /// Records a pass, which changes nothing but the side to move.
    #[inline(always)]
    pub fn push_null(&mut self) {
        self.top += 1;
        let change = &mut self.changes[self.top];
        change.pieces = Delta::NONE;
        change.threats = ThreatDelta::NONE;
        change.threat_refresh = [false; 2];
        let entry = &mut self.entries[self.top];
        entry.computed = [false; 2];
        entry.threats_computed = [false; 2];
    }

    /// Takes the last move back.
    #[inline(always)]
    pub fn pop(&mut self) {
        self.top -= 1;
    }

    /// The network's output for `pos`, which the moves pushed so far lead to, from the side to
    /// move's point of view.
    #[inline]
    pub fn evaluate(&mut self, net: &Network, pos: &Pos) -> i32 {
        for side in Side::ALL {
            self.update(net, pos, side);
            self.update_threats(net, pos, side);
        }
        let us = pos.turn();
        let them = us.opponent();
        let bucket = stack_bucket(pos.piece_count());
        let entry = &self.entries[self.top];
        let (u, t) = (us.index(), them.index());
        let psqt = entry.psqt[u][bucket] + entry.threat_psqt[u][bucket]
            - entry.psqt[t][bucket]
            - entry.threat_psqt[t][bucket];
        net.output(
            [&entry.values[u], &entry.threats[u]],
            [&entry.values[t], &entry.threats[t]],
            psqt,
            bucket,
        )
    }

    fn update(&mut self, net: &Network, pos: &Pos, side: Side) {
        let p = side.index();
        if self.entries[self.top].computed[p] {
            return;
        }
        let mut i = self.top;
        loop {
            if self.changes[i].pieces.refresh[p] || i == 0 || self.top - i >= MAX_REPLAY {
                self.refresh(net, pos, side);
                return;
            }
            i -= 1;
            if self.entries[i].computed[p] {
                break;
            }
        }
        let orientation = Orientation::new(side, pos.board().general(side));
        for j in i + 1..=self.top {
            let (before, after) = self.entries.split_at_mut(j);
            apply(net, &before[j - 1], &mut after[0], &self.changes[j].pieces, orientation, p);
        }
    }

    fn refresh(&mut self, net: &Network, pos: &Pos, side: Side) {
        let p = side.index();
        let mut active = [0u16; MAX_ACTIVE];
        let n = board_features(side, pos.board(), pos.pools(), pos.limit(), &mut active);
        let bias = &net.ft_bias.0;
        let mut rows = [bias; MAX_ACTIVE];
        let mut psqt = [0i32; STACKS];
        for (row, &f) in rows.iter_mut().zip(&active[..n]) {
            *row = &net.ft_weights[f as usize].0;
            for (s, w) in psqt.iter_mut().zip(net.ft_psqt[f as usize]) {
                *s += w;
            }
        }
        let entry = &mut self.entries[self.top];
        update_rows(bias, &mut entry.values[p], &[], &rows[..n]);
        entry.psqt[p] = psqt;
        entry.computed[p] = true;
    }

    fn update_threats(&mut self, net: &Network, pos: &Pos, side: Side) {
        let p = side.index();
        if self.entries[self.top].threats_computed[p] {
            return;
        }
        let mut i = self.top;
        loop {
            if self.changes[i].threat_refresh[p] || i == 0 || self.top - i >= MAX_REPLAY {
                self.refresh_threats(net, pos, side);
                return;
            }
            i -= 1;
            if self.entries[i].threats_computed[p] {
                break;
            }
        }
        let orientation = Orientation::new(side, pos.board().general(side));
        for j in i + 1..=self.top {
            let (before, after) = self.entries.split_at_mut(j);
            apply_threats(
                net,
                &before[j - 1],
                &mut after[0],
                &self.changes[j].threats,
                orientation,
                p,
            );
        }
    }

    fn refresh_threats(&mut self, net: &Network, pos: &Pos, side: Side) {
        let p = side.index();
        let orientation = Orientation::new(side, pos.board().general(side));
        let list = ThreatList::of(pos.board());
        const ZERO: [i16; L1] = [0; L1];
        const NONE: [i8; L1] = [0; L1];
        let mut rows = [&NONE; MAX_THREATS];
        let mut psqt = [0i32; STACKS];
        for (row, &threat) in rows.iter_mut().zip(list.as_slice()) {
            let f = orientation.threat_index(threat);
            *row = &net.threat_weights[f].0;
            for (s, w) in psqt.iter_mut().zip(net.threat_psqt[f]) {
                *s += w;
            }
        }
        let n = list.as_slice().len();
        let entry = &mut self.entries[self.top];
        update_rows_i8(&ZERO, &mut entry.threats[p], &[], &rows[..n]);
        entry.threat_psqt[p] = psqt;
        entry.threats_computed[p] = true;
    }
}

/// Sets `after` to `before` less the rows `sub` plus the rows `add`, in one pass: each stretch of
/// the sums is loaded once, has every row applied to it in registers, and is stored once.
#[inline(always)]
fn update_rows(before: &[i16; L1], after: &mut [i16; L1], sub: &[&[i16; L1]], add: &[&[i16; L1]]) {
    const CHUNK: usize = 64;
    for c in (0..L1).step_by(CHUNK) {
        let mut v = [0i16; CHUNK];
        v.copy_from_slice(&before[c..c + CHUNK]);
        for row in sub {
            for (x, &w) in v.iter_mut().zip(&row[c..c + CHUNK]) {
                *x = x.wrapping_sub(w);
            }
        }
        for row in add {
            for (x, &w) in v.iter_mut().zip(&row[c..c + CHUNK]) {
                *x = x.wrapping_add(w);
            }
        }
        after[c..c + CHUNK].copy_from_slice(&v);
    }
}

/// The same with rows of bytes, which are widened to 16 bits as they are added.
#[inline(always)]
fn update_rows_i8(before: &[i16; L1], after: &mut [i16; L1], sub: &[&[i8; L1]], add: &[&[i8; L1]]) {
    const CHUNK: usize = 64;
    for c in (0..L1).step_by(CHUNK) {
        let mut v = [0i16; CHUNK];
        v.copy_from_slice(&before[c..c + CHUNK]);
        for row in sub {
            for (x, &w) in v.iter_mut().zip(&row[c..c + CHUNK]) {
                *x = x.wrapping_sub(i16::from(w));
            }
        }
        for row in add {
            for (x, &w) in v.iter_mut().zip(&row[c..c + CHUNK]) {
                *x = x.wrapping_add(i16::from(w));
            }
        }
        after[c..c + CHUNK].copy_from_slice(&v);
    }
}

/// Works out one side's piece sums after a move from those before it.
#[inline(always)]
fn apply(
    net: &Network,
    before: &Entry,
    after: &mut Entry,
    delta: &Delta,
    o: Orientation,
    p: usize,
) {
    let zero = &net.ft_bias.0;
    let (mut sub, mut add) = ([zero; 5], [zero; 2]);
    let (mut ns, mut na) = (0, 0);
    let mut psqt = before.psqt[p];
    for &raw in delta.removed() {
        if let Some(f) = o.index(raw) {
            sub[ns] = &net.ft_weights[f as usize].0;
            ns += 1;
            for (s, w) in psqt.iter_mut().zip(net.ft_psqt[f as usize]) {
                *s -= w;
            }
        }
    }
    for &raw in delta.added() {
        if let Some(f) = o.index(raw) {
            add[na] = &net.ft_weights[f as usize].0;
            na += 1;
            for (s, w) in psqt.iter_mut().zip(net.ft_psqt[f as usize]) {
                *s += w;
            }
        }
    }
    update_rows(&before.values[p], &mut after.values[p], &sub[..ns], &add[..na]);
    after.psqt[p] = psqt;
    after.computed[p] = true;
}

/// Works out one side's threat sums after a move from those before it. An attack that ends and
/// one that starts with the same feature (a Chariot that slides along its line and still attacks
/// the same piece) cancel.
#[inline(always)]
fn apply_threats(
    net: &Network,
    before: &Entry,
    after: &mut Entry,
    delta: &ThreatDelta,
    o: Orientation,
    p: usize,
) {
    let mut removed = [0usize; MAX_CHANGES];
    let mut nr = 0;
    for &threat in delta.removed() {
        removed[nr] = o.threat_index(threat);
        nr += 1;
    }
    const NONE: [i8; L1] = [0; L1];
    let mut add = [&NONE; MAX_CHANGES];
    let mut na = 0;
    let mut psqt = before.threat_psqt[p];
    for &threat in delta.added() {
        let f = o.threat_index(threat);
        if let Some(k) = removed[..nr].iter().position(|&r| r == f) {
            nr -= 1;
            removed[k] = removed[nr];
            continue;
        }
        add[na] = &net.threat_weights[f].0;
        na += 1;
        for (s, w) in psqt.iter_mut().zip(net.threat_psqt[f]) {
            *s += w;
        }
    }
    let mut sub = [&NONE; MAX_CHANGES];
    for (slot, &f) in sub.iter_mut().zip(&removed[..nr]) {
        *slot = &net.threat_weights[f].0;
        for (s, w) in psqt.iter_mut().zip(net.threat_psqt[f]) {
            *s -= w;
        }
    }
    update_rows_i8(&before.threats[p], &mut after.threats[p], &sub[..nr], &add[..na]);
    after.threat_psqt[p] = psqt;
    after.threats_computed[p] = true;
}

/// The network's output for a position, summed from scratch: what the stack has to agree with.
pub fn evaluate_afresh(net: &Network, pos: &Pos) -> i32 {
    let mut stack = AccumulatorStack::new();
    stack.evaluate(net, pos)
}

#[cfg(test)]
mod tests {
    use super::*;
    use jieqi_core::{MoveList, Moves, Position};

    #[test]
    fn updates_agree_with_sums_from_scratch() {
        let net = Network::randomized(3);
        let mut checked = 0;
        for game in 0..12u64 {
            let mut pos = Pos::new(&Position::start());
            let mut stack = AccumulatorStack::new();
            stack.reset();
            let mut rng = 12345u64 ^ game.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let mut undos = Vec::new();
            for ply in 0..200 {
                assert_eq!(stack.evaluate(&net, &pos), evaluate_afresh(&net, &pos), "ply {ply}");
                checked += 1;
                let mut moves = MoveList::new();
                pos.board().generate(Moves::All, &mut moves);
                if moves.is_empty() {
                    break;
                }
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let mv = moves[(rng >> 33) as usize % moves.len()];
                let us = pos.turn();
                let reveal = pos.board().is_dark(mv.from()).then(|| {
                    pos.pool(us)
                        .iter()
                        .nth((rng >> 40) as usize % pos.pool(us).distinct() as usize)
                        .unwrap()
                        .0
                });
                let told = pos.board().is_dark(mv.to()).then(|| {
                    let pool = pos.pool(us.opponent());
                    pool.iter().nth((rng >> 45) as usize % pool.distinct() as usize).unwrap().0
                });
                stack.push(pos.board(), pos.pools(), pos.limit(), mv, reveal, told);
                undos.push(pos.make(mv, reveal, told));
                // Now and then evaluate only every other ply, so updates span several moves.
                if ply % 3 == 0 {
                    pos.pass();
                    stack.push_null();
                    assert_eq!(stack.evaluate(&net, &pos), evaluate_afresh(&net, &pos));
                    pos.pass();
                    stack.pop();
                }
                // And now and then not at all, for longer stretches.
                if ply % 7 == 3 {
                    for _ in 0..2 {
                        let mut moves = MoveList::new();
                        pos.board().generate(Moves::All, &mut moves);
                        let Some(&mv) = moves.first() else { break };
                        if pos.board().is_dark(mv.from()) || pos.board().is_dark(mv.to()) {
                            break;
                        }
                        stack.push(pos.board(), pos.pools(), pos.limit(), mv, None, None);
                        undos.push(pos.make(mv, None, None));
                    }
                }
            }
            while let Some(undo) = undos.pop() {
                pos.unmake(undo);
                stack.pop();
                assert_eq!(stack.evaluate(&net, &pos), evaluate_afresh(&net, &pos));
            }
        }
        assert!(checked > 1000, "{checked}");
    }
}
