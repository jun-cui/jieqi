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
//! Summing the piece features afresh starts from the last sums of the same view with the same
//! bucket, whatever position they were of: a General steps to and fro between few points, and
//! most of the other pieces are still where they were.
//!
//! Four evaluations in five are of positions right after a reveal, and a chance node evaluates
//! five of its outcomes on average. The outcomes of a reveal differ only in the piece that
//! arrives: the point it left, the piece it took and the lines it opened and closed are the same.
//! So a reveal is applied in two steps, and the sums between them are kept for the outcomes that
//! follow.

use jieqi_core::{Board, Move, MoveCode, Piece, PieceType, Side};

use super::features::{Delta, Facts, MAX_ACTIVE, ORIENTATIONS, Orientation, Raw, stack_of};
use super::threats::{MAX_CHANGES, MAX_THREATS, Threat, ThreatDelta, ThreatList};
use super::{HALF, L1, Network, Row};
use crate::pos::Pos;

/// The sums of one kind of features in both sides' views.
#[derive(Clone)]
#[repr(C, align(64))]
struct Sums<const N: usize> {
    values: [[i16; N]; 2],
    computed: [bool; 2],
}

impl<const N: usize> Sums<N> {
    const EMPTY: Sums<N> = Sums { values: [[0; N]; 2], computed: [false; 2] };
}

/// The sums at one ply.
#[derive(Clone)]
struct Entry {
    pieces: Sums<L1>,
    threats: Sums<HALF>,
}

impl Entry {
    const EMPTY: Entry = Entry { pieces: Sums::EMPTY, threats: Sums::EMPTY };

    #[inline(always)]
    fn invalidate(&mut self) {
        self.pieces.computed = [false; 2];
        self.threats.computed = [false; 2];
    }
}

/// What one move changed.
#[derive(Clone)]
struct Change {
    pieces: Delta,
    threats: ThreatDelta,
    /// How far `threats` has been worked out. It is only when an evaluation needs it: about half
    /// the moves the search makes lead to no evaluation that updates through them (a table
    /// cutoff right after the move, say), and the attacks a move changes are the dearest part
    /// of making it.
    progress: Progress,
    /// The position before the move, by its board, key and limit count, and the move, to work the
    /// attacks out from and to know another outcome of the same reveal by; no move for a pass.
    board: Board,
    key: u64,
    limit: u32,
    mv: Option<Move>,
    reveal: Option<PieceType>,
    /// The sides whose view became mirrored or stopped being so: their threat sums have to be
    /// computed afresh.
    mirrored: [bool; 2],
}

/// How much of a move's changes among the attacks has been worked out.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Progress {
    Nothing,
    /// What does not depend on the piece that arrives.
    Left,
    Everything,
}

impl Change {
    /// Works out the attacks the move changes, as far as that is not done yet.
    #[inline(always)]
    fn ensure_threats(&mut self) {
        let Some(mv) = self.mv else { return };
        if self.progress == Progress::Everything {
            return;
        }
        if self.progress == Progress::Nothing {
            self.threats.leave(&self.board, mv);
        }
        let landed = self.reveal.or(self.board.moves_as(mv.from())).expect("a piece to move");
        self.threats.land(&self.board, mv, landed);
        self.progress = Progress::Everything;
    }
}

/// The last sums of the piece features for one of the views, and the facts they are of.
#[derive(Clone)]
#[repr(C, align(64))]
struct Kept {
    values: [i16; L1],
    facts: Facts,
}

impl Kept {
    /// The sums without any feature.
    fn empty(net: &Network) -> Kept {
        Kept { values: net.weights.bias.0, facts: Facts::NONE }
    }
}

/// How far back an earlier sum is still worth updating from, rather than summing afresh.
const MAX_REPLAY: usize = 12;

/// The entries of every ply, and the changes that lead from one to the next.
pub struct AccumulatorStack {
    entries: Vec<Entry>,
    /// The sums between the two steps of the reveal that led to each ply: with what all its
    /// outcomes share applied to the entry before it.
    between: Vec<Entry>,
    changes: Vec<Change>,
    /// By [`Orientation::number`]; empty until a network first evaluates with it.
    kept: Vec<Kept>,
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
        AccumulatorStack::with_depth(crate::score::MAX_PLY + 16)
    }

    /// A stack for a root position and the `depth - 1` plies after it.
    fn with_depth(depth: usize) -> AccumulatorStack {
        let change = Change {
            pieces: Delta::NONE,
            threats: ThreatDelta::NONE,
            progress: Progress::Nothing,
            board: Board::start(),
            key: 0,
            limit: 0,
            mv: None,
            reveal: None,
            mirrored: [false; 2],
        };
        AccumulatorStack {
            entries: vec![Entry::EMPTY; depth],
            between: vec![Entry::EMPTY; depth],
            changes: vec![change; depth],
            kept: Vec::new(),
            top: 0,
        }
    }

    /// Starts again from a new position, or with a new network.
    pub fn reset(&mut self) {
        self.top = 0;
        self.entries[0].invalidate();
        self.kept.clear();
        // What is kept between outcomes belongs to the last search.
        for change in &mut self.changes {
            change.mv = None;
        }
    }

    /// Records a move about to be made in `pos`, which is as for [`Pos::make`].
    #[inline(always)]
    pub fn push(&mut self, pos: &Pos, code: MoveCode) {
        self.top += 1;
        self.entries[self.top].invalidate();
        let mv = code.mv;
        let change = &mut self.changes[self.top];
        change.pieces.set(pos, code);
        change.reveal = code.reveal;
        let before = (Some(mv), pos.key(), pos.limit());
        if code.reveal.is_some() && (change.mv, change.key, change.limit) == before {
            // Another outcome of the reveal that was here last.
            if change.progress == Progress::Everything {
                change.progress = Progress::Left;
            }
            return;
        }
        (change.mv, change.key, change.limit) = before;
        change.board.clone_from(pos.board());
        change.progress = Progress::Nothing;
        change.mirrored = [false; 2];
        if let Piece::Revealed(us, PieceType::General) = pos.mover(mv) {
            change.mirrored[us.index()] = (mv.from().column() > 4) != (mv.to().column() > 4);
        }
        self.between[self.top].invalidate();
    }

    /// Records a pass, which changes nothing but the side to move.
    #[inline(always)]
    pub fn push_null(&mut self) {
        self.top += 1;
        self.entries[self.top].invalidate();
        let change = &mut self.changes[self.top];
        change.pieces = Delta::NONE;
        change.threats = ThreatDelta::NONE;
        change.mv = None;
        change.reveal = None;
        change.mirrored = [false; 2];
        self.between[self.top].invalidate();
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
            let view = Orientation::new(side, pos.board().general(side));
            self.update(net, pos, view);
            self.update_threats(net, pos, view);
        }
        let us = pos.turn();
        let stack = stack_of(pos.piece_count(), pos.board().dark().count());
        let Entry { pieces, threats } = &self.entries[self.top];
        let sums = |side: Side| (&pieces.values[side.index()], &threats.values[side.index()]);
        net.output(sums(us), sums(us.opponent()), stack)
    }

    fn update(&mut self, net: &Network, pos: &Pos, view: Orientation) {
        let p = view.perspective().index();
        if self.entries[self.top].pieces.computed[p] {
            return;
        }
        // The first change to apply.
        let mut first = self.top;
        loop {
            let refresh = first == 0 || self.changes[first].pieces.refresh[p];
            if refresh || self.top - first >= MAX_REPLAY {
                self.refresh(net, pos, view);
                return;
            }
            if self.between[first].pieces.computed[p] || self.entries[first - 1].pieces.computed[p]
            {
                break;
            }
            first -= 1;
        }
        for i in first..=self.top {
            let (before, after) = self.entries.split_at_mut(i);
            let (before, after) = (&before[i - 1].pieces, &mut after[0].pieces);
            let change = &self.changes[i];
            if change.reveal.is_none() {
                apply(net, before, after, change.pieces.whole(), view);
                continue;
            }
            let between = &mut self.between[i].pieces;
            if !between.computed[p] {
                apply(net, before, between, change.pieces.shared(), view);
            }
            apply(net, between, after, change.pieces.own(), view);
        }
    }

    /// Sums the piece features of `view`'s side afresh, from the last sums of a like view.
    fn refresh(&mut self, net: &Network, pos: &Pos, view: Orientation) {
        if self.kept.is_empty() {
            self.kept.resize(ORIENTATIONS, Kept::empty(net));
        }
        let kept = &mut self.kept[view.number()];
        let now = Facts::of(pos);
        let (mut sub, mut add) = ([0; MAX_ACTIVE], [0; MAX_ACTIVE]);
        let (mut subs, mut adds) = (0, 0);
        kept.facts.compare(
            &now,
            |raw| {
                if let Some(f) = view.index(raw) {
                    sub[subs] = f;
                    subs += 1;
                }
            },
            |raw| {
                if let Some(f) = view.index(raw) {
                    add[adds] = f;
                    adds += 1;
                }
            },
        );
        kept.facts = now;
        let p = view.perspective().index();
        let sums = &mut self.entries[self.top].pieces;
        update_sums(
            &kept.values,
            &mut sums.values[p],
            &net.weights.pieces,
            &sub[..subs],
            &add[..adds],
        );
        kept.values = sums.values[p];
        sums.computed[p] = true;
    }

    fn update_threats(&mut self, net: &Network, pos: &Pos, view: Orientation) {
        let p = view.perspective().index();
        if self.entries[self.top].threats.computed[p] {
            return;
        }
        let mut first = self.top;
        loop {
            let change = &mut self.changes[first];
            change.ensure_threats();
            let refresh = first == 0 || change.mirrored[p] || change.threats.overflow;
            if refresh || self.top - first >= MAX_REPLAY {
                self.refresh_threats(net, pos, view);
                return;
            }
            if self.between[first].threats.computed[p]
                || self.entries[first - 1].threats.computed[p]
            {
                break;
            }
            first -= 1;
        }
        for i in first..=self.top {
            let (before, after) = self.entries.split_at_mut(i);
            let (before, after) = (&before[i - 1].threats, &mut after[0].threats);
            let change = &self.changes[i];
            if change.reveal.is_none() {
                apply_threats(net, before, after, change.threats.whole(), view);
                continue;
            }
            let between = &mut self.between[i].threats;
            if !between.computed[p] {
                apply_threats(net, before, between, change.threats.shared(), view);
            }
            apply_threats(net, between, after, change.threats.own(), view);
        }
    }

    fn refresh_threats(&mut self, net: &Network, pos: &Pos, view: Orientation) {
        let list = ThreatList::of(pos.board());
        let threats = list.as_slice();
        let mut add = [0; MAX_THREATS];
        for (f, &threat) in add.iter_mut().zip(threats) {
            *f = view.threat_index(threat);
        }
        let p = view.perspective().index();
        let sums = &mut self.entries[self.top].threats;
        let none = [0; HALF];
        update_sums(&none, &mut sums.values[p], &net.weights.threats, &[], &add[..threats.len()]);
        sums.computed[p] = true;
    }
}

/// Sets `after` to `before` less the rows of the features `sub` plus those of `add`, in one pass:
/// each stretch of the sums is loaded once, has every row applied to it, and is stored once. Rows
/// of bytes are widened to 16 bits as they are added.
#[inline(always)]
fn update_sums<const N: usize, W: Copy>(
    before: &[i16; N],
    after: &mut [i16; N],
    rows: &[Row<W, N>],
    sub: &[u32],
    add: &[u32],
) where
    i16: From<W>,
{
    const STRETCH: usize = 128;
    for c in (0..N).step_by(STRETCH) {
        let mut sums = [0i16; STRETCH];
        sums.copy_from_slice(&before[c..c + STRETCH]);
        for &f in sub {
            for (sum, &w) in sums.iter_mut().zip(&rows[f as usize].0[c..c + STRETCH]) {
                *sum = sum.wrapping_sub(i16::from(w));
            }
        }
        for &f in add {
            for (sum, &w) in sums.iter_mut().zip(&rows[f as usize].0[c..c + STRETCH]) {
                *sum = sum.wrapping_add(i16::from(w));
            }
        }
        after[c..c + STRETCH].copy_from_slice(&sums);
    }
}

/// Works out the piece sums of `view`'s side after a step from those before it, which ends the
/// facts `removed` and starts `added`.
#[inline(always)]
fn apply(
    net: &Network,
    before: &Sums<L1>,
    after: &mut Sums<L1>,
    (removed, added): (&[Raw], &[Raw]),
    view: Orientation,
) {
    let p = view.perspective().index();
    let (mut sub, mut add) = ([0; 5], [0; 2]);
    let (sub, add) = (number(removed, &mut sub, view), number(added, &mut add, view));
    update_sums(&before.values[p], &mut after.values[p], &net.weights.pieces, sub, add);
    after.computed[p] = true;
}

/// Writes the features of some facts into `out` and returns those written.
#[inline(always)]
fn number<'a>(facts: &[Raw], out: &'a mut [u32], view: Orientation) -> &'a [u32] {
    let mut n = 0;
    for feature in facts.iter().filter_map(|&raw| view.index(raw)) {
        out[n] = feature;
        n += 1;
    }
    &out[..n]
}

/// Works out the threat sums of `view`'s side after a step from those before it, which ends the
/// attacks `removed` and starts `added`.
#[inline(always)]
fn apply_threats(
    net: &Network,
    before: &Sums<HALF>,
    after: &mut Sums<HALF>,
    (removed, added): (&[Threat], &[Threat]),
    view: Orientation,
) {
    let p = view.perspective().index();
    let (mut sub, mut add) = ([0; MAX_CHANGES], [0; MAX_CHANGES]);
    for (f, &threat) in sub.iter_mut().zip(removed) {
        *f = view.threat_index(threat);
    }
    for (f, &threat) in add.iter_mut().zip(added) {
        *f = view.threat_index(threat);
    }
    let (sub, add) = (&sub[..removed.len()], &add[..added.len()]);
    update_sums(&before.values[p], &mut after.values[p], &net.weights.threats, sub, add);
    after.computed[p] = true;
}

/// The network's output for a position, summed from scratch: what the stack has to agree with. Its
/// own stack holds one ply, since setting up one for a search (some 2 MB) takes far longer than the
/// evaluation.
pub fn evaluate_afresh(net: &Network, pos: &Pos) -> i32 {
    AccumulatorStack::with_depth(1).evaluate(net, pos)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pos::PosUndo;
    use jieqi_core::{Disclosure, Position};
    use jieqi_engine_kit::rng::Rng;

    /// A line of moves, each made on the stack as well.
    struct Line {
        net: Network,
        pos: Pos,
        stack: AccumulatorStack,
        undos: Vec<PosUndo>,
        /// How many evaluations have been compared.
        checked: usize,
    }

    impl Line {
        fn make(&mut self, code: MoveCode) {
            self.stack.push(&self.pos, code);
            self.undos.push(self.pos.make(code));
        }

        fn unmake(&mut self) {
            self.pos.unmake(self.undos.pop().unwrap());
            self.stack.pop();
        }

        /// The stack agrees with sums from scratch.
        fn check(&mut self) {
            let afresh = evaluate_afresh(&self.net, &self.pos);
            assert_eq!(self.stack.evaluate(&self.net, &self.pos), afresh);
            self.checked += 1;
        }

        /// The same after a pass.
        fn check_pass(&mut self) {
            self.stack.push_null();
            self.pos.pass();
            self.check();
            self.pos.pass();
            self.stack.pop();
        }
    }

    #[test]
    fn updates_agree_with_sums_from_scratch() {
        let mut line = Line {
            net: Network::randomized(3),
            pos: Pos::new(&Position::start()),
            stack: AccumulatorStack::new(),
            undos: Vec::new(),
            checked: 0,
        };
        for game in 0..12 {
            let mut rng = Rng::new(game);
            line.stack.reset();
            for ply in 0..200 {
                line.check();
                let board = line.pos.board();
                let moves = board.legal_moves();
                if moves.is_empty() {
                    break;
                }
                let mv = moves[rng.below(moves.len())];
                // Any identity in the pool of a dark piece's side.
                let mut identity = |piece: Option<Piece>| {
                    let pool = line.pos.pool(piece.filter(|piece| piece.is_dark())?.side());
                    let (identity, _) = pool.iter().nth(rng.below(pool.distinct() as usize))?;
                    Some(identity)
                };
                let code = MoveCode {
                    mv,
                    reveal: identity(board.piece(mv.from())),
                    disclosure: identity(board.piece(mv.to())).map(Disclosure::Told),
                };
                // A chance node looks at every outcome of a reveal in turn, some of them deeper.
                if let Some(played) = code.reveal {
                    for (identity, _) in line.pos.pool(line.pos.turn()).iter() {
                        if identity == played {
                            continue;
                        }
                        line.make(MoveCode { reveal: Some(identity), ..code });
                        if identity.index() % 3 != 0 {
                            line.check();
                        }
                        let board = line.pos.board();
                        let is_capture = |mv: Move| board.piece(mv.to()).is_some();
                        let replies = board.legal_moves();
                        let reply =
                            replies.iter().find(|m| is_capture(**m) && !board.is_dark(m.from()));
                        if let Some(&reply) = reply {
                            line.make(MoveCode::decision(reply));
                            line.check();
                            line.unmake();
                        }
                        line.unmake();
                    }
                    // Then it passes, where the outcomes were.
                    line.check_pass();
                }
                line.make(code);
                // Now and then evaluate only every other ply, so updates span several moves.
                if ply % 3 == 0 {
                    line.check_pass();
                }
                // And now and then not at all, for longer stretches.
                if ply % 7 == 3 {
                    for _ in 0..2 {
                        let board = line.pos.board();
                        let moves = board.legal_moves();
                        let quiet = |m: &&Move| !board.is_dark(m.from()) && !board.is_dark(m.to());
                        let Some(&mv) = moves.iter().find(quiet) else { break };
                        line.make(MoveCode::decision(mv));
                    }
                }
            }
            while !line.undos.is_empty() {
                line.unmake();
                line.check();
            }
        }
        assert!(line.checked > 5000, "{}", line.checked);
    }
}
