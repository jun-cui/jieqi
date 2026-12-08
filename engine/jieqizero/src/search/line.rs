//! The positions of a search: its root as the view knows it, and the line a simulation follows
//! from there, with what the rules and the network need to know about it.

use jieqi_core::{
    Board, Layout, Move, MoveCode, MoveKind, PieceType, Position, Ruleset, Side, Undo, Verdict,
    View, span_verdict,
};
use jieqi_engine_kit::search::Root;

use crate::encode::{HISTORY, Knowledge, Occupancy, Repetition, occupancy};

/// The kind of a move, as nodes keep it: 0 idle, 1 chase, 2 jiang, 3 a capture or a reveal.
pub fn move_kind(before: &Board, after: &Board, irreversible: bool) -> u8 {
    if irreversible {
        return 3;
    }
    match MoveKind::of(before, after) {
        MoveKind::Idle => 0,
        MoveKind::Chase => 1,
        MoveKind::Jiang => 2,
    }
}

/// The repetition state of the position on `board`, reached by the moves `stretch` since the
/// last capture or reveal, whose kinds are `kinds`.
pub fn repetition_of(board: &Board, stretch: &[Undo], kinds: &[u8]) -> Repetition {
    let key = board.key();
    let occurrences = stretch.iter().filter(|undo| undo.key() == key).count() as u32;
    let mut jiang = [0u32; 2];
    let mut pressure = [0u32; 2];
    let us = board.turn();
    let n = kinds.len();
    // The last move was the opponent's, the one before it the side to move's, and so on.
    for (side, first) in [(us.opponent(), 1), (us, 2)] {
        let (mut gives_jiang, mut presses) = (true, true);
        let mut back = first;
        while back <= n && (gives_jiang || presses) {
            let kind = kinds[n - back];
            gives_jiang &= kind == 2;
            presses &= kind == 1 || kind == 2;
            jiang[side.index()] += u32::from(gives_jiang);
            pressure[side.index()] += u32::from(presses);
            back += 2;
        }
    }
    Repetition { occurrences, stretch: stretch.len() as u32, jiang, pressure }
}

/// The root of a search: the position as its view knows it, and what came before.
#[derive(Clone, Debug)]
pub struct Context {
    /// The view.
    pub view: View,
    /// The ruleset.
    pub rules: Ruleset,
    /// The position.
    pub position: Position,
    /// The layout, in the arbiter's view.
    pub layout: Option<Layout>,
    /// The moves since the last capture or reveal.
    pub stretch: Vec<Undo>,
    /// The kind of each of those moves.
    pub kinds: Vec<u8>,
    /// The positions before the root, the latest first.
    pub history: Vec<Occupancy>,
    /// The last move and the one before.
    pub last_moves: [Option<Move>; 2],
    /// The game's moves as the view knows them, when the root belongs to a game.
    pub moves: Vec<MoveCode>,
    /// The game's starting position, when the root belongs to a game.
    pub start: Option<Position>,
}

impl Context {
    /// The context of a search's root.
    pub fn new(root: &Root, rules: Ruleset) -> Context {
        let mut position = root.position.clone();
        position.set_confined(rules.confined);
        let stretch = root.stretch.to_vec();
        // The boards before each move of the stretch, from the root back.
        let mut boards = vec![position.board().clone()];
        for undo in stretch.iter().rev() {
            let mut board = boards.last().expect("a board").clone();
            board.unmake_move(*undo);
            boards.push(board);
        }
        let k = stretch.len();
        let kinds = (0..k).map(|i| move_kind(&boards[k - i], &boards[k - i - 1], false)).collect();
        let mut history: Vec<Occupancy> = Vec::new();
        let mut moves = Vec::new();
        let last_moves;
        if let Some(game) = root.game {
            moves = game.moves().iter().map(|played| played.code).collect();
            // The game is replayed for the boards before the root.
            let mut replay = game.start().clone();
            replay.set_confined(rules.confined);
            let n = moves.len();
            for (i, code) in moves.iter().enumerate() {
                if i + HISTORY >= n {
                    history.push(occupancy(replay.board()));
                }
                replay.make_move(code.mv, code.reveal, code.told());
            }
            history.reverse();
            last_moves =
                [n.checked_sub(1).map(|i| moves[i].mv), n.checked_sub(2).map(|i| moves[i].mv)];
        } else {
            history = boards[1..].iter().take(HISTORY).map(occupancy).collect();
            last_moves = [
                stretch.last().map(|u| u.mv()),
                stretch.len().checked_sub(2).map(|i| stretch[i].mv()),
            ];
        }
        Context {
            view: root.view,
            rules,
            position,
            layout: root.layout.cloned(),
            stretch,
            kinds,
            history,
            last_moves,
            moves,
            start: root.game.map(|game| game.start().clone()),
        }
    }

    /// Whose knowledge the tree's pools are, for a node where `side` is to move.
    pub fn knowledge(&self, side: Side) -> Knowledge {
        match self.view {
            View::Arbiter => Knowledge::Arbiter,
            View::Public => Knowledge::Public,
            view if view == View::of(side) => Knowledge::Mover,
            _ => Knowledge::Opponent,
        }
    }

    /// The identity of the dark piece on `point`, in the arbiter's view.
    pub fn known(&self, board: &Board, point: jieqi_core::Point) -> Option<PieceType> {
        if board.is_dark(point) {
            self.layout.as_ref().and_then(|l| l.identity(point))
        } else {
            None
        }
    }
}

/// The line a simulation follows: the position it has reached, and the moves that led there.
pub struct Line {
    /// The position, as the view knows it.
    pub position: Position,
    /// The moves since the last capture or reveal, the root's stretch included.
    pub stretch: Vec<Undo>,
    /// The kind of each.
    pub kinds: Vec<u8>,
    /// The positions the line passed through, the latest last.
    pub passed: Vec<Occupancy>,
    /// The last move and the one before.
    pub last_moves: [Option<Move>; 2],
    /// Moves made from the root.
    pub depth: usize,
}

impl Line {
    /// The line at the root.
    pub fn new(context: &Context) -> Line {
        Line {
            position: context.position.clone(),
            stretch: context.stretch.clone(),
            kinds: context.kinds.clone(),
            passed: Vec::new(),
            last_moves: context.last_moves,
            depth: 0,
        }
    }

    /// The board.
    pub fn board(&self) -> &Board {
        self.position.board()
    }

    /// Makes a move whose kind is already known; `told` is the identity of a captured dark piece
    /// if the view is told it.
    pub fn play(&mut self, mv: Move, reveal: Option<PieceType>, told: Option<PieceType>, kind: u8) {
        self.passed.push(occupancy(self.position.board()));
        let undo = self.position.make_move(mv, reveal, told);
        if undo.board().is_irreversible() {
            self.stretch.clear();
            self.kinds.clear();
        } else {
            self.stretch.push(undo.board());
            self.kinds.push(kind);
        }
        self.last_moves = [Some(mv), self.last_moves[0]];
        self.depth += 1;
    }

    /// The kind `mv` would have, played now.
    pub fn kind_of(&self, mv: Move, reveal: Option<PieceType>) -> u8 {
        let board = self.position.board();
        let irreversible = board.is_dark(mv.from()) || board.piece(mv.to()).is_some();
        if irreversible {
            return 3;
        }
        let mut after = board.clone();
        after.make_move(mv, reveal);
        move_kind(board, &after, false)
    }

    /// The positions before this one, the latest first: the line's, then the root's.
    pub fn history<'a>(&'a self, context: &'a Context, n: usize) -> Vec<Occupancy> {
        self.passed.iter().rev().chain(context.history.iter()).take(n).copied().collect()
    }

    /// The repetition state.
    pub fn repetition(&self) -> Repetition {
        repetition_of(self.position.board(), &self.stretch, &self.kinds)
    }

    /// If the position occurred before since the last capture or reveal, what the repetition
    /// rules make of that cycle, as the tree sees it: a draw, a win for the side to move if its
    /// opponent is the offender and has just gone round (it would have to break the cycle), or
    /// nothing if the side to move is the offender, which has to change its move.
    pub fn cycle(&self) -> Option<f32> {
        let board = self.position.board();
        let key = board.key();
        let n = self.stretch.len();
        let mut i = n;
        while i > 0 {
            i -= 1;
            let distance = n - i;
            if distance >= 4 && distance.is_multiple_of(2) && self.stretch[i].key() == key {
                return match span_verdict(board, &self.stretch[i..]) {
                    Verdict::Draw => Some(0.5),
                    Verdict::Offender(side, _) if side != board.turn() => Some(1.0),
                    Verdict::Offender(..) => None,
                };
            }
        }
        None
    }
}
