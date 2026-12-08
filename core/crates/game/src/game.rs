//! Games: playing moves and ending by the rules (rules 8 and 9).

use core::fmt;

use jieqi_board::{Move, MoveList, Piece, Side, Undo};

use crate::layout::{Layout, LayoutError};
use crate::move_code::{Disclosure, MoveCode};
use crate::position::{MOVE_LIMIT, MoveError, Position};
use crate::repetition::{cannot_change, forbidden, forbidden_moves, repetition_result};
use crate::result::{GameResult, Reason};
use crate::ruleset::{Ruleset, View};

/// The result the rules give in a position, if the game is over (rule 8.9).
///
/// `stretch` holds the moves since the last irreversible one (see [`repetition_result`]).
pub fn rule_result(position: &Position, stretch: &[Undo]) -> Option<GameResult> {
    let board = position.board();
    let turn = board.turn();
    if !board.has_legal_move() {
        let reason = if board.is_under_jiang(turn) { Reason::Kill } else { Reason::Trap };
        return Some(GameResult::win(turn.opponent(), reason));
    }
    // A repetition without an offender is a draw, even if every move after it would be
    // forbidden; only then is a side that cannot change its move lost (rule 9.9).
    if let Some(result) = repetition_result(board, stretch) {
        return Some(result);
    }
    if let Some(offence) = cannot_change(board, stretch) {
        return Some(GameResult::win(turn.opponent(), offence));
    }
    if position.limit_count() >= MOVE_LIMIT {
        return Some(GameResult::draw(Reason::MoveLimit));
    }
    // Both sides always have their General.
    (board.occupied().count() == 2).then(|| GameResult::draw(Reason::BareGenerals))
}

/// A move that was played in a game.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Played {
    /// The outcome, as far as the holder of the game knows it.
    pub code: MoveCode,
    /// The side that moved.
    pub side: Side,
    /// What was captured.
    pub captured: Option<Piece>,
    /// Whether the move gave jiang.
    pub jiang: bool,
}

impl Played {
    /// The outcome as it is written for `view` (spec 5, section 4.3).
    pub fn code_for(&self, view: View, rules: Ruleset) -> MoveCode {
        let mut code = self.code;
        if code.disclosure.is_some() && !view.is_told(self.side, rules) {
            code.disclosure = Some(Disclosure::Unknown);
        }
        code
    }
}

/// A game, as the arbiter or any other party knows it.
///
/// The arbiter's game has a layout, which supplies the outcome of every move. Any other game is
/// played from outcomes that its holder is told.
#[derive(Clone, Debug)]
pub struct Game {
    rules: Ruleset,
    start: Position,
    layout: Option<Layout>,
    position: Position,
    moves: Vec<Played>,
    /// The moves since the last irreversible one (rule 9.2).
    stretch: Vec<Undo>,
    result: Option<GameResult>,
}

impl Game {
    /// A game from `start`.
    pub fn new(mut start: Position, rules: Ruleset) -> Game {
        start.set_confined(rules.confined);
        Game {
            rules,
            position: start.clone(),
            layout: None,
            moves: Vec::new(),
            stretch: Vec::new(),
            result: rule_result(&start, &[]),
            start,
        }
    }

    /// The arbiter's game from `start`, if the layout fits that position.
    pub fn with_layout(
        start: Position,
        layout: Layout,
        rules: Ruleset,
    ) -> Result<Game, LayoutError> {
        layout.validate(&start)?;
        Ok(Game { layout: Some(layout), ..Game::new(start, rules) })
    }

    /// The ruleset.
    pub const fn rules(&self) -> Ruleset {
        self.rules
    }

    /// The starting position.
    pub const fn start(&self) -> &Position {
        &self.start
    }

    /// The layout, in the arbiter's game.
    pub const fn layout(&self) -> Option<&Layout> {
        self.layout.as_ref()
    }

    /// The current position.
    pub const fn position(&self) -> &Position {
        &self.position
    }

    /// The side to move.
    pub const fn turn(&self) -> Side {
        self.position.turn()
    }

    /// The moves played.
    pub fn moves(&self) -> &[Played] {
        &self.moves
    }

    /// The moves since the last capture or reveal, as [`rule_result`] takes them.
    pub fn stretch(&self) -> &[Undo] {
        &self.stretch
    }

    /// How the game ended, if it has.
    pub const fn result(&self) -> Option<GameResult> {
        self.result
    }

    /// The legal moves: those rules 3 to 6 allow, less those the repetition rules forbid
    /// (rule 9.8). None once the game is over.
    pub fn legal_moves(&self) -> MoveList {
        let mut moves = MoveList::new();
        if self.result.is_none() {
            let board = self.position.board();
            for &mv in &board.legal_moves() {
                if forbidden(board, &self.stretch, mv).is_none() {
                    moves.push(mv);
                }
            }
        }
        moves
    }

    /// The moves that rules 3 to 6 allow in the current position but the repetition rules
    /// forbid, each with the offence it would commit (rule 9.8). They do not depend on whether
    /// the game is over; after a loss by rule 9.9 they are why.
    pub fn forbidden_moves(&self) -> Vec<(Move, Reason)> {
        forbidden_moves(self.position.board(), &self.stretch)
    }

    /// Plays a move. In the arbiter's game a decision is enough, and whatever else the code
    /// says has to agree with the layout. In any other game the code has to be an outcome.
    pub fn play(&mut self, code: MoveCode) -> Result<&Played, PlayError> {
        if self.result.is_some() {
            return Err(PlayError::Over);
        }
        let code = self.outcome(code)?;
        let board = self.position.board();
        if board.is_legal(code.mv)
            && let Some(offence) = forbidden(board, &self.stretch, code.mv)
        {
            return Err(PlayError::Forbidden(offence));
        }
        let side = self.turn();
        let undo = self.position.play(code)?.board();
        if undo.is_irreversible() {
            self.stretch.clear();
        } else {
            self.stretch.push(undo);
        }
        let jiang = self.position.board().is_under_jiang(side.opponent());
        self.moves.push(Played { code, side, captured: undo.captured(), jiang });
        self.result = rule_result(&self.position, &self.stretch);
        Ok(&self.moves[self.moves.len() - 1])
    }

    /// The outcome of a decision, which the layout supplies in the arbiter's game.
    fn outcome(&self, mut code: MoveCode) -> Result<MoveCode, PlayError> {
        if let Some(layout) = &self.layout {
            let board = self.position.board();
            let dark = |point| if board.is_dark(point) { layout.identity(point) } else { None };
            let reveal = dark(code.mv.from());
            if code.reveal.is_some() && code.reveal != reveal {
                return Err(PlayError::AgainstLayout);
            }
            let captured = dark(code.mv.to()).map(Disclosure::Told);
            match code.disclosure {
                None | Some(Disclosure::Unknown) if captured.is_some() => {}
                given if given == captured => {}
                _ => return Err(PlayError::AgainstLayout),
            }
            (code.reveal, code.disclosure) = (reveal, captured);
        }
        if self.rules.open_capture && code.disclosure == Some(Disclosure::Unknown) {
            return Err(PlayError::OpenCapture);
        }
        Ok(code)
    }

    /// Ends the game for a reason that the board does not decide: resignation, agreement, time,
    /// forfeit or adjudication.
    pub fn end(&mut self, result: GameResult) -> Result<(), PlayError> {
        if self.result.is_some() {
            return Err(PlayError::Over);
        }
        if result.reason().is_decided_by_board() {
            return Err(PlayError::NotOver);
        }
        self.result = Some(result);
        Ok(())
    }

    /// The current position as `view` knows it: without the capture disclosures that the view
    /// is not told. It never holds more than the view is entitled to, and all of that in the
    /// arbiter's game.
    pub fn position_for(&self, view: View) -> Position {
        let mut pools = self.position.pools();
        for played in &self.moves {
            if let Some(identity) = played.code.told()
                && !view.is_told(played.side, self.rules)
            {
                pools[played.side.opponent().index()].add(identity);
            }
        }
        self.position.with_pools(pools)
    }

    /// The moves as they are written for `view`.
    pub fn codes_for(&self, view: View) -> impl Iterator<Item = MoveCode> {
        self.moves.iter().map(move |played| played.code_for(view, self.rules))
    }
}

/// Why a move was not played, or a game not ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlayError {
    /// The game is over.
    Over,
    /// The move does not fit the position.
    Move(MoveError),
    /// The code says something else than the layout.
    AgainstLayout,
    /// Under `open-capture`, every capture disclosure is known.
    OpenCapture,
    /// The result is decided by the board, which does not show it.
    NotOver,
    /// The repetition rules forbid the move: it would repeat a position with the mover as the
    /// offender, by perpetual jiang or perpetual chase (rule 9.8). Another one must be played.
    Forbidden(Reason),
}

impl From<MoveError> for PlayError {
    fn from(error: MoveError) -> PlayError {
        PlayError::Move(error)
    }
}

impl fmt::Display for PlayError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PlayError::Over => f.write_str("the game is over"),
            PlayError::Move(error) => error.fmt(f),
            PlayError::AgainstLayout => f.write_str("the outcome is not the one the layout gives"),
            PlayError::OpenCapture => {
                f.write_str("under open-capture every capture disclosure is known")
            }
            PlayError::NotOver => {
                f.write_str("the board decides this result, and does not show it")
            }
            PlayError::Forbidden(offence) => write!(
                f,
                "the move is forbidden: it would repeat the position with the mover as the \
                 offender by {offence} (rule 9.8), so another move must be played"
            ),
        }
    }
}

impl core::error::Error for PlayError {}
