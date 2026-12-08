//! Errors.

use std::fmt;

use jieqi_game::{GameResult, LayoutError, PlayError};

/// Why text is not a record, or a record does not hold up (spec 5, section 5).
#[derive(Debug)]
pub enum RecordError {
    /// The text is not JSON, or does not have the shape of a record.
    Json(serde_json::Error),
    /// The name of a tag or of an annotation member is not written in lower_snake_case.
    Name(String),
    /// The arbiter's record has no layout.
    NoLayout,
    /// The record holds a layout, a salt or a seed, but it is not the arbiter's.
    Secret,
    /// The layout does not fit the starting position.
    Layout(LayoutError),
    /// The seed is empty, or produces another layout.
    Seed,
    /// The salt or the commitment does not have the right form.
    Hex,
    /// The commitment is not one to this layout with this salt, or there is none.
    Commitment,
    /// A move, counted from 1, cannot be played.
    Move(usize, PlayError),
    /// A move, counted from 1, is not written as the outcome it had.
    Outcome(usize),
    /// A move, counted from 1, discloses a captured piece that the view is not told about, or
    /// leaves out one that it is.
    Disclosure(usize),
    /// The game is over, but the record has another result or none.
    Result(GameResult),
    /// The board does not show the result that the record claims.
    Claim,
    /// The reason does not go with the outcome.
    Reason,
    /// An adjudication does not say who decided.
    Adjudicator,
    /// An annotation, counted from 1, has a place, a visibility or a member it cannot have.
    Annotation(usize),
}

impl fmt::Display for RecordError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RecordError::Json(error) => error.fmt(f),
            RecordError::Name(name) => write!(f, "{name:?} is not written in lower_snake_case"),
            RecordError::NoLayout => f.write_str("an arbiter's record must give the layout"),
            RecordError::Secret => {
                f.write_str("only an arbiter's record may hold a layout, a salt or a seed")
            }
            RecordError::Layout(error) => error.fmt(f),
            RecordError::Seed => f.write_str("the seed does not produce this layout"),
            RecordError::Hex => {
                f.write_str("a salt or commitment is 64 lowercase hexadecimal digits")
            }
            RecordError::Commitment => {
                f.write_str("the commitment does not match the board, the layout and the salt")
            }
            RecordError::Move(number, error) => write!(f, "move {number}: {error}"),
            RecordError::Outcome(number) => {
                write!(f, "move {number} is not written as the outcome it had")
            }
            RecordError::Disclosure(number) => {
                write!(f, "move {number} discloses more or less than the view is told")
            }
            RecordError::Result(result) => {
                write!(f, "the game ended as {result}, which the record must give as its result")
            }
            RecordError::Claim => f.write_str("the board does not show the result of the record"),
            RecordError::Reason => f.write_str("the reason does not go with the outcome"),
            RecordError::Adjudicator => f.write_str("an adjudication must say who decided"),
            RecordError::Annotation(number) => write!(f, "annotation {number} is not valid"),
        }
    }
}

impl std::error::Error for RecordError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            RecordError::Json(error) => Some(error),
            RecordError::Layout(error) => Some(error),
            RecordError::Move(_, error) => Some(error),
            _ => None,
        }
    }
}
