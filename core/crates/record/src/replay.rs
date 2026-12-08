//! Checking records by replaying them.

use jieqi_game::{Game, GameResult, Layout, Reason, View};
use jieqi_shuffle::{Commitment, Salt, seeded_layout};

use crate::error::RecordError;
use crate::json::{is_annotation_member, is_lower_snake_case};
use crate::record::{Record, RecordResult, Shuffle};

impl Record {
    /// Replays the record, making every check that a reader has to make (spec 5, section 5),
    /// and returns the game.
    pub fn replay(&self) -> Result<Game, RecordError> {
        if let Some(name) = self.tags.keys().find(|name| !is_lower_snake_case(name)) {
            return Err(RecordError::Name(name.clone()));
        }
        let mut game = self.new_game()?;
        self.play_moves(&mut game)?;
        self.check_result(&mut game)?;
        self.check_annotations()?;
        Ok(game)
    }

    /// The game before the first move, after checking the shuffle.
    fn new_game(&self) -> Result<Game, RecordError> {
        let none = Shuffle::default();
        let Shuffle { commitment, layout, salt, seed } = self.shuffle.as_ref().unwrap_or(&none);
        let commitment = commitment.as_deref().map(str::parse::<Commitment>).transpose();
        let commitment = commitment.map_err(|_| RecordError::Hex)?;
        if self.view != View::Arbiter {
            if layout.is_some() || salt.is_some() || seed.is_some() {
                return Err(RecordError::Secret);
            }
            return Ok(Game::new(self.start.clone(), self.rules));
        }
        let letters = layout.as_deref().filter(|letters| !letters.is_empty());
        let layout = Layout::parse(letters.ok_or(RecordError::NoLayout)?, self.start.board())
            .map_err(RecordError::Layout)?;
        let game = Game::with_layout(self.start.clone(), layout.clone(), self.rules)
            .map_err(RecordError::Layout)?;
        if let Some(seed) = seed
            && seeded_layout(&self.start, seed) != Ok(layout.clone())
        {
            return Err(RecordError::Seed);
        }
        if let Some(salt) = salt {
            let salt: Salt = salt.parse().map_err(|_| RecordError::Hex)?;
            let expected = Commitment::new(&self.start, &layout, &salt);
            if commitment.is_some_and(|commitment| commitment != expected) {
                return Err(RecordError::Commitment);
            }
        }
        Ok(game)
    }

    fn play_moves(&self, game: &mut Game) -> Result<(), RecordError> {
        for (i, &code) in self.moves.iter().enumerate() {
            let number = i + 1;
            let is_told = self.view.is_told(game.turn(), self.rules);
            let played = game.play(code).map_err(|error| RecordError::Move(number, error))?;
            let is_disclosed = code.told().is_some();
            if code.disclosure.is_some() && is_disclosed != is_told {
                return Err(RecordError::Disclosure(number));
            }
            if played.code != code {
                return Err(RecordError::Outcome(number));
            }
        }
        Ok(())
    }

    fn check_result(&self, game: &mut Game) -> Result<(), RecordError> {
        let claimed = self.result.as_ref();
        match game.result() {
            Some(result) => match claimed.map(|claimed| (claimed.outcome, claimed.reason)) {
                Some(claimed) if claimed == (result.outcome(), result.reason()) => Ok(()),
                _ => Err(RecordError::Result(result)),
            },
            None => match claimed {
                Some(claimed) => game.end(claimed.check()?).map_err(|_| RecordError::Claim),
                None => Ok(()),
            },
        }
    }

    fn check_annotations(&self) -> Result<(), RecordError> {
        for (i, annotation) in self.annotations.iter().enumerate() {
            let in_range = annotation.after <= self.moves.len();
            let is_visible = annotation.visibility.is_none_or(|view| self.view.covers(view));
            let are_valid = annotation.members.iter().all(|(name, value)| {
                is_lower_snake_case(name) && is_annotation_member(name, value)
            });
            if !(in_range && is_visible && are_valid) {
                return Err(RecordError::Annotation(i + 1));
            }
        }
        Ok(())
    }

    /// Checks the record against a shuffle that the arbiter has opened (spec 6, section 5): the
    /// record is valid, the commitment is one to this layout, and every reveal and every
    /// disclosed capture agrees with it. If so, no identity was changed during the game.
    pub fn verify(&self, layout: &str, salt: &Salt) -> Result<(), RecordError> {
        self.replay()?;
        let layout = Layout::parse(layout, self.start.board()).map_err(RecordError::Layout)?;
        let commitment = self.shuffle.as_ref().and_then(|shuffle| shuffle.commitment.as_deref());
        let expected = Commitment::new(&self.start, &layout, salt).to_string();
        if commitment != Some(expected.as_str()) {
            return Err(RecordError::Commitment);
        }
        let mut game = Game::with_layout(self.start.clone(), layout, self.rules)
            .map_err(RecordError::Layout)?;
        for (i, &code) in self.moves.iter().enumerate() {
            game.play(code).map_err(|error| RecordError::Move(i + 1, error))?;
        }
        Ok(())
    }
}

impl RecordResult {
    /// The result, if its parts go together.
    fn check(&self) -> Result<GameResult, RecordError> {
        let no_one = self.by.as_deref().is_none_or(str::is_empty);
        if self.reason == Reason::Adjudication && no_one {
            return Err(RecordError::Adjudicator);
        }
        GameResult::new(self.outcome, self.reason).ok_or(RecordError::Reason)
    }
}
