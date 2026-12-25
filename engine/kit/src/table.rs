//! A game held by an arbiter, each side seeing only its own view, as in self-play and in matches
//! run inside one program; and the tally of a match.

use jieqi_core::{
    Game, Layout, Move, MoveCode, Outcome, Pool, Position, Reason, Record, RecordResult, Ruleset,
    Side, View, draw_layout, seeded_layout,
};
use serde_json::{Value, json};

use crate::rng::Rng;

/// A game in progress, with each side's view of it. Each side searches its own view, exactly as
/// it would over the engine protocol: it knows the identities of the dark pieces it captured,
/// not those of its own pieces the opponent took. The arbiter supplies every reveal from the
/// layout.
pub struct Table {
    /// The arbiter's game, which holds the layout.
    pub arbiter: Game,
    views: [Game; 2],
}

impl Table {
    /// A game from the start with a layout drawn from `rng`, or from a seed.
    pub fn new(rng: &mut Rng, seed: Option<&str>) -> Table {
        let start = Position::start();
        match seed {
            Some(seed) => {
                let layout = seeded_layout(&start, seed).expect("a non-empty seed");
                Table::with_layout(start, layout)
            }
            None => Table::from_position(start, rng),
        }
    }

    /// A game from any position, its dark pieces dealt anew from its pools, which both sides know.
    pub fn from_position(start: Position, rng: &mut Rng) -> Table {
        let layout = draw_layout(&start, &mut || (rng.next_u64() >> 32) as u32);
        Table::with_layout(start, layout)
    }

    fn with_layout(start: Position, layout: Layout) -> Table {
        let arbiter = Game::with_layout(start.clone(), layout, Ruleset::JIEQI).expect("a layout");
        let views = [Game::new(start.clone(), Ruleset::JIEQI), Game::new(start, Ruleset::JIEQI)];
        Table { arbiter, views }
    }

    /// The game as `side` knows it.
    pub fn view(&self, side: Side) -> &Game {
        &self.views[side.index()]
    }

    /// Plays a move, sending each side its own view of the outcome.
    pub fn play(&mut self, mv: Move) {
        let played = *self.arbiter.play(MoveCode::decision(mv)).expect("a legal move");
        for side in Side::ALL {
            let code = played.code_for(View::of(side), self.arbiter.rules());
            self.views[side.index()].play(code).expect("the same move in each view");
        }
    }

    /// The pools as each side knows them and as they are: Red's as Red knows it, Red's true one
    /// (which Black knows), Black's as Black knows it, Black's true one.
    pub fn pools(&self) -> [Pool; 4] {
        let truth = self.arbiter.position();
        [
            self.views[0].position().pool(Side::Red),
            truth.pool(Side::Red),
            self.views[1].position().pool(Side::Black),
            truth.pool(Side::Black),
        ]
    }

    /// The outcome of the game, a draw if it was cut off before the rules decided it.
    pub fn outcome(&self) -> Outcome {
        self.arbiter.result().map_or(Outcome::Draw, |r| r.outcome())
    }
}

/// An arbiter's record of a finished game, one line, for looking at it in a GUI. A game the
/// rules did not decide is adjudicated a draw by `adjudicator`.
pub fn game_record(game: &Game, red: &str, black: &str, event: &str, adjudicator: &str) -> String {
    let mut record = Record::new(game, View::Arbiter);
    record.tags.insert("event".into(), event.into());
    record.tags.insert("red".into(), red.into());
    record.tags.insert("black".into(), black.into());
    record.tags.insert("site".into(), "local".into());
    if record.result.is_none() {
        record.result = Some(RecordResult {
            outcome: Outcome::Draw,
            reason: Reason::Adjudication,
            by: Some(adjudicator.into()),
            note: Some("move cap reached".into()),
        });
    }
    record.to_jgrl()
}

/// The result of a match, from the first player's side.
#[derive(Clone, Debug, Default)]
pub struct MatchResult {
    /// Wins, draws and losses of the first player.
    pub wdl: [u64; 3],
    /// For each layout played twice: how many pairs scored 0, ½, 1, 1½ and 2 for the first
    /// player.
    pub pentanomial: [u64; 5],
}

impl MatchResult {
    /// Counts a pair of games on one layout: the outcomes with the first player as Red and as
    /// Black.
    pub fn add_pair(&mut self, outcomes: [Outcome; 2]) {
        let mut points = 0.0;
        for (outcome, side) in outcomes.into_iter().zip(Side::ALL) {
            points += outcome.score(side);
            let column = match outcome.winner() {
                Some(winner) if winner == side => 0,
                None => 1,
                Some(_) => 2,
            };
            self.wdl[column] += 1;
        }
        self.pentanomial[(points * 2.0).round() as usize] += 1;
    }

    /// The first player's score: a win counts 1 and a draw ½, over all games played.
    pub fn score(&self) -> f64 {
        let games = self.wdl.iter().sum::<u64>().max(1) as f64;
        (self.wdl[0] as f64 + 0.5 * self.wdl[1] as f64) / games
    }

    /// The summary a match command prints, with the players' names and the time it took.
    pub fn summary(&self, a: &str, b: &str, seconds: f64) -> Value {
        json!({
            "a": a,
            "b": b,
            "games": self.wdl.iter().sum::<u64>(),
            "wins": self.wdl[0],
            "draws": self.wdl[1],
            "losses": self.wdl[2],
            "pentanomial": self.pentanomial,
            "score": self.score(),
            "seconds": seconds,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pairs_count_from_the_first_players_side() {
        let mut result = MatchResult::default();
        // Won as Red, drew as Black: 1½ points.
        result.add_pair([Outcome::RedWin, Outcome::Draw]);
        // Lost as Red, won as Black: 1 point.
        result.add_pair([Outcome::BlackWin, Outcome::BlackWin]);
        assert_eq!(result.wdl, [2, 1, 1]);
        assert_eq!(result.pentanomial, [0, 0, 1, 1, 0]);
        assert_eq!(result.score(), 0.625);
    }

    #[test]
    fn each_side_sees_only_its_own_captures() {
        let mut table = Table::new(&mut Rng::new(1), Some("demo"));
        // Red's piece on h2 takes the dark piece on h9: Red is told what it was, Black is not.
        table.play(Move::parse("h2h9").unwrap());
        let red = table
            .view(Side::Red)
            .moves()
            .last()
            .unwrap()
            .code_for(View::Red, table.arbiter.rules());
        let black = table
            .view(Side::Black)
            .moves()
            .last()
            .unwrap()
            .code_for(View::Black, table.arbiter.rules());
        assert_eq!(red.to_string(), "h2h9=S:A");
        assert_eq!(black.to_string(), "h2h9=S:?");
        assert_eq!(table.outcome(), Outcome::Draw, "an unfinished game counts as a draw");
    }
}
