//! How much the reveals of a game favored a side, and match scores less that.
//!
//! What a dark piece turns out to be is luck. A judge, any network, can say how much: by what the
//! position is worth with the identity that came, less what it is worth on average over all that
//! could have come. Whatever the judge, that averages zero over all deals, so a game's result
//! less the luck in it is still an unbiased estimate of its expected result, with much of the
//! deal's noise taken out.

use jieqi_core::{Game, MoveCode, Side, View};
use serde_json::{Value, json};

use crate::nnue::accumulator::evaluate_afresh;
use crate::nnue::{Network, output_to_score};
use crate::pos::Pos;
use crate::score::ev;

/// The luck of each move's reveal for Red, in points, from the arbiter's game: for a move of a dark
/// piece, what the identity it turned out to have is worth less the average over all it could
/// have had, weighted by their odds in its true pool, as `judge` sees the position after the move
/// (from the view of the side then to move); for any other move, 0.
pub fn reveal_luck(game: &Game, judge: &Network) -> Vec<f64> {
    let layout = game.layout().expect("the arbiter's game").clone();
    let start = game.start().clone();
    let mut replay = Game::with_layout(start, layout, game.rules()).expect("the same start");
    // Red's expected score.
    let value = |pos: &Pos| {
        let ours = if pos.board().has_legal_move() {
            ev(output_to_score(evaluate_afresh(judge, pos)))
        } else {
            0.0
        };
        if pos.turn() == Side::Red { ours } else { 1.0 - ours }
    };
    let mut lucks = Vec::with_capacity(game.moves().len());
    for played in game.moves() {
        let code = played.code;
        lucks.push(code.reveal.map_or(0.0, |came| {
            let pool = replay.position().pool(played.side);
            let before = Pos::new(&replay.position_for(View::of(played.side.opponent())));
            let (mut average, mut came_out) = (0.0, 0.0);
            for (identity, count) in pool.iter() {
                let mut after = before.clone();
                after.make(MoveCode::revealing(code.mv, identity));
                let value = value(&after);
                average += f64::from(count) / f64::from(pool.size()) * value;
                if identity == came {
                    came_out = value;
                }
            }
            came_out - average
        }));
        replay.play(code).expect("a move that was played");
    }
    lucks
}

/// The first player's points in each pair of a match's games, less the luck in them.
#[derive(Clone, Debug, Default)]
pub struct LuckCorrected {
    pairs: u64,
    sum: f64,
    sum_sq: f64,
}

impl LuckCorrected {
    /// Counts a pair whose two games gave the first player `points` (0 to 2), corrected.
    pub fn add_pair(&mut self, points: f64) {
        self.pairs += 1;
        self.sum += points;
        self.sum_sq += points * points;
    }

    /// The corrected score with its Elo and the half-width of a 95% interval.
    pub fn summary(&self) -> Value {
        let n = self.pairs.max(1) as f64;
        let mean = self.sum / n / 2.0;
        let variance = (self.sum_sq / n / 4.0 - mean * mean).max(0.0);
        let error = 1.96 * (variance / n).sqrt();
        let elo = |score: f64| -400.0 * (1.0 / score.clamp(1e-6, 1.0 - 1e-6) - 1.0).log10();
        json!({
            "score": mean,
            "elo": elo(mean),
            "elo_error": (elo(mean + error) - elo(mean - error)) / 2.0,
        })
    }
}
