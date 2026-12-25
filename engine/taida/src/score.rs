//! Scores: what the search compares, and what chance nodes average.
//!
//! A score is a whole number on a logistic scale. Outside the bands of proven results, `s`
//! stands for the expected score (EV, win 1, draw ½, loss 0) `1 / (1 + e^(-s / 400))`: 0 is an
//! even game, +400 about 73 % and -400 about 27 %. Comparing scores is comparing expected
//! scores, so alpha-beta can work on them directly, while chance nodes convert them to
//! expected scores, average, and convert back. The logistic scale keeps its resolution in
//! clearly won positions, where an expected score close to 1 would not.
//!
//! Proven results are kept apart: `MATE - n` is a win by rule 8.1 (kill or trap) `n` moves
//! from the root, and `-MATE + n` the corresponding loss. They are proofs that hold for every
//! reveal, so a chance node only gets one when every outcome has one.

use std::sync::LazyLock;

/// A score, from the point of view of the side to move.
pub type Score = i32;

/// How many score units make one unit of the logit of the expected score.
pub const SCALE: f64 = 400.0;

/// An even position, and every draw by rule.
pub const DRAW: Score = 0;

/// The largest score that is not a proven result. It stands for an expected score within
/// 2 · 10⁻⁹ of 1, which leaves doubles enough resolution to average scores near it.
pub const EVAL_MAX: Score = 8_000;

/// A win by rule 8.1 at the root itself. Wins further away score less.
pub const MATE: Score = 30_000;

/// The deepest ply the search reaches.
pub const MAX_PLY: usize = 246;

/// Scores from here up are proven wins, and from minus this down proven losses.
pub const MATE_BAND: Score = MATE - MAX_PLY as Score - 10;

const _: () = assert!(MATE_BAND > EVAL_MAX);

/// More than any score.
pub const INFINITE: Score = MATE + 1;

/// Stands for "no score" where a score is optional, as in the transposition table.
pub const NONE: Score = MATE + 2;

/// The score of a win `ply` moves from the root.
#[inline]
pub const fn mate_in(ply: usize) -> Score {
    MATE - ply as Score
}

/// The score of a loss `ply` moves from the root.
#[inline]
pub const fn mated_in(ply: usize) -> Score {
    -MATE + ply as Score
}

/// Whether the score is a proven win.
#[inline]
pub const fn is_win(score: Score) -> bool {
    score >= MATE_BAND
}

/// Whether the score is a proven loss.
#[inline]
pub const fn is_loss(score: Score) -> bool {
    score <= -MATE_BAND
}

/// Whether the score is a proven win or loss.
#[inline]
pub const fn is_proven(score: Score) -> bool {
    is_win(score) || is_loss(score)
}

/// The expected scores of the scores from `-EVAL_MAX` to `EVAL_MAX`: chance nodes ask for several
/// each, and a table answers in a fraction of the time an exponential takes.
static EVS: LazyLock<Box<[f64]>> = LazyLock::new(|| {
    (-EVAL_MAX..=EVAL_MAX).map(|s| 1.0 / (1.0 + (-f64::from(s) / SCALE).exp())).collect()
});

/// The expected score a score stands for: exactly 1 for proven wins and 0 for proven losses.
#[inline]
pub fn ev(score: Score) -> f64 {
    if is_win(score) {
        1.0
    } else if is_loss(score) {
        0.0
    } else {
        EVS[(score.clamp(-EVAL_MAX, EVAL_MAX) + EVAL_MAX) as usize]
    }
}

/// The logit of an expected score in score units, unrounded and unclamped.
#[inline]
fn logit(ev: f64) -> f64 {
    (ev / (1.0 - ev)).ln() * SCALE
}

/// The score nearest to an expected score, short of the proven bands.
#[inline]
pub fn from_ev(ev: f64) -> Score {
    if ev.is_nan() || ev <= 0.0 {
        return -EVAL_MAX;
    }
    if ev >= 1.0 {
        return EVAL_MAX;
    }
    (logit(ev).round() as Score).clamp(-EVAL_MAX, EVAL_MAX)
}

/// The highest score whose expected score is at most `ev`: a child that scores at most this
/// cannot lift the average above `ev`. Below 0 nothing qualifies and the result is
/// `-INFINITE`; from 1 up everything does and it is `INFINITE`.
#[inline]
pub fn floor_score(ev: f64) -> Score {
    if ev < 0.0 || ev.is_nan() {
        -INFINITE
    } else if ev >= 1.0 {
        INFINITE
    } else if ev == 0.0 {
        // Only proven losses have an expected score of exactly 0.
        -MATE_BAND
    } else {
        let s = logit(ev).floor();
        if s >= f64::from(EVAL_MAX) {
            EVAL_MAX
        } else if s < -f64::from(EVAL_MAX) {
            -MATE_BAND
        } else {
            s as Score
        }
    }
}

/// The lowest score whose expected score is at least `ev`: the counterpart of [`floor_score`].
#[inline]
pub fn ceil_score(ev: f64) -> Score {
    if ev <= 0.0 || ev.is_nan() {
        -INFINITE
    } else if ev > 1.0 {
        INFINITE
    } else if ev == 1.0 {
        // Only proven wins have an expected score of exactly 1.
        MATE_BAND
    } else {
        let s = logit(ev).ceil();
        if s > f64::from(EVAL_MAX) {
            MATE_BAND
        } else if s <= -f64::from(EVAL_MAX) {
            -EVAL_MAX
        } else {
            s as Score
        }
    }
}

/// A proven result as the engine protocol reports it (spec 7, section 6): `n > 0` when the
/// side to move wins within `n` of its own moves whatever is revealed, `-n` when it loses within
/// `n` of the opponent's moves.
pub fn kill_moves(score: Score) -> Option<i32> {
    if is_win(score) {
        let plies = MATE - score;
        Some((plies + 1) / 2)
    } else if is_loss(score) {
        let plies = MATE + score;
        Some(-(plies + 1) / 2)
    } else {
        None
    }
}

/// A score as the transposition table keeps it: proven results counted from the node instead
/// of from the root.
#[inline]
pub const fn to_tt(score: Score, ply: usize) -> Score {
    if is_win(score) {
        score + ply as Score
    } else if is_loss(score) {
        score - ply as Score
    } else {
        score
    }
}

/// A score from the transposition table, counted from the root again.
#[inline]
pub const fn from_tt(score: Score, ply: usize) -> Score {
    if score == NONE {
        NONE
    } else if is_win(score) {
        score - ply as Score
    } else if is_loss(score) {
        score + ply as Score
    } else {
        score
    }
}

/// An expected score rounded to four decimals for the engine protocol.
pub fn rounded_ev(score: Score) -> f64 {
    (ev(score) * 10_000.0).round() / 10_000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expected_scores_round_trip() {
        for s in (-EVAL_MAX..=EVAL_MAX).step_by(7) {
            let e = ev(s);
            assert!((0.0..=1.0).contains(&e));
            assert_eq!(from_ev(e), s, "{s}");
        }
        assert_eq!(ev(0), 0.5);
        assert_eq!(ev(mate_in(3)), 1.0);
        assert_eq!(ev(mated_in(3)), 0.0);
        assert!(ev(EVAL_MAX) < 1.0 && ev(-EVAL_MAX) > 0.0);
    }

    #[test]
    fn floors_and_ceilings_bracket() {
        for i in 1..1000 {
            let e = f64::from(i) / 1000.0;
            let (f, c) = (floor_score(e), ceil_score(e));
            assert!(ev(f) <= e + 1e-12 && ev(c) >= e - 1e-12, "{e}");
            assert!(c - f <= 1);
        }
        assert_eq!(floor_score(-0.1), -INFINITE);
        assert_eq!(floor_score(1.0), INFINITE);
        assert_eq!(ceil_score(0.0), -INFINITE);
        assert_eq!(ceil_score(1.0), MATE_BAND);
        assert_eq!(ceil_score(1.5), INFINITE);
        assert_eq!(floor_score(0.0), -MATE_BAND);
    }

    #[test]
    fn kills_count_own_moves() {
        assert_eq!(kill_moves(mate_in(1)), Some(1));
        assert_eq!(kill_moves(mate_in(3)), Some(2));
        assert_eq!(kill_moves(mated_in(2)), Some(-1));
        assert_eq!(kill_moves(mated_in(4)), Some(-2));
        assert_eq!(kill_moves(EVAL_MAX), None);
    }

    #[test]
    fn table_scores_count_from_the_node() {
        let s = mate_in(10);
        assert_eq!(from_tt(to_tt(s, 4), 4), s);
        assert_eq!(from_tt(to_tt(s, 4), 6), mate_in(12));
        assert_eq!(from_tt(to_tt(-s, 4), 6), mated_in(12));
        assert_eq!(to_tt(123, 9), 123);
    }
}
