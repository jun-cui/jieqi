//! Results (rule 10).

use core::fmt;
use core::str::FromStr;

use jieqi_board::Side;

/// Who won.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Outcome {
    /// Red won.
    RedWin,
    /// Black won.
    BlackWin,
    /// Nobody won (和棋).
    Draw,
}

impl Outcome {
    /// Every outcome.
    pub const ALL: [Outcome; 3] = [Outcome::RedWin, Outcome::BlackWin, Outcome::Draw];

    /// The outcome when `side` wins.
    pub const fn win(side: Side) -> Outcome {
        match side {
            Side::Red => Outcome::RedWin,
            Side::Black => Outcome::BlackWin,
        }
    }

    /// The side that won.
    pub const fn winner(self) -> Option<Side> {
        match self {
            Outcome::RedWin => Some(Side::Red),
            Outcome::BlackWin => Some(Side::Black),
            Outcome::Draw => None,
        }
    }

    /// What `side` scores: 1 for a win, ½ for a draw and 0 for a loss.
    pub fn score(self, side: Side) -> f64 {
        match self.winner() {
            Some(winner) if winner == side => 1.0,
            Some(_) => 0.0,
            None => 0.5,
        }
    }

    /// The name used in records and messages.
    pub const fn name(self) -> &'static str {
        match self {
            Outcome::RedWin => "red-win",
            Outcome::BlackWin => "black-win",
            Outcome::Draw => "draw",
        }
    }
}

/// Why a game ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Reason {
    /// The loser is under jiang and has no legal move (将死, rule 8.1).
    Kill,
    /// The loser has no legal move without being under jiang (困毙, rule 8.1).
    Trap,
    /// The loser could not change its move: every move it had was forbidden, one of them for
    /// perpetual jiang (长将, rule 9.9).
    PerpetualJiang,
    /// The loser could not change its move: every move it had was forbidden, none of them for
    /// perpetual jiang, so for perpetual chase (长捉, rule 9.9).
    PerpetualChase,
    /// A position repeated, and neither side was the offender (rule 9.7).
    Repetition,
    /// 120 moves were played without a capture (自然限着, rule 8.3).
    MoveLimit,
    /// Only the two Generals are left (rule 8.4).
    BareGenerals,
    /// The loser resigned (认输, rule 8.5).
    Resignation,
    /// The players agreed to a draw (议和, rule 8.6).
    Agreement,
    /// The loser ran out of time (超时, rule 8.7).
    Time,
    /// The arbiter declared a loss for a breach of the rules (判负, rule 8.8).
    Forfeit,
    /// The arbiter decided outside the rules.
    Adjudication,
}

impl Reason {
    /// Every reason.
    pub const ALL: [Reason; 12] = [
        Reason::Kill,
        Reason::Trap,
        Reason::PerpetualJiang,
        Reason::PerpetualChase,
        Reason::Repetition,
        Reason::MoveLimit,
        Reason::BareGenerals,
        Reason::Resignation,
        Reason::Agreement,
        Reason::Time,
        Reason::Forfeit,
        Reason::Adjudication,
    ];

    /// Whether the board decides this (rules 8.1 to 8.4 and 9), rather than a player, the
    /// clock or the arbiter.
    pub const fn is_decided_by_board(self) -> bool {
        match self {
            Reason::Kill
            | Reason::Trap
            | Reason::PerpetualJiang
            | Reason::PerpetualChase
            | Reason::Repetition
            | Reason::MoveLimit
            | Reason::BareGenerals => true,
            Reason::Resignation
            | Reason::Agreement
            | Reason::Time
            | Reason::Forfeit
            | Reason::Adjudication => false,
        }
    }

    /// Whether this can be the reason for `outcome`.
    pub const fn fits(self, outcome: Outcome) -> bool {
        let draw = matches!(outcome, Outcome::Draw);
        match self {
            Reason::Repetition | Reason::MoveLimit | Reason::BareGenerals | Reason::Agreement => {
                draw
            }
            Reason::Adjudication => true,
            _ => !draw,
        }
    }

    /// The name used in records and messages.
    pub const fn name(self) -> &'static str {
        match self {
            Reason::Kill => "kill",
            Reason::Trap => "trap",
            Reason::PerpetualJiang => "perpetual-jiang",
            Reason::PerpetualChase => "perpetual-chase",
            Reason::Repetition => "repetition",
            Reason::MoveLimit => "move-limit",
            Reason::BareGenerals => "bare-generals",
            Reason::Resignation => "resignation",
            Reason::Agreement => "agreement",
            Reason::Time => "time",
            Reason::Forfeit => "forfeit",
            Reason::Adjudication => "adjudication",
        }
    }
}

/// The text is not the name of an outcome or of a reason.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResultError;

impl fmt::Display for ResultError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("unknown outcome or reason")
    }
}

impl core::error::Error for ResultError {}

impl fmt::Display for Outcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(self.name())
    }
}

impl FromStr for Outcome {
    type Err = ResultError;

    fn from_str(text: &str) -> Result<Outcome, ResultError> {
        Outcome::ALL.into_iter().find(|outcome| outcome.name() == text).ok_or(ResultError)
    }
}

impl fmt::Display for Reason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(self.name())
    }
}

impl FromStr for Reason {
    type Err = ResultError;

    fn from_str(text: &str) -> Result<Reason, ResultError> {
        Reason::ALL.into_iter().find(|reason| reason.name() == text).ok_or(ResultError)
    }
}

/// How a game ended: an outcome and a reason that fits it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GameResult {
    outcome: Outcome,
    reason: Reason,
}

impl GameResult {
    /// The result with this outcome and reason, if they fit together.
    pub const fn new(outcome: Outcome, reason: Reason) -> Option<GameResult> {
        if reason.fits(outcome) { Some(GameResult { outcome, reason }) } else { None }
    }

    pub(crate) const fn win(side: Side, reason: Reason) -> GameResult {
        GameResult { outcome: Outcome::win(side), reason }
    }

    pub(crate) const fn draw(reason: Reason) -> GameResult {
        GameResult { outcome: Outcome::Draw, reason }
    }

    /// Who won.
    pub const fn outcome(&self) -> Outcome {
        self.outcome
    }

    /// Why the game ended.
    pub const fn reason(&self) -> Reason {
        self.reason
    }
}

impl fmt::Display for GameResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} {}", self.outcome, self.reason)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_round_trip() {
        for outcome in Outcome::ALL {
            assert_eq!(outcome.name().parse(), Ok(outcome));
        }
        for reason in Reason::ALL {
            assert_eq!(reason.name().parse(), Ok(reason));
        }
        assert_eq!("win".parse::<Reason>(), Err(ResultError));
        assert_eq!("red".parse::<Outcome>(), Err(ResultError));
    }

    #[test]
    fn reasons_only_go_with_the_outcomes_they_fit() {
        let fitting = |outcome| {
            let reasons =
                Reason::ALL.into_iter().filter(|r| GameResult::new(outcome, *r).is_some());
            reasons.map(Reason::name).collect::<Vec<_>>().join(" ")
        };
        let win = "kill trap perpetual-jiang perpetual-chase resignation time forfeit adjudication";
        assert_eq!(fitting(Outcome::RedWin), win);
        assert_eq!(fitting(Outcome::BlackWin), win);
        let draw = "repetition move-limit bare-generals agreement adjudication";
        assert_eq!(fitting(Outcome::Draw), draw);
        assert_eq!(GameResult::win(Side::Black, Reason::Kill).to_string(), "black-win kill");
        assert_eq!(Outcome::win(Side::Red).score(Side::Red), 1.0);
        assert_eq!(Outcome::win(Side::Red).score(Side::Black), 0.0);
        assert_eq!(Outcome::Draw.score(Side::Black), 0.5);
    }
}
