//! Rulesets and their modifiers (rule 11), and views (spec 5, section 4).

use core::fmt;
use core::str::FromStr;

use jieqi_board::Side;

/// A ruleset (规则): `jieqi`, with or without modifiers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct Ruleset {
    /// The `open-capture` modifier: the identity of a captured dark piece is shown to both
    /// players and to spectators.
    pub open_capture: bool,
    /// The `confined` modifier: revealed Advisors stay in their palace and revealed Elephants on
    /// their own side of the river, as in Xiangqi.
    pub confined: bool,
}

impl Ruleset {
    /// `jieqi`, without modifiers.
    pub const JIEQI: Ruleset = Ruleset { open_capture: false, confined: false };
    /// `jieqi+open-capture`
    pub const OPEN_CAPTURE: Ruleset = Ruleset { open_capture: true, confined: false };
    /// `jieqi+confined`: from the Xiangqi setup, with every piece revealed, this is Xiangqi.
    pub const CONFINED: Ruleset = Ruleset { open_capture: false, confined: true };
}

impl fmt::Display for Ruleset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match (self.open_capture, self.confined) {
            (false, false) => "jieqi",
            (true, false) => "jieqi+open-capture",
            (false, true) => "jieqi+confined",
            (true, true) => "jieqi+open-capture+confined",
        };
        f.pad(name)
    }
}

/// The name of a ruleset or of a modifier is not known, or a modifier is repeated. A game under
/// such a ruleset has to be refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RulesetError;

impl fmt::Display for RulesetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("unknown ruleset")
    }
}

impl core::error::Error for RulesetError {}

impl FromStr for Ruleset {
    type Err = RulesetError;

    fn from_str(text: &str) -> Result<Ruleset, RulesetError> {
        let mut rules = Ruleset::JIEQI;
        let mut parts = text.split('+');
        if parts.next() != Some("jieqi") {
            return Err(RulesetError);
        }
        for modifier in parts {
            match modifier {
                "open-capture" if !rules.open_capture => rules.open_capture = true,
                "confined" if !rules.confined => rules.confined = true,
                _ => return Err(RulesetError),
            }
        }
        Ok(rules)
    }
}

/// A view (视角): what one party knows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum View {
    /// Everything: the layout, every reveal and every capture disclosure.
    Arbiter,
    /// What is public, and the identities of the Black dark pieces that Red captured.
    Red,
    /// What is public, and the identities of the Red dark pieces that Black captured.
    Black,
    /// The board, every move and every reveal, but no capture disclosures.
    Public,
}

impl View {
    /// Every view.
    pub const ALL: [View; 4] = [View::Arbiter, View::Red, View::Black, View::Public];

    /// The view of the player of `side`.
    pub const fn of(side: Side) -> View {
        match side {
            Side::Red => View::Red,
            Side::Black => View::Black,
        }
    }

    /// Whether this view is `other` or wider than it (spec 5, section 4.2).
    pub fn covers(self, other: View) -> bool {
        self == other || self == View::Arbiter || other == View::Public
    }

    /// Whether this view is told the identity of a dark piece that `capturer` captures.
    pub fn is_told(self, capturer: Side, rules: Ruleset) -> bool {
        rules.open_capture || self == View::Arbiter || self == View::of(capturer)
    }

    /// The name used in records and messages.
    pub const fn name(self) -> &'static str {
        match self {
            View::Arbiter => "arbiter",
            View::Red => "red",
            View::Black => "black",
            View::Public => "public",
        }
    }
}

impl fmt::Display for View {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(self.name())
    }
}

/// The text is not the name of a view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ViewError;

impl fmt::Display for ViewError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a view is arbiter, red, black or public")
    }
}

impl core::error::Error for ViewError {}

impl FromStr for View {
    type Err = ViewError;

    fn from_str(text: &str) -> Result<View, ViewError> {
        View::ALL.into_iter().find(|view| view.name() == text).ok_or(ViewError)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rulesets_round_trip_and_unknown_ones_are_refused() {
        let both = Ruleset { open_capture: true, confined: true };
        for rules in [Ruleset::JIEQI, Ruleset::OPEN_CAPTURE, Ruleset::CONFINED, both] {
            assert_eq!(rules.to_string().parse(), Ok(rules));
        }
        assert_eq!("jieqi+confined+open-capture".parse(), Ok(both));
        assert_eq!(both.to_string(), "jieqi+open-capture+confined");
        for text in [
            "",
            "Jieqi",
            "xiangqi",
            "jieqi+",
            "jieqi+blitz",
            "jieqi+open-capture+open-capture",
            "jieqi+confined+confined",
            "jieqi+open-capture+",
            "open-capture",
            "jieqi +open-capture",
        ] {
            assert_eq!(text.parse::<Ruleset>(), Err(RulesetError), "{text}");
        }
    }

    #[test]
    fn a_confined_game_confines_its_board() {
        let xiangqi = "rheagaehr/9/1c5c1/s1s1s1s1s/9/9/S1S1S1S1S/1C5C1/9/RHEAGAEHR r - - 0 1";
        let start: crate::Position = xiangqi.parse().unwrap();
        let game = crate::Game::new(start.clone(), Ruleset::CONFINED);
        assert!(game.position().board().confined());
        assert_eq!(game.legal_moves().len(), 44);
        let free = crate::Game::new(start, Ruleset::JIEQI);
        assert!(!free.position().board().confined());
        assert_eq!(free.legal_moves().len(), 46);
    }

    #[test]
    fn views_are_ordered_and_know_what_they_should() {
        use View::*;
        for view in View::ALL {
            assert_eq!(view.name().parse(), Ok(view));
            assert!(Arbiter.covers(view) && view.covers(Public) && view.covers(view));
            assert!(view.is_told(Side::Red, Ruleset::OPEN_CAPTURE));
        }
        assert!(!Red.covers(Black) && !Black.covers(Red) && !Public.covers(Red));
        assert!(!Red.covers(Arbiter));
        for (view, told) in [
            (Arbiter, [true, true]),
            (Red, [true, false]),
            (Black, [false, true]),
            (Public, [false, false]),
        ] {
            assert_eq!(Side::ALL.map(|side| view.is_told(side, Ruleset::JIEQI)), told);
        }
        assert_eq!("spectator".parse::<View>(), Err(ViewError));
    }
}
