//! The search's numbers in one place, so that matches can play one setting against another
//! (`makojie-ab match --params-a ... --params-b ...`) without rebuilding the program.
//!
//! Every parameter is a whole number; the defaults are the values the search plays with. A list
//! such as `"rfp_margin=70,partial=0"` changes some of them; `makojie-ab params` prints them all.

macro_rules! params {
    ($($(#[doc = $doc:literal])+ $name:ident: $default:expr,)*) => {
        /// The search's parameters.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub struct Params {
            $($(#[doc = $doc])+ pub $name: i32,)*
        }

        impl Default for Params {
            fn default() -> Params {
                Params { $($name: $default,)* }
            }
        }

        impl Params {
            /// Sets the parameter `name`.
            pub fn set(&mut self, name: &str, value: i32) -> Result<(), String> {
                match name {
                    $(stringify!($name) => self.$name = value,)*
                    _ => return Err(format!("no search parameter named \"{name}\"")),
                }
                Ok(())
            }

            /// Every parameter with its value, in order.
            pub fn values(&self) -> Vec<(&'static str, i32)> {
                vec![$((stringify!($name), self.$name),)*]
            }
        }
    };
}

// Where a comment says what something is worth, it is Elo in whole games at 20,000 nodes a move. In
// each pair of 54,000, every feature of the search was on for one side and off for the other, as a
// coin decided (± 1.5), and those that seemed to be worth nothing were measured again in 21,000
// pairs with all the others on (± 2.1). Of the nine that still were, four have been taken out; the
// other five are marked "long": they are worth nothing there, but something in searches of 200,000
// nodes. Nor does any of the numbers want another value: 21 of them were tried at a higher and a
// lower one each in 21,000 more pairs (± 3.1), and none was better.
//
// The margins and reductions had been tuned together before, by SPSA (`makojie-ab tune`) at 20,000
// nodes a move. What suits short searches does not suit longer ones: tuned at 5,000 nodes instead,
// they scored +27 there and nothing at 20,000.
params! {
    /// Late-move pruning: at depth `d`, with `k` dark pieces on the board, a node skips the quiet
    /// moves after its first `lmp_base + lmp_dark · k + d²`, or after half as many unless its
    /// evaluation improves. A Jieqi position has many pieces with many moves, dark ones above
    /// all, and the order the histories give them is far from sure. But how many are worth a look
    /// depends on how many are dark: one fixed number that keeps a third of the moves that are
    /// best on the whole gains 10 ± 6 Elo from positions with at most 4 dark pieces, and loses
    /// 47 ± 9 in whole games.
    lmp_base: 5,
    /// See `lmp_base`.
    lmp_dark: 2,
    /// The deepest node that late-move pruning applies to.
    lmp_depth: 6,
    /// Reverse futility pruning's margin per ply.
    rfp_margin: 99,
    /// The deepest node that reverse futility pruning applies to.
    rfp_depth: 6,
    /// Futility pruning: a quiet move is skipped when the evaluation plus
    /// `fut_base + fut_margin · depth` cannot reach alpha.
    fut_base: 144,
    /// Futility pruning's margin per ply.
    fut_margin: 145,
    /// The deepest node that futility pruning applies to.
    fut_depth: 4,
    /// A quiet move that loses more than this by static exchange, times the depth squared, is
    /// skipped (+2). The deeper the node, the more the piece has to be worth: at depths 4 and 5
    /// only a Chariot is, and beyond none.
    see_quiet: 30,
    /// Whether late-move pruning, futility pruning and `see_quiet` spare a move that gives jiang
    /// (1) or not (0): +19.
    spare_jiang: 1,
    /// Null move: the reduction is `nmp_base + depth / nmp_div + min((eval - beta) / nmp_eval, 3)`.
    nmp_base: 3,
    /// See `nmp_base`.
    nmp_div: 3,
    /// See `nmp_base` (long).
    nmp_eval: 378,
    /// Null move from this depth on.
    nmp_depth: 3,
    /// The aspiration window's first half-width (+15).
    asp_delta: 35,
    /// Late-move reductions: `lmr_base / 100 + ln(depth) · ln(count) / (lmr_div / 100)`.
    lmr_base: 61,
    /// See `lmr_base`.
    lmr_div: 196,
    /// They change by a ply for every this much history of a quiet move (long),
    lmr_hist: 7279,
    /// are this much smaller for one that takes a piece from an attacked point to one that is not
    /// (long),
    lmr_escape: 1,
    /// and are a ply larger once more than this many of the positions after the node's moves have
    /// cut off (+2).
    lmr_cutoffs: 2,
    /// Internal iterative reduction: a node with no move from the table, on the main line or
    /// expected to cut, is searched a ply less deeply from this depth on (+3).
    iir_depth: 4,
    /// Singular extensions from this depth on: the table's move is searched a ply deeper where
    /// every other move, searched half as deep, falls short of its score by
    /// `se_margin · depth` (+5).
    se_depth: 7,
    /// See `se_depth`.
    se_margin: 2,
    /// Singular extensions only with at most this many dark pieces on the board: with more, one
    /// more ply of reveals costs far more than it shows.
    se_dark: 10,
    /// The history bonus of a move that caused a cutoff at depth `d`:
    /// `hist_mul · d² + hist_add · d`, at most `hist_max`.
    hist_mul: 16,
    /// See `hist_mul`.
    hist_add: 32,
    /// See `hist_mul`.
    hist_max: 1600,
    /// The share of the histories, in percent, that is kept from one search to the next (+39).
    hist_keep: 70,
    /// The quiescence search tries the captures of dark pieces whose victim is worth at least
    /// this (a revealed Horse, Chariot or Cannon at 400), scoring each outcome by evaluation
    /// alone; 0 for none (+17). Without them, a Chariot that a dark piece could take was safe as
    /// far as the quiescence search could see.
    qs_dark: 400,
    /// Whether the first ply of the quiescence search tries quiet moves that give jiang (1) or
    /// not (0): +4.
    qs_jiang: 1,
    /// A reveal that is to be searched from two to this many plies deep fails low without a
    /// search where its outcomes, by the table or else by their static evaluations, average
    /// `reveal_margin` below alpha (+10).
    reveal_depth: 6,
    /// See `reveal_depth`; in thousandths of a point.
    reveal_margin: 25,
    /// From this depth on, the outcomes of a reveal but the most likely are searched two plies
    /// less deep than it, not one (+3).
    chance_deep: 5,
    /// Where a reveal needs more than a yes or no, on the main line above all, each outcome is
    /// first searched in a window that reaches this far from the score it is expected to have; 0
    /// for the widest that matters (+8).
    chance_asp: 40,
    /// Static evaluations are corrected by this many percent, for each side, of how far off those
    /// with its Horses, Chariots, Cannons and General on the same points have been (+2),
    corr_pieces: 30,
    /// and by this many of how far off those after the same move have been (+1).
    corr_moved: 40,
    /// What a search finds holds the corrections of the evaluations that it rests on, and where
    /// pieces only shuffle, those are the node's own. So what is learned would feed on itself, the
    /// more the longer the search and the game: once, in self-play with nothing hidden, a side
    /// that expected 0.71 scored 0.52. Therefore this many percent of the correction that the node
    /// itself was given are taken off what its search found.
    corr_own: 70,
    /// A search of depth `d` moves each of these by `d / corr_slowness` toward what it found.
    corr_slowness: 48,
    /// This many percent of the luck of each side's last reveal is taken out of whether the
    /// evaluation improves: a Chariot that came out of a dark piece says nothing about the moves
    /// (long).
    improving_luck: 100,
    /// When a search is stopped in the middle of an iteration, the root moves that iteration
    /// has already searched count (1) or not (0): a move found better than the last iteration's
    /// best is played (+13).
    partial: 1,
    /// With a fixed time for the move, the share of it (per mille) after which no new iteration
    /// is started. The move's time is its own, and with `partial` an unfinished iteration is not
    /// wasted, so the search goes on until the time is up.
    fixed_soft: 1000,
    /// With a clock, a move takes this many percent of its share of the time left while 16 or
    /// more pieces are dark, where more search is worth little. As 50, 125 and 140 the three
    /// scored +12 ± 6 Elo against 100 each (6,000 games at 6 s and 60 ms a move, counted in
    /// nodes).
    clock_opening: 45,
    /// The same with 5 to 15 dark pieces.
    clock_middle: 135,
    /// The same with at most 4.
    clock_late: 140,
    /// With a clock, a move takes this many percent more time after a change of the best move,
    /// half as many after another iteration, and so on (`pace.rs`). With the next three, larger
    /// shares and a later hard limit: +8 ± 6 Elo (4,800 games at 1,000,000 nodes and 10,000 a
    /// move).
    clock_change: 90,
    /// Half this many percent more when the best move has just changed, and less when it has
    /// stayed the same for 6 iterations.
    clock_settle: 65,
    /// Half this many percent more when no nodes went into the best move, and less when all did.
    clock_effort: 85,
    /// This many percent less where the game is won or lost, and fewer the more open it is.
    clock_decided: 70,
    /// With at most 15 dark pieces, this many percent more for every doubling of the 35,000 nodes
    /// that the four before were chosen with, up to five of them. Long searches have mostly
    /// settled: without this, one of a million nodes took a third less of its share, and in games
    /// at 3 minutes and 2 seconds a move the clock stood still at 90 seconds.
    clock_long: 10,
}

impl Params {
    /// The defaults changed by a list of `name=value` separated by commas.
    pub fn parse(text: &str) -> Result<Params, String> {
        let mut params = Params::default();
        for item in text.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let (name, value) =
                item.split_once('=').ok_or_else(|| format!("\"{item}\" is not name=value"))?;
            let value =
                value.trim().parse().map_err(|_| format!("{name}: cannot read \"{value}\""))?;
            params.set(name.trim(), value)?;
        }
        Ok(params)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parameters_are_read_and_listed() {
        let p = Params::parse("rfp_margin=70, lmp_base=30").unwrap();
        assert_eq!(p, Params { rfp_margin: 70, lmp_base: 30, ..Params::default() });
        assert!(p.values().contains(&("rfp_margin", 70)));
        assert_eq!(Params::parse("").unwrap(), Params::default());
        assert!(Params::parse("nothing=1").is_err());
        assert!(Params::parse("rfp_margin").is_err());
        assert!(Params::parse("rfp_margin=x").is_err());
    }
}
