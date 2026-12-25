//! The search's numbers in one place, so that matches can play one setting against another
//! (`taida match --params-a ... --params-b ...`) without rebuilding the program.
//!
//! Every parameter is a whole number; the defaults are the values the search plays with. A list
//! such as `"rfp_margin=70,partial=0"` changes some of them; `taida params` prints them all.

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

// The margins and reductions below were tuned together by SPSA (`taida tune`): 12,000
// iterations, 24,000 games at 20,000 nodes a move, from the values chosen one at a time before
// ("was"). Against those, the tuned values scored +8 ± 9 Elo at 20,000 nodes a move (4,000
// games), +15 ± 14 at 40,000 and +15 ± 13 at 50 ms a move (2,000 games each). Tuned at 5,000
// nodes instead, they had scored +27 there and nothing at 20,000: what suits short searches does
// not suit longer ones. A second round at 40,000 nodes, on generation 202's network and with the
// seven parameters after `lmr_hist` as well (32,000 games), found nothing more: against the
// values here its own scored 0 ± 9 at 40,000 nodes and +3 ± 9 at 20,000 (4,000 games each),
// −1 ± 13 at 50 ms a move (2,000) and +7 ± 11 at 100,000 nodes (3,000), so these stay.
params! {
    /// Late-move pruning: at depth `d`, with `k` dark pieces on the board, a node skips the quiet
    /// moves after its first `lmp_base + lmp_dark · k + d²`, or after half as many unless its
    /// evaluation improves. A Jieqi position has many pieces with many moves, dark ones above
    /// all, and the order the histories give them is far from sure. With 2 moves at depth 1, as it
    /// once was, the search was 54 Elo weaker at 5,000 nodes. But how many are worth a look
    /// depends on how many are dark: one fixed number that keeps a third of the 19 moves that
    /// were best on the whole gains 10 ± 6 Elo from positions with at most 4 dark pieces, and
    /// loses 47 ± 9 in whole games.
    lmp_base: 5,
    /// See `lmp_base`.
    lmp_dark: 2,
    /// The deepest node that late-move pruning applies to.
    lmp_depth: 6,
    /// Reverse futility pruning's margin per ply (was 80).
    rfp_margin: 99,
    /// The deepest node that reverse futility pruning applies to.
    rfp_depth: 6,
    /// Futility pruning: a quiet move is skipped when the evaluation plus
    /// `fut_base + fut_margin · depth` cannot reach alpha (was 140).
    fut_base: 144,
    /// Futility pruning's margin per ply (was 110).
    fut_margin: 126,
    /// The deepest node that futility pruning applies to.
    fut_depth: 5,
    /// A quiet move that loses more than this by static exchange, times the depth squared, is
    /// skipped: +9 Elo on top of `spare_jiang`, measured like it. The deeper the node, the more
    /// the piece has to be worth: at depths 4 and 5 only a Chariot is, and beyond none.
    see_quiet: 30,
    /// Whether late-move pruning, futility pruning and `see_quiet` spare a move that gives jiang
    /// (1) or not (0): +20 ± 6 Elo in games from positions with at most 6 dark pieces (3,000 at
    /// 10,000 nodes a move).
    spare_jiang: 1,
    /// Null move: the reduction is `nmp_base + depth / nmp_div + min((eval - beta) / nmp_eval, 3)`.
    nmp_base: 3,
    /// See `nmp_base`.
    nmp_div: 3,
    /// See `nmp_base` (was 300).
    nmp_eval: 378,
    /// The aspiration window's first half-width (was 36).
    asp_delta: 35,
    /// Late-move reductions: `lmr_base / 100 + ln(depth) · ln(count) / (lmr_div / 100)` (was 50).
    lmr_base: 61,
    /// See `lmr_base` (was 225).
    lmr_div: 196,
    /// A quiet move's reduction changes by one for every this much history (was 6000).
    lmr_hist: 7279,
    /// Null move from this depth on.
    nmp_depth: 3,
    /// Internal iterative reduction: a node with no move from the table, on the main line or
    /// expected to cut, is searched a ply less deeply from this depth on.
    iir_depth: 4,
    /// Late-move reductions are this much larger in a node expected to cut.
    lmr_cut: 1,
    /// And this much smaller while the evaluation improves.
    lmr_improving: 1,
    /// The history bonus of a move that caused a cutoff at depth `d`:
    /// `hist_mul · d² + hist_add · d`, at most `hist_max`.
    hist_mul: 16,
    /// See `hist_mul`.
    hist_add: 32,
    /// See `hist_mul`.
    hist_max: 1600,
    /// When a search is stopped in the middle of an iteration, the root moves that iteration
    /// has already searched count: a move found better than the last iteration's best is played.
    /// Before, the unfinished iteration was thrown away: +26 Elo at 5,000 nodes a move (8,000
    /// games), where the node limit stops nearly every search in the middle of an iteration.
    partial: 1,
    /// With a fixed time for the move, the share of it (per mille) after which no new iteration
    /// is started. The move's time is its own, and with `partial` an unfinished iteration is not
    /// wasted, so the search goes on until the time is up: +8 Elo at 50 ms a move against 550,
    /// +19 with `partial` together (2,000 games each).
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
    /// The quiescence search tries the captures of dark pieces whose victim is worth at least
    /// this (a revealed Horse, Chariot or Cannon at 400), scoring each outcome by evaluation
    /// alone; 0 for none. Without them, a Chariot that a dark piece could take was safe as far as
    /// the quiescence search could see. +14 Elo at 5,000 nodes (8,000 games), +12 at 50 ms a move
    /// (2,000), +10 at 20,000 nodes (4,000); 300, which takes in most dark victims, +7, and 900,
    /// Chariots alone, +7.
    qs_dark: 400,
    /// Whether the first ply of the quiescence search tries quiet moves that give jiang (1) or
    /// not (0): +13 ± 6 Elo on top of `spare_jiang` and `see_quiet`, measured like them. The
    /// three together are worth +30 ± 8 in whole games (4,000 at 10,000 nodes a move).
    qs_jiang: 1,
    /// A reveal that is to be searched from two to this many plies deep fails low without a
    /// search where its outcomes, by the table or else by their static evaluations, average
    /// `reveal_margin` below alpha: +9 ± 6 Elo in 6,000 games at 10,000 nodes a move.
    reveal_depth: 6,
    /// See `reveal_depth`; in thousandths of a point.
    reveal_margin: 25,
    /// Late-move reductions are a ply larger once more than this many of the positions after the
    /// node's moves have cut off,
    lmr_cutoffs: 2,
    /// and this much smaller for a quiet move that takes a piece from an attacked point to one
    /// that is not.
    lmr_escape: 1,
    /// Singular extensions from this depth on: the table's move is searched a ply deeper where
    /// every other move, searched half as deep, falls short of its score by
    /// `se_margin · depth`.
    se_depth: 7,
    /// See `se_depth`.
    se_margin: 2,
    /// Singular extensions only with at most this many dark pieces on the board: with more, one
    /// more ply of reveals costs far more than it shows.
    se_dark: 10,
    /// From this depth on, the outcomes of a reveal but the most likely are searched two plies
    /// less deep than it, not one.
    chance_deep: 5,
    /// The share of the histories, in percent, that is kept from one search to the next.
    hist_keep: 70,
    /// Static evaluations are corrected by this many percent of how far off those of positions
    /// with the same structure have been,
    corr_structure: 60,
    /// by this many, for each side, of how far off those with its Horses, Chariots, Cannons and
    /// General on the same points have been,
    corr_pieces: 30,
    /// and by this many of how far off those after the same move have been. More than these
    /// together is harmful: twice the corrections by structure alone lost 29 Elo.
    corr_moved: 40,
    /// A search of depth `d` moves each of these by `d / corr_slowness` toward what it found.
    corr_slowness: 128,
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

    /// The parameters that differ from the defaults, as `parse` reads them.
    pub fn changes(&self) -> String {
        let defaults = Params::default().values();
        self.values()
            .into_iter()
            .zip(defaults)
            .filter(|((_, v), (_, d))| v != d)
            .map(|((name, v), _)| format!("{name}={v}"))
            .collect::<Vec<_>>()
            .join(",")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parameters_are_read_and_listed() {
        let p = Params::parse("rfp_margin=70, lmp_base=30").unwrap();
        assert_eq!((p.rfp_margin, p.lmp_base), (70, 30));
        assert_eq!(p.changes(), "lmp_base=30,rfp_margin=70");
        assert_eq!(Params::parse("").unwrap(), Params::default());
        assert!(Params::parse("nothing=1").is_err());
        assert!(Params::parse("rfp_margin").is_err());
        assert!(Params::parse("rfp_margin=x").is_err());
    }
}
