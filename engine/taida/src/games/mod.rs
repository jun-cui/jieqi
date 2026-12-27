//! Games the engine plays against itself: to learn from, to compare two versions of it, and to
//! tune its search.
//!
//! Every game is played on a [`Table`](jieqi_engine_kit::table::Table), which holds it as the
//! arbiter and gives each side only its own view, exactly as the engine protocol would.
//!
//! | module          | contents                                                      |
//! |-----------------|---------------------------------------------------------------|
//! | [`selfplay`]    | self-play games, which make training records                  |
//! | [`mod@matches`] | matches between two networks, limits or sets of parameters    |
//! | [`tune`]        | tuning the search's parameters (SPSA)                         |
//! | [`starts`]      | where games start: at the beginning, or at recorded positions |
//! | [`luck`]        | how much the reveals of a game favored a side                 |

pub mod luck;
pub mod matches;
pub mod selfplay;
pub mod starts;
#[cfg(test)]
mod testing;
pub mod tune;

use std::sync::Arc;

use jieqi_engine_kit::cli::option;

use crate::nnue::Network;

/// The network a command's option names; the zero network when it names none, or "zero".
fn net_or_zero(args: &[String], name: &str) -> Result<Arc<Network>, String> {
    match option(args, name) {
        Some("zero") | None => Ok(Arc::new(Network::zero())),
        Some(path) => Network::open(path),
    }
}
