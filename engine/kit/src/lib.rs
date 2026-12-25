//! jieqi-engine-kit: what every Jieqi engine of this repository shares, so that a new engine
//! writes its search and its network and nothing else.
//!
//! An engine implements [`jep::Engine`]: what hello says about it, its options, and a search
//! that reports in the protocol's terms ([`search::Report`]). [`jep::run`] then speaks the engine
//! protocol of jieqi-standard (JEP, spec 7) for it. The rest serves self-play and testing.
//!
//! | module     | contents                                                                |
//! |------------|-------------------------------------------------------------------------|
//! | [`jep`]    | the engine protocol around any engine                                   |
//! | [`uci`]    | UCI in Pikafish's Jieqi dialect, for hosts that speak it, around the same |
//! | [`search`] | what a search is given (the root, the limits, the clock) and reports    |
//! | [`table`]  | a game held by an arbiter, each side seeing its own view; match tallies |
//! | [`arena`]  | matches between any two programs that speak the protocol                |
//! | [`memory`] | memory that several processes share, for networks                       |
//! | [`rng`]    | random numbers                                                          |
//! | [`cli`]    | the options of a program's commands                                     |

use std::sync::{Mutex, MutexGuard};

pub mod arena;
pub mod cli;
pub mod jep;
pub mod memory;
pub mod rng;
pub mod search;
pub mod table;
pub mod uci;

/// The environment variable that tells an engine of this repository which network to load.
pub const NETWORK_ENV: &str = "JIEQI_NET";

/// Locks `mutex`, even if a thread panicked while it held it: everything kept under a lock here
/// (output, files, tallies) is still whole after a panic elsewhere.
pub fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}
