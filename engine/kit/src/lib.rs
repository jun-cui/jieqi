//! jieqi-engine-kit: what every Jieqi engine of this repository shares, so that a new engine
//! writes its search and its network and nothing else.
//!
//! An engine implements [`jep::Engine`]: what hello says about it, its options, and a search
//! that reports in the protocol's terms ([`search::Report`]). [`jep::run`] then speaks the engine
//! protocol of jieqi-standard (JEP, spec 7) for it. The rest serves self-play and testing.
//!
//! | module      | contents                                                                 |
//! |-------------|--------------------------------------------------------------------------|
//! | [`jep`]     | the engine protocol around any engine                                    |
//! | [`uci`]     | UCI in Pikafish's Jieqi dialect, for hosts that speak it, around the same |
//! | [`search`]  | when a search has to stop (its limits, a clock) and what it reports      |
//! | [`table`]   | a game held by an arbiter, each side seeing its own view; match tallies  |
//! | [`arena`]   | matches between any two programs that speak the protocol                 |
//! | [`threads`] | work shared out between threads                                          |
//! | [`memory`]  | memory that several processes share, for networks                        |
//! | [`rng`]     | random numbers                                                           |
//! | [`cli`]     | the options of a program's commands                                      |

pub mod arena;
pub mod cli;
pub mod jep;
pub mod memory;
pub mod rng;
pub mod search;
pub mod table;
#[cfg(test)]
mod testing;
pub mod threads;
pub mod uci;

/// The environment variable that tells an engine of this repository which network to load.
pub const NETWORK_ENV: &str = "JIEQI_NET";
