//! JieqiZero, a Jieqi (揭棋) engine: Monte Carlo tree search with exact chance nodes, guided by a
//! transformer that is trained by self-play from zero.
//!
//! | module               | contents                                                           |
//! |----------------------|--------------------------------------------------------------------|
//! | [`encode`]           | what a position looks like to the network, shared with the trainer |
//! | [`net`]              | network files, and the evaluators that run them                    |
//! | [`cache`]            | the evaluation cache                                               |
//! | [`search`]           | the tree, its chance nodes and proofs, PUCT and Gumbel search      |
//! | [`kill`]             | kill probes                                                        |
//! | [`proof`]            | the proof-number search for kills, beside the tree search          |
//! | [`protocol`]         | the engine as the engine protocol drives it                        |
//! | [`data`]             | self-play game records                                             |
//! | [`selfplay`]         | many games at once, for self-play and matches between networks     |
//! | [`bench`](mod@bench) | the fixed search that tells one version of the search from another |

pub mod bench;
pub mod cache;
pub mod data;
pub mod encode;
pub mod kill;
pub mod net;
pub mod proof;
pub mod protocol;
pub mod search;
pub mod selfplay;
