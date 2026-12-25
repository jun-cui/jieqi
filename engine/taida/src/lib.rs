//! Taida: a Jieqi (揭棋) engine of alpha-beta search and an efficiently updatable neural
//! network (NNUE), for the engine protocol of jieqi-standard (JEP).
//!
//! The engine searches with alpha-beta over the moves both sides can choose, and averages over
//! what dark pieces turn out to be with the exact odds of the searching side's pools (spec 8):
//! a move by a dark piece is a chance node whose outcomes are weighted by their probability. It
//! evaluates positions with an efficiently updatable neural network that sees only what the
//! searching side knows, and that network is trained from self-play alone. The protocol, the
//! limits and the match tools come from [`jieqi_engine_kit`].
//!
//! | module       | contents                                                          |
//! |--------------|-------------------------------------------------------------------|
//! | [`score`]    | the score scale, expected scores and proven results               |
//! | [`pos`]      | the position the search works on                                  |
//! | [`nnue`]     | the network: features, accumulators, integer inference            |
//! | [`search`]   | iterative deepening, alpha-beta with chance nodes, threads, time  |
//! | [`protocol`] | the engine as the protocol drives it                              |
//! | [`data`]     | the training records self-play writes                             |
//! | [`selfplay`] | games for training, and matches between networks                  |
//! | [`tune`]     | tuning the search's parameters by self-play (SPSA)                |
//! | [`vary`]     | new positions made from recorded ones, to train on                |

pub mod data;
pub mod nnue;
pub mod pos;
pub mod protocol;
pub mod score;
pub mod search;
pub mod selfplay;
pub mod tune;
pub mod vary;
