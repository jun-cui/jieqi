//! This engine as the engine protocol drives it ([`jieqi_engine_kit::jep`]): what hello says about
//! it, its options, and its search's iterations turned into the protocol's reports.

use std::sync::Arc;

use jieqi_core::{Game, Move, Ruleset, View};
use jieqi_engine_kit::jep::{About, Control, Engine, IntegerOption};
use jieqi_engine_kit::search::{Candidate, Eval, Limits, Report, RevealEval};
use jieqi_engine_kit::threads::available_threads;
use serde_json::{Value, json};

use crate::nnue::Network;
use crate::score::{INFINITE, Score, ev, kill_moves};
use crate::search::{Iteration, RootMove, Threads};

/// The engine's name, as hello gives it and as records name the adjudicator.
pub const NAME: &str = "Makojie AB";
/// The network the program plays with when it is told of none: this file next to it.
pub const NETWORK_FILE: &str = "makojie-ab.jnn";

const THREADS: IntegerOption =
    IntegerOption { name: "threads", min: 1, max: 1024, label: "Search threads" };
const HASH_MB: IntegerOption =
    IntegerOption { name: "hash_mb", min: 1, max: 65536, label: "Transposition table (MiB)" };
/// The table size the engine starts with, in mebibytes.
const DEFAULT_HASH_MB: usize = 256;

/// The alpha-beta search with its network.
pub struct MakojieAb {
    threads: Threads,
    /// The network the program started with, which the option `net` set to nothing goes back to.
    default_net: Arc<Network>,
}

impl MakojieAb {
    /// The engine with `net`, on every thread the machine runs at once.
    pub fn new(net: Arc<Network>) -> MakojieAb {
        let threads = Threads::new(net.clone(), available_threads(), DEFAULT_HASH_MB);
        MakojieAb { threads, default_net: net }
    }
}

impl Engine for MakojieAb {
    fn about(&self) -> About {
        let net = self.threads.net();
        About {
            name: NAME,
            author: "jieqi.gg",
            version: env!("CARGO_PKG_VERSION"),
            rules: &[Ruleset::JIEQI, Ruleset::OPEN_CAPTURE],
            views: &View::ALL,
            features: &["candidates", "reveal-breakdown", "kill", "line"],
            extra: vec![("x_net", json!(format!("{} {}", net.id(), net.description())))],
        }
    }

    fn options(&self) -> Vec<Value> {
        vec![
            THREADS.describe(available_threads() as u64),
            HASH_MB.describe(DEFAULT_HASH_MB as u64),
            json!({ "name": "net", "kind": "string", "default": "",
                "label": "Network file (empty: the one next to the program)" }),
        ]
    }

    fn set_option(&mut self, name: &str, value: &Value) -> Result<(), String> {
        match name {
            "threads" => self.threads.set_threads(THREADS.read(value)? as usize),
            "hash_mb" => self.threads.set_hash(HASH_MB.read(value)? as usize),
            "net" => self.threads.set_net(match value.as_str() {
                Some("") => self.default_net.clone(),
                Some(path) => Network::open(path)?,
                None => return Err("net must be a string".to_string()),
            }),
            other => return Err(format!("no option named \"{other}\"")),
        }
        Ok(())
    }

    fn new_game(&mut self) {
        self.threads.clear();
    }

    fn control(&self) -> Arc<dyn Control> {
        self.threads.control()
    }

    fn search(
        &mut self,
        game: &Game,
        limits: Limits,
        report: &mut dyn FnMut(Report),
    ) -> Option<(Move, Eval)> {
        let found = self.threads.search(game, &limits, &mut |iteration, nodes, time_ms| {
            report(report_of(iteration, nodes, time_ms, limits.candidates));
        });
        let best = &found.iteration?.moves[0];
        Some((best.mv, eval_of(best.score)))
    }
}

/// A score as the protocol reports it.
fn eval_of(score: Score) -> Eval {
    Eval { ev: ev(score), kill: kill_moves(score) }
}

/// A completed iteration as the protocol reports it, with the best `candidates` root moves.
fn report_of(iteration: &Iteration, nodes: u64, time_ms: u64, candidates: usize) -> Report {
    let best = &iteration.moves[0];
    // A move that was not searched to the end has no score of its own.
    let scored = iteration.moves.iter().take(candidates).filter(|root| root.score > -INFINITE);
    Report {
        depth: iteration.depth,
        seldepth: iteration.seldepth,
        nodes,
        time_ms,
        eval: eval_of(best.score),
        line: best.pv.clone(),
        candidates: scored.map(candidate_of).collect(),
    }
}

/// A root move as the protocol reports it: a move by a dark piece with its reveal breakdown, if
/// the search worked it out, valued at the average of its outcomes.
fn candidate_of(root: &RootMove) -> Candidate {
    let reveals: Vec<RevealEval> = root
        .reveals
        .iter()
        .map(|reveal| RevealEval {
            identity: reveal.identity,
            p: f64::from(reveal.count) / f64::from(reveal.total),
            eval: eval_of(reveal.score),
        })
        .collect();
    let eval = if reveals.is_empty() {
        eval_of(root.score)
    } else {
        Eval::ev(reveals.iter().map(|reveal| reveal.p * reveal.eval.ev).sum())
    };
    Candidate { mv: root.mv, eval, reveals, line: root.pv.clone() }
}
