//! This engine as the engine protocol drives it ([`jieqi_engine_kit::jep`]): what hello says about
//! it, its options, and its search's iterations turned into the protocol's reports.

use std::sync::Arc;
use std::sync::atomic::Ordering::{Relaxed, SeqCst};

use jieqi_core::Move;
use jieqi_engine_kit::jep::{About, Control, Engine, IntegerOption};
use jieqi_engine_kit::search::{Candidate, Eval, Limits, Report, RevealEval, Root};
use serde_json::{Value, json};

use crate::nnue::Network;
use crate::score::{INFINITE, Score, ev, kill_moves};
use crate::search::{Iteration, Pool, RootMove, Shared, available_threads};

/// The engine's name, as hello gives it and as records name the adjudicator.
pub const NAME: &str = "Jieqifish";
const AUTHOR: &str = "jieqi.gg";
/// The network the program plays with when it is told of none: this file next to it.
pub const NETWORK_FILE: &str = "jieqifish.jnn";
const RULES: [&str; 5] = [
    "jieqi",
    "jieqi+open-capture",
    "jieqi+confined",
    "jieqi+open-capture+confined",
    "jieqi+confined+open-capture",
];
const VIEWS: [&str; 4] = ["arbiter", "red", "black", "public"];
const FEATURES: [&str; 4] = ["candidates", "reveal-breakdown", "kill", "line"];

const THREADS: IntegerOption =
    IntegerOption { name: "threads", min: 1, max: 1024, label: "Search threads" };
const HASH_MB: IntegerOption =
    IntegerOption { name: "hash_mb", min: 1, max: 65536, label: "Transposition table (MiB)" };
/// The table size the engine starts with, in mebibytes.
const DEFAULT_HASH_MB: usize = 256;

/// The alpha-beta search with its network.
pub struct Jieqifish {
    pool: Pool,
    /// The network the program started with, which the option `net` set to nothing goes back to.
    default_net: Arc<Network>,
}

impl Jieqifish {
    /// The engine with `net`, on every thread the machine runs at once.
    pub fn new(net: Arc<Network>) -> Jieqifish {
        Jieqifish {
            pool: Pool::new(net.clone(), available_threads(), DEFAULT_HASH_MB),
            default_net: net,
        }
    }
}

impl Engine for Jieqifish {
    fn about(&self) -> About {
        let net = self.pool.net();
        let list = |items: &[&str]| items.iter().map(|s| s.to_string()).collect();
        About {
            name: NAME.into(),
            author: AUTHOR.into(),
            version: env!("CARGO_PKG_VERSION").into(),
            extra: vec![("x_net".into(), json!(format!("{} {}", net.id(), net.description())))],
            rules: list(&RULES),
            views: list(&VIEWS),
            features: list(&FEATURES),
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
            "threads" => THREADS.read(value).map(|v| self.pool.set_threads(v as usize)),
            "hash_mb" => HASH_MB.read(value).map(|v| self.pool.set_hash(v as usize)),
            "net" => match value.as_str() {
                Some("") => {
                    self.pool.set_net(self.default_net.clone());
                    Ok(())
                }
                Some(path) => Network::load(path)
                    .map(|net| self.pool.set_net(Arc::new(net)))
                    .map_err(|error| format!("{path}: {error}")),
                None => Err("net must be a string".to_string()),
            },
            other => Err(format!("no option named \"{other}\"")),
        }
    }

    fn new_game(&mut self) {
        self.pool.clear();
    }

    fn control(&self) -> Arc<dyn Control> {
        self.pool.stop_flag()
    }

    fn search(
        &mut self,
        root: &Root,
        limits: Limits,
        report: &mut dyn FnMut(Report),
    ) -> Option<(Move, Eval)> {
        let mut relay = |it: &Iteration, nodes: u64, ms: u64| {
            report(report_of(it, nodes, ms, limits.candidates));
        };
        let found = self.pool.search(root, limits, &mut relay);
        found.iteration.map(|it| (it.moves[0].mv, eval_of(it.moves[0].score)))
    }
}

impl Control for Shared {
    fn reset(&self) {
        self.stop.store(false, Relaxed);
    }

    fn stop(&self) {
        self.stop.store(true, SeqCst);
    }

    fn nodes(&self) -> u64 {
        self.nodes.load(Relaxed)
    }
}

/// A score as the protocol reports it.
fn eval_of(score: Score) -> Eval {
    Eval { ev: ev(score), kill: kill_moves(score), wdl: None }
}

/// A completed iteration as the protocol reports it, with the best `candidates` root moves.
fn report_of(it: &Iteration, nodes: u64, ms: u64, candidates: usize) -> Report {
    let best = &it.moves[0];
    Report {
        depth: it.depth,
        seldepth: it.seldepth,
        nodes,
        time_ms: ms,
        eval: eval_of(best.score),
        line: best.pv.clone(),
        candidates: it
            .moves
            .iter()
            .take(candidates)
            .filter(|rm| rm.score > -INFINITE)
            .map(candidate_of)
            .collect(),
    }
}

/// A root move as the protocol reports it: a move by a dark piece with its reveal breakdown, if
/// the search worked it out, valued at the average of its outcomes.
fn candidate_of(rm: &RootMove) -> Candidate {
    if rm.reveals.is_empty() {
        return Candidate {
            mv: rm.mv,
            eval: eval_of(rm.score),
            reveals: Vec::new(),
            captures: Vec::new(),
            visits: None,
            line: rm.pv.clone(),
        };
    }
    let total = f64::from(rm.reveals[0].total);
    let average = rm.reveals.iter().map(|r| f64::from(r.count) * ev(r.score)).sum::<f64>() / total;
    let reveals = rm
        .reveals
        .iter()
        .map(|r| RevealEval {
            identity: r.identity,
            p: f64::from(r.count) / f64::from(r.total),
            eval: eval_of(r.score),
        })
        .collect();
    Candidate {
        mv: rm.mv,
        eval: Eval::ev(average),
        reveals,
        captures: Vec::new(),
        visits: None,
        line: rm.pv.clone(),
    }
}
