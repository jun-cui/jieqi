//! JieqiZero as the engine protocol drives it ([`jieqi_engine_kit::jep`]): what hello says about
//! it, its options, and its searches, which keep their tree from one move of a game to the next.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering;

use jieqi_core::{Game, Move, Ruleset};
use jieqi_engine_kit::NETWORK_ENV;
use jieqi_engine_kit::jep::{About, Control, Engine, IntegerOption};
use jieqi_engine_kit::search::{Eval, Limits, Report, Root};
use serde_json::{Value, json};

use crate::cache::Cache;
use crate::net::{self, Evaluator};
use crate::search::line::Context;
use crate::search::play::{self, Stopper};
use crate::search::tree::{Kind, NONE, Tree};
use crate::search::{Search, Settings};

/// The engine's name, as hello gives it.
pub const NAME: &str = "JieqiZero";
const AUTHOR: &str = "jieqi.gg";
/// The network the program plays with when it is told of none: this file next to it.
pub const NETWORK_FILE: &str = "jieqizero.jzn";
const RULES: [&str; 5] = [
    "jieqi",
    "jieqi+open-capture",
    "jieqi+confined",
    "jieqi+open-capture+confined",
    "jieqi+confined+open-capture",
];
const VIEWS: [&str; 4] = ["arbiter", "red", "black", "public"];
const FEATURES: [&str; 6] =
    ["candidates", "reveal-breakdown", "capture-breakdown", "wdl", "kill", "line"];

const THREADS: IntegerOption =
    IntegerOption { name: "threads", min: 1, max: 1024, label: "Search threads" };
const HASH_MB: IntegerOption =
    IntegerOption { name: "hash_mb", min: 16, max: 65536, label: "Evaluation cache (MiB)" };
const BATCH: IntegerOption = IntegerOption {
    name: "batch",
    min: 0,
    max: 4096,
    label: "Positions the network evaluates at once (0: what suits the backend)",
};
const DEFAULT_HASH_MB: usize = 512;
const PROOF_NODES: IntegerOption = IntegerOption {
    name: "proof_nodes",
    min: 0,
    max: 100_000_000,
    label: "Nodes of the proof search for kills beside the tree (0: none)",
};

/// An option whose value is a number in a range.
struct NumberOption {
    name: &'static str,
    min: f64,
    max: f64,
    label: &'static str,
}

impl NumberOption {
    fn describe(&self, default: f32) -> Value {
        // As the 32-bit default reads, not with the digits of its 64-bit widening.
        let default = (f64::from(default) * 1e6).round() / 1e6;
        json!({ "name": self.name, "kind": "number", "default": default,
            "min": self.min, "max": self.max, "label": self.label })
    }

    fn read(&self, value: &Value) -> Result<f32, String> {
        value.as_f64().filter(|v| (self.min..=self.max).contains(v)).map(|v| v as f32).ok_or_else(
            || format!("{} must be a number from {} to {}", self.name, self.min, self.max),
        )
    }
}

/// The search's constants, for tuning in matches.
const POLICY_TEMPERATURE: NumberOption = NumberOption {
    name: "policy_temperature",
    min: 0.1,
    max: 5.0,
    label: "Softmax temperature of the network's policy in the search",
};
const CPUCT: NumberOption = NumberOption {
    name: "cpuct",
    min: 0.01,
    max: 20.0,
    label: "PUCT's exploration constant at the start of a search",
};
const FPU_REDUCTION: NumberOption = NumberOption {
    name: "fpu_reduction",
    min: 0.0,
    max: 2.0,
    label: "How much less a move not yet visited is first valued, by the policy already visited",
};

/// The network the program plays with when it is told of none: the one the environment names,
/// else the file next to the program, if there is one.
pub fn default_net() -> Option<PathBuf> {
    if let Ok(path) = std::env::var(NETWORK_ENV)
        && !path.is_empty()
    {
        return Some(PathBuf::from(path));
    }
    let beside = std::env::current_exe().ok()?.parent()?.join(NETWORK_FILE);
    beside.exists().then_some(beside)
}

/// What stops a search from the protocol's thread.
struct Stop(Arc<Stopper>);

impl Control for Stop {
    fn reset(&self) {
        self.0.stop.store(false, Ordering::SeqCst);
        self.0.nodes.store(0, Ordering::SeqCst);
    }
    fn stop(&self) {
        self.0.stop.store(true, Ordering::SeqCst);
    }
    fn nodes(&self) -> u64 {
        self.0.nodes.load(Ordering::Relaxed)
    }
}

/// The engine.
pub struct JieqiZero {
    evaluator: Arc<dyn Evaluator>,
    default_net: Option<PathBuf>,
    backend: String,
    cache: Arc<Cache>,
    settings: Settings,
    search: Option<Search>,
    stopper: Arc<Stopper>,
    batch: usize,
    threads: usize,
}

/// The evaluator of a network file, or the uniform one if it cannot be loaded, with why not.
fn load(path: Option<&Path>, backend: &str) -> Arc<dyn Evaluator> {
    match net::load(path, backend) {
        Ok(evaluator) => evaluator,
        Err(error) => {
            eprintln!("{NAME}: {error}; playing with the uniform evaluator");
            Arc::new(net::stub::Uniform)
        }
    }
}

impl JieqiZero {
    /// The engine with the network at `net`, if any, on `backend`.
    pub fn new(net: Option<PathBuf>, backend: &str) -> JieqiZero {
        let engine = JieqiZero {
            evaluator: load(net.as_deref(), backend),
            default_net: net,
            backend: backend.to_string(),
            cache: Arc::new(Cache::with_mb(DEFAULT_HASH_MB)),
            settings: Settings::play(),
            search: None,
            stopper: Arc::new(Stopper::default()),
            batch: 0,
            threads: 1,
        };
        engine.prepare();
        engine
    }

    /// Readies the network for this engine's batches while the host is still setting up: a
    /// search that starts sooner waits for it.
    fn prepare(&self) {
        let (evaluator, batch) = (self.evaluator.clone(), self.batch);
        std::thread::spawn(move || evaluator.prepare(batch));
    }

    /// The engine with a given evaluator, as tests and matches use it.
    pub fn with_evaluator(evaluator: Arc<dyn Evaluator>, settings: Settings) -> JieqiZero {
        JieqiZero {
            evaluator,
            default_net: None,
            backend: "auto".into(),
            cache: Arc::new(Cache::with_mb(64)),
            settings,
            search: None,
            stopper: Arc::new(Stopper::default()),
            batch: 0,
            threads: 1,
        }
    }
}

/// The ruleset of a root: its game's, or for a position without one, what its board says.
fn rules_of(root: &Root) -> Ruleset {
    root.game
        .map(Game::rules)
        .unwrap_or(Ruleset { open_capture: false, confined: root.position.board().confined() })
}

/// The old search's subtree for `context`, if the context's game continues the old one's and
/// the tree followed it: the moves played since are found among the tree's edges and outcomes.
fn reuse(old: Search, context: &Context) -> Option<Search> {
    let (before, now) = (&old.context, context);
    let same_game = before.view == now.view
        && before.rules == now.rules
        && before.start == now.start
        && now.moves.starts_with(&before.moves)
        && now.moves.len() - before.moves.len() <= 4;
    // A position without a game is only the same if it is the same position.
    if !same_game || (now.start.is_none() && before.position != now.position) {
        return None;
    }
    let tree = &old.tree;
    let mut node = Tree::ROOT;
    for code in &context.moves[old.context.moves.len()..] {
        if tree.node(node).kind != Kind::Decision {
            return None;
        }
        let edge = tree.edges(node).iter().find(|e| e.mv == code.mv)?;
        node = edge.child;
        if node == NONE {
            return None;
        }
        if tree.node(node).kind == Kind::Chance {
            let outcome = tree
                .outcomes(node)
                .iter()
                .find(|o| o.reveal == code.reveal && o.told == code.told())?;
            node = outcome.child;
            if node == NONE {
                return None;
            }
        }
    }
    let root = tree.node(node);
    if root.kind != Kind::Decision || root.proof.is_some() {
        return None;
    }
    Some(Search {
        tree: tree.subtree(node),
        context: context.clone(),
        settings: old.settings,
        history: old.history,
    })
}

impl Engine for JieqiZero {
    fn about(&self) -> About {
        let (id, description) = self.evaluator.name();
        let list = |items: &[&str]| items.iter().map(|s| s.to_string()).collect();
        About {
            name: NAME.into(),
            author: AUTHOR.into(),
            version: env!("CARGO_PKG_VERSION").into(),
            extra: vec![("x_net".into(), json!(format!("{id} {description}")))],
            rules: list(&RULES),
            views: list(&VIEWS),
            features: list(&FEATURES),
        }
    }

    fn options(&self) -> Vec<Value> {
        vec![
            THREADS.describe(1),
            HASH_MB.describe(DEFAULT_HASH_MB as u64),
            BATCH.describe(0),
            json!({ "name": "net", "kind": "string", "default": "",
              "label": "Network file (empty: the one next to the program)" }),
            json!({ "name": "backend", "kind": "choice", "default": "auto",
              "choices": ["auto", "directml", "cpu"], "label": "Where the network runs" }),
            PROOF_NODES.describe(Settings::play().proof_budget as u64),
            POLICY_TEMPERATURE.describe(Settings::play().policy_temperature),
            CPUCT.describe(Settings::play().cpuct_init),
            FPU_REDUCTION.describe(Settings::play().fpu_reduction),
        ]
    }

    fn set_option(&mut self, name: &str, value: &Value) -> Result<(), String> {
        match name {
            "threads" => THREADS.read(value).map(|v| self.threads = v as usize),
            "hash_mb" => HASH_MB.read(value).map(|v| {
                self.cache = Arc::new(Cache::with_mb(v as usize));
            }),
            "batch" => BATCH.read(value).map(|v| {
                self.batch = v as usize;
                self.prepare();
            }),
            "net" | "backend" => {
                let text = value.as_str().ok_or_else(|| format!("{name} must be a string"))?;
                if name == "backend" {
                    if !["auto", "directml", "cpu"].contains(&text) {
                        return Err("backend must be auto, directml or cpu".into());
                    }
                    self.backend = text.to_string();
                } else if !text.is_empty() {
                    self.default_net = Some(PathBuf::from(text));
                }
                let net = if name == "net" && text.is_empty() {
                    default_net()
                } else {
                    self.default_net.clone()
                };
                self.evaluator = net::load(net.as_deref(), &self.backend)?;
                self.cache.clear();
                self.search = None;
                self.prepare();
                Ok(())
            }
            "proof_nodes" => PROOF_NODES.read(value).map(|v| {
                self.settings.proof_budget = v as usize;
                self.search = None;
            }),
            "policy_temperature" => POLICY_TEMPERATURE.read(value).map(|v| {
                self.settings.policy_temperature = v;
                self.search = None;
            }),
            "cpuct" => CPUCT.read(value).map(|v| {
                self.settings.cpuct_init = v;
                self.search = None;
            }),
            "fpu_reduction" => FPU_REDUCTION.read(value).map(|v| {
                self.settings.fpu_reduction = v;
                self.search = None;
            }),
            _ => Err(format!("no option named \"{name}\"")),
        }
    }

    fn new_game(&mut self) {
        self.search = None;
        self.cache.clear();
    }

    fn control(&self) -> Arc<dyn Control> {
        Arc::new(Stop(self.stopper.clone()))
    }

    fn search(
        &mut self,
        root: &Root,
        limits: Limits,
        report: &mut dyn FnMut(Report),
    ) -> Option<(Move, Eval)> {
        let context = Context::new(root, rules_of(root));
        let history = self.evaluator.history();
        let mut search = match self.search.take().and_then(|old| reuse(old, &context)) {
            Some(search) if search.history == history => search,
            _ => Search::new(context, self.settings.clone(), history),
        };
        let evaluator = self.evaluator.clone();
        let found = play::run(
            &mut search,
            evaluator.as_ref(),
            &self.cache,
            &limits,
            self.batch,
            &self.stopper,
            report,
        );
        let found = match found {
            Ok(found) => found,
            Err(error) => {
                // The network failed: the uniform evaluator still finds a legal move.
                eprintln!(
                    "{NAME}: the network failed ({error}); playing with the uniform evaluator"
                );
                self.evaluator = Arc::new(net::stub::Uniform);
                self.cache.clear();
                let context = Context::new(root, rules_of(root));
                search = Search::new(context, self.settings.clone(), 3);
                let quick = Limits { nodes: Some(64), ..Limits::default() };
                play::run(
                    &mut search,
                    &net::stub::Uniform,
                    &self.cache,
                    &quick,
                    0,
                    &self.stopper,
                    report,
                )
                .ok()
                .flatten()
            }
        };
        self.search = Some(search);
        found
    }
}
