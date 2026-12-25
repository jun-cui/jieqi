//! The search: iterative deepening over alpha-beta with chance nodes, on one or more threads.
//!
//! Several threads search the same position and share their results through the transposition
//! table (lazy SMP). The first thread reports and decides when to stop.

pub mod bench;
pub mod history;
pub mod pace;
pub mod params;
pub mod searcher;
pub mod tt;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use jieqi_engine_kit::search::{Limits, Root};

pub use params::Params;
pub use searcher::{Iteration, Reveal, RootMove, Searcher};
pub use tt::TranspositionTable;

use crate::nnue::Network;

/// What the search threads share.
pub struct Shared {
    /// Set to stop every thread.
    pub stop: AtomicBool,
    /// Nodes searched by all threads, updated now and then.
    pub nodes: AtomicU64,
    /// The transposition table.
    pub tt: TranspositionTable,
    threads: usize,
}

impl Shared {
    /// State for `threads` threads and a table of `hash_mb` mebibytes.
    pub fn new(threads: usize, hash_mb: usize) -> Shared {
        Shared {
            stop: AtomicBool::new(false),
            nodes: AtomicU64::new(0),
            tt: TranspositionTable::new(hash_mb),
            threads: threads.max(1),
        }
    }

    /// The number of threads.
    pub fn threads(&self) -> usize {
        self.threads
    }
}

/// What a search found.
#[derive(Clone, Debug)]
pub struct Found {
    /// The last completed iteration, `None` if there is no legal move.
    pub iteration: Option<Iteration>,
    /// Nodes searched.
    pub nodes: u64,
    /// Time taken in milliseconds.
    pub time_ms: u64,
}

/// The number of threads the machine runs at once: the default for searches and self-play.
pub fn available_threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

/// One or more search threads with their shared state.
pub struct Pool {
    shared: Arc<Shared>,
    net: Arc<Network>,
    searchers: Vec<Searcher>,
    hash_mb: usize,
    params: Params,
}

impl Pool {
    /// Search threads with a network, a number of threads and a table size.
    pub fn new(net: Arc<Network>, threads: usize, hash_mb: usize) -> Pool {
        let shared = Arc::new(Shared::new(threads, hash_mb));
        let searchers =
            (0..threads.max(1)).map(|_| Searcher::new(net.clone(), shared.clone())).collect();
        Pool { shared, net, searchers, hash_mb, params: Params::default() }
    }

    /// The shared state whose `stop` flag stops a running search.
    pub fn stop_flag(&self) -> Arc<Shared> {
        self.shared.clone()
    }

    /// The network.
    pub fn net(&self) -> &Arc<Network> {
        &self.net
    }

    /// The number of threads.
    pub fn threads(&self) -> usize {
        self.searchers.len()
    }

    /// Changes the number of threads, with a new, empty table of the same size.
    pub fn set_threads(&mut self, threads: usize) {
        let params = self.params;
        *self = Pool::new(self.net.clone(), threads, self.hash_mb);
        self.set_params(params);
    }

    /// Changes the size of the table, which starts empty.
    pub fn set_hash(&mut self, hash_mb: usize) {
        let params = self.params;
        *self = Pool::new(self.net.clone(), self.searchers.len(), hash_mb);
        self.set_params(params);
    }

    /// Searches with these parameters.
    pub fn set_params(&mut self, params: Params) {
        for s in &mut self.searchers {
            s.set_params(params);
        }
        self.params = params;
    }

    /// Counts time in nodes from the next search on, one for a millisecond, or in milliseconds.
    pub fn set_node_time(&mut self, on: bool) {
        for s in &mut self.searchers {
            s.set_node_time(on);
        }
    }

    /// Uses another network.
    pub fn set_net(&mut self, net: Arc<Network>) {
        for s in &mut self.searchers {
            s.set_net(net.clone());
        }
        self.net = net;
    }

    /// Forgets everything from earlier games.
    pub fn clear(&mut self) {
        self.shared.tt.clear();
        for s in &mut self.searchers {
            s.clear();
        }
    }

    /// Makes the next search run until its limits: clears a stop left over from the last one.
    /// A host calls this before starting the search, so that a `stop` that comes right after
    /// cannot be lost.
    pub fn reset_stop(&self) {
        self.shared.stop.store(false, Relaxed);
    }

    /// Searches `root` within `limits`, or until stopped; call [`Pool::reset_stop`] first.
    /// `report` is called after every completed iteration with the iteration, the nodes of all
    /// threads and the time so far.
    pub fn search(
        &mut self,
        root: &Root,
        limits: Limits,
        report: &mut dyn FnMut(&Iteration, u64, u64),
    ) -> Found {
        let start = Instant::now();
        self.shared.nodes.store(0, Relaxed);
        self.shared.tt.new_search();
        // What the histories learned in the game's earlier searches is kept at full strength, as
        // self-play always kept it: halving it before each search, as the engine under the
        // protocol used to, cost 10 Elo (+10 ± 6 for keeping it, 8,000 games at 5,000 nodes).
        for s in &mut self.searchers {
            s.set_root(root.position, root.layout, root.stretch);
        }
        let (main, helpers) = self.searchers.split_first_mut().expect("one searcher");
        let shared = self.shared.clone();
        let iteration = std::thread::scope(|scope| {
            for helper in helpers.iter_mut() {
                scope.spawn(move || {
                    let mut silent = |_: &Iteration, _: u64, _: &Searcher| {};
                    helper.think(limits, false, &mut silent);
                });
            }
            let mut relay = |it: &Iteration, nodes: u64, _: &Searcher| {
                report(it, nodes, start.elapsed().as_millis() as u64);
            };
            let found = main.think(limits, true, &mut relay);
            shared.stop.store(true, Relaxed);
            found
        });
        Found {
            iteration,
            nodes: self.shared.nodes.load(Relaxed),
            time_ms: start.elapsed().as_millis() as u64,
        }
    }
}
