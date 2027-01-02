//! The search: iterative deepening over alpha-beta with chance nodes, on one or more threads.
//!
//! Several threads search the same position and share their results through the transposition
//! table (lazy SMP). The first one reports and decides when to stop.

pub mod bench;
mod exchange;
mod history;
mod pace;
mod params;
mod searcher;
mod tt;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::thread;
use std::time::Instant;

use jieqi_core::Game;
use jieqi_engine_kit::jep::Control;
use jieqi_engine_kit::search::Limits;

pub use params::Params;
pub use searcher::{Iteration, Reveal, RootMove, Searcher};

use crate::nnue::Network;
use crate::pos::Pos;
use tt::TranspositionTable;

/// What the threads of a search share.
pub struct Shared {
    /// Tells every thread to stop. Not set while no search runs.
    stop: AtomicBool,
    /// Nodes searched by all threads, updated now and then.
    nodes: AtomicU64,
    tt: TranspositionTable,
    /// How many threads there are.
    threads: usize,
}

impl Shared {
    /// For so many threads, with a table of `hash_mb` mebibytes.
    fn new(threads: usize, hash_mb: usize) -> Shared {
        Shared {
            stop: AtomicBool::new(false),
            nodes: AtomicU64::new(0),
            tt: TranspositionTable::new(hash_mb),
            threads,
        }
    }
}

impl Control for Shared {
    fn reset(&self) {
        self.stop.store(false, Relaxed);
    }

    fn stop(&self) {
        self.stop.store(true, Relaxed);
    }

    fn nodes(&self) -> u64 {
        self.nodes.load(Relaxed)
    }
}

/// What a search found.
#[derive(Clone, Debug)]
pub struct Found {
    /// The last completed iteration, `None` if there is no move to choose.
    pub iteration: Option<Iteration>,
    /// Nodes searched.
    pub nodes: u64,
    /// Time taken in milliseconds.
    pub time_ms: u64,
}

/// One or more search threads with what they share.
pub struct Threads {
    shared: Arc<Shared>,
    net: Arc<Network>,
    /// One for each thread, the main one first.
    searchers: Vec<Searcher>,
    hash_mb: usize,
    params: Params,
}

impl Threads {
    /// So many threads, at least one, with a network and a table of `hash_mb` mebibytes.
    pub fn new(net: Arc<Network>, threads: usize, hash_mb: usize) -> Threads {
        let threads = threads.max(1);
        let shared = Arc::new(Shared::new(threads, hash_mb));
        let searchers = (0..threads).map(|_| Searcher::new(net.clone(), shared.clone())).collect();
        Threads { shared, net, searchers, hash_mb, params: Params::default() }
    }

    /// What stops a running search, and counts its nodes, from another thread.
    pub fn control(&self) -> Arc<Shared> {
        self.shared.clone()
    }

    /// The network.
    pub fn net(&self) -> &Arc<Network> {
        &self.net
    }

    /// The main thread's part of the search, for what takes only one.
    pub fn main(&mut self) -> &mut Searcher {
        &mut self.searchers[0]
    }

    /// Changes the number of threads, with a new, empty table of the same size.
    pub fn set_threads(&mut self, threads: usize) {
        self.rebuild(threads, self.hash_mb);
    }

    /// Changes the size of the table, which starts empty.
    pub fn set_hash(&mut self, hash_mb: usize) {
        self.rebuild(self.searchers.len(), hash_mb);
    }

    fn rebuild(&mut self, threads: usize, hash_mb: usize) {
        // The old table goes first: there may not be room for both.
        self.searchers.clear();
        self.shared = Arc::new(Shared::new(1, 0));
        let params = self.params;
        *self = Threads::new(self.net.clone(), threads, hash_mb);
        self.set_params(params);
    }

    /// Searches with these parameters.
    pub fn set_params(&mut self, params: Params) {
        self.params = params;
        for searcher in &mut self.searchers {
            searcher.set_params(params);
        }
    }

    /// Counts time in nodes from the next search on, one for a millisecond, or in milliseconds.
    pub fn set_node_time(&mut self, on: bool) {
        for searcher in &mut self.searchers {
            searcher.set_node_time(on);
        }
    }

    /// Uses another network.
    pub fn set_net(&mut self, net: Arc<Network>) {
        for searcher in &mut self.searchers {
            searcher.set_net(net.clone());
        }
        self.net = net;
    }

    /// Forgets everything from earlier games.
    pub fn clear(&mut self) {
        self.shared.tt.clear();
        for searcher in &mut self.searchers {
            searcher.clear();
        }
    }

    /// Searches the position of `game`, as the searching side knows it, within `limits` or until
    /// stopped. `report` is called after every completed iteration with the iteration, the nodes
    /// of all threads and the milliseconds so far.
    pub fn search(
        &mut self,
        game: &Game,
        limits: &Limits,
        report: &mut dyn FnMut(&Iteration, u64, u64),
    ) -> Found {
        for searcher in &mut self.searchers {
            searcher.set_root(game);
        }
        self.think(limits, report)
    }

    /// Searches a position by itself, whatever led to it, within `limits`.
    pub fn search_position(&mut self, pos: &Pos, limits: &Limits) -> Found {
        for searcher in &mut self.searchers {
            searcher.set_root_position(pos.clone());
        }
        self.think(limits, &mut |_, _, _| {})
    }

    /// Searches the position that every thread has been given.
    fn think(&mut self, limits: &Limits, report: &mut dyn FnMut(&Iteration, u64, u64)) -> Found {
        let start = Instant::now();
        let time_ms = || start.elapsed().as_millis() as u64;
        let shared = &*self.shared;
        shared.nodes.store(0, Relaxed);
        shared.tt.new_search();
        let (main, helpers) = self.searchers.split_first_mut().expect("a thread");
        let iteration = thread::scope(|scope| {
            for helper in helpers {
                scope.spawn(|| helper.think(limits, None));
            }
            let mut report = |it: &Iteration| report(it, shared.nodes(), time_ms());
            let found = main.think(limits, Some(&mut report));
            shared.stop();
            found
        });
        // Nothing runs any more, and the next search must not stop at once.
        shared.reset();
        Found { iteration, nodes: shared.nodes(), time_ms: time_ms() }
    }
}
