//! Searching for the protocol: batches of leaves for the network, until the limits say stop. The
//! network evaluates one batch while the search gathers the next, and the proof search (proof.rs)
//! looks for a kill from the root beside them.

use std::collections::HashMap;
use std::panic::AssertUnwindSafe;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, mpsc};
use std::time::{Duration, Instant};

use jieqi_core::Move;
use jieqi_engine_kit::search::{Eval, Limits, Report};

use super::tree::{Kill, Kind, Tree};
use super::{Leaf, Search, Visit, protocol_kill};
use crate::cache::Cache;
use crate::encode::Inputs;
use crate::net::{Evaluation, Evaluator, Outputs};
use crate::proof::{self, Found};

/// What stops a running search, and what it has done, from another thread.
#[derive(Default)]
pub struct Stopper {
    /// Set to stop.
    pub stop: AtomicBool,
    /// Simulations of the running search so far (the visits a reused tree already had are not
    /// counted).
    pub nodes: AtomicU64,
}

/// The state of a search's statistics as reports give them.
struct Progress {
    start: Instant,
    simulations: u64,
    /// The deepest simulation, in plies.
    seldepth: usize,
}

impl Progress {
    fn count(&mut self, depth: usize) {
        self.simulations += 1;
        self.seldepth = self.seldepth.max(depth);
    }
}

/// The longest line reports give.
const REPORTED_LINE: usize = 32;

/// The search's main line: its most visited root move, the most visited reply and so on, through
/// the most likely outcome of each reveal, as far as the tree has been searched.
fn main_line(search: &Search) -> Vec<Move> {
    search.best().map(|i| search.line_from(i, 128)).unwrap_or_default()
}

/// The kill the proof search proved, if the tree has not proven one as quick.
fn proven_kill<'a>(search: &Search, kill: &'a OnceLock<Found>) -> Option<&'a Found> {
    let found = kill.get()?;
    let tree = search.tree.node(Tree::ROOT).proof.and_then(|p| p.kill);
    match tree {
        Some(Kill::Win(plies)) if plies <= found.plies => None,
        _ => Some(found),
    }
}

/// The value of a position with a kill in `plies`.
fn kill_eval(plies: u16) -> Eval {
    Eval { ev: 1.0, kill: Some(protocol_kill(Kill::Win(plies))), wdl: Some([1.0, 0.0, 0.0]) }
}

/// A report on the search so far. Its depth is the length of the main line, in plies: MCTS has
/// no iterations, and the average depth of its simulations says little in Jieqi, where every
/// reveal has up to six outcomes to search each on its own. A kill the proof search found is
/// the line, and the value.
fn report(search: &Search, progress: &Progress, candidates: usize, kill: Option<&Found>) -> Report {
    let (mut line, eval) = match kill {
        Some(found) => (found.line.clone(), kill_eval(found.plies)),
        None => (main_line(search), search.eval()),
    };
    let depth = line.len().max(1);
    line.truncate(REPORTED_LINE);
    Report {
        depth: depth as i32,
        seldepth: progress.seldepth.max(depth),
        nodes: progress.simulations,
        time_ms: progress.start.elapsed().as_millis() as u64,
        eval,
        line,
        candidates: if candidates > 0 { search.candidates(candidates) } else { Vec::new() },
    }
}

/// Averages row 1 of `outputs` into row 0, for `moves` legal moves: the two evaluations of a
/// position and of its mirror image, whose moves are in the same order.
fn average_rows(outputs: &mut Outputs, moves: usize) {
    use crate::encode::{MAX_MOVES, VALUES};
    for m in 0..moves {
        outputs.policy[m] = (outputs.policy[m] + outputs.policy[MAX_MOVES + m]) / 2.0;
        for v in 0..VALUES {
            let (a, b) = (m * VALUES + v, (MAX_MOVES + m) * VALUES + v);
            outputs.values[a] = (outputs.values[a] + outputs.values[b]) / 2.0;
        }
    }
    for k in 0..3 {
        outputs.wdl[k] = (outputs.wdl[k] + outputs.wdl[3 + k]) / 2.0;
    }
    outputs.moves_left[0] = (outputs.moves_left[0] + outputs.moves_left[1]) / 2.0;
}

/// Whether the most visited root move can no longer be overtaken in `remaining` simulations.
fn settled(search: &Search, remaining: f64) -> bool {
    let n = search.tree.edges(Tree::ROOT).len();
    let mut visits: Vec<u32> = (0..n).map(|i| search.edge_visits(i)).collect();
    visits.sort_unstable_by(|a, b| b.cmp(a));
    match visits.as_slice() {
        [] | [_] => true,
        [first, second, ..] => f64::from(first - second) > remaining,
    }
}

/// Whether a proof at the root ends the search: one that is no kill for the side to move, or a
/// kill in one move, or one after which every root move is proven, so that no quicker kill is
/// left to find.
fn settled_proof(search: &Search) -> bool {
    let Some(proof) = search.tree.node(Tree::ROOT).proof else { return false };
    if !matches!(proof.kill, Some(Kill::Win(n)) if n > 1) {
        return true;
    }
    let n = search.tree.edges(Tree::ROOT).len();
    (0..n).all(|i| search.edge_proof(i).is_some())
}

/// Whether the most visited root move is also the best valued of those searched enough to judge
/// (a quarter of its visits): a move seen a few times may look best by chance alone.
fn agreed(search: &Search) -> bool {
    let n = search.tree.edges(Tree::ROOT).len();
    let Some(most) = (0..n).max_by_key(|&i| search.edge_visits(i)) else { return true };
    let enough = search.edge_visits(most).div_ceil(4).max(1);
    let valued = (0..n)
        .filter(|&i| search.edge_visits(i) >= enough)
        .max_by(|&a, &b| search.edge_value(a).0.total_cmp(&search.edge_value(b).0));
    valued == Some(most)
}

/// A batch of leaves, with the network's inputs and outputs for them.
struct Batch {
    inputs: Inputs,
    outputs: Outputs,
    /// The leaves, each with its row: leaves that reached the same position share one.
    leaves: Vec<(Leaf, usize)>,
    /// Whether row 1 is the root of row 0 mirrored, to be averaged into it.
    mirrored: bool,
}

impl Batch {
    fn new(capacity: usize) -> Batch {
        Batch {
            inputs: Inputs::new(capacity),
            outputs: Outputs::new(capacity),
            leaves: Vec::new(),
            mirrored: false,
        }
    }

    /// Gives up the visits of its leaves.
    fn abandon(&mut self, search: &mut Search) {
        for (leaf, _) in self.leaves.drain(..) {
            search.abandon(&leaf);
        }
    }
}

/// Fills `batch` with new leaves, until it is full or the search keeps running into leaves already
/// under way; `flying` leaves are with the network already. Visits that need no network are
/// completed at once: returns whether there were any.
fn gather(
    search: &mut Search,
    batch: &mut Batch,
    cache: &Cache,
    limits: &Limits,
    flying: u64,
    progress: &mut Progress,
) -> bool {
    let capacity = batch.inputs.capacity;
    batch.inputs.len = 0;
    batch.leaves.clear();
    batch.mirrored = false;
    let mut rows: HashMap<u64, usize> = HashMap::new();
    let mut blocked = 0;
    let mut done_any = false;
    while batch.inputs.len < capacity && blocked < 8 {
        let under_way = progress.simulations + flying + batch.leaves.len() as u64;
        if limits.nodes.is_some_and(|n| under_way >= n) {
            break;
        }
        let row = batch.inputs.len;
        match search.visit(None, batch.inputs.row(row), Some(cache)) {
            Visit::Done(depth) => {
                progress.count(depth);
                done_any = true;
            }
            Visit::Wait(leaf) => {
                let row = *rows.entry(leaf.hash).or_insert_with(|| {
                    batch.inputs.len += 1;
                    row
                });
                batch.leaves.push((leaf, row));
            }
            Visit::Blocked => blocked += 1,
        }
        let root = search.tree.node(Tree::ROOT);
        if root.kind != Kind::Decision || settled_proof(search) {
            break;
        }
    }
    // The root's first evaluation is averaged with that of the root mirrored left to right.
    let leaves = &batch.leaves;
    let root_alone = leaves.len() == 1 && leaves[0].0.path.len() == 1 && batch.inputs.len == 1;
    if root_alone && capacity >= 2 {
        search.mirrored_root(&batch.leaves[0].0, batch.inputs.row(1));
        batch.inputs.len = 2;
        batch.mirrored = true;
    }
    done_any
}

/// Completes the visits of a batch the network has evaluated.
fn complete(search: &mut Search, batch: &mut Batch, cache: &Cache, progress: &mut Progress) {
    if batch.mirrored {
        average_rows(&mut batch.outputs, batch.leaves[0].0.moves.len());
    }
    let mut kept = vec![false; batch.inputs.len];
    for (leaf, row) in batch.leaves.drain(..) {
        let output = batch.outputs.row(row, leaf.moves.len());
        if !kept[row] {
            cache.put(leaf.hash, Arc::new(Evaluation::of(output)));
            kept[row] = true;
        }
        search.finish(&leaf, output);
        progress.count(leaf.depth);
    }
}

/// What comes back from the network's thread: the batch, and whether its evaluation failed.
type Evaluated = (Box<Batch>, Result<(), String>);

/// Searches until `limits` (or `stopper`) end it, reporting about once a second, and returns the
/// move to play with the root's value, or nothing if the root has no legal move. The network sees
/// batches of `batch` positions, or of the evaluator's own size if that is 0. A node limit, like the
/// reports, counts this search's simulations: those a reused tree already had are a bonus.
///
/// The network runs on a thread of its own: while it evaluates one batch, the search gathers the
/// next, and completes the visits of the one before.
pub fn run(
    search: &mut Search,
    evaluator: &dyn Evaluator,
    cache: &Cache,
    limits: &Limits,
    batch: usize,
    stopper: &Stopper,
    reporter: &mut dyn FnMut(Report),
) -> Result<Option<(Move, Eval)>, String> {
    let capacity = if batch > 0 { batch } else { evaluator.batch().max(1) };
    let kill = OnceLock::new();
    let proof_stop = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let budget = search.settings.proof_budget;
        if budget > 0 && search.tree.node(Tree::ROOT).kind != Kind::Terminal {
            let position = search.context.position.clone();
            let stretch = search.context.stretch.clone();
            let (kill, stop) = (&kill, &proof_stop);
            scope.spawn(move || {
                let (board, pools, limit) =
                    (position.board(), position.pools(), position.limit_count());
                if let Some(found) = proof::search(board, pools, limit, &stretch, budget, stop) {
                    let _ = kill.set(found);
                }
            });
        }
        let (to_network, inbox) = mpsc::channel::<Box<Batch>>();
        let (back, from_network) = mpsc::channel::<Evaluated>();
        scope.spawn(move || {
            for mut batch in inbox {
                let Batch { inputs, outputs, .. } = &mut *batch;
                let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
                    evaluator.evaluate(inputs, outputs)
                }))
                .unwrap_or_else(|_| Err("the network failed".into()));
                if back.send((batch, result)).is_err() {
                    return;
                }
            }
        });
        let network = Network { to: &to_network, from: &from_network };
        let found = search_with(search, capacity, cache, limits, stopper, reporter, network, &kill);
        // Ends the network's thread and the proof search.
        drop(to_network);
        proof_stop.store(true, Ordering::Relaxed);
        found
    })
}

/// The way to the network's thread and back.
#[derive(Clone, Copy)]
struct Network<'a> {
    to: &'a mpsc::Sender<Box<Batch>>,
    from: &'a mpsc::Receiver<Evaluated>,
}

#[allow(clippy::too_many_arguments)]
fn search_with(
    search: &mut Search,
    capacity: usize,
    cache: &Cache,
    limits: &Limits,
    stopper: &Stopper,
    reporter: &mut dyn FnMut(Report),
    network: Network,
    kill: &OnceLock<Found>,
) -> Result<Option<(Move, Eval)>, String> {
    let (to_network, from_network) = (network.to, network.from);
    let mut progress = Progress { start: Instant::now(), simulations: 0, seldepth: 0 };
    let mut spare = vec![Box::new(Batch::new(capacity)), Box::new(Batch::new(capacity))];
    // The leaves of the batch the network has, if it has one.
    let mut flying: Option<u64> = None;
    let mut last_report = Instant::now();
    let mut idle = 0;
    let outcome = loop {
        let root = search.tree.node(Tree::ROOT);
        if root.kind == Kind::Terminal {
            // The game is over in the root: nothing to search.
            break Ok(());
        }
        let expanded = root.kind == Kind::Decision;
        let elapsed = progress.start.elapsed().as_millis() as u64;
        let simulations = progress.simulations;
        stopper.nodes.store(simulations, Ordering::Relaxed);
        if expanded {
            let moves = root.count;
            let rate = simulations as f64 / (elapsed.max(1) as f64);
            // Nothing is left to search: the root's result is settled, or the tree is full.
            let exhausted = flying.is_none() && (settled_proof(search) || idle > 64);
            // A kill the proof search proved ends a search that is not an analysis.
            let killed = proven_kill(search, kill).is_some();
            let done = stopper.stop.load(Ordering::Relaxed)
                || limits.hard_ms.is_some_and(|h| elapsed >= h)
                || limits.nodes.is_some_and(|n| simulations >= n)
                || limits.depth.is_some_and(|d| main_line(search).len() >= d.max(1) as usize)
                || (!limits.infinite && (moves == 1 || exhausted || killed));
            if done {
                break Ok(());
            }
            if exhausted {
                // An analysis goes on until it is stopped (spec 7): it waits.
                reporter(report(search, &progress, limits.candidates, proven_kill(search, kill)));
                while !stopper.stop.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(5));
                }
                break Ok(());
            }
            if !limits.infinite {
                // With a clock, time left over is saved for later moves: past the soft limit, a
                // search whose most visited move is also its best valued one stops. A move's own
                // time is not saved, so it is used, but for what cannot change the move.
                if let Some(soft) = limits.soft_ms
                    && !limits.fixed_time
                    && elapsed >= soft
                    && agreed(search)
                {
                    break Ok(());
                }
                if let Some(hard) = limits.hard_ms {
                    let remaining = rate * hard.saturating_sub(elapsed) as f64;
                    if elapsed > 50 && settled(search, remaining) {
                        break Ok(());
                    }
                }
            }
        } else if stopper.stop.load(Ordering::Relaxed) && progress.simulations > 0 {
            break Ok(());
        }

        let mut next = spare.pop().expect("a batch is free whenever the network has at most one");
        let done_any = gather(search, &mut next, cache, limits, flying.unwrap_or(0), &mut progress);
        let waiting = flying.take();
        // The new batch goes to the network at once, to be evaluated as soon as the one it has is.
        if next.leaves.is_empty() {
            spare.push(next);
        } else {
            let leaves = next.leaves.len() as u64;
            if let Err(mpsc::SendError(mut lost)) = to_network.send(next) {
                lost.abandon(search);
                break Err("the network stopped".to_string());
            }
            flying = Some(leaves);
        }
        if waiting.is_some() {
            let Ok((mut evaluated, result)) = from_network.recv() else {
                break Err("the network stopped".to_string());
            };
            if let Err(error) = result {
                evaluated.abandon(search);
                break Err(error);
            }
            complete(search, &mut evaluated, cache, &mut progress);
            spare.push(evaluated);
        }
        idle = if done_any || waiting.is_some() || flying.is_some() { 0 } else { idle + 1 };
        if last_report.elapsed().as_millis() >= 1000
            && search.tree.node(Tree::ROOT).kind == Kind::Decision
        {
            last_report = Instant::now();
            reporter(report(search, &progress, limits.candidates, proven_kill(search, kill)));
        }
    };
    // The batch the network still has: its visits are completed, or given up if it failed.
    if flying.is_some()
        && let Ok((mut evaluated, result)) = from_network.recv()
    {
        match result {
            Ok(()) => complete(search, &mut evaluated, cache, &mut progress),
            Err(_) => evaluated.abandon(search),
        }
    }
    outcome?;
    if search.tree.node(Tree::ROOT).kind != Kind::Decision {
        return Ok(None);
    }
    let proven = proven_kill(search, kill);
    reporter(report(search, &progress, limits.candidates, proven));
    if let Some(found) = proven {
        return Ok(Some((found.mv, kill_eval(found.plies))));
    }
    let best = search.best();
    Ok(best.map(|i| (search.tree.edges(Tree::ROOT)[i].mv, search.eval())))
}
