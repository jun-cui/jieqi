//! Turns self-play records into training batches for the Python trainer.
//!
//! The trainer loads this library with `ctypes` and calls the functions below. Features are
//! computed by the engine's own code ([`taida::nnue::features`]), so what the trainer
//! learns from is exactly what the engine will see.
//!
//! Each side's view of a position is a list of its piece features and one of its threat features,
//! numbered as the engine numbers them. A batch holds the lists of all views one after another,
//! with where each begins: about 80 of the 224 features a view can have are active, and a batch
//! padded to that many is three times the memory to move, which kept the GPU waiting whenever
//! self-play had the CPU busy too.
//!
//! A position of a game is learned from its search's score and the game's result; one from inside
//! a search, which has no result, from its score alone.
//!
//! A loader holds every record of its files in memory. Worker threads draw records at random,
//! skip the kinds of positions the configuration excludes, pick whose knowledge to see each
//! position with, mirror half of them left to right (the rules are symmetric), and hand finished
//! batches over a bounded queue.

use std::ffi::{CStr, c_char};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use jieqi_core::{Board, Point};
use jieqi_engine_kit::rng::Rng;
use taida::data::{
    FLAG_CAPTURE, FLAG_JIANG, FLAG_PROVEN, FLAG_SAMPLE, Knowledge, RECORD_SIZE, Record, VERSION,
    records,
};
use taida::nnue::accumulator::evaluate_afresh;
use taida::nnue::features::Orientation;
use taida::nnue::features::{FEATURES, FEATURES_PER_BUCKET, MAX_ACTIVE, board_features, stack_of};
use taida::nnue::threats::{
    MAX_THREATS, THREAT_FEATURES, THREAT_GROUPS, ThreatList, threat_groups,
};
use taida::nnue::{FORMAT_VERSION, L1, L2, L3, Network, STACKS, fnv1a};
use taida::pos::Pos;
use taida::score::ev;

/// The sizes the trainer's model has to match.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ArchInfo {
    /// Piece features.
    pub piece_features: u32,
    /// Piece features per General bucket.
    pub features_per_bucket: u32,
    /// The most piece features a view of a position has.
    pub max_pieces: u32,
    /// Threat features.
    pub threat_features: u32,
    /// Groups of threat features (`jl_threat_groups`).
    pub threat_groups: u32,
    /// The most threat features a view of a position has.
    pub max_threats: u32,
    /// Feature transformer outputs per side.
    pub l1: u32,
    /// First hidden layer.
    pub l2: u32,
    /// Second hidden layer.
    pub l3: u32,
    /// Layer stacks.
    pub stacks: u32,
    /// The network file format.
    pub format_version: u32,
    /// The record format.
    pub record_version: u32,
}

/// How batches are made.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LoaderConfig {
    /// Positions per batch.
    pub batch_size: u32,
    /// Worker threads.
    pub threads: u32,
    /// Seed of the workers' random numbers.
    pub seed: u64,
    /// The share of the search's score in the target; the rest is the game's result.
    pub lambda: f32,
    /// How often each kind of knowledge is used: the mover's, the opponent's, a spectator's,
    /// the arbiter's.
    pub knowledge: [f32; 4],
    /// Skip positions where the side to move is under jiang.
    pub skip_jiang: u8,
    /// Skip positions whose best move captures.
    pub skip_capture: u8,
    /// Skip positions with a proven score.
    pub skip_proven: u8,
    /// Mirror half of the positions left to right.
    pub mirror: u8,
    /// Skip positions before this ply.
    pub min_ply: u32,
}

/// A batch, in arrays the caller owns. It has the side to move's view of every position, then the
/// other side's of every position.
#[repr(C)]
#[derive(Debug)]
pub struct Batch {
    /// Room for this many positions, and for the most features of each kind in both views of all.
    pub capacity: u32,
    /// The piece features written.
    pub n_pieces: u32,
    /// The threat features written.
    pub n_threats: u32,
    /// The active piece features of one view after another.
    pub pieces: *mut u32,
    /// Where each view's begin.
    pub piece_starts: *mut u32,
    /// The active threat features of one view after another.
    pub threats: *mut u32,
    /// Where each view's begin.
    pub threat_starts: *mut u32,
    /// The layer stack of each position.
    pub stack: *mut i64,
    /// The target expected score.
    pub target: *mut f32,
    /// The search's expected score.
    pub score: *mut f32,
    /// The game's result; for a position from inside a search, the score again.
    pub result: *mut f32,
}

/// The active features of one kind in one view after another.
#[derive(Default)]
struct Lists {
    features: Vec<u32>,
    /// Where each view's begin.
    starts: Vec<u32>,
}

impl Lists {
    fn push(&mut self, view: impl IntoIterator<Item = u32>) {
        self.starts.push(self.features.len() as u32);
        self.features.extend(view);
    }
}

/// Positions as a batch holds them.
#[derive(Default)]
struct Items {
    /// The features of the side to move's views, and of the other side's.
    pieces: [Lists; 2],
    threats: [Lists; 2],
    stack: Vec<i64>,
    target: Vec<f32>,
    score: Vec<f32>,
    result: Vec<f32>,
}

/// An open set of records with its workers.
pub struct Loader {
    records: Arc<Vec<Record>>,
    receiver: Option<Mutex<Receiver<Items>>>,
    workers: Vec<JoinHandle<()>>,
}

fn knowledge_of(index: u32) -> Knowledge {
    match index {
        1 => Knowledge::Opponent,
        2 => Knowledge::Public,
        3 => Knowledge::Arbiter,
        _ => Knowledge::Mover,
    }
}

impl Items {
    /// The number of positions.
    fn len(&self) -> usize {
        self.stack.len()
    }

    /// Adds the features and targets of one record seen with `knowledge`, mirrored or not.
    /// `None`, and nothing is added, for a game's record without a result or a record without a
    /// valid board, which batches leave out.
    fn push(
        &mut self,
        record: &Record,
        knowledge: Knowledge,
        mirror: bool,
        lambda: f32,
    ) -> Option<()> {
        let score = ev(record.score()) as f32;
        let result = if is_sample(record) { score } else { record.result()? as f32 };
        let us = record.turn();
        let mut points = [None; Point::COUNT];
        for (point, piece) in record.pieces() {
            let column = if mirror { 8 - point.column() } else { point.column() };
            points[Point::new(column, point.row())?.index()] = Some(piece);
        }
        let board = Board::new(&points, us).ok()?;
        let pools = record.pools(knowledge);
        // The attacks are the same for both views, only numbered differently.
        let threats = ThreatList::of(&board);
        for (view, side) in [us, us.opponent()].into_iter().enumerate() {
            let mut pieces = [0; MAX_ACTIVE];
            let n = board_features(side, &board, pools, record.limit(), &mut pieces);
            self.pieces[view].push(pieces[..n].iter().copied());
            let orientation = Orientation::new(side, board.general(side));
            let threats = threats.as_slice().iter();
            self.threats[view].push(threats.map(|&threat| orientation.threat_index(threat)));
        }
        self.stack.push(stack_of(board.occupied().count(), board.dark().count()) as i64);
        self.target.push(lambda * score + (1.0 - lambda) * result);
        self.score.push(score);
        self.result.push(result);
        Some(())
    }
}

/// Whether a record comes from inside a search, not from a game.
fn is_sample(record: &Record) -> bool {
    record.flags() & FLAG_SAMPLE != 0
}

fn wanted(record: &Record, config: &LoaderConfig) -> bool {
    let flags = record.flags();
    record.version() == VERSION
        && (is_sample(record) || record.result().is_some())
        && !(config.skip_jiang != 0 && flags & FLAG_JIANG != 0)
        && !(config.skip_capture != 0 && flags & FLAG_CAPTURE != 0)
        && !(config.skip_proven != 0 && flags & FLAG_PROVEN != 0)
        && record.ply() >= config.min_ply
}

fn worker(records: Arc<Vec<Record>>, config: LoaderConfig, seed: u64, sender: SyncSender<Items>) {
    let mut rng = Rng::new(seed);
    let total: f32 = config.knowledge.iter().sum::<f32>().max(1e-9);
    let size = config.batch_size.max(1) as usize;
    loop {
        let mut batch = Items::default();
        let mut misses = 0usize;
        while batch.len() < size {
            let record = &records[rng.below(records.len())];
            if !wanted(record, &config) {
                misses += 1;
                if misses > 1000 * size {
                    return;
                }
                continue;
            }
            let mut pick = rng.next_f64() as f32 * total;
            let mut k = 0;
            while k < 3 && pick >= config.knowledge[k] {
                pick -= config.knowledge[k];
                k += 1;
            }
            let mirror = config.mirror != 0 && rng.next_u64() & 1 == 1;
            // A record that cannot be used is passed over.
            let _ = batch.push(record, knowledge_of(k as u32), mirror, config.lambda);
        }
        if sender.send(batch).is_err() {
            return;
        }
    }
}

fn read_records(paths: &[String]) -> Result<Vec<Record>, String> {
    // Room for all of them at once: a list of gigabytes should not be copied to grow.
    let size = |path: &String| std::fs::metadata(path).map_or(0, |file| file.len() as usize);
    let mut all = Vec::with_capacity(paths.iter().map(size).sum::<usize>() / RECORD_SIZE);
    for path in paths {
        let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        all.extend(records(&bytes));
    }
    Ok(all)
}

unsafe fn strings(paths: *const *const c_char, n: u32) -> Vec<String> {
    (0..n as usize)
        .filter_map(|i| {
            // SAFETY: the caller passes `n` valid pointers to NUL-terminated strings.
            let p = unsafe { *paths.add(i) };
            (!p.is_null()).then(|| {
                // SAFETY: as above.
                unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
            })
        })
        .collect()
}

/// Writes the architecture into `out`.
///
/// # Safety
/// `out` must point to an `ArchInfo`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jl_info(out: *mut ArchInfo) {
    let info = ArchInfo {
        piece_features: FEATURES as u32,
        features_per_bucket: FEATURES_PER_BUCKET as u32,
        max_pieces: MAX_ACTIVE as u32,
        threat_features: THREAT_FEATURES as u32,
        threat_groups: THREAT_GROUPS as u32,
        max_threats: MAX_THREATS as u32,
        l1: L1 as u32,
        l2: L2 as u32,
        l3: L3 as u32,
        stacks: STACKS as u32,
        format_version: FORMAT_VERSION,
        record_version: u32::from(VERSION),
    };
    // SAFETY: the caller passes a valid pointer.
    unsafe { out.write(info) };
}

/// Writes the group of every threat feature into `out` (`threat_groups` in the engine).
///
/// # Safety
/// `out` must hold `threat_features` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jl_threat_groups(out: *mut u32) {
    let groups = threat_groups();
    // SAFETY: there is one group for each feature, and `out` has room for them.
    unsafe { std::ptr::copy_nonoverlapping(groups.as_ptr(), out, groups.len()) };
}

/// Opens record files and starts the workers. Returns null if a file cannot be read or holds
/// no records.
///
/// # Safety
/// `paths` must hold `n` pointers to NUL-terminated strings and `config` must point to a
/// `LoaderConfig`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jl_open(
    paths: *const *const c_char,
    n: u32,
    config: *const LoaderConfig,
) -> *mut Loader {
    // SAFETY: guaranteed by the caller.
    let (paths, config) = unsafe { (strings(paths, n), *config) };
    let records = match read_records(&paths) {
        Ok(records) if !records.is_empty() => Arc::new(records),
        Ok(_) => return std::ptr::null_mut(),
        Err(error) => {
            eprintln!("taida-loader: {error}");
            return std::ptr::null_mut();
        }
    };
    let mut loader = Loader { records: records.clone(), receiver: None, workers: Vec::new() };
    if config.threads > 0 {
        let (sender, receiver) = sync_channel(2 * config.threads as usize + 2);
        for t in 0..config.threads {
            let (records, sender) = (records.clone(), sender.clone());
            let seed = config.seed ^ u64::from(t).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            loader.workers.push(std::thread::spawn(move || worker(records, config, seed, sender)));
        }
        loader.receiver = Some(Mutex::new(receiver));
    }
    Box::into_raw(Box::new(loader))
}

/// The number of records loaded.
///
/// # Safety
/// `loader` must come from `jl_open`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jl_records(loader: *const Loader) -> u64 {
    // SAFETY: guaranteed by the caller.
    unsafe { (*loader).records.len() as u64 }
}

/// Copies `items` into the caller's arrays and returns how many positions they are.
///
/// # Safety
/// `batch` must describe arrays of its capacity, and `items` must be no more positions than that.
unsafe fn write_items(items: &Items, batch: &mut Batch) -> u32 {
    assert!(items.len() <= batch.capacity as usize, "more positions than the batch has room for");
    unsafe fn copy<T: Copy>(from: &[T], to: *mut T) {
        // SAFETY: the caller's array has room for `from`.
        unsafe { std::ptr::copy_nonoverlapping(from.as_ptr(), to, from.len()) }
    }
    /// Writes the lists of the side to move's views, then the other side's. Returns how many
    /// features they have.
    unsafe fn join([us, them]: &[Lists; 2], features: *mut u32, starts: *mut u32) -> u32 {
        let first = us.features.len() as u32;
        // SAFETY: the caller's arrays have room for both.
        unsafe {
            copy(&us.features, features);
            copy(&them.features, features.add(us.features.len()));
            copy(&us.starts, starts);
            for (i, start) in them.starts.iter().enumerate() {
                *starts.add(us.starts.len() + i) = first + start;
            }
        }
        first + them.features.len() as u32
    }
    // SAFETY: each array has room for its share of `capacity` positions: the most features there
    // can be and a start for each of two views, and one of everything else.
    unsafe {
        batch.n_pieces = join(&items.pieces, batch.pieces, batch.piece_starts);
        batch.n_threats = join(&items.threats, batch.threats, batch.threat_starts);
        copy(&items.stack, batch.stack);
        copy(&items.target, batch.target);
        copy(&items.score, batch.score);
        copy(&items.result, batch.result);
    }
    items.len() as u32
}

/// Fills `batch` with the next random batch and returns its size, 0 when the loader has no
/// workers or the configuration excludes every record.
///
/// # Safety
/// `loader` must come from `jl_open` and `batch` must describe arrays of its capacity.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jl_next(loader: *mut Loader, batch: *mut Batch) -> u32 {
    // SAFETY: guaranteed by the caller.
    let (loader, batch) = unsafe { (&*loader, &mut *batch) };
    let Some(receiver) = &loader.receiver else { return 0 };
    let items = match receiver.lock() {
        Ok(r) => r.recv(),
        Err(_) => return 0,
    };
    match items {
        // SAFETY: guaranteed by the caller.
        Ok(items) => unsafe { write_items(&items, batch) },
        Err(_) => 0,
    }
}

/// Fills `batch` with records `first`, `first + 1`, … in order, seen with `knowledge` (0 the
/// mover's, 1 the opponent's, 2 a spectator's, 3 the arbiter's), without filters, mirroring or
/// randomness: for validation and for checking the engine against the trainer. Records without
/// a result or a valid board are skipped. Returns how many were written.
///
/// # Safety
/// As for `jl_next`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jl_fill(
    loader: *const Loader,
    first: u64,
    knowledge: u32,
    lambda: f32,
    batch: *mut Batch,
) -> u32 {
    // SAFETY: guaranteed by the caller.
    let (loader, batch) = unsafe { (&*loader, &mut *batch) };
    let records = &loader.records;
    let start = (first as usize).min(records.len());
    let mut items = Items::default();
    for record in &records[start..] {
        if items.len() == batch.capacity as usize {
            break;
        }
        // A record that cannot be used is passed over.
        let _ = items.push(record, knowledge_of(knowledge), false, lambda);
    }
    // SAFETY: guaranteed by the caller.
    unsafe { write_items(&items, batch) }
}

/// The engine's own integer output for records `first`, `first + 1`, … seen with `knowledge`,
/// with the network in `net_path`. It skips exactly the records `jl_fill` skips, so that the
/// trainer can compare the two position by position. Writes up to `count` outputs and returns
/// how many, or -1 if the network cannot be read.
///
/// # Safety
/// `loader` must come from `jl_open`, `net_path` must be a NUL-terminated string and `out` must
/// hold `count` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jl_engine_eval(
    loader: *const Loader,
    net_path: *const c_char,
    first: u64,
    knowledge: u32,
    count: u32,
    out: *mut i32,
) -> i32 {
    // SAFETY: guaranteed by the caller.
    let (loader, path) =
        unsafe { (&*loader, CStr::from_ptr(net_path).to_string_lossy().into_owned()) };
    let net = match Network::load(&path) {
        Ok(net) => net,
        Err(error) => {
            eprintln!("taida-loader: {path}: {error}");
            return -1;
        }
    };
    let records = &loader.records;
    let start = (first as usize).min(records.len());
    let mut written = 0;
    for record in &records[start..] {
        if written >= count as usize {
            break;
        }
        // What `Items::push` leaves out: no result, or no valid board.
        if record.result().is_none() && !is_sample(record) {
            continue;
        }
        let Some(board) = record.board() else { continue };
        let pools = record.pools(knowledge_of(knowledge));
        let value = evaluate_afresh(&net, &Pos::from_parts(board, pools, record.limit()));
        // SAFETY: written < count, the size of `out`.
        unsafe { *out.add(written) = value };
        written += 1;
    }
    written as i32
}

/// FNV-1a 64 of `len` bytes, the checksum of network files.
///
/// # Safety
/// `data` must point to `len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jl_fnv1a(data: *const u8, len: usize) -> u64 {
    // SAFETY: guaranteed by the caller.
    fnv1a(unsafe { std::slice::from_raw_parts(data, len) })
}

/// Stops the workers and frees the loader.
///
/// # Safety
/// `loader` must come from `jl_open` and not be used again.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jl_close(loader: *mut Loader) {
    if loader.is_null() {
        return;
    }
    // SAFETY: guaranteed by the caller.
    let mut loader = unsafe { Box::from_raw(loader) };
    // Dropping the receiver makes every worker's next send fail.
    let receiver = loader.receiver.take();
    if let Some(receiver) = &receiver
        && let Ok(r) = receiver.lock()
    {
        while r.try_recv().is_ok() {}
    }
    drop(receiver);
    for worker in loader.workers.drain(..) {
        let _ = worker.join();
    }
}
