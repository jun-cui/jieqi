//! Turns self-play records into training batches for the Python trainer.
//!
//! The trainer loads this library with `ctypes` and calls the functions below. Features are
//! computed by the engine's own code ([`jieqifish::nnue::features`]), so what the trainer
//! learns from is exactly what the engine will see.
//!
//! Each side's view of a position is one row of feature numbers: its piece features (numbered
//! as the engine numbers them), then its threat features (numbered after all piece features),
//! then padding with the number of all features.
//!
//! A loader holds every record of its files in memory. Worker threads draw records at random,
//! skip the kinds of positions the configuration excludes, pick whose knowledge to see each
//! position with, mirror half of them left to right (the rules are symmetric), and hand finished
//! batches over a bounded queue.

use std::ffi::{CStr, c_char};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use jieqi_core::{Board, Piece, Point, Side};
use jieqi_engine_kit::rng::Rng;
use jieqifish::data::{
    FLAG_CAPTURE, FLAG_JIANG, FLAG_PROVEN, Knowledge, RECORD_SIZE, Record, VERSION, records,
};
use jieqifish::nnue::accumulator::evaluate_afresh;
use jieqifish::nnue::features::Orientation;
use jieqifish::nnue::features::{
    FEATURES, FEATURES_PER_BUCKET, KING_BUCKETS, MAX_ACTIVE, active_features, stack_bucket,
};
use jieqifish::nnue::threats::{MAX_THREATS, THREAT_FEATURES, ThreatList};
use jieqifish::nnue::{FORMAT_VERSION, L1, L2, L3, Network, STACKS, fnv1a};
use jieqifish::pos::Pos;
use jieqifish::score::ev;

/// Feature numbers per side's view of a position: at most `MAX_ACTIVE` piece features and
/// `MAX_THREATS` threat features.
const ROW: usize = MAX_ACTIVE + MAX_THREATS;

/// The sizes the trainer's model has to match.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ArchInfo {
    /// All features, piece and threat; the padding index is this number.
    pub features: u32,
    /// Piece features, which come first.
    pub piece_features: u32,
    /// Threat features, which come after them.
    pub threat_features: u32,
    /// Features per General bucket.
    pub features_per_bucket: u32,
    /// General buckets.
    pub buckets: u32,
    /// Feature numbers per side's view, padding included.
    pub max_active: u32,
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

/// A batch, in arrays the caller owns.
#[repr(C)]
#[derive(Debug)]
pub struct Batch {
    /// Room for this many positions.
    pub capacity: u32,
    /// Active features from the side to move's view, `max_active` per position, padded with
    /// `features`.
    pub stm: *mut i32,
    /// The same from the other side's view.
    pub nstm: *mut i32,
    /// The layer stack of each position.
    pub bucket: *mut i64,
    /// The target expected score.
    pub target: *mut f32,
    /// The search's expected score.
    pub score: *mut f32,
    /// The game's result.
    pub result: *mut f32,
}

/// One position's worth of a batch.
#[derive(Clone)]
struct Item {
    stm: [i32; ROW],
    nstm: [i32; ROW],
    bucket: i64,
    target: f32,
    score: f32,
    result: f32,
}

/// An open set of records with its workers.
pub struct Loader {
    records: Arc<Vec<Record>>,
    receiver: Option<Mutex<Receiver<Vec<Item>>>>,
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

/// The features and targets of one record seen with `knowledge`, mirrored or not; `None` for a
/// record without a result or a valid board, which batches leave out.
fn item(record: &Record, knowledge: Knowledge, mirror: bool, lambda: f32) -> Option<Item> {
    let mut pieces: Vec<(Point, Piece)> = record.pieces().collect();
    if mirror {
        for (point, _) in &mut pieces {
            *point = Point::new(8 - point.column(), point.row())?;
        }
    }
    let general = |side: Side| {
        pieces
            .iter()
            .find(|(_, p)| *p == Piece::Revealed(side, jieqi_core::PieceType::General))
            .map(|&(q, _)| q)
    };
    let pools = record.pools(knowledge);
    let us = record.turn();
    let mut points = [None; Point::COUNT];
    for &(point, piece) in &pieces {
        points[point.index()] = Some(piece);
    }
    let board = Board::new(&points, us).ok()?;
    // The attacks are the same for both views, only numbered differently.
    let threats = ThreatList::of(&board);
    debug_assert!(threats.as_slice().len() <= MAX_THREATS);
    let pad = (FEATURES + THREAT_FEATURES) as i32;
    let mut rows = [[pad; ROW]; 2];
    for (row, side) in rows.iter_mut().zip([us, us.opponent()]) {
        let mut features = [0u16; MAX_ACTIVE];
        let general = general(side)?;
        let n = active_features(
            side,
            general,
            pieces.iter().copied(),
            pools,
            record.limit(),
            &mut features,
        );
        for (slot, &f) in row.iter_mut().zip(&features[..n]) {
            *slot = i32::from(f);
        }
        let orientation = Orientation::new(side, general);
        for (slot, &threat) in row[MAX_ACTIVE..].iter_mut().zip(threats.as_slice()) {
            *slot = (FEATURES + orientation.threat_index(threat)) as i32;
        }
    }
    let [stm, nstm] = rows;
    let score = ev(record.score()) as f32;
    let result = record.result()? as f32;
    Some(Item {
        stm,
        nstm,
        bucket: stack_bucket(pieces.len() as u32) as i64,
        target: lambda * score + (1.0 - lambda) * result,
        score,
        result,
    })
}

fn wanted(record: &Record, config: &LoaderConfig) -> bool {
    let flags = record.flags();
    record.version() == VERSION
        && record.result().is_some()
        && !(config.skip_jiang != 0 && flags & FLAG_JIANG != 0)
        && !(config.skip_capture != 0 && flags & FLAG_CAPTURE != 0)
        && !(config.skip_proven != 0 && flags & FLAG_PROVEN != 0)
        && record.ply() >= config.min_ply
}

fn worker(
    records: Arc<Vec<Record>>,
    config: LoaderConfig,
    seed: u64,
    sender: SyncSender<Vec<Item>>,
) {
    let mut rng = Rng::new(seed);
    let total: f32 = config.knowledge.iter().sum::<f32>().max(1e-9);
    let size = config.batch_size.max(1) as usize;
    loop {
        let mut batch = Vec::with_capacity(size);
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
            if let Some(it) = item(record, knowledge_of(k as u32), mirror, config.lambda) {
                batch.push(it);
            }
        }
        if sender.send(batch).is_err() {
            return;
        }
    }
}

fn read_records(paths: &[String]) -> Result<Vec<Record>, String> {
    let mut all = Vec::new();
    for path in paths {
        let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        all.reserve(bytes.len() / RECORD_SIZE);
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
        features: (FEATURES + THREAT_FEATURES) as u32,
        piece_features: FEATURES as u32,
        threat_features: THREAT_FEATURES as u32,
        features_per_bucket: FEATURES_PER_BUCKET as u32,
        buckets: KING_BUCKETS as u32,
        max_active: ROW as u32,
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
            eprintln!("jieqifish-loader: {error}");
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

unsafe fn write_items(items: &[Item], batch: &mut Batch) -> u32 {
    let n = items.len().min(batch.capacity as usize);
    for (i, it) in items[..n].iter().enumerate() {
        // SAFETY: the caller's arrays hold `capacity` positions, and i < capacity.
        unsafe {
            std::ptr::copy_nonoverlapping(it.stm.as_ptr(), batch.stm.add(i * ROW), ROW);
            std::ptr::copy_nonoverlapping(it.nstm.as_ptr(), batch.nstm.add(i * ROW), ROW);
            *batch.bucket.add(i) = it.bucket;
            *batch.target.add(i) = it.target;
            *batch.score.add(i) = it.score;
            *batch.result.add(i) = it.result;
        }
    }
    n as u32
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
    let items: Vec<Item> = records[start..]
        .iter()
        .filter_map(|r| item(r, knowledge_of(knowledge), false, lambda))
        .take(batch.capacity as usize)
        .collect();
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
            eprintln!("jieqifish-loader: {path}: {error}");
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
        // What `item` leaves out: no result, or no valid board.
        if record.result().is_none() {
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
