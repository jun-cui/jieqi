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
//! leave out those that hang on the next move or are proven, pick whose knowledge to see each
//! position with, mirror half of them left to right (the rules are symmetric), and hand finished
//! batches over a bounded queue.

use std::ffi::{CStr, c_char};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::thread::JoinHandle;

use jieqi_core::{Board, Point};
use jieqi_engine_kit::rng::Rng;
use taida::data::{
    FLAG_CAPTURE, FLAG_JIANG, FLAG_PROVEN, FLAG_SAMPLE, Knowledge, RECORD_SIZE, Record, VERSION,
    records,
};
use taida::nnue::accumulator::evaluate_afresh;
use taida::nnue::features::{
    FEATURES, FEATURES_PER_BUCKET, MAX_ACTIVE, Orientation, board_features, stack_of,
};
use taida::nnue::threats::{
    MAX_THREATS, THREAT_FEATURES, THREAT_GROUPS, ThreatList, threat_groups,
};
use taida::nnue::{FORMAT_VERSION, L1, L2, L3, Network, STACKS, fnv1a};
use taida::pos::Pos;
use taida::score::ev;

/// Whose knowledge the trainer's numbers stand for.
const KNOWLEDGE: [Knowledge; 4] =
    [Knowledge::Mover, Knowledge::Opponent, Knowledge::Public, Knowledge::Arbiter];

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

/// A position to learn from.
struct Example {
    board: Board,
    /// The search's expected score.
    score: f32,
    /// The game's result; for a position from inside a search, the score again.
    result: f32,
}

impl Example {
    /// What `record` has to teach, its board mirrored left to right or not. `None` for a game's
    /// record without a result, and for one without a valid board.
    fn of(record: &Record, mirror: bool) -> Option<Example> {
        let score = ev(record.score()) as f32;
        let is_sample = record.flags() & FLAG_SAMPLE != 0;
        let result = if is_sample { score } else { record.result()? as f32 };
        let mut points = [None; Point::COUNT];
        for (point, piece) in record.pieces() {
            let column = if mirror { 8 - point.column() } else { point.column() };
            points[Point::new(column, point.row())?.index()] = Some(piece);
        }
        let board = Board::new(&points, record.turn()).ok()?;
        Some(Example { board, score, result })
    }
}

impl Items {
    /// The number of positions.
    fn len(&self) -> usize {
        self.stack.len()
    }

    /// Adds the features and targets of `example`, from `record`, seen with `knowledge`.
    fn push(&mut self, record: &Record, example: &Example, knowledge: Knowledge, lambda: f32) {
        let &Example { ref board, score, result } = example;
        let pools = record.pools(knowledge);
        // The attacks are the same for both views, only numbered differently.
        let threats = ThreatList::of(board);
        for (view, side) in [board.turn(), board.turn().opponent()].into_iter().enumerate() {
            let mut pieces = [0; MAX_ACTIVE];
            let n = board_features(side, board, pools, record.limit(), &mut pieces);
            self.pieces[view].push(pieces[..n].iter().copied());
            let orientation = Orientation::new(side, board.general(side));
            let threats = threats.as_slice().iter();
            self.threats[view].push(threats.map(|&threat| orientation.threat_index(threat)));
        }
        self.stack.push(stack_of(board.occupied().count(), board.dark().count()) as i64);
        self.target.push(lambda * score + (1.0 - lambda) * result);
        self.score.push(score);
        self.result.push(result);
    }
}

/// An open set of records with its workers.
pub struct Loader {
    records: Arc<Vec<Record>>,
    /// Where the workers' batches come from; `None` without workers.
    receiver: Option<Receiver<Items>>,
    workers: Vec<JoinHandle<()>>,
}

impl Loader {
    /// A loader of `records` whose workers, if `config` asks for any, are already at work.
    fn new(records: Vec<Record>, config: LoaderConfig) -> Loader {
        let mut loader = Loader { records: Arc::new(records), receiver: None, workers: Vec::new() };
        if config.threads > 0 {
            let (sender, receiver) = sync_channel(2 * config.threads as usize + 2);
            loader.receiver = Some(receiver);
            for t in 0..config.threads {
                let (records, sender) = (loader.records.clone(), sender.clone());
                let seed = config.seed ^ u64::from(t).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                let work = move || worker(&records, &config, seed, &sender);
                loader.workers.push(std::thread::spawn(work));
            }
        }
        loader
    }

    /// The records from number `first` on that there is something to learn from, in order.
    fn examples(&self, first: u64) -> impl Iterator<Item = (&Record, Example)> {
        let records = self.records.get(first as usize..).unwrap_or_default();
        records.iter().filter_map(|record| Some((record, Example::of(record, false)?)))
    }
}

impl Drop for Loader {
    fn drop(&mut self) {
        // Without a receiver every worker's next send fails, which is what ends it.
        self.receiver = None;
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

/// Whether random batches use a record. They leave out positions that hang on the next move (a
/// side under jiang, a best move that captures), which a search looks into before it trusts an
/// evaluation, and proven scores, which need none.
fn is_wanted(record: &Record) -> bool {
    record.version() == VERSION && record.flags() & (FLAG_JIANG | FLAG_CAPTURE | FLAG_PROVEN) == 0
}

/// Whose knowledge to see a position with, drawn by the shares of each kind.
fn draw_knowledge(shares: &[f32; 4], rng: &mut Rng) -> Knowledge {
    let mut left = rng.next_f64() as f32 * shares.iter().sum::<f32>();
    let mut kind = 0;
    while kind < 3 && left >= shares[kind] {
        left -= shares[kind];
        kind += 1;
    }
    KNOWLEDGE[kind]
}

/// Makes random batches until nobody takes them any more, or until next to no record turns out to
/// be of use.
fn worker(records: &[Record], config: &LoaderConfig, seed: u64, sender: &SyncSender<Items>) {
    let mut rng = Rng::new(seed);
    let mut draw = || {
        let record = &records[rng.below(records.len())];
        if !is_wanted(record) {
            return None;
        }
        let knowledge = draw_knowledge(&config.knowledge, &mut rng);
        let mirror = rng.next_u64() & 1 == 1;
        Some((record, Example::of(record, mirror)?, knowledge))
    };
    let size = config.batch_size as usize;
    loop {
        let mut batch = Items::default();
        let mut misses = 0;
        while batch.len() < size {
            match draw() {
                Some((record, example, knowledge)) => {
                    batch.push(record, &example, knowledge, config.lambda);
                }
                None if misses == 1000 * size => return,
                None => misses += 1,
            }
        }
        if sender.send(batch).is_err() {
            return;
        }
    }
}

/// Every record of some files.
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

/// The text a pointer of the trainer's points to.
///
/// # Safety
/// `text` must point to a NUL-terminated string.
unsafe fn string(text: *const c_char) -> String {
    // SAFETY: guaranteed by the caller.
    unsafe { CStr::from_ptr(text) }.to_string_lossy().into_owned()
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

/// Opens record files and starts the workers. Returns null if a file cannot be read or if there
/// are no records.
///
/// # Safety
/// `paths` must point to `n` pointers to NUL-terminated strings, and `config` to a
/// `LoaderConfig`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jl_open(
    paths: *const *const c_char,
    n: u32,
    config: *const LoaderConfig,
) -> *mut Loader {
    // SAFETY: guaranteed by the caller.
    let paths = unsafe { std::slice::from_raw_parts(paths, n as usize) };
    // SAFETY: as above.
    let paths: Vec<String> = paths.iter().map(|&path| unsafe { string(path) }).collect();
    match read_records(&paths) {
        // SAFETY: as above.
        Ok(records) if !records.is_empty() => unsafe {
            Box::into_raw(Box::new(Loader::new(records, *config)))
        },
        Ok(_) => std::ptr::null_mut(),
        Err(error) => {
            eprintln!("taida-loader: {error}");
            std::ptr::null_mut()
        }
    }
}

/// The number of records loaded.
///
/// # Safety
/// `loader` must come from `jl_open`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jl_records(loader: *const Loader) -> u64 {
    // SAFETY: guaranteed by the caller.
    let loader = unsafe { &*loader };
    loader.records.len() as u64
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
/// workers or its records hold nothing to learn from.
///
/// # Safety
/// `loader` must come from `jl_open` and be in no other call, and `batch` must describe arrays of
/// its capacity.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jl_next(loader: *mut Loader, batch: *mut Batch) -> u32 {
    // SAFETY: guaranteed by the caller.
    let (loader, batch) = unsafe { (&mut *loader, &mut *batch) };
    match loader.receiver.as_mut().map(|receiver| receiver.recv()) {
        // SAFETY: guaranteed by the caller.
        Some(Ok(items)) => unsafe { write_items(&items, batch) },
        _ => 0,
    }
}

/// Fills `batch` with records `first`, `first + 1`, … in order, seen with `knowledge` (0 the
/// mover's, 1 the opponent's, 2 a spectator's, 3 the arbiter's), without choosing, mirroring or
/// randomness: for validation and for checking the engine against the trainer. Records without
/// a result or a valid board are left out. Returns how many were written.
///
/// # Safety
/// `loader` must come from `jl_open` and `batch` must describe arrays of its capacity.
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
    let mut items = Items::default();
    for (record, example) in loader.examples(first).take(batch.capacity as usize) {
        items.push(record, &example, KNOWLEDGE[knowledge as usize], lambda);
    }
    // SAFETY: guaranteed by the caller.
    unsafe { write_items(&items, batch) }
}

/// The engine's own integer output, with the network in `net_path`, for the records that
/// `jl_fill` writes with the same `first` and `knowledge`, so that the trainer can compare the
/// two position by position. Writes up to `count` outputs and returns how many, or -1 if the
/// network cannot be read.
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
    let (loader, path) = unsafe { (&*loader, string(net_path)) };
    let net = match Network::load(&path) {
        Ok(net) => net,
        Err(error) => {
            eprintln!("taida-loader: {path}: {error}");
            return -1;
        }
    };
    let mut written = 0;
    for (record, example) in loader.examples(first).take(count as usize) {
        let pools = record.pools(KNOWLEDGE[knowledge as usize]);
        let pos = Pos::from_parts(example.board, pools, record.limit());
        // SAFETY: written < count, the size of `out`.
        unsafe { out.add(written).write(evaluate_afresh(&net, &pos)) };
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
/// `loader` must come from `jl_open`, be in no other call and not be used again.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jl_close(loader: *mut Loader) {
    // SAFETY: guaranteed by the caller.
    drop(unsafe { Box::from_raw(loader) });
}
