//! Turns self-play records into training batches for the Python trainer.
//!
//! The trainer loads this library with `ctypes` and calls the functions below. Features are
//! computed by the engine's own code ([`makojie_ab::nnue::features`]), so what the trainer
//! learns from is exactly what the engine will see.
//!
//! Each side's view of a position is a list of its piece features and one of its threat features,
//! numbered as the engine numbers them. A batch holds the lists of all views one after another,
//! with where each begins: about 80 of the 224 features a view can have are active, and a batch
//! padded to that many is three times the memory to move, which kept the GPU waiting whenever
//! self-play had the CPU busy too.
//!
//! What the network learns from is lessons: records whose score is a teacher's opinion of the
//! position as one side knows it, or a spectator, and whose pools are what that one knows.
//!
//! A loader holds every record of its files in memory. Worker threads draw records at random,
//! leave out those that hang on the next move or are proven, mirror half of them left to right
//! (the rules are symmetric), and hand finished batches over a bounded queue. For validation, and
//! to compare the engine with the trainer, it also gives the records of games in order.

use std::ffi::{CStr, c_char};
use std::fs::File;
use std::io::Read;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use jieqi_core::{Board, Point};
use jieqi_engine_kit::rng::Rng;
use jieqi_engine_kit::threads::{available_threads, lock, run_jobs};
use makojie_ab::data::{
    FLAG_CAPTURE, FLAG_JIANG, FLAG_PROVEN, FLAG_SAMPLE, Knowledge, RECORD_SIZE, Record, VERSION,
};
use makojie_ab::nnue::accumulator::evaluate_afresh;
use makojie_ab::nnue::features::{
    FEATURES, FEATURES_PER_BUCKET, MAX_ACTIVE, Orientation, board_features, stack_of,
};
use makojie_ab::nnue::threats::{
    MAX_THREATS, THREAT_FEATURES, THREAT_GROUPS, ThreatList, threat_groups,
};
use makojie_ab::nnue::{FORMAT_VERSION, L1, L2, L3, Network, STACKS, fnv1a};
use makojie_ab::pos::Pos;
use makojie_ab::score::ev;

/// Whose knowledge the trainer's numbers stand for.
const KNOWLEDGE: [Knowledge; 3] = [Knowledge::Mover, Knowledge::Opponent, Knowledge::Public];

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
    /// The expected score that the record's score stands for: a search's or, in a lesson, the
    /// teacher's opinion.
    pub score: *mut f32,
    /// The game's result, less the luck of the reveals after the position; for a position from
    /// inside a search, the score again.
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
    score: Vec<f32>,
    result: Vec<f32>,
}

/// A position to learn from.
struct Example {
    board: Board,
    /// The record's score as an expected score.
    score: f32,
    /// The game's result, less the luck of the reveals after the position, which leaves its average
    /// alone; for a position from inside a search, the score again.
    result: f32,
}

impl Example {
    /// What `record` has to teach, its board mirrored left to right or not. `None` for a game's
    /// record without a result, and for one without a valid board.
    fn of(record: &Record, mirror: bool) -> Option<Example> {
        let score = ev(record.score()) as f32;
        let is_sample = record.flags() & FLAG_SAMPLE != 0;
        let result = if is_sample { score } else { (record.result()? - record.luck()) as f32 };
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

    /// Adds the features and answers of `example`, from `record`, seen with `knowledge`.
    fn push(&mut self, record: &Record, example: &Example, knowledge: Knowledge) {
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
        self.score.push(score);
        self.result.push(result);
    }
}

/// A [`Record`] as a file holds it.
type Bytes = [u8; RECORD_SIZE];

/// An open set of records with its workers.
pub struct Loader {
    records: Arc<Vec<Bytes>>,
    /// Where the workers' batches come from; `None` without workers.
    receiver: Option<Receiver<Items>>,
    workers: Vec<JoinHandle<()>>,
}

impl Loader {
    /// A loader of `records` whose workers, if `config` asks for any, are already at work.
    fn new(records: Vec<Bytes>, config: LoaderConfig) -> Loader {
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
    fn examples(&self, first: u64) -> impl Iterator<Item = (Record, Example)> {
        let records = self.records.get(first as usize..).unwrap_or_default();
        records.iter().map(|&bytes| Record(bytes)).filter_map(|record| {
            let example = Example::of(&record, false)?;
            Some((record, example))
        })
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

/// Makes random batches until nobody takes them any more, or until next to no record turns out to
/// be of use.
fn worker(records: &[Bytes], config: &LoaderConfig, seed: u64, sender: &SyncSender<Items>) {
    let mut rng = Rng::new(seed);
    let mut draw = || {
        let record = Record(records[rng.below(records.len())]);
        if !is_wanted(&record) {
            return None;
        }
        let mirror = rng.next_u64() & 1 == 1;
        let example = Example::of(&record, mirror)?;
        Some((record, example))
    };
    let size = config.batch_size as usize;
    loop {
        let mut batch = Items::default();
        let mut misses = 0;
        while batch.len() < size {
            match draw() {
                // In a lesson the side to move knows just what the one it is for does.
                Some((record, example)) => batch.push(&record, &example, Knowledge::Mover),
                None if misses == 1000 * size => return,
                None => misses += 1,
            }
        }
        if sender.send(batch).is_err() {
            return;
        }
    }
}

/// Every record of some files, a partial one at the end of a file left out. The files are read side
/// by side, each into its part of the whole: there are gigabytes of them, and the GPU waits.
fn read_records(paths: &[String]) -> Result<Vec<Bytes>, String> {
    let mut files = Vec::with_capacity(paths.len());
    for path in paths {
        let sized = |file: File| Ok((file.metadata()?.len() as usize / RECORD_SIZE, file));
        files.push(File::open(path).and_then(sized).map_err(|e| format!("{path}: {e}"))?);
    }
    let mut all = vec![[0; RECORD_SIZE]; files.iter().map(|(size, _)| size).sum()];
    let mut rest = &mut all[..];
    let parts = files.into_iter().map(|(size, file)| {
        Mutex::new((file, rest.split_off_mut(..size).expect("room for every file")))
    });
    let parts: Vec<_> = parts.collect();
    let read = |(): &mut (), i| {
        let (file, part) = &mut *lock(&parts[i as usize]);
        file.read_exact(part.as_flattened_mut()).map_err(|e| format!("{}: {e}", paths[i as usize]))
    };
    run_jobs(parts.len() as u64, available_threads(), |_| (), read)?;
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
            eprintln!("makojie-ab-loader: {error}");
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
/// mover's, 1 the opponent's, 2 a spectator's), without choosing, mirroring or randomness: for
/// validation and for checking the engine against the trainer. Records without a result or a
/// valid board are left out. Returns how many were written.
///
/// # Safety
/// `loader` must come from `jl_open` and `batch` must describe arrays of its capacity.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jl_fill(
    loader: *const Loader,
    first: u64,
    knowledge: u32,
    batch: *mut Batch,
) -> u32 {
    // SAFETY: guaranteed by the caller.
    let (loader, batch) = unsafe { (&*loader, &mut *batch) };
    let mut items = Items::default();
    for (record, example) in loader.examples(first).take(batch.capacity as usize) {
        items.push(&record, &example, KNOWLEDGE[knowledge as usize]);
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
            eprintln!("makojie-ab-loader: {path}: {error}");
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn files_are_read_in_order_and_cut_to_whole_records() {
        // The files have 3, 0, 1, … records, filled with the file's number, and a part of another.
        let sizes = [3, 0, 1, 200, 7];
        let paths: Vec<String> = (0..sizes.len())
            .map(|i| {
                std::env::temp_dir().join(format!("makojie-ab-loader-{}-{i}", std::process::id()))
            })
            .map(|path| path.to_str().expect("a plain path").to_string())
            .collect();
        for (i, path) in paths.iter().enumerate() {
            std::fs::write(path, vec![i as u8; sizes[i] * RECORD_SIZE + 9 * i]).unwrap();
        }
        let read = read_records(&paths);
        let missing = read_records(&[paths[0].clone(), format!("{}-none", paths[0])]);
        for path in &paths {
            std::fs::remove_file(path).unwrap();
        }
        let expected: Vec<Bytes> = sizes
            .iter()
            .enumerate()
            .flat_map(|(i, &size)| std::iter::repeat_n([i as u8; RECORD_SIZE], size))
            .collect();
        assert_eq!(read.unwrap(), expected);
        assert!(missing.is_err());
    }
}
