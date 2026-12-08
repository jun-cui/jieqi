//! What JieqiZero's trainer loads with `ctypes`: the self-play driver, with the network run in
//! PyTorch by the caller, and the loader that turns self-play records into training samples
//! with the engine's own encoder.
//!
//! Every function returns 0 for success, or a negative number after which
//! [`jz_last_error`] says what went wrong. The batches live in this library: [`jz_driver_buffers`]
//! and [`jz_loader_buffers`] give their addresses, which the trainer sees as NumPy arrays without
//! copying.

mod loader;

use std::cell::RefCell;
use std::ffi::{CStr, c_char};

use jieqizero::encode::{
    EDGE_TYPES, ENCODING, GLOBALS, HISTORY, Inputs, MAX_EDGES, MAX_MOVES, POINTS, TOKENS, VALUES,
};
use jieqizero::net::Outputs;
use jieqizero::search::Settings;
use jieqizero::selfplay::{Config, Driver};
use serde_json::Value;

thread_local! {
    static LAST_ERROR: RefCell<String> = const { RefCell::new(String::new()) };
}

fn fail(error: impl Into<String>) -> i32 {
    LAST_ERROR.with(|e| *e.borrow_mut() = error.into());
    -1
}

/// Copies the last error into `buffer` (of `capacity` bytes, with a terminating zero) and returns
/// its length.
///
/// # Safety
/// `buffer` must hold `capacity` bytes, or be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jz_last_error(buffer: *mut u8, capacity: usize) -> usize {
    LAST_ERROR.with(|e| {
        let e = e.borrow();
        if !buffer.is_null() && capacity > 0 {
            let n = e.len().min(capacity - 1);
            // SAFETY: the caller gives `capacity` bytes at `buffer`, and n + 1 <= capacity.
            unsafe {
                std::ptr::copy_nonoverlapping(e.as_ptr(), buffer, n);
                *buffer.add(n) = 0;
            }
        }
        e.len()
    })
}

/// The sizes of the encoding: points, tokens, earlier positions, inputs about the whole
/// position, edge kinds, edges, moves, values per move and the encoding's version, in that
/// order, into `out` (9 numbers).
///
/// # Safety
/// `out` must hold 9 numbers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jz_constants(out: *mut u64) {
    let values = [
        POINTS,
        TOKENS,
        HISTORY,
        GLOBALS,
        EDGE_TYPES,
        MAX_EDGES,
        MAX_MOVES,
        VALUES,
        ENCODING as usize,
    ];
    for (i, v) in values.into_iter().enumerate() {
        // SAFETY: the caller gives room for 9 numbers.
        unsafe { *out.add(i) = v as u64 };
    }
}

/// The addresses of a batch of inputs.
#[repr(C)]
pub struct InputPointers {
    cur: *mut u8,
    hist: *mut u8,
    feat: *mut u8,
    glob: *mut f32,
    mix: *mut f32,
    edges: *mut i32,
    mfrom: *mut u8,
    mto: *mut u8,
    counts: *mut u16,
    capacity: u64,
}

impl InputPointers {
    fn of(inputs: &mut Inputs) -> InputPointers {
        InputPointers {
            cur: inputs.cur.as_mut_ptr(),
            hist: inputs.hist.as_mut_ptr(),
            feat: inputs.feat.as_mut_ptr(),
            glob: inputs.glob.as_mut_ptr(),
            mix: inputs.mix.as_mut_ptr(),
            edges: inputs.edges.as_mut_ptr(),
            mfrom: inputs.mfrom.as_mut_ptr(),
            mto: inputs.mto.as_mut_ptr(),
            counts: inputs.counts.as_mut_ptr(),
            capacity: inputs.capacity as u64,
        }
    }
}

/// The addresses of a batch of outputs.
#[repr(C)]
pub struct OutputPointers {
    policy: *mut f32,
    values: *mut f32,
    wdl: *mut f32,
    moves_left: *mut f32,
}

/// The addresses of a batch of targets.
#[repr(C)]
pub struct TargetPointers {
    policy: *mut f32,
    policy_weight: *mut f32,
    wdl: *mut f32,
    values: *mut f32,
    values_weight: *mut f32,
    moves_left: *mut f32,
    short: *mut f32,
    short_weight: *mut f32,
    knowledge: *mut u8,
    moves_left_weight: *mut f32,
    opp_from: *mut u8,
    opp_to: *mut u8,
    opp_policy: *mut f32,
    opp_weight: *mut f32,
}

/// Reads a C string.
///
/// # Safety
/// `text` must be a valid, zero-terminated string.
unsafe fn text<'a>(text: *const c_char) -> Result<&'a str, String> {
    if text.is_null() {
        return Err("a null string".into());
    }
    // SAFETY: the caller passes a valid zero-terminated string.
    unsafe { CStr::from_ptr(text) }.to_str().map_err(|e| e.to_string())
}

/// A self-play or match driver with its batches.
pub struct DriverHandle {
    driver: Driver,
    inputs: [Inputs; 2],
    outputs: [Outputs; 2],
}

fn settings_of(json: &Value) -> Settings {
    let mut s = Settings::selfplay();
    let f = |name: &str, default: f32| {
        json.get(name).and_then(Value::as_f64).map_or(default, |v| v as f32)
    };
    let u = |name: &str, default: u32| {
        json.get(name).and_then(Value::as_u64).map_or(default, |v| v as u32)
    };
    let b = |name: &str, default: bool| json.get(name).and_then(Value::as_bool).unwrap_or(default);
    s.cpuct_init = f("cpuct_init", s.cpuct_init);
    s.cpuct_base = f("cpuct_base", s.cpuct_base);
    s.cpuct_factor = f("cpuct_factor", s.cpuct_factor);
    s.policy_temperature = f("policy_temperature", s.policy_temperature);
    s.fpu_reduction = f("fpu_reduction", s.fpu_reduction);
    s.action_values = b("action_values", s.action_values);
    s.gumbel = b("gumbel", s.gumbel);
    s.c_visit = f("c_visit", s.c_visit);
    s.c_scale = f("c_scale", s.c_scale);
    s.kill_depth = u("kill_depth", s.kill_depth);
    s.kill_budget = u("kill_budget", s.kill_budget);
    s
}

fn config_of(json: &Value) -> Config {
    let d = Config::default();
    let f = |name: &str, default: f32| {
        json.get(name).and_then(Value::as_f64).map_or(default, |v| v as f32)
    };
    let u = |name: &str, default: u64| json.get(name).and_then(Value::as_u64).unwrap_or(default);
    Config {
        games: u("games", d.games),
        concurrent: u("concurrent", d.concurrent as u64) as usize,
        threads: u("threads", d.threads as u64) as usize,
        full_visits: u("full_visits", u64::from(d.full_visits)) as u32,
        fast_visits: u("fast_visits", u64::from(d.fast_visits)) as u32,
        full_share: f("full_share", d.full_share),
        considered: u("considered", d.considered as u64) as usize,
        noise_moves: u("noise_moves", u64::from(d.noise_moves)) as u32,
        resign_below: f("resign_below", d.resign_below),
        resign_moves: u("resign_moves", u64::from(d.resign_moves)) as u32,
        resign_off_share: f("resign_off_share", d.resign_off_share),
        max_moves: u("max_moves", u64::from(d.max_moves)) as u32,
        seed: u("seed", d.seed),
        search: settings_of(json),
        matched: json.get("matched").and_then(Value::as_bool).unwrap_or(false),
        cache_mb: u("cache_mb", d.cache_mb as u64) as usize,
        leaves: u("leaves", d.leaves as u64).max(1) as usize,
        harvest_visits: u("harvest_visits", u64::from(d.harvest_visits)) as u32,
    }
}

/// A driver configured by `config` (JSON): the fields of the engine's self-play configuration,
/// the search settings, `nets` (two network ids) and `histories` (the earlier positions each
/// reads). Null on error.
///
/// # Safety
/// `config` must be a valid zero-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jz_driver_new(config: *const c_char) -> *mut DriverHandle {
    // SAFETY: the caller passes a valid string.
    let json = match unsafe { text(config) }
        .and_then(|t| serde_json::from_str::<Value>(t).map_err(|e| e.to_string()))
    {
        Ok(json) => json,
        Err(error) => {
            fail(error);
            return std::ptr::null_mut();
        }
    };
    let config = config_of(&json);
    let pair = |name: &str| -> [u64; 2] {
        let list = json.get(name).and_then(Value::as_array);
        let at = |i: usize| list.and_then(|l| l.get(i)).and_then(Value::as_u64).unwrap_or(3);
        [at(0), at(1)]
    };
    let nets = pair("nets").map(|n| n as u32);
    let histories = pair("histories").map(|h| h as usize);
    let driver = Driver::new(config, nets, histories);
    let capacity = driver.capacity();
    let handle = DriverHandle {
        driver,
        inputs: [Inputs::new(capacity), Inputs::new(capacity)],
        outputs: [Outputs::new(capacity), Outputs::new(capacity)],
    };
    Box::into_raw(Box::new(handle))
}

/// The addresses of network `net`'s batches.
///
/// # Safety
/// `handle` must come from [`jz_driver_new`]; `inputs` and `outputs` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jz_driver_buffers(
    handle: *mut DriverHandle,
    net: u32,
    inputs: *mut InputPointers,
    outputs: *mut OutputPointers,
) -> i32 {
    // SAFETY: the caller passes a live handle.
    let Some(handle) = (unsafe { handle.as_mut() }) else { return fail("a null driver") };
    let net = (net as usize).min(1);
    let o = &mut handle.outputs[net];
    // SAFETY: the caller passes valid places for the addresses.
    unsafe {
        *inputs = InputPointers::of(&mut handle.inputs[net]);
        *outputs = OutputPointers {
            policy: o.policy.as_mut_ptr(),
            values: o.values.as_mut_ptr(),
            wdl: o.wdl.as_mut_ptr(),
            moves_left: o.moves_left.as_mut_ptr(),
        };
    }
    0
}

/// Advances every game until it needs a network; writes how many positions each network's batch
/// holds into `counts` (2 numbers).
///
/// # Safety
/// `handle` must come from [`jz_driver_new`]; `counts` must hold 2 numbers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jz_driver_collect(handle: *mut DriverHandle, counts: *mut u32) -> i32 {
    // SAFETY: the caller passes a live handle.
    let Some(handle) = (unsafe { handle.as_mut() }) else { return fail("a null driver") };
    let found = handle.driver.collect(&mut handle.inputs);
    // SAFETY: the caller gives room for 2 numbers.
    unsafe {
        *counts = found[0] as u32;
        *counts.add(1) = found[1] as u32;
    }
    0
}

/// Finishes the searches with the outputs the caller wrote into the batches.
///
/// # Safety
/// `handle` must come from [`jz_driver_new`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jz_driver_apply(handle: *mut DriverHandle) -> i32 {
    // SAFETY: the caller passes a live handle.
    let Some(handle) = (unsafe { handle.as_mut() }) else { return fail("a null driver") };
    handle.driver.apply(&handle.outputs);
    0
}

/// Plays on with new networks, whose ids are `red` and `black` (the same in self-play): the games
/// under way go on, and the evaluations of the old networks are forgotten.
///
/// # Safety
/// `handle` must come from [`jz_driver_new`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jz_driver_new_networks(
    handle: *mut DriverHandle,
    first: u32,
    second: u32,
) {
    // SAFETY: the caller passes a live handle.
    if let Some(handle) = unsafe { handle.as_mut() } {
        handle.driver.new_networks([first, second]);
    }
}

/// Sets the expected score below which a side resigns, from the next move on.
///
/// # Safety
/// `handle` must come from [`jz_driver_new`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jz_driver_set_resign_below(handle: *mut DriverHandle, below: f32) {
    // SAFETY: the caller passes a live handle.
    if let Some(handle) = unsafe { handle.as_mut() } {
        handle.driver.set_resign_below(below);
    }
}

/// 1 once every game asked for is finished.
///
/// # Safety
/// `handle` must come from [`jz_driver_new`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jz_driver_done(handle: *mut DriverHandle) -> i32 {
    // SAFETY: the caller passes a live handle.
    unsafe { handle.as_ref() }.map_or(1, |h| i32::from(h.driver.done()))
}

/// The bytes of the records of the games finished since the last call: their number, and if
/// `buffer` holds at least that many, the records themselves, which are then forgotten.
///
/// # Safety
/// `handle` must come from [`jz_driver_new`]; `buffer` must hold `capacity` bytes, or be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jz_driver_records(
    handle: *mut DriverHandle,
    buffer: *mut u8,
    capacity: u64,
) -> u64 {
    // SAFETY: the caller passes a live handle.
    let Some(handle) = (unsafe { handle.as_mut() }) else { return 0 };
    let n = handle.driver.pending_records();
    if !buffer.is_null() && capacity >= n as u64 {
        let records = handle.driver.take_records();
        // SAFETY: the buffer holds at least `n` bytes.
        unsafe { std::ptr::copy_nonoverlapping(records.as_ptr(), buffer, records.len()) };
    }
    n as u64
}

/// The driver's counts as JSON, into `buffer` with a terminating zero; returns their length.
///
/// # Safety
/// `handle` must come from [`jz_driver_new`]; `buffer` must hold `capacity` bytes, or be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jz_driver_stats(
    handle: *mut DriverHandle,
    buffer: *mut u8,
    capacity: usize,
) -> usize {
    // SAFETY: the caller passes a live handle.
    let Some(handle) = (unsafe { handle.as_ref() }) else { return 0 };
    let s = &handle.driver.stats;
    let r = &handle.driver.result;
    let json = serde_json::json!({
        "games": s.games, "positions": s.moves, "results": s.results,
        "adjudicated": s.adjudicated, "resigned": s.resigned, "resign_checks": s.resign_checks,
        "evaluated": s.evaluated, "values": s.values, "valued": s.valued,
        "match": { "wdl": r.wdl, "pentanomial": r.pentanomial, "score": r.score() },
    })
    .to_string();
    if !buffer.is_null() && capacity > json.len() {
        // SAFETY: the buffer holds more than `json.len()` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(json.as_ptr(), buffer, json.len());
            *buffer.add(json.len()) = 0;
        }
    }
    json.len()
}

/// Frees a driver.
///
/// # Safety
/// `handle` must come from [`jz_driver_new`] and not be used again.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jz_driver_free(handle: *mut DriverHandle) {
    if !handle.is_null() {
        // SAFETY: the handle came from `Box::into_raw` and is freed once.
        drop(unsafe { Box::from_raw(handle) });
    }
}

/// A loader for the self-play files named in `files` (one path per line), configured by
/// `config` (JSON: `knowledge` four shares, `mirror`, `lambda`, `history`, `threads`, `seed`),
/// for batches of up to `capacity` samples. Null on error.
///
/// # Safety
/// `files` and `config` must be valid zero-terminated strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jz_loader_new(
    files: *const c_char,
    config: *const c_char,
    capacity: u32,
) -> *mut loader::Loader {
    let made = (|| -> Result<loader::Loader, String> {
        // SAFETY: the caller passes valid strings.
        let files = unsafe { text(files) }?;
        // SAFETY: as above.
        let json: Value =
            serde_json::from_str(unsafe { text(config) }?).map_err(|e| e.to_string())?;
        let knowledge = json.get("knowledge").and_then(Value::as_array);
        let share = |i: usize, d: f64| {
            knowledge.and_then(|k| k.get(i)).and_then(Value::as_f64).unwrap_or(d)
        };
        let f = |name: &str, d: f64| json.get(name).and_then(Value::as_f64).unwrap_or(d);
        let u = |name: &str, d: u64| json.get(name).and_then(Value::as_u64).unwrap_or(d);
        let config = loader::Config {
            knowledge: [share(0, 0.55), share(1, 0.25), share(2, 0.15), share(3, 0.05)],
            mirror: f("mirror", 0.5),
            lambda: f("lambda", 0.8),
            history: u("history", 3) as usize,
            threads: u("threads", 8) as usize,
            seed: u("seed", 1),
            surprise_weight: f("surprise_weight", 0.5),
            harvest_weight: f("harvest_weight", 0.5),
        };
        let files: Vec<String> =
            files.lines().map(str::trim).filter(|l| !l.is_empty()).map(String::from).collect();
        loader::Loader::new(&files, config, capacity.max(1) as usize)
    })();
    match made {
        Ok(loader) => Box::into_raw(Box::new(loader)),
        Err(error) => {
            fail(error);
            std::ptr::null_mut()
        }
    }
}

/// The positions, games and harvested outcomes in a loader's window, and the samples it could
/// not write and drew again, into `out` (4 numbers).
///
/// # Safety
/// `loader` must come from [`jz_loader_new`]; `out` must hold 4 numbers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jz_loader_size(loader: *mut loader::Loader, out: *mut u64) -> i32 {
    // SAFETY: the caller passes a live loader.
    let Some(loader) = (unsafe { loader.as_ref() }) else { return fail("a null loader") };
    // SAFETY: the caller gives room for 4 numbers.
    unsafe {
        *out = loader.positions() as u64;
        *out.add(1) = loader.games() as u64;
        *out.add(2) = loader.harvested() as u64;
        *out.add(3) = loader.failures();
    }
    0
}

/// The addresses of a loader's batch.
///
/// # Safety
/// `loader` must come from [`jz_loader_new`]; `inputs` and `targets` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jz_loader_buffers(
    loader: *mut loader::Loader,
    inputs: *mut InputPointers,
    targets: *mut TargetPointers,
) -> i32 {
    // SAFETY: the caller passes a live loader.
    let Some(loader) = (unsafe { loader.as_mut() }) else { return fail("a null loader") };
    let t = &mut loader.targets;
    // SAFETY: the caller passes valid places for the addresses.
    unsafe {
        *targets = TargetPointers {
            policy: t.policy.as_mut_ptr(),
            policy_weight: t.policy_weight.as_mut_ptr(),
            wdl: t.wdl.as_mut_ptr(),
            values: t.values.as_mut_ptr(),
            values_weight: t.values_weight.as_mut_ptr(),
            moves_left: t.moves_left.as_mut_ptr(),
            short: t.short.as_mut_ptr(),
            short_weight: t.short_weight.as_mut_ptr(),
            knowledge: t.knowledge.as_mut_ptr(),
            moves_left_weight: t.moves_left_weight.as_mut_ptr(),
            opp_from: t.opp_from.as_mut_ptr(),
            opp_to: t.opp_to.as_mut_ptr(),
            opp_policy: t.opp_policy.as_mut_ptr(),
            opp_weight: t.opp_weight.as_mut_ptr(),
        };
        *inputs = InputPointers::of(&mut loader.inputs);
    }
    0
}

/// Writes `n` random samples into the loader's batch.
///
/// # Safety
/// `loader` must come from [`jz_loader_new`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jz_loader_sample(loader: *mut loader::Loader, n: u32) -> i32 {
    // SAFETY: the caller passes a live loader.
    let Some(loader) = (unsafe { loader.as_mut() }) else { return fail("a null loader") };
    match loader.sample(n as usize) {
        Ok(()) => 0,
        Err(error) => fail(error),
    }
}

/// Frees a loader.
///
/// # Safety
/// `loader` must come from [`jz_loader_new`] and not be used again.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jz_loader_free(loader: *mut loader::Loader) {
    if !loader.is_null() {
        // SAFETY: the loader came from `Box::into_raw` and is freed once.
        drop(unsafe { Box::from_raw(loader) });
    }
}

/// FNV-1a, 64 bits, of `length` bytes at `data`: the checksum of network files.
///
/// # Safety
/// `data` must hold `length` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jz_fnv1a(data: *const u8, length: usize) -> u64 {
    if data.is_null() {
        return jieqizero::net::fnv1a(&[]);
    }
    // SAFETY: the caller gives `length` bytes at `data`.
    jieqizero::net::fnv1a(unsafe { std::slice::from_raw_parts(data, length) })
}
