//! The engine protocol of jieqi-standard (JEP, spec 7), around any engine.
//!
//! An engine implements [`Engine`]; [`run`] does the rest. The protocol thread reads one JSON
//! message per line and never blocks on a search: `go` starts the search on a thread of its own,
//! which writes the `info` messages and the final `move`. While it runs, only `stop`, `ping` and
//! `quit` are handled; anything else is answered with `busy`. The search counts as over the
//! moment its `move` is about to be sent, so a `play` that the host sends right after it is
//! accepted.

use std::io::{BufRead, Write};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use jieqi_core::{
    Disclosure, Game, Jps, Layout, Move, MoveCode, PieceType, Position, Ruleset, Side, View,
};
use serde_json::{Map, Value, json};

use crate::lock;
use crate::search::{Candidate, Clock, Eval, Limits, Report, RevealEval, Root};

/// A Jieqi engine as the protocol drives it. The protocol calls these from its own thread, one at
/// a time, except [`Engine::search`], which runs on a thread of its own while the protocol keeps
/// answering, and [`Control`], which reaches into a running search from the protocol's thread.
pub trait Engine: Send + 'static {
    /// What hello says about the engine.
    fn about(&self) -> About;

    /// The options the engine offers, as hello lists them (spec 7, section 3). The protocol adds
    /// one of its own, `move_overhead_ms`.
    fn options(&self) -> Vec<Value>;

    /// Sets one of the engine's options; an error says why the value is refused.
    fn set_option(&mut self, name: &str, value: &Value) -> Result<(), String>;

    /// Forgets what earlier games taught the engine.
    fn new_game(&mut self);

    /// What stops the next search, and counts its nodes, from another thread.
    fn control(&self) -> Arc<dyn Control>;

    /// Searches `root` within `limits`, calling `report` whenever it has something new; returns
    /// the move to play and its value, or `None` if there is no legal move.
    fn search(
        &mut self,
        root: &Root,
        limits: Limits,
        report: &mut dyn FnMut(Report),
    ) -> Option<(Move, Eval)>;
}

/// A search as the protocol's thread sees it while it runs.
pub trait Control: Send + Sync {
    /// Lets the next search run until its limits: clears a stop left over from the last one.
    fn reset(&self);
    /// Stops the search as soon as it can.
    fn stop(&self);
    /// The nodes searched so far.
    fn nodes(&self) -> u64;
}

/// Who an engine is and what it can do, as hello says (spec 7, section 3).
#[derive(Clone, Debug)]
pub struct About {
    /// Its name.
    pub name: String,
    /// Who wrote it.
    pub author: String,
    /// Its version.
    pub version: String,
    /// More members of hello's engine object, such as `x_net`.
    pub extra: Vec<(String, Value)>,
    /// The rulesets it plays.
    pub rules: Vec<String>,
    /// The views it can search from.
    pub views: Vec<String>,
    /// The protocol's optional features it has.
    pub features: Vec<String>,
}

/// An option whose value is a whole number in a range.
#[derive(Clone, Copy, Debug)]
pub struct IntegerOption {
    /// Its name.
    pub name: &'static str,
    /// The smallest value.
    pub min: u64,
    /// The largest value.
    pub max: u64,
    /// What a host shows for it.
    pub label: &'static str,
}

impl IntegerOption {
    /// How hello describes it, with this default.
    pub fn describe(&self, default: u64) -> Value {
        json!({ "name": self.name, "kind": "integer", "default": default, "min": self.min,
            "max": self.max, "label": self.label })
    }

    /// `value` if it is a whole number in range, else why not.
    pub fn read(&self, value: &Value) -> Result<u64, String> {
        value.as_u64().filter(|v| (self.min..=self.max).contains(v)).ok_or_else(|| {
            format!("{} must be an integer from {} to {}", self.name, self.min, self.max)
        })
    }
}

/// The protocol's own option: time kept back from every move for the host and the pipes.
const MOVE_OVERHEAD_MS: IntegerOption = IntegerOption {
    name: "move_overhead_ms",
    min: 0,
    max: 10_000,
    label: "Time kept back for communication (ms)",
};
const DEFAULT_MOVE_OVERHEAD_MS: u64 = 30;

/// Speaks the protocol for `engine` on standard input and output until told to quit or the input
/// ends.
pub fn run(engine: impl Engine) -> Result<(), String> {
    run_with(engine, std::io::stdin().lock(), std::io::stdout())
}

/// Speaks the protocol for `engine`, reading messages from `input` and writing to `output`, until
/// told to quit or the input ends.
///
/// A host whose first line is `uci` speaks UCI instead, in the dialect of Pikafish's Jieqi
/// branch: [`crate::uci`] then translates for the same session.
pub fn run_with<E: Engine>(
    engine: E,
    input: impl BufRead,
    output: impl Write + Send + 'static,
) -> Result<(), String> {
    let mut lines = input.lines().map_while(Result::ok).filter(|line| !line.trim().is_empty());
    let first = lines.next();
    if first.as_deref().map(str::trim) == Some("uci") {
        return crate::uci::run_lines(engine, first.into_iter().chain(lines), output);
    }
    let mut session = Session::new(engine, output);
    for line in first.into_iter().chain(lines) {
        if !session.handle(&line) {
            return Ok(());
        }
    }
    // End of input counts as stop, then quit: answer a running search before leaving.
    session.finish();
    Ok(())
}

/// Where messages go, one line each, never two at once.
#[derive(Clone)]
struct Output(Arc<Mutex<Box<dyn Write + Send>>>);

impl Output {
    fn send(&self, message: &Value) {
        write_line(&mut **lock(&self.0), message);
    }

    /// Sends `message` only while `running` is set, checked under the lock that the search's
    /// last message is sent under, so that nothing of a search follows its answer.
    fn send_while(&self, running: &AtomicBool, message: &Value) -> bool {
        let mut out = lock(&self.0);
        if !running.load(Ordering::SeqCst) {
            return false;
        }
        write_line(&mut **out, message);
        true
    }

    /// Sends a search's last message, `move` or `resign`, and marks the search over at the same
    /// moment, so that no progress message can follow it.
    fn send_last(&self, running: &AtomicBool, busy: &AtomicBool, message: &Value) {
        let mut out = lock(&self.0);
        running.store(false, Ordering::SeqCst);
        busy.store(false, Ordering::SeqCst);
        write_line(&mut **out, message);
    }

    fn error(&self, code: &str, message: impl Into<String>) {
        self.send(&json!({ "type": "error", "code": code, "message": message.into() }));
    }
}

fn write_line(out: &mut dyn Write, message: &Value) {
    let _ = writeln!(out, "{message}");
    let _ = out.flush();
}

/// A session with a host.
pub(crate) struct Session<E: Engine> {
    out: Output,
    engine: Arc<Mutex<E>>,
    busy: Arc<AtomicBool>,
    control: Option<Arc<dyn Control>>,
    search: Option<JoinHandle<()>>,
    rules: Ruleset,
    game: Option<Game>,
    /// The view of the current position.
    view: View,
    move_overhead_ms: u64,
    /// The expected score of the last move, as bits of an `f64`.
    last_ev: Arc<AtomicU64>,
}

impl<E: Engine> Session<E> {
    /// A session for `engine`, whose messages go to `output`, one line each.
    pub(crate) fn new(engine: E, output: impl Write + Send + 'static) -> Session<E> {
        Session {
            out: Output(Arc::new(Mutex::new(Box::new(output)))),
            engine: Arc::new(Mutex::new(engine)),
            busy: Arc::new(AtomicBool::new(false)),
            control: None,
            search: None,
            rules: Ruleset::JIEQI,
            game: None,
            view: View::Public,
            move_overhead_ms: DEFAULT_MOVE_OVERHEAD_MS,
            last_ev: Arc::new(AtomicU64::new(0.5f64.to_bits())),
        }
    }

    /// The end of the host's input: stops a running search and waits for its answer.
    pub(crate) fn finish(&mut self) {
        self.stop_search();
        self.wait();
    }

    /// Waits for a running search to end by itself, for hosts that send the next command without
    /// waiting for the answer to the last (UCI's, which then expect the engine to wait).
    pub(crate) fn idle(&mut self) {
        self.wait();
    }

    /// Handles one line; `false` once the session should end.
    pub(crate) fn handle(&mut self, line: &str) -> bool {
        let Ok(message @ Value::Object(_)) = serde_json::from_str::<Value>(line) else {
            self.out.error("bad-message", "each line must be one JSON object");
            return true;
        };
        let Some(kind) = message.get("type").and_then(Value::as_str) else {
            self.out.error("bad-message", "the message has no string member \"type\"");
            return true;
        };
        let busy = self.busy.load(Ordering::SeqCst);
        match kind {
            "stop" => self.stop_search(),
            "ping" => {
                let id = message.get("id").cloned().unwrap_or(Value::Null);
                self.out.send(&json!({ "type": "pong", "id": id }));
            }
            "quit" => {
                self.stop_search();
                return false;
            }
            "hello" | "option" | "newgame" | "position" | "play" | "go" | "offer" | "result"
                if busy =>
            {
                self.out.error("busy", format!("\"{kind}\" has to wait until the search ends"));
            }
            "offer" => self.offer(&message),
            "result" => {}
            "hello" | "option" | "newgame" | "position" | "play" | "go" => {
                // The search thread may still be finishing after its last message.
                self.wait();
                match kind {
                    "hello" => self.hello(),
                    "option" => self.option(&message),
                    "newgame" => self.newgame(&message),
                    "position" => self.position(&message),
                    "play" => self.play(&message),
                    _ => self.go(&message),
                }
            }
            other => self.out.error("unknown-type", format!("unknown message type \"{other}\"")),
        }
        true
    }

    fn stop_search(&self) {
        if let Some(control) = &self.control {
            control.stop();
        }
    }

    /// Waits for a finished search thread to exit.
    fn wait(&mut self) {
        if let Some(handle) = self.search.take() {
            let _ = handle.join();
        }
    }

    fn engine(&self) -> MutexGuard<'_, E> {
        lock(&self.engine)
    }

    fn hello(&self) {
        let (about, mut options) = {
            let engine = self.engine();
            (engine.about(), engine.options())
        };
        options.push(MOVE_OVERHEAD_MS.describe(DEFAULT_MOVE_OVERHEAD_MS));
        let mut identity = Map::new();
        identity.insert("name".into(), json!(about.name));
        identity.insert("author".into(), json!(about.author));
        identity.insert("version".into(), json!(about.version));
        for (key, value) in about.extra {
            identity.insert(key, value);
        }
        self.out.send(&json!({
            "type": "hello",
            "protocol": "jep",
            "engine": identity,
            "rules": about.rules,
            "views": about.views,
            "features": about.features,
            "options": options,
        }));
    }

    fn option(&mut self, message: &Value) {
        let Some(name) = message.get("name").and_then(Value::as_str) else {
            return self.out.error("bad-message", "an option needs a name");
        };
        let value = message.get("value").cloned().unwrap_or(Value::Null);
        let applied = if name == MOVE_OVERHEAD_MS.name {
            MOVE_OVERHEAD_MS.read(&value).map(|v| self.move_overhead_ms = v)
        } else {
            self.engine().set_option(name, &value)
        };
        if let Err(error) = applied {
            self.out.error("bad-option", error);
        }
    }

    fn newgame(&mut self, message: &Value) {
        let rules = message.get("rules").and_then(Value::as_str).unwrap_or("jieqi");
        match rules.parse::<Ruleset>() {
            Ok(rules) => {
                self.rules = rules;
                self.game = None;
                self.engine().new_game();
            }
            Err(_) => self.out.error("unsupported-rules", format!("cannot play {rules}")),
        }
    }

    fn position(&mut self, message: &Value) {
        self.game = None;
        let view = message.get("view").and_then(Value::as_str).unwrap_or("public");
        let Ok(view) = view.parse::<View>() else {
            return self.out.error("unsupported-view", format!("unknown view \"{view}\""));
        };
        let Some(start) = message.get("start").and_then(Value::as_str) else {
            return self.out.error("bad-position", "the position needs a start");
        };
        let jps: Jps = match start.parse() {
            Ok(jps) => jps,
            Err(error) => return self.out.error("bad-position", format!("{start}: {error}")),
        };
        let dark = jps.position.board().dark().any();
        let mut game = match (view, jps.layout) {
            (View::Arbiter, Some(layout)) => {
                match Game::with_layout(jps.position, layout, self.rules) {
                    Ok(game) => game,
                    Err(error) => return self.out.error("bad-position", error.to_string()),
                }
            }
            (View::Arbiter, None) if dark => {
                return self
                    .out
                    .error("bad-position", "an arbiter position needs the layout field");
            }
            (_, Some(_)) => {
                return self
                    .out
                    .error("bad-position", "only an arbiter position may hold a layout");
            }
            (_, None) => Game::new(jps.position, self.rules),
        };
        let moves = message.get("moves").and_then(Value::as_array).cloned().unwrap_or_default();
        for (i, code) in moves.iter().enumerate() {
            let Some(text) = code.as_str() else {
                return self.out.error("bad-position", format!("move {} is not a string", i + 1));
            };
            if let Err(error) = play_text(&mut game, text) {
                return self.out.error("bad-position", format!("move {} ({text}): {error}", i + 1));
            }
        }
        self.game = Some(game);
        self.view = view;
    }

    fn play(&mut self, message: &Value) {
        let Some(text) = message.get("move").and_then(Value::as_str) else {
            return self.out.error("bad-message", "play needs a move");
        };
        let Some(game) = &mut self.game else {
            return self.out.error("bad-position", "no position has been set");
        };
        if let Err(error) = play_text(game, text) {
            self.out.send(&json!({ "type": "error", "code": "illegal-move",
                "message": format!("{text}: {error}"), "move": text }));
        }
    }

    fn offer(&self, message: &Value) {
        let kind = message.get("kind").and_then(Value::as_str).unwrap_or("draw");
        if kind != "draw" {
            return self.out.error("bad-message", format!("cannot answer an offer of \"{kind}\""));
        }
        let ev = f64::from_bits(self.last_ev.load(Ordering::SeqCst));
        self.out.send(&json!({ "type": "reply", "kind": "draw", "accept": ev <= 0.4 }));
    }

    fn go(&mut self, message: &Value) {
        let id = message.get("id").cloned();
        let Some(game) = self.game.clone() else {
            return self.out.error("bad-position", "go arrived without a position");
        };
        if let Some(result) = game.result() {
            return self.out.error("bad-position", format!("the game is over ({result})"));
        }
        let limits = self.limits(message, game.turn());
        // Taken and reset before the search starts, so that a stop that comes right after `go`
        // cannot be lost.
        let control = self.engine().control();
        control.reset();
        self.control = Some(control.clone());
        self.busy.store(true, Ordering::SeqCst);
        // This search's own flag: a progress thread left over from an earlier search must not
        // speak during this one.
        let running = Arc::new(AtomicBool::new(true));
        self.report_progress(control, running.clone(), id.clone());
        let (engine, out) = (self.engine.clone(), self.out.clone());
        let (busy, last_ev, view) = (self.busy.clone(), self.last_ev.clone(), self.view);
        self.search = Some(std::thread::spawn(move || {
            let mut engine = lock(&engine);
            let position = game.position().clone();
            let root = Root {
                view,
                position: &position,
                layout: game.layout(),
                stretch: game.stretch(),
                game: Some(&game),
            };
            let mut report = |report: Report| {
                let layout = game.layout();
                out.send(&info(&report, &position, layout, id.as_ref(), limits.candidates));
            };
            let best = engine.search(&root, limits, &mut report);
            drop(engine);
            let mut reply = match best {
                Some((mv, eval)) => {
                    last_ev.store(eval.ev.to_bits(), Ordering::SeqCst);
                    json!({ "type": "move", "move": mv.to_string(), "score": eval_json(eval) })
                }
                // No legal move: the game is lost.
                None => json!({ "type": "resign" }),
            };
            if let Some(id) = &id {
                reply["id"] = id.clone();
            }
            out.send_last(&running, &busy, &reply);
        }));
    }

    /// Iterations can take long: once a second, while `running` is set, says how far the search
    /// has got.
    fn report_progress(
        &self,
        control: Arc<dyn Control>,
        running: Arc<AtomicBool>,
        id: Option<Value>,
    ) {
        let out = self.out.clone();
        let start = Instant::now();
        std::thread::spawn(move || {
            loop {
                std::thread::sleep(Duration::from_millis(1000));
                let ms = start.elapsed().as_millis() as u64;
                let nodes = control.nodes();
                let mut info = json!({
                    "type": "info", "nodes": nodes, "time_ms": ms, "nps": nodes * 1000 / ms.max(1),
                });
                if let Some(id) = &id {
                    info["id"] = id.clone();
                }
                if !out.send_while(&running, &info) {
                    return;
                }
            }
        });
    }

    fn limits(&self, message: &Value, turn: Side) -> Limits {
        let mut limits = Limits {
            candidates: message.get("candidates").and_then(Value::as_u64).unwrap_or(0).min(64)
                as usize,
            ..Limits::default()
        };
        let infinite = message.get("infinite").and_then(Value::as_bool).unwrap_or(false);
        let given = message.get("limits");
        let field = |name: &str| given.and_then(|l| l.get(name)).and_then(Value::as_u64);
        limits.depth = field("depth").map(|d| d.clamp(1, 200) as i32);
        limits.nodes = field("nodes").filter(|&n| n > 0);
        let overhead = self.move_overhead_ms;
        if let Some(ms) = field("time_ms") {
            limits = limits.with_move_time(ms, overhead);
        } else if let Some(clock) = message.get("clock") {
            let get = |name: &str| clock.get(name).and_then(Value::as_u64).unwrap_or(0);
            let clock = Clock {
                left_ms: [get("red_ms"), get("black_ms")],
                inc_ms: [get("red_inc_ms"), get("black_inc_ms")],
                moves_to_go: clock
                    .get("moves_to_go")
                    .and_then(Value::as_u64)
                    .map(|n| n.min(1000) as u32),
            };
            limits = limits.with_clock(clock, turn, overhead);
        }
        if infinite {
            limits.infinite = true;
            limits.soft_ms = None;
            limits.hard_ms = None;
            limits.depth = None;
            limits.nodes = None;
        } else if limits.depth.is_none() && limits.nodes.is_none() && limits.hard_ms.is_none() {
            // No limit at all: a second.
            limits = limits.with_move_time(1000, overhead);
        }
        limits
    }
}

/// Plays a move given as an outcome code, if it is one and the game allows it.
fn play_text(game: &mut Game, text: &str) -> Result<(), String> {
    let code: MoveCode = text.parse().map_err(|e| format!("{e}"))?;
    game.play(code).map(|_| ()).map_err(|e| e.to_string())
}

/// An expected score rounded to four decimals, as reports give it.
fn round4(ev: f64) -> f64 {
    (ev * 10_000.0).round() / 10_000.0
}

/// A value for the protocol: the expected score, its win-draw-loss probabilities if the engine
/// gives them, and a proven result if there is one.
fn eval_json(eval: Eval) -> Value {
    let mut value = json!({ "ev": round4(eval.ev) });
    if let Some(wdl) = eval.wdl {
        value["wdl"] = json!(wdl_json(wdl));
    }
    if let Some(kill) = eval.kill {
        value["kill"] = json!(kill);
    }
    value
}

/// Win-draw-loss probabilities rounded to four decimals, still adding up to 1.
fn wdl_json(wdl: [f64; 3]) -> [f64; 3] {
    let (win, draw) = (round4(wdl[0].clamp(0.0, 1.0)), round4(wdl[1].clamp(0.0, 1.0)));
    let draw = draw.min(1.0 - win);
    [win, draw, round4(1.0 - win - draw)]
}

/// The identities of a breakdown, as `reveals` and `captures` list them.
fn breakdown_json(entries: &[RevealEval]) -> Value {
    let list = entries.iter().map(|r| {
        json!({
            "as": r.identity.letter().to_string(),
            "p": (r.p * 1_000_000.0).round() / 1_000_000.0,
            "ev": round4(r.eval.ev),
        })
    });
    Value::Array(list.collect())
}

/// The identity a line assumes for a reveal: the most likely, the first of equals in pool
/// order, which is the outcome a search usually follows on its main line.
fn likely_reveal(position: &Position, side: Side) -> Option<PieceType> {
    let pool = position.pool(side);
    let mut best: Option<(PieceType, u32)> = None;
    for (identity, count) in pool.iter() {
        if best.is_none_or(|(_, c)| count > c) {
            best = Some((identity, count));
        }
    }
    best.map(|(identity, _)| identity)
}

/// A line as outcome codes, from `position`: reveals as the line assumes them, disclosures as `?`
/// unless the layout is known.
fn line_codes(moves: &[Move], position: &Position, layout: Option<&Layout>) -> Vec<String> {
    let mut position = position.clone();
    let mut codes = Vec::with_capacity(moves.len());
    for &mv in moves {
        let board = position.board();
        if !board.is_legal(mv) {
            break;
        }
        let side = position.turn();
        let reveal = if board.is_dark(mv.from()) {
            match layout {
                Some(layout) => layout.identity(mv.from()),
                None => likely_reveal(&position, side),
            }
        } else {
            None
        };
        let disclosure =
            board.is_dark(mv.to()).then(|| match layout.and_then(|l| l.identity(mv.to())) {
                Some(identity) => Disclosure::Told(identity),
                None => Disclosure::Unknown,
            });
        let code = MoveCode { mv, reveal, disclosure };
        if position.play(code).is_err() {
            break;
        }
        codes.push(code.to_string());
    }
    codes
}

fn candidate_json(c: &Candidate, position: &Position, layout: Option<&Layout>) -> Value {
    let mut m = Map::new();
    m.insert("move".into(), json!(c.mv.to_string()));
    m.insert("ev".into(), json!(round4(c.eval.ev)));
    if let Some(wdl) = c.eval.wdl {
        m.insert("wdl".into(), json!(wdl_json(wdl)));
    }
    if let Some(visits) = c.visits {
        m.insert("visits".into(), json!(visits));
    }
    if c.reveals.is_empty() {
        if let Some(kill) = c.eval.kill {
            m.insert("kill".into(), json!(kill));
        }
    } else {
        m.insert("reveals".into(), breakdown_json(&c.reveals));
    }
    if !c.captures.is_empty() {
        m.insert("captures".into(), breakdown_json(&c.captures));
    }
    m.insert("line".into(), json!(line_codes(&c.line, position, layout)));
    Value::Object(m)
}

/// The `info` message of a report.
fn info(
    report: &Report,
    position: &Position,
    layout: Option<&Layout>,
    id: Option<&Value>,
    candidates: usize,
) -> Value {
    let mut message = json!({
        "type": "info",
        "depth": report.depth,
        "seldepth": report.seldepth,
        "nodes": report.nodes,
        "time_ms": report.time_ms,
        "nps": report.nodes * 1000 / report.time_ms.max(1),
        "score": eval_json(report.eval),
        "line": line_codes(&report.line, position, layout),
    });
    if candidates > 0 {
        let list: Vec<Value> =
            report.candidates.iter().map(|c| candidate_json(c, position, layout)).collect();
        message["candidates"] = Value::Array(list);
    }
    if report.eval.kill.is_some() {
        message["text"] = json!("proven result");
    }
    if let Some(id) = id {
        message["id"] = id.clone();
    }
    message
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc::{Receiver, channel};

    /// An engine that plays its first legal move at once: enough to drive the protocol. The time
    /// it reports is the longest it might have taken.
    struct FirstMove {
        control: Arc<Stopped>,
        games: u32,
    }

    #[derive(Default)]
    struct Stopped(AtomicBool);

    impl Control for Stopped {
        fn reset(&self) {
            self.0.store(false, Ordering::SeqCst);
        }
        fn stop(&self) {
            self.0.store(true, Ordering::SeqCst);
        }
        fn nodes(&self) -> u64 {
            1
        }
    }

    impl Engine for FirstMove {
        fn about(&self) -> About {
            About {
                name: "first-move".into(),
                author: "tests".into(),
                version: "0".into(),
                extra: vec![("x_games".into(), json!(self.games))],
                rules: vec!["jieqi".into()],
                views: vec!["red".into(), "black".into(), "public".into()],
                features: vec![],
            }
        }
        fn options(&self) -> Vec<Value> {
            vec![]
        }
        fn set_option(&mut self, name: &str, _: &Value) -> Result<(), String> {
            Err(format!("no option named \"{name}\""))
        }
        fn new_game(&mut self) {
            self.games += 1;
        }
        fn control(&self) -> Arc<dyn Control> {
            self.control.clone()
        }
        fn search(
            &mut self,
            root: &Root,
            limits: Limits,
            report: &mut dyn FnMut(Report),
        ) -> Option<(Move, Eval)> {
            let mv = *root.position.board().legal_moves().first()?;
            let eval = Eval::ev(0.5);
            report(Report {
                depth: 1,
                seldepth: 1,
                nodes: 1,
                time_ms: limits.hard_ms.unwrap_or(0),
                eval,
                line: vec![mv],
                candidates: vec![],
            });
            Some((mv, eval))
        }
    }

    /// Lines written by the protocol, as they come.
    struct Lines(std::sync::mpsc::Sender<String>, Vec<u8>);

    impl Write for Lines {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.1.extend_from_slice(bytes);
            while let Some(end) = self.1.iter().position(|&b| b == b'\n') {
                let line: Vec<u8> = self.1.drain(..=end).collect();
                let _ = self.0.send(String::from_utf8_lossy(&line).trim().to_string());
            }
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    fn session(input: &str) -> Receiver<String> {
        let (sender, lines) = channel();
        let engine = FirstMove { control: Arc::new(Stopped::default()), games: 0 };
        run_with(engine, input.as_bytes(), Lines(sender, Vec::new())).unwrap();
        lines
    }

    fn messages(lines: Receiver<String>) -> Vec<Value> {
        lines.into_iter().map(|line| serde_json::from_str(&line).unwrap()).collect()
    }

    #[test]
    fn hello_lists_the_engine_and_the_protocols_own_option() {
        let out = messages(session("{\"type\":\"newgame\"}\n{\"type\":\"hello\"}\n"));
        assert_eq!(out.len(), 1);
        let hello = &out[0];
        assert_eq!(hello["engine"]["name"], "first-move");
        assert_eq!(hello["engine"]["x_games"], 1);
        assert_eq!(hello["options"][0]["name"], "move_overhead_ms");
    }

    #[test]
    fn a_search_reports_and_answers_with_its_id() {
        let start = Position::start().to_string();
        let input = format!(
            "{{\"type\":\"position\",\"view\":\"public\",\"start\":\"{start}\",\"moves\":[]}}\n\
             {{\"type\":\"go\",\"id\":\"g1\",\"limits\":{{\"nodes\":10}}}}\n"
        );
        let out = messages(session(&input));
        let kinds: Vec<&str> = out.iter().map(|m| m["type"].as_str().unwrap()).collect();
        assert_eq!(kinds, ["info", "move"]);
        assert_eq!(out[0]["id"], "g1");
        assert_eq!(out[1]["id"], "g1");
        assert_eq!(out[1]["score"]["ev"], 0.5);
        assert_eq!(out[0]["line"][0], out[1]["move"]);
    }

    #[test]
    fn a_clock_is_divided_up_unless_the_move_has_a_time_of_its_own() {
        let start = Position::start().to_string();
        let longest = |go: Value| {
            let position =
                json!({ "type": "position", "view": "public", "start": start, "moves": [] });
            messages(session(&format!("{position}\n{go}\n")))[0]["time_ms"].as_u64().unwrap()
        };
        let times = json!({ "red_ms": 60_000, "black_ms": 5, "red_inc_ms": 1_000 });
        let clock = |moves_to_go| Clock { left_ms: [60_000, 5], inc_ms: [1_000, 0], moves_to_go };
        let limits =
            |clock| Limits::default().with_clock(clock, Side::Red, DEFAULT_MOVE_OVERHEAD_MS);
        assert_eq!(
            Some(longest(json!({ "type": "go", "clock": times }))),
            limits(clock(None)).hard_ms
        );
        let mut last = times.clone();
        last["moves_to_go"] = json!(1);
        let last = longest(json!({ "type": "go", "clock": last }));
        assert_eq!(Some(last), limits(clock(Some(1))).hard_ms);
        let own = longest(json!({ "type": "go", "clock": times, "limits": { "time_ms": 200 } }));
        assert_eq!(own, 200 - DEFAULT_MOVE_OVERHEAD_MS);
    }

    #[test]
    fn mistakes_are_answered_with_errors() {
        let out = messages(session(
            "not json\n{\"type\":\"go\"}\n{\"type\":\"option\",\"name\":\"move_overhead_ms\",\"value\":-1}\n",
        ));
        let codes: Vec<&str> = out.iter().map(|m| m["code"].as_str().unwrap()).collect();
        assert_eq!(codes, ["bad-message", "bad-position", "bad-option"]);
    }

    #[test]
    fn reports_carry_win_draw_loss_visits_and_capture_breakdowns() {
        let eval = Eval { ev: 0.6, kill: None, wdl: Some([0.5, 0.2, 0.3]) };
        assert_eq!(eval_json(eval)["wdl"], json!([0.5, 0.2, 0.3]));
        assert!(eval_json(Eval::ev(0.6)).get("wdl").is_none());
        let candidate = Candidate {
            mv: Move::parse("h2h9").unwrap(),
            eval,
            reveals: vec![RevealEval {
                identity: PieceType::Soldier,
                p: 1.0 / 3.0,
                eval: Eval::ev(0.7),
            }],
            captures: vec![RevealEval {
                identity: PieceType::Chariot,
                p: 2.0 / 15.0,
                eval: Eval::ev(0.4),
            }],
            visits: Some(42),
            line: Vec::new(),
        };
        let json = candidate_json(&candidate, &Position::start(), None);
        assert_eq!(json["visits"], 42);
        assert_eq!(json["wdl"], json!([0.5, 0.2, 0.3]));
        assert_eq!(json["reveals"][0]["as"], "S");
        assert_eq!(json["captures"][0]["as"], "R");
        assert_eq!(json["captures"][0]["ev"], 0.4);
    }
}
