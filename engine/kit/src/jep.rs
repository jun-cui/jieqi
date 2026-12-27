//! The engine protocol of jieqi-standard (JEP, spec 7), around any engine.
//!
//! An engine implements [`Engine`]; [`run`] does the rest. The protocol thread reads one JSON
//! message per line and never blocks on a search: `go` starts the search on a thread of its own,
//! which writes the `info` messages and the final `move`. While it runs, only `stop`, `ping` and
//! `quit` are handled; anything else is answered with `busy`. The search counts as over the
//! moment its `move` is about to be sent, so a `play` that the host sends right after it is
//! accepted.

use std::fmt::Display;
use std::io::{BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::sync::mpsc::{Receiver, RecvTimeoutError, channel};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use jieqi_core::{Disclosure, Game, Jps, Move, MoveCode, PieceType, Position, Ruleset, Side, View};
use serde_json::{Value, json};

use crate::search::{Candidate, Clock, Eval, Limits, Report, RevealEval};
use crate::threads::lock;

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

    /// Searches the position of `game` within `limits`, calling `report` whenever it has
    /// something new; returns the move to play and its value, or `None` if there is no legal
    /// move. The game is as the searching side knows it: the arbiter's, with the layout, only if
    /// the host gave that view.
    fn search(
        &mut self,
        game: &Game,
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
    pub name: &'static str,
    /// Who wrote it.
    pub author: &'static str,
    /// Its version.
    pub version: &'static str,
    /// The rulesets it plays; games under any other are refused.
    pub rules: &'static [Ruleset],
    /// The views it can search from; positions in any other are refused.
    pub views: &'static [View],
    /// The protocol's optional features it has.
    pub features: &'static [&'static str],
    /// More members of hello's engine object, such as `x_net`.
    pub extra: Vec<(&'static str, Value)>,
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

/// The most candidates a host can ask for.
pub(crate) const MAX_CANDIDATES: usize = 64;

/// The expected score of a game that has just begun.
const EVEN: f64 = 0.5;

/// An offered draw is taken by a side whose last move left it this expected score or less.
const DRAW_ACCEPTED_AT: f64 = 0.4;

/// Speaks the protocol for `engine` on standard input and output until told to quit or the input
/// ends.
pub fn run(engine: impl Engine) {
    run_with(engine, std::io::stdin().lock(), std::io::stdout());
}

/// Speaks the protocol for `engine`, reading messages from `input` and writing to `output`, until
/// told to quit or the input ends.
///
/// A host whose first line is `uci` speaks UCI instead, in the dialect of Pikafish's Jieqi
/// branch: [`crate::uci`] then translates for the same session.
pub fn run_with(engine: impl Engine, input: impl BufRead, mut output: impl Write + Send + 'static) {
    let mut lines = input
        .split(b'\n')
        .map_while(Result::ok)
        .map(|line| String::from_utf8_lossy(&line).trim().to_string())
        .filter(|line| !line.is_empty())
        .peekable();
    if lines.peek().is_some_and(|line| line == "uci") {
        return crate::uci::run(engine, lines, output);
    }
    let mut session = Session::new(engine, move |message| {
        let _ = writeln!(output, "{message}");
        let _ = output.flush();
    });
    for line in lines {
        if !session.handle_line(&line) {
            return;
        }
    }
    session.finish();
}

/// An `error` message.
fn error(code: &str, message: impl Display) -> Value {
    json!({ "type": "error", "code": code, "message": message.to_string() })
}

/// What takes the messages of a session.
type Sink = dyn FnMut(&Value) + Send;

/// Where messages go, never two at once.
#[derive(Clone)]
struct Output(Arc<Mutex<Sink>>);

impl Output {
    fn send(&self, message: &Value) {
        lock(&self.0)(message);
    }
}

/// Where a search's messages go, each with the `id` of its `go`.
#[derive(Clone)]
struct Answers {
    out: Output,
    id: Option<Value>,
    /// Set until the last message, and read and cleared only while the output is locked, so that
    /// nothing of a search follows its answer.
    running: Arc<AtomicBool>,
}

impl Answers {
    /// Sends an `info`, unless the search is over; whether it still ran.
    fn report(&self, info: Value) -> bool {
        let mut send = lock(&self.out.0);
        let running = self.running.load(SeqCst);
        if running {
            send(&self.with_id(info));
        }
        running
    }

    /// Sends the last message, `move` or `resign`; the search is over from here on.
    fn finish(&self, answer: Value) {
        let mut send = lock(&self.out.0);
        self.running.store(false, SeqCst);
        send(&self.with_id(answer));
    }

    fn with_id(&self, mut message: Value) -> Value {
        if let Some(id) = &self.id {
            message["id"] = id.clone();
        }
        message
    }
}

/// A search on a thread of its own.
struct Search {
    control: Arc<dyn Control>,
    running: Arc<AtomicBool>,
    /// Returns the expected score of the move it found, if there was one.
    thread: JoinHandle<Option<f64>>,
}

/// A session with a host.
pub(crate) struct Session<E> {
    out: Output,
    engine: Arc<Mutex<E>>,
    /// The last search, until it has been waited for.
    search: Option<Search>,
    rules: Ruleset,
    game: Option<Game>,
    move_overhead_ms: u64,
    /// The expected score of the engine's last move in this game.
    last_ev: f64,
    /// The moves the next search has to choose from, if not all: UCI hosts can ask for that,
    /// others have no message for it.
    pub(crate) only: Vec<Move>,
}

impl<E: Engine> Session<E> {
    /// A session for `engine`, whose messages are given to `send`.
    pub(crate) fn new(engine: E, send: impl FnMut(&Value) + Send + 'static) -> Session<E> {
        Session {
            out: Output(Arc::new(Mutex::new(send))),
            engine: Arc::new(Mutex::new(engine)),
            search: None,
            rules: Ruleset::JIEQI,
            game: None,
            move_overhead_ms: DEFAULT_MOVE_OVERHEAD_MS,
            last_ev: EVEN,
            only: Vec::new(),
        }
    }

    /// The end of the host's input, which counts as stop, then quit: a running search still
    /// answers.
    pub(crate) fn finish(&mut self) {
        self.stop_search();
        self.wait();
    }

    /// Waits for the search to end by itself, if one is running.
    pub(crate) fn wait(&mut self) {
        if let Some(search) = self.search.take()
            && let Ok(Some(ev)) = search.thread.join()
        {
            self.last_ev = ev;
        }
    }

    fn stop_search(&self) {
        if let Some(search) = &self.search {
            search.control.stop();
        }
    }

    fn engine(&self) -> MutexGuard<'_, E> {
        lock(&self.engine)
    }

    /// Handles a line of the host's; `false` once the session should end.
    fn handle_line(&mut self, line: &str) -> bool {
        match serde_json::from_str::<Value>(line) {
            Ok(message) if message["type"].is_string() => self.handle(&message),
            _ => {
                let what = "each line must be one JSON object with a string member \"type\"";
                self.out.send(&error("bad-message", what));
                true
            }
        }
    }

    /// Handles a message; `false` once the session should end.
    pub(crate) fn handle(&mut self, message: &Value) -> bool {
        let kind = message["type"].as_str().unwrap_or_default();
        let handler: fn(&mut Session<E>, &Value) -> Result<(), Value> = match kind {
            "stop" => {
                self.stop_search();
                return true;
            }
            "ping" => {
                self.out.send(&json!({ "type": "pong", "id": message["id"] }));
                return true;
            }
            "quit" => {
                self.stop_search();
                return false;
            }
            "hello" => |session, _| {
                session.out.send(&session.hello());
                Ok(())
            },
            "option" => Session::option,
            "newgame" => Session::newgame,
            "position" => Session::position,
            "play" => Session::play,
            "go" => Session::go,
            "offer" => Session::offer,
            "result" => |_, _| Ok(()),
            _ => {
                let what = format!("unknown message type \"{kind}\"");
                self.out.send(&error("unknown-type", what));
                return true;
            }
        };
        let running = self.search.as_ref().is_some_and(|search| search.running.load(SeqCst));
        let handled = if running {
            Err(error("busy", format!("\"{kind}\" has to wait until the search ends")))
        } else {
            // The search's thread may still be finishing after its last message.
            self.wait();
            handler(self, message)
        };
        if let Err(refusal) = handled {
            self.out.send(&refusal);
        }
        true
    }

    /// The engine's `hello`.
    pub(crate) fn hello(&self) -> Value {
        let engine = self.engine();
        let about = engine.about();
        let mut identity =
            json!({ "name": about.name, "author": about.author, "version": about.version });
        for (key, value) in about.extra {
            identity[key] = value;
        }
        let mut options = engine.options();
        options.push(MOVE_OVERHEAD_MS.describe(DEFAULT_MOVE_OVERHEAD_MS));
        json!({
            "type": "hello",
            "protocol": "jep",
            "engine": identity,
            "rules": about.rules.iter().map(Ruleset::to_string).collect::<Vec<_>>(),
            "views": about.views.iter().map(|view| view.name()).collect::<Vec<_>>(),
            "features": about.features,
            "options": options,
        })
    }

    fn option(&mut self, message: &Value) -> Result<(), Value> {
        let name = message["name"]
            .as_str()
            .ok_or_else(|| error("bad-message", "an option needs a name"))?;
        let value = &message["value"];
        let applied = if name == MOVE_OVERHEAD_MS.name {
            MOVE_OVERHEAD_MS.read(value).map(|ms| self.move_overhead_ms = ms)
        } else {
            self.engine().set_option(name, value)
        };
        applied.map_err(|e| error("bad-option", e))
    }

    fn newgame(&mut self, message: &Value) -> Result<(), Value> {
        let name = message["rules"].as_str().unwrap_or("jieqi");
        let rules = name.parse().ok().filter(|rules| self.engine().about().rules.contains(rules));
        self.rules =
            rules.ok_or_else(|| error("unsupported-rules", format!("cannot play {name}")))?;
        self.game = None;
        self.last_ev = EVEN;
        self.engine().new_game();
        Ok(())
    }

    fn position(&mut self, message: &Value) -> Result<(), Value> {
        self.game = None;
        let name = message["view"].as_str().unwrap_or_default();
        let view = name.parse().ok().filter(|view| self.engine().about().views.contains(view));
        let view = view.ok_or_else(|| {
            error("unsupported-view", format!("cannot search from the view \"{name}\""))
        })?;
        self.game = Some(self.read_position(view, message).map_err(|e| error("bad-position", e))?);
        Ok(())
    }

    /// The game of a `position` in this view.
    fn read_position(&self, view: View, message: &Value) -> Result<Game, String> {
        let start = message["start"].as_str().ok_or("the position needs a start")?;
        let Jps { position, layout } = start.parse().map_err(|e| format!("{start}: {e}"))?;
        let mut game = match layout {
            Some(layout) if view == View::Arbiter => {
                Game::with_layout(position, layout, self.rules).map_err(|e| e.to_string())?
            }
            Some(_) => return Err("only an arbiter position may hold a layout".into()),
            None if view == View::Arbiter && position.board().dark().any() => {
                return Err("an arbiter position needs the layout field".into());
            }
            None => Game::new(position, self.rules),
        };
        for (i, code) in message["moves"].as_array().into_iter().flatten().enumerate() {
            play_text(&mut game, code).map_err(|e| format!("move {} ({code}): {e}", i + 1))?;
        }
        Ok(game)
    }

    fn play(&mut self, message: &Value) -> Result<(), Value> {
        let code = &message["move"];
        play_text(self.current_game()?, code).map_err(|e| {
            let mut refusal = error("illegal-move", format!("{code}: {e}"));
            refusal["move"] = code.clone();
            refusal
        })
    }

    /// The game of the last `position`.
    fn current_game(&mut self) -> Result<&mut Game, Value> {
        self.game.as_mut().ok_or_else(|| error("bad-position", "no position has been set"))
    }

    fn offer(&mut self, message: &Value) -> Result<(), Value> {
        let kind = &message["kind"];
        if kind != "draw" {
            return Err(error("bad-message", format!("cannot answer an offer of {kind}")));
        }
        let accept = self.last_ev <= DRAW_ACCEPTED_AT;
        self.out.send(&json!({ "type": "reply", "kind": "draw", "accept": accept }));
        Ok(())
    }

    fn go(&mut self, message: &Value) -> Result<(), Value> {
        let game = self.current_game()?.clone();
        if let Some(result) = game.result() {
            return Err(error("bad-position", format!("the game is over ({result})")));
        }
        let limits = self.limits(message, game.turn());
        // Taken and reset before the search starts, so that a stop that comes right after `go`
        // cannot be lost.
        let control = self.engine().control();
        control.reset();
        let running = Arc::new(AtomicBool::new(true));
        let answers = Answers {
            out: self.out.clone(),
            id: message.get("id").cloned(),
            running: running.clone(),
        };
        let (searching, over) = channel::<()>();
        thread::spawn({
            let (answers, control) = (answers.clone(), control.clone());
            move || report_progress(&answers, &*control, &over)
        });
        let engine = self.engine.clone();
        let thread = thread::spawn(move || {
            // Dropped at the end, which ends the reports of progress as well.
            let _searching = searching;
            search(&engine, &game, limits, &answers)
        });
        self.search = Some(Search { control, running, thread });
        Ok(())
    }

    /// The limits of a `go` for a move by `turn`.
    fn limits(&mut self, message: &Value, turn: Side) -> Limits {
        let whole = |object: &Value, name: &str| object[name].as_u64();
        let limits = Limits {
            candidates: whole(message, "candidates")
                .map_or(0, |n| n.min(MAX_CANDIDATES as u64) as usize),
            only: std::mem::take(&mut self.only),
            ..Limits::default()
        };
        if message["infinite"] == true {
            return Limits { infinite: true, ..limits };
        }
        let (given, clock) = (&message["limits"], &message["clock"]);
        let limits = Limits {
            depth: whole(given, "depth").map(|depth| depth.clamp(1, 200) as i32),
            nodes: whole(given, "nodes").filter(|&nodes| nodes > 0),
            ..limits
        };
        let overhead = self.move_overhead_ms;
        if let Some(ms) = whole(given, "time_ms") {
            limits.with_move_time(ms, overhead)
        } else if clock.is_object() {
            let ms = |name| whole(clock, name).unwrap_or(0);
            let clock = Clock {
                left_ms: [ms("red_ms"), ms("black_ms")],
                inc_ms: [ms("red_inc_ms"), ms("black_inc_ms")],
                moves_to_go: whole(clock, "moves_to_go").map(|n| n.min(1000) as u32),
            };
            limits.with_clock(clock, turn, overhead)
        } else if limits.depth.is_none() && limits.nodes.is_none() {
            // No limit at all: a second.
            limits.with_move_time(1000, overhead)
        } else {
            limits
        }
    }
}

/// Searches the game's position and answers with the move; returns its expected score.
fn search(
    engine: &Mutex<impl Engine>,
    game: &Game,
    limits: Limits,
    answers: &Answers,
) -> Option<f64> {
    let mut report = |report: Report| {
        answers.report(info(&report, game));
    };
    let best = lock(engine).search(game, limits, &mut report);
    answers.finish(match best {
        Some((mv, eval)) => {
            json!({ "type": "move", "move": mv.to_string(), "score": eval_json(eval) })
        }
        // No legal move: the game is lost.
        None => json!({ "type": "resign" }),
    });
    best.map(|(_, eval)| eval.ev)
}

/// Iterations can take long: says once a second how far the search has got, until it is `over`.
fn report_progress(answers: &Answers, control: &dyn Control, over: &Receiver<()>) {
    let start = Instant::now();
    while over.recv_timeout(Duration::from_secs(1)) == Err(RecvTimeoutError::Timeout) {
        let (nodes, ms) = (control.nodes(), start.elapsed().as_millis() as u64);
        let info = json!({ "type": "info", "nodes": nodes, "time_ms": ms, "nps": nps(nodes, ms) });
        if !answers.report(info) {
            return;
        }
    }
}

fn nps(nodes: u64, ms: u64) -> u64 {
    nodes * 1000 / ms.max(1)
}

/// Plays a move given as an outcome code, if it is one and the game allows it.
fn play_text(game: &mut Game, code: &Value) -> Result<(), String> {
    let code: MoveCode =
        code.as_str().ok_or("not a string")?.parse().map_err(|e| format!("{e}"))?;
    game.play(code).map(|_| ()).map_err(|e| e.to_string())
}

/// The `info` message of a report.
fn info(report: &Report, game: &Game) -> Value {
    let mut message = json!({
        "type": "info",
        "depth": report.depth,
        "seldepth": report.seldepth,
        "nodes": report.nodes,
        "time_ms": report.time_ms,
        "nps": nps(report.nodes, report.time_ms),
        "score": eval_json(report.eval),
        "line": line_codes(&report.line, game),
    });
    if !report.candidates.is_empty() {
        message["candidates"] =
            report.candidates.iter().map(|candidate| candidate_json(candidate, game)).collect();
    }
    if report.eval.kill.is_some() {
        message["text"] = json!("proven result");
    }
    message
}

fn candidate_json(candidate: &Candidate, game: &Game) -> Value {
    let mut value = eval_json(candidate.eval);
    value["move"] = json!(candidate.mv.to_string());
    if !candidate.reveals.is_empty() {
        value["reveals"] = candidate.reveals.iter().map(reveal_json).collect();
    }
    value["line"] = json!(line_codes(&candidate.line, game));
    value
}

fn reveal_json(reveal: &RevealEval) -> Value {
    json!({
        "as": reveal.identity.letter().to_string(),
        "p": rounded(reveal.p, 6),
        "ev": rounded(reveal.eval.ev, 4),
    })
}

/// A value for the protocol: the expected score, and a proven result if there is one.
fn eval_json(eval: Eval) -> Value {
    let mut value = json!({ "ev": rounded(eval.ev, 4) });
    if let Some(kill) = eval.kill {
        value["kill"] = json!(kill);
    }
    value
}

/// A probability to so many decimals.
fn rounded(p: f64, decimals: i32) -> f64 {
    let scale = 10f64.powi(decimals);
    (p * scale).round() / scale
}

/// A line from the game's position as outcome codes: reveals as the line assumes them,
/// disclosures as `?`, unless the layout is known.
fn line_codes(moves: &[Move], game: &Game) -> Vec<String> {
    let mut position = game.position().clone();
    let mut codes = Vec::with_capacity(moves.len());
    for &mv in moves {
        let board = position.board();
        if !board.is_legal(mv) {
            break;
        }
        let code = match game.layout() {
            Some(layout) => layout.outcome(board, mv),
            None => MoveCode {
                mv,
                reveal: if board.is_dark(mv.from()) { likely_reveal(&position) } else { None },
                disclosure: board.is_dark(mv.to()).then_some(Disclosure::Unknown),
            },
        };
        if position.play(code).is_err() {
            break;
        }
        codes.push(code.to_string());
    }
    codes
}

/// The identity a line assumes for a reveal by the side to move: the most likely, the first of
/// equals in pool order, which is the outcome a search usually follows on its main line.
fn likely_reveal(position: &Position) -> Option<PieceType> {
    let pool = position.pool(position.turn());
    let (identity, _) =
        pool.iter().reduce(|best, next| if next.1 > best.1 { next } else { best })?;
    Some(identity)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{BEST, Ranked, talk};
    use jieqi_core::seeded_layout;

    /// What the engine answers to these messages, each sent once the search before it is over.
    fn answers(messages: &[Value]) -> Vec<Value> {
        let out = Arc::new(Mutex::new(Vec::new()));
        let mut session = Session::new(Ranked::default(), {
            let out = out.clone();
            move |message| lock(&out).push(message.clone())
        });
        for message in messages {
            assert!(session.handle_line(&message.to_string()));
            session.wait();
        }
        lock(&out).clone()
    }

    fn position(start: &str) -> Value {
        json!({ "type": "position", "view": "public", "start": start, "moves": [] })
    }

    fn start() -> Value {
        position(&Position::start().to_string())
    }

    /// The member `name` of every message.
    fn members<'a>(messages: &'a [Value], name: &str) -> Vec<&'a str> {
        messages.iter().map(|message| message[name].as_str().unwrap_or("")).collect()
    }

    #[test]
    fn hello_lists_the_engine_and_the_protocols_own_option() {
        let out = answers(&[json!({ "type": "newgame" }), json!({ "type": "hello" })]);
        let [hello] = &out[..] else { panic!("{out:?}") };
        assert_eq!(
            hello["engine"],
            json!({
                "name": "ranked", "author": "tests", "version": "1", "x_games": 1
            })
        );
        assert_eq!(hello["rules"], json!(["jieqi"]));
        assert_eq!(hello["views"], json!(["red", "black", "public"]));
        assert_eq!(hello["options"][2]["name"], "move_overhead_ms");
    }

    #[test]
    fn a_search_reports_and_answers_with_its_id() {
        let go = json!({ "type": "go", "id": "g1", "limits": { "nodes": 10 }, "candidates": 2 });
        let out = answers(&[start(), go]);
        assert_eq!(members(&out, "type"), ["info", "move"]);
        assert_eq!(members(&out, "id"), ["g1", "g1"]);
        assert_eq!(out[1]["score"], json!({ "ev": BEST }));
        assert_eq!(out[0]["line"], json!([out[1]["move"]]));
        let candidates = out[0]["candidates"].as_array().unwrap();
        assert_eq!(candidates.len(), 2);
        assert_eq!(candidates[0]["move"], out[1]["move"]);
        assert_eq!(candidates[1]["ev"], rounded(BEST - 0.01, 4));
    }

    #[test]
    fn a_line_assumes_what_is_not_known() {
        let start = Position::start();
        let line = ["h2h9", "b7b0", "h9h9"].map(|mv| Move::parse(mv).unwrap());
        // The likeliest reveals, and captures that nobody is told of; the last is no legal move.
        let game = Game::new(start.clone(), Ruleset::JIEQI);
        assert_eq!(line_codes(&line, &game), ["h2h9=S:?", "b7b0=S:?"]);
        let layout = seeded_layout(&start, "demo").unwrap();
        let game = Game::with_layout(start, layout, Ruleset::JIEQI).unwrap();
        assert_eq!(line_codes(&line, &game), ["h2h9=S:A", "b7b0=S:R"]);
    }

    #[test]
    fn a_clock_is_divided_up_unless_the_move_has_a_time_of_its_own() {
        let longest = |go: Value| answers(&[start(), go])[0]["time_ms"].as_u64();
        let times = json!({ "red_ms": 60_000, "black_ms": 5, "red_inc_ms": 1_000 });
        let hard = |moves_to_go| {
            let clock = Clock { left_ms: [60_000, 5], inc_ms: [1_000, 0], moves_to_go };
            Limits::default().with_clock(clock, Side::Red, DEFAULT_MOVE_OVERHEAD_MS).hard_ms
        };
        assert_eq!(longest(json!({ "type": "go", "clock": times })), hard(None));
        let mut last = times.clone();
        last["moves_to_go"] = json!(1);
        assert_eq!(longest(json!({ "type": "go", "clock": last })), hard(Some(1)));
        let own = json!({ "type": "go", "clock": times, "limits": { "time_ms": 200 } });
        assert_eq!(longest(own), Some(200 - DEFAULT_MOVE_OVERHEAD_MS));
        // Without any limit, a second.
        assert_eq!(longest(json!({ "type": "go" })), Some(1000 - DEFAULT_MOVE_OVERHEAD_MS));
    }

    #[test]
    fn mistakes_are_answered_with_errors() {
        let bare = "4g4/9/9/9/9/9/9/9/9/3G5 r - - 0 1";
        for (message, code) in [
            (json!("not an object"), "bad-message"),
            (json!({ "id": 1 }), "bad-message"),
            (json!({ "type": 1 }), "bad-message"),
            (json!({ "type": "frobnicate" }), "unknown-type"),
            (json!({ "type": "go" }), "bad-position"),
            (json!({ "type": "play", "move": "h2e2" }), "bad-position"),
            (json!({ "type": "option", "value": 1 }), "bad-message"),
            (json!({ "type": "option", "name": "move_overhead_ms", "value": -1 }), "bad-option"),
            (json!({ "type": "option", "name": "threads", "value": 9 }), "bad-option"),
            (json!({ "type": "newgame", "rules": "xiangqi" }), "unsupported-rules"),
            // Known, but the engine does not list them.
            (json!({ "type": "newgame", "rules": "jieqi+open-capture" }), "unsupported-rules"),
            (json!({ "type": "position", "view": "arbiter", "start": bare }), "unsupported-view"),
            (json!({ "type": "position", "start": bare }), "unsupported-view"),
            (json!({ "type": "position", "view": "red" }), "bad-position"),
            (position("nonsense"), "bad-position"),
            (json!({ "type": "offer", "kind": "peace" }), "bad-message"),
        ] {
            assert_eq!(
                members(&answers(std::slice::from_ref(&message)), "code"),
                [code],
                "{message}"
            );
        }
        let illegal = json!({ "type": "play", "move": "h2e2" });
        let out = answers(&[start(), illegal, position(bare), json!({ "type": "go" })]);
        assert_eq!(members(&out, "code"), ["illegal-move", "bad-position"]);
        assert_eq!(out[0]["move"], "h2e2");
    }

    #[test]
    fn a_line_that_is_no_message_does_not_end_the_session() {
        let out = talk(b"\xFF\xFE\nnot json\n\n{\"type\":\"ping\",\"id\":7}\r\n");
        assert!(out[..2].iter().all(|line| line.contains("bad-message")), "{out:?}");
        assert_eq!(out[2..], [json!({ "type": "pong", "id": 7 }).to_string()]);
    }

    #[test]
    fn a_draw_is_taken_when_the_last_move_of_the_game_left_little() {
        let offer = json!({ "type": "offer", "kind": "draw" });
        let go = json!({ "type": "go" });
        let newgame = json!({ "type": "newgame" });
        let out = answers(&[offer.clone(), start(), go, offer.clone(), newgame, offer]);
        let replies = out.iter().filter(|message| message["type"] == "reply");
        let accepted: Vec<&Value> = replies.map(|reply| &reply["accept"]).collect();
        // Nothing is known of the next game yet.
        assert_eq!(accepted, [false, true, false]);
    }

    #[test]
    fn what_has_to_wait_is_refused_while_a_search_runs() {
        let refused = |running| {
            let out = Arc::new(Mutex::new(Vec::new()));
            let mut session = Session::new(Ranked::default(), {
                let out = out.clone();
                move |message| lock(&out).push(message.clone())
            });
            let control = session.engine().control();
            let running = Arc::new(AtomicBool::new(running));
            session.search = Some(Search { control, running, thread: thread::spawn(|| None) });
            for kind in ["ping", "stop", "result", "newgame"] {
                assert!(session.handle(&json!({ "type": kind })));
            }
            assert!(!session.handle(&json!({ "type": "quit" })));
            members(&lock(&out), "code").len()
        };
        assert_eq!((refused(true), refused(false)), (3, 1));
    }
}
