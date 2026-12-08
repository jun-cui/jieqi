//! The engine protocol, against the program itself: the checks of spec 9, section 3, with the
//! uniform evaluator (no network), so that they test the search and the protocol alone.

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{Receiver, channel};
use std::time::Duration;

use jieqi_core::{Board, Move, Position};
use serde_json::{Value, json};

const START: &str =
    "xxxxgxxxx/9/1x5x1/x1x1x1x1x/9/9/X1X1X1X1X/1X5X1/9/XXXXGXXXX r A2E2H2R2C2S5 a2e2h2r2c2s5 0 1";

struct Engine {
    child: Child,
    stdin: Option<ChildStdin>,
    lines: Receiver<Value>,
}

impl Engine {
    fn start() -> Engine {
        let mut child = Command::new(env!("CARGO_BIN_EXE_jieqizero"))
            .env("JIEQI_NET", "none")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("the engine starts");
        let stdin = child.stdin.take().expect("stdin");
        let stdout = child.stdout.take().expect("stdout");
        let (sender, lines) = channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let Ok(line) = line else { break };
                let value: Value = serde_json::from_str(&line).expect("every line is JSON");
                if sender.send(value).is_err() {
                    break;
                }
            }
        });
        Engine { child, stdin: Some(stdin), lines }
    }

    fn send(&mut self, message: Value) {
        let stdin = self.stdin.as_mut().expect("input open");
        writeln!(stdin, "{message}").expect("the engine reads");
        stdin.flush().expect("flush");
    }

    /// Ends the engine's input, as a host does when it goes away.
    fn close_input(&mut self) {
        self.stdin.take();
    }

    /// The next message that satisfies `test`, skipping others.
    fn expect(&self, test: impl Fn(&Value) -> bool) -> Value {
        loop {
            let message = self.lines.recv_timeout(Duration::from_secs(60)).expect("an answer");
            if test(&message) {
                return message;
            }
        }
    }

    fn kind(kind: &'static str) -> impl Fn(&Value) -> bool {
        move |m| m["type"] == kind
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        let _ = self.child.kill();
    }
}

/// The outcome code a host would send back for a decision in the starting position.
fn outcome(decision: &str) -> String {
    let start: Position = START.parse().unwrap();
    let mv = Move::parse(decision).unwrap();
    let mut code = decision.to_string();
    if start.board().is_dark(mv.from()) {
        code.push_str("=S");
    }
    if start.board().is_dark(mv.to()) {
        code.push_str(":H");
    }
    code
}

#[test]
fn a_session_follows_the_protocol() {
    let mut e = Engine::start();
    e.send(json!({"type": "hello", "protocol": "jep", "host": {"name": "test"}}));
    let hello = e.expect(Engine::kind("hello"));
    assert_eq!(hello["protocol"], "jep");
    assert_eq!(hello["engine"]["name"], "JieqiZero");
    assert!(hello["rules"].as_array().unwrap().contains(&json!("jieqi")));
    assert!(hello["views"].as_array().unwrap().contains(&json!("red")));
    let features = hello["features"].as_array().unwrap();
    for feature in ["candidates", "reveal-breakdown", "capture-breakdown", "wdl", "kill", "line"] {
        assert!(features.contains(&json!(feature)), "{feature}");
    }

    e.send(json!({"type": "option", "name": "threads", "value": 2}));
    e.send(json!({"type": "option", "name": "hash_mb", "value": 16}));
    e.send(json!({"type": "option", "name": "no_such_option", "value": 1}));
    assert_eq!(e.expect(Engine::kind("error"))["code"], "bad-option");

    e.send(json!({"type": "newgame", "rules": "jieqi", "side": "red"}));
    e.send(json!({"type": "position", "view": "red", "start": START, "moves": []}));
    e.send(json!({"type": "go", "id": "g1", "limits": {"nodes": 3000}, "candidates": 3}));
    let mut infos = Vec::new();
    let mv = loop {
        let m = e.expect(|m| m["type"] == "info" || m["type"] == "move");
        if m["type"] == "move" {
            break m;
        }
        assert_eq!(m["id"], "g1", "every info carries the id of its go");
        infos.push(m);
    };
    assert_eq!(mv["id"], "g1");
    let decision = mv["move"].as_str().unwrap();
    let start: Position = START.parse().unwrap();
    assert!(start.board().is_legal(Move::parse(decision).unwrap()));
    let score = &mv["score"];
    let ev = score["ev"].as_f64().unwrap();
    assert!((0.0..=1.0).contains(&ev));
    let wdl: Vec<f64> =
        score["wdl"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
    assert!((wdl.iter().sum::<f64>() - 1.0).abs() < 1e-3, "win, draw and loss add up to 1");
    assert!((wdl[0] + wdl[1] / 2.0 - ev).abs() < 2e-3, "ev is win + draw / 2");
    let last = infos.iter().rev().find(|i| i["candidates"].is_array()).expect("candidates");
    let candidates = last["candidates"].as_array().unwrap();
    assert_eq!(candidates.len(), 3);
    for c in candidates {
        assert!(c["visits"].is_u64());
        let Some(reveals) = c["reveals"].as_array() else { continue };
        let total: f64 = reveals.iter().map(|r| r["p"].as_f64().unwrap()).sum();
        assert!((total - 1.0).abs() < 1e-3, "reveal odds add up to 1");
        let mixed: f64 =
            reveals.iter().map(|r| r["p"].as_f64().unwrap() * r["ev"].as_f64().unwrap()).sum();
        assert!((mixed - c["ev"].as_f64().unwrap()).abs() < 2e-3, "the breakdown averages to ev");
        // The starting pool's odds: 5 Soldiers in 15, 2 of every other identity.
        for r in reveals {
            let p = r["p"].as_f64().unwrap();
            let expected = if r["as"] == "S" { 5.0 / 15.0 } else { 2.0 / 15.0 };
            assert!((p - expected).abs() < 1e-5);
        }
    }

    // The host reports the outcome at once; the engine is idle by then.
    e.send(json!({"type": "play", "move": outcome(decision)}));
    e.send(json!({"type": "ping", "id": "p1"}));
    let pong = e.expect(|m| m["type"] == "pong" || m["type"] == "error");
    assert_eq!(pong, json!({"type": "pong", "id": "p1"}));
    e.send(json!({"type": "play", "move": "e9e7"}));
    assert_eq!(e.expect(Engine::kind("error"))["code"], "illegal-move");

    e.send(json!({"type": "go", "id": "g2", "infinite": true}));
    e.send(json!({"type": "ping", "id": "p2"}));
    assert_eq!(e.expect(Engine::kind("pong"))["id"], "p2");
    e.send(json!({"type": "position", "view": "red", "start": START, "moves": []}));
    assert_eq!(e.expect(Engine::kind("error"))["code"], "busy");
    std::thread::sleep(Duration::from_millis(200));
    e.send(json!({"type": "stop"}));
    let stopped = e.expect(Engine::kind("move"));
    assert_eq!(stopped["id"], "g2");

    e.send(json!({"type": "frobnicate"}));
    assert_eq!(e.expect(Engine::kind("error"))["code"], "unknown-type");
    e.send(json!({"type": "newgame", "rules": "jieqi+unknown-modifier"}));
    assert_eq!(e.expect(Engine::kind("error"))["code"], "unsupported-rules");
    e.send(json!({"type": "position", "view": "red", "start": START, "moves": []}));
    e.send(json!({"type": "go", "id": "g3", "limits": {"nodes": 2000}}));
    assert_eq!(e.expect(Engine::kind("move"))["id"], "g3");

    e.send(json!({"type": "quit"}));
    let status = e.child.wait().expect("the engine exits");
    assert!(status.success());
}

#[test]
fn an_arbiter_position_needs_its_layout() {
    let mut e = Engine::start();
    e.send(json!({"type": "hello", "protocol": "jep"}));
    e.expect(Engine::kind("hello"));
    e.send(json!({"type": "position", "view": "arbiter", "start": START, "moves": []}));
    assert_eq!(e.expect(Engine::kind("error"))["code"], "bad-position");
    let with_layout = format!("{START} scsascassheerhrSESHASSSRCAECRH");
    e.send(json!({"type": "position", "view": "arbiter", "start": with_layout, "moves": ["h2h9"]}));
    e.send(json!({"type": "go", "id": "a1", "limits": {"nodes": 500}}));
    assert_eq!(e.expect(|m| m["type"] == "move" || m["type"] == "error")["id"], "a1");
    e.send(json!({"type": "position", "view": "red", "start": with_layout, "moves": []}));
    assert_eq!(e.expect(Engine::kind("error"))["code"], "bad-position");
}

#[test]
fn the_engine_answers_and_exits_when_its_input_ends() {
    let mut e = Engine::start();
    e.send(json!({"type": "position", "view": "public", "start": START, "moves": []}));
    e.send(json!({"type": "go", "id": "last", "infinite": true}));
    std::thread::sleep(Duration::from_millis(100));
    e.close_input();
    let message = e.expect(Engine::kind("move"));
    assert_eq!(message["id"], "last");
    assert!(e.child.wait().expect("the engine exits").success());
}

#[test]
fn a_proven_kill_is_reported() {
    let mut e = Engine::start();
    e.send(json!({"type": "position", "view": "public",
        "start": "4g4/9/9/9/9/9/9/9/R8/R2G5 r - - 0 1", "moves": []}));
    e.send(json!({"type": "go", "id": "k", "limits": {"nodes": 20000}}));
    let mv = e.expect(Engine::kind("move"));
    assert_eq!(mv["score"]["kill"], 2);
    assert_eq!(mv["score"]["ev"], 1.0);
}

#[test]
fn an_analysis_goes_on_until_it_is_stopped() {
    let mut e = Engine::start();
    // A kill in one: proven at once, with nothing left to search.
    e.send(json!({"type": "position", "view": "public",
        "start": "4g4/R8/9/9/9/9/9/9/9/1R3G3 r - - 0 1", "moves": []}));
    e.send(json!({"type": "go", "id": "a", "infinite": true}));
    let until = std::time::Instant::now() + Duration::from_millis(1500);
    while let Some(left) = until.checked_duration_since(std::time::Instant::now()) {
        match e.lines.recv_timeout(left) {
            Ok(message) => assert_ne!(message["type"], "move", "an analysis answered before stop"),
            Err(_) => break,
        }
    }
    e.send(json!({"type": "stop"}));
    let mv = e.expect(Engine::kind("move"));
    assert_eq!(mv["id"], "a");
    assert_eq!(mv["score"]["kill"], 1);
}

#[test]
fn a_kill_beyond_the_trees_probes_is_found_and_played_at_once() {
    let mut e = Engine::start();
    // The proof search beside the tree proves a kill in four moves that all give jiang (c7c9
    // first), beyond the tree's probes. A quicker kill ends with a quiet move (c7e7, then e7e8
    // leaves Black without a legal move), which only the tree can find: which proof comes first
    // depends on the machine. Either ends the search, and what the engine claims must hold.
    let start = "4g4/8H/2R6/9/9/9/9/9/9/1C3G3 r - - 0 1";
    e.send(json!({"type": "position", "view": "public", "start": start, "moves": []}));
    e.send(json!({"type": "go", "id": "k4", "limits": {"time_ms": 20000}}));
    let started = std::time::Instant::now();
    let mv = e.expect(Engine::kind("move"));
    assert!(started.elapsed() < Duration::from_secs(10), "a proven kill ends the search");
    let kill = mv["score"]["kill"].as_u64().expect("a proven kill");
    assert!((2..=4).contains(&kill), "no quicker than possible, no slower than the proof: {mv}");
    let mut board = start.parse::<Position>().unwrap().board().clone();
    let played = Move::parse(mv["move"].as_str().expect("a move")).expect("a move");
    assert!(wins_after(&mut board, played, kill), "{mv} is no kill in {kill}");
}

#[test]
fn the_kill_check_agrees_with_a_brute_force_search() {
    // From the reference implementation: c7e7 kills in two, c7c9 in three but not in two.
    let position: Position = "4g4/8H/2R6/9/9/9/9/9/9/1C3G3 r - - 0 1".parse().unwrap();
    let mut board = position.board().clone();
    let mv = |text| Move::parse(text).unwrap();
    assert!(wins_after(&mut board, mv("c7e7"), 2));
    assert!(!wins_after(&mut board, mv("c7c9"), 2));
    assert!(wins_after(&mut board, mv("c7c9"), 3));
    assert_eq!(board, *position.board(), "the board is left as it was");
}

/// Whether, after `mv`, the side that made it wins within `n` of its own moves however the other
/// side answers: a side without a legal move has lost (rule 8.1). Exact for positions without
/// dark pieces and for lines too short for the repetition rules and the move limit.
fn wins_after(board: &mut Board, mv: Move, n: u64) -> bool {
    let undo = board.make_move(mv, None);
    let replies = board.legal_moves();
    let won = replies.is_empty()
        || (n > 1
            && replies.iter().all(|&reply| {
                let answer = board.make_move(reply, None);
                let won = board.legal_moves().iter().any(|&next| wins_after(board, next, n - 1));
                board.unmake_move(answer);
                won
            }));
    board.unmake_move(undo);
    won
}

#[test]
fn a_moves_own_time_is_used_while_the_move_can_change() {
    let mut e = Engine::start();
    e.send(json!({"type": "position", "view": "red", "start": START, "moves": []}));
    let started = std::time::Instant::now();
    e.send(json!({"type": "go", "id": "t", "limits": {"time_ms": 600}}));
    e.expect(Engine::kind("move"));
    // Time a clock would save for later is no use to a move's own: with every move as good as
    // the next to the uniform evaluator, the search goes on to the end of it.
    assert!(started.elapsed() >= Duration::from_millis(450), "{:?}", started.elapsed());
}
