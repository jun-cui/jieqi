//! UCI for any engine of the kit, in the dialect of Pikafish's Jieqi branch, for the hosts that
//! speak it: JieqiBox, jqe's match harness, the bots and analysis boards built on PikaJieQi.
//!
//! A host whose first line is `uci` gets this instead of JEP ([`crate::jep::run_with`]). Every
//! command becomes the JEP message it means for the same session, and every message of the session
//! the UCI lines it means, so the engine searches exactly as it does under JEP. Positions and moves
//! are written as Pikafish's Jieqi branch writes them:
//!
//! ```text
//! position fen xxxxkxxxx/9/1x5x1/x1x1x1x1x/9/9/X1X1X1X1X/1X5X1/9/XXXXKXXXX w R2A2C2P5N2B2r2a2c2p5n2b2 0 1 moves h2e2C b7b0cN
//! ```
//!
//! The board in K A B N R C P, with X for a dark piece; one field of pools, Red's then Black's in
//! the order R A C P N B; then moves with what they revealed: the moving dark piece's identity in its
//! side's case, then the captured dark piece's in the victim's case if whoever's game it is was told
//! it. An `x` after a lone reveal (`h2e2Cx`), which Pikafish's own hosts write, is read as nothing.
//! The engine searches from the view of the side to move. Scores are given as `cp`, 430 times the
//! logit of the expected score, as jqe and AB-JChess count them, so that the bridge of this
//! repository (bridge/uci.js) reads back the expected score the engine reported; a proven result
//! is a `mate`.
//!
//! `searchmoves`, and `banmoves` as Pikafish's hosts send it before `go`, restrict the answer: the
//! search then also scores its best moves exactly, and the best one allowed is played.

use std::collections::HashSet;
use std::io::{self, Write};
use std::sync::{Arc, Mutex};

use jieqi_core::{Disclosure, Game, Jps, Move, MoveCode, PieceType, Position, Ruleset, Side};
use serde_json::{Value, json};

use crate::jep::{Engine, Session};
use crate::lock;

/// UCI's `cp` to a unit of the logit of the expected score: the scale jqe and AB-JChess use.
pub const CP_SCALE: f64 = 430.0;

/// The starting position as the dialect writes it.
pub const START_FEN: &str =
    "xxxxkxxxx/9/1x5x1/x1x1x1x1x/9/9/X1X1X1X1X/1X5X1/9/XXXXKXXXX w R2A2C2P5N2B2r2a2c2p5n2b2 0 1";

/// The dialect writes pools in this order.
const POOL_ORDER: [PieceType; 6] = [
    PieceType::Chariot,
    PieceType::Advisor,
    PieceType::Cannon,
    PieceType::Soldier,
    PieceType::Horse,
    PieceType::Elephant,
];

/// The standard's letter (G A E H R C S X) of a letter of the dialect (K A B N R C P X), in the
/// same case.
fn standard_letter(c: char) -> Option<char> {
    let upper = match c.to_ascii_uppercase() {
        'K' => 'G',
        'B' => 'E',
        'N' => 'H',
        'P' => 'S',
        l @ ('A' | 'R' | 'C' | 'X') => l,
        _ => return None,
    };
    Some(if c.is_ascii_uppercase() { upper } else { upper.to_ascii_lowercase() })
}

/// The dialect's letter of a letter of the standard, in the same case.
fn dialect_letter(c: char) -> Option<char> {
    let upper = match c.to_ascii_uppercase() {
        'G' => 'K',
        'E' => 'B',
        'H' => 'N',
        'S' => 'P',
        l @ ('A' | 'R' | 'C' | 'X') => l,
        _ => return None,
    };
    Some(if c.is_ascii_uppercase() { upper } else { upper.to_ascii_lowercase() })
}

/// The letter of an identity of `side` in the dialect.
fn identity_letter(identity: PieceType, side: Side) -> char {
    let letter = dialect_letter(identity.letter()).unwrap_or('?');
    if side == Side::Red { letter } else { letter.to_ascii_lowercase() }
}

/// A position as the dialect's FEN.
pub fn fen(position: &Position) -> String {
    let jps = position.to_string();
    let board: String = jps
        .split(' ')
        .next()
        .unwrap_or("")
        .chars()
        .map(|c| dialect_letter(c).unwrap_or(c))
        .collect();
    let mut pools = String::new();
    for side in Side::ALL {
        for identity in POOL_ORDER {
            let n = position.pool(side).count(identity);
            if n > 0 {
                pools.push(identity_letter(identity, side));
                pools.push_str(&n.to_string());
            }
        }
    }
    if pools.is_empty() {
        pools.push('-');
    }
    let turn = if position.turn() == Side::Red { 'w' } else { 'b' };
    format!("{board} {turn} {pools} {} {}", position.limit_count(), position.round())
}

/// A FEN of the dialect as a position. Lenient where engines and hosts differ (`r` for Red, pools in
/// any order or as an empty field, counters left out), but the result must be a valid position.
pub fn position_of(fen: &str) -> Result<Position, String> {
    let text = fen.trim();
    let mut fields: Vec<&str> = text.split(' ').collect();
    // Pikafish writes empty pools as an empty field: "b  0 83".
    if fields.len() > 2 && fields[2].is_empty() {
        fields[2] = "-";
    }
    fields.retain(|f| !f.is_empty());
    let (Some(board), Some(turn)) = (fields.first(), fields.get(1)) else {
        return Err(format!("\"{fen}\" is not a FEN"));
    };
    let board: String = board
        .chars()
        .map(|c| match c {
            '0'..='9' | '/' => Ok(c),
            _ => standard_letter(c).ok_or_else(|| format!("\"{c}\" is not a piece of the dialect")),
        })
        .collect::<Result<_, _>>()?;
    let turn = match *turn {
        "w" | "r" => 'r',
        "b" => 'b',
        other => return Err(format!("\"{other}\" is not a side to move")),
    };
    // Counts per side, in the standard's order A E H R C S.
    let mut counts = [[0u32; 6]; 2];
    let pools = fields.get(2).copied().unwrap_or("-");
    if pools != "-" {
        let mut chars = pools.chars().peekable();
        while let Some(c) = chars.next() {
            let letter = standard_letter(c).filter(|l| "AEHRCSaehrcs".contains(*l));
            let Some(letter) = letter else {
                return Err(format!("\"{pools}\" is not a pool field"));
            };
            let mut digits = String::new();
            while let Some(d) = chars.peek().filter(|d| d.is_ascii_digit()) {
                digits.push(*d);
                chars.next();
            }
            let n: u32 = digits.parse().map_err(|_| format!("\"{pools}\" is not a pool field"))?;
            let side = usize::from(letter.is_ascii_lowercase());
            let index = "AEHRCS".find(letter.to_ascii_uppercase()).unwrap_or(0);
            counts[side][index] += n;
        }
    }
    let pool = |side: usize| {
        let mut s = String::new();
        for (index, letter) in "AEHRCS".chars().enumerate() {
            if counts[side][index] > 0 {
                s.push(if side == 0 { letter } else { letter.to_ascii_lowercase() });
                s.push_str(&counts[side][index].to_string());
            }
        }
        if s.is_empty() { "-".to_string() } else { s }
    };
    let limit = fields.get(3).and_then(|f| f.parse::<u32>().ok()).unwrap_or(0);
    let round = fields.get(4).and_then(|f| f.parse::<u64>().ok()).filter(|&r| r > 0).unwrap_or(1);
    let jps = format!("{board} {turn} {} {} {limit} {round}", pool(0), pool(1));
    let jps: Jps = jps.parse().map_err(|e| format!("{fen}: {e}"))?;
    if jps.layout.is_some() {
        return Err(format!("{fen}: a FEN cannot hold a layout"));
    }
    Ok(jps.position)
}

/// The identity a letter of the dialect names, which has to be in `side`'s case.
fn identity_of(c: char, side: Side, what: &str) -> Result<PieceType, String> {
    let letter =
        standard_letter(c).ok_or_else(|| format!("\"{c}\" is not a piece of the dialect"))?;
    let of = if c.is_ascii_uppercase() { Side::Red } else { Side::Black };
    if of != side {
        return Err(format!("the {what} must be written in {}'s case", side.name()));
    }
    PieceType::identity_from_letter(letter.to_ascii_uppercase())
        .ok_or_else(|| format!("\"{c}\" cannot be the {what}"))
}

/// The outcome code (spec 4) of a move of the dialect played in `position`. A capture of a dark
/// piece that the token says nothing about was not told: `:?`.
pub fn code_of(token: &str, position: &Position) -> Result<MoveCode, String> {
    if !token.is_ascii() || !(4..=6).contains(&token.len()) {
        return Err(format!("\"{token}\" is not a move of the dialect"));
    }
    let mv = Move::parse(&token[..4]).ok_or_else(|| format!("\"{token}\" is not a move"))?;
    let board = position.board();
    let side = position.turn();
    let mut rest = token[4..].chars().filter(|&c| c != 'x' && c != 'X');
    let reveal = if board.is_dark(mv.from()) {
        let c = rest
            .next()
            .ok_or_else(|| format!("{token}: a dark piece moved, so its identity must follow"))?;
        Some(identity_of(c, side, "identity of the moving piece")?)
    } else {
        None
    };
    let disclosure = match rest.next() {
        Some(c) => {
            if !board.is_dark(mv.to()) {
                return Err(format!("{token}: no dark piece was captured"));
            }
            Some(Disclosure::Told(identity_of(c, side.opponent(), "captured identity")?))
        }
        None => board.is_dark(mv.to()).then_some(Disclosure::Unknown),
    };
    if rest.next().is_some() {
        return Err(format!("\"{token}\" has too many letters"));
    }
    Ok(MoveCode { mv, reveal, disclosure })
}

/// UCI's `cp` for an expected score.
pub fn cp(ev: f64) -> i64 {
    let ev = ev.clamp(0.0005, 0.9995);
    // At most about ±3300, well inside an i64.
    #[allow(clippy::cast_possible_truncation)]
    let cp = (CP_SCALE * (ev / (1.0 - ev)).ln()).round() as i64;
    cp
}

/// An option of the engine as UCI names it.
#[derive(Clone, Debug)]
struct UciOption {
    /// The UCI name.
    uci: String,
    /// The JEP name.
    jep: String,
    /// Its JEP description.
    spec: Value,
}

/// The UCI name of a JEP option: the usual ones by their usual names, others in words.
fn uci_name(jep: &str) -> String {
    match jep {
        "threads" => "Threads".into(),
        "hash_mb" => "Hash".into(),
        "net" => "EvalFile".into(),
        "move_overhead_ms" => "Move Overhead".into(),
        other => other
            .split('_')
            .filter(|w| !w.is_empty())
            .map(|w| {
                let mut c = w.chars();
                c.next()
                    .map(|f| f.to_ascii_uppercase().to_string() + c.as_str())
                    .unwrap_or_default()
            })
            .collect::<Vec<_>>()
            .join(" "),
    }
}

/// The `option` line of an option, or `None` for a kind UCI cannot show.
fn option_line(o: &UciOption) -> Option<String> {
    let s = &o.spec;
    let name = &o.uci;
    let text = |v: &Value| match v {
        Value::String(s) if s.is_empty() => "<empty>".to_string(),
        Value::String(s) => s.clone(),
        Value::Null => "<empty>".to_string(),
        other => other.to_string(),
    };
    Some(match s["kind"].as_str()? {
        "integer" => format!(
            "option name {name} type spin default {} min {} max {}",
            s["default"].as_i64().unwrap_or(0),
            s["min"].as_i64().unwrap_or(i64::from(i32::MIN)),
            s["max"].as_i64().unwrap_or(i64::from(i32::MAX)),
        ),
        "boolean" => format!(
            "option name {name} type check default {}",
            s["default"].as_bool().unwrap_or(false)
        ),
        "choice" => {
            let vars: Vec<String> =
                s["choices"].as_array()?.iter().map(|v| format!(" var {}", text(v))).collect();
            format!(
                "option name {name} type combo default {}{}",
                text(&s["default"]),
                vars.concat()
            )
        }
        "string" | "number" => {
            format!("option name {name} type string default {}", text(&s["default"]))
        }
        "action" => format!("option name {name} type button"),
        _ => return None,
    })
}

/// What the translation needs to remember between commands and messages.
#[derive(Default)]
struct State {
    /// The engine's hello.
    hello: Option<Value>,
    /// Its options.
    options: Vec<UciOption>,
    /// How many lines to report.
    multipv: usize,
    /// Whether to report win-draw-loss probabilities.
    show_wdl: bool,
    /// The position of the last `position`, if it could be read.
    position: Option<Position>,
    /// Its legal moves.
    legal: Vec<String>,
    /// The moves the next `go` may not answer with (`banmoves`).
    banned: Vec<String>,
    /// The moves the current search may answer with, when the host restricted them.
    allowed: Option<HashSet<String>>,
    /// The best moves of the current search's last report, best first.
    best: Vec<String>,
}

/// The lines for the engine's hello, in answer to `uci`.
fn uci_answer(state: &State) -> Vec<String> {
    let mut lines = Vec::new();
    let engine = state.hello.as_ref().map(|h| &h["engine"]);
    let name = engine.and_then(|e| e["name"].as_str()).unwrap_or("engine");
    let version = engine.and_then(|e| e["version"].as_str()).unwrap_or("");
    lines.push(format!(
        "id name {name}{}",
        if version.is_empty() { String::new() } else { format!(" {version}") }
    ));
    lines.push(format!("id author {}", engine.and_then(|e| e["author"].as_str()).unwrap_or("")));
    lines.extend(state.options.iter().filter_map(option_line));
    lines.push("option name MultiPV type spin default 1 min 1 max 64".into());
    lines.push("option name UCI_ShowWDL type check default false".into());
    lines.push("uciok".into());
    lines
}

/// The decisions of a line of outcome codes.
fn decisions(line: &Value) -> Vec<String> {
    line.as_array()
        .map(|l| l.iter().filter_map(|c| c.as_str()).map(|c| c.chars().take(4).collect()).collect())
        .unwrap_or_default()
}

/// `score ...` of a value: `mate` for a proven result, else `cp`; and win-draw-loss.
fn score_text(score: &Value, show_wdl: bool) -> String {
    let mut s = match score["kill"].as_i64() {
        Some(kill) => format!("score mate {kill}"),
        None => format!("score cp {}", cp(score["ev"].as_f64().unwrap_or(0.5))),
    };
    if show_wdl && let Some(wdl) = score["wdl"].as_array().filter(|w| w.len() == 3) {
        let permille: Vec<String> = wdl
            .iter()
            .map(|p| {
                #[allow(clippy::cast_possible_truncation)]
                let v = (p.as_f64().unwrap_or(0.0) * 1000.0).round() as i64;
                v.to_string()
            })
            .collect();
        s.push_str(&format!(" wdl {}", permille.join(" ")));
    }
    s
}

/// The UCI lines of a message of the session.
fn translate(message: &Value, state: &mut State) -> Vec<String> {
    match message["type"].as_str().unwrap_or("") {
        "hello" => {
            state.options = message["options"]
                .as_array()
                .map(|options| {
                    options
                        .iter()
                        .filter_map(|o| {
                            let jep = o["name"].as_str()?.to_string();
                            Some(UciOption { uci: uci_name(&jep), jep, spec: o.clone() })
                        })
                        .collect()
                })
                .unwrap_or_default();
            state.hello = Some(message.clone());
            Vec::new()
        }
        "pong" if message["id"] == "isready" => vec!["readyok".into()],
        "info" => info_lines(message, state),
        "move" => {
            let mut mv = message["move"].as_str().unwrap_or("").to_string();
            if let Some(allowed) = state.allowed.take()
                && !allowed.contains(&mv)
            {
                // The host ruled the move out: the best one it allows.
                let next = state.best.iter().chain(&state.legal).find(|m| allowed.contains(*m));
                mv = next.cloned().unwrap_or_else(|| "(none)".into());
            }
            vec![format!("bestmove {mv}")]
        }
        "resign" => {
            state.allowed = None;
            vec!["bestmove (none)".into()]
        }
        "error" => vec![format!(
            "info string ERROR {}: {}",
            message["code"].as_str().unwrap_or("internal"),
            message["message"].as_str().unwrap_or("")
        )],
        _ => Vec::new(),
    }
}

/// The `info` lines of an `info` message.
fn info_lines(m: &Value, state: &mut State) -> Vec<String> {
    let mut lines = Vec::new();
    let mut tail = String::new();
    for (key, uci) in [("nodes", "nodes"), ("nps", "nps"), ("time_ms", "time")] {
        if let Some(v) = m[key].as_u64() {
            tail.push_str(&format!(" {uci} {v}"));
        }
    }
    let depth = m["depth"].as_u64();
    let seldepth = m["seldepth"].as_u64().map(|s| format!(" seldepth {s}")).unwrap_or_default();
    let candidates = m["candidates"].as_array().filter(|c| !c.is_empty());
    if let (Some(depth), Some(score)) = (depth, m.get("score").filter(|s| s.is_object())) {
        if let Some(candidates) = candidates {
            state.best =
                candidates.iter().filter_map(|c| c["move"].as_str().map(String::from)).collect();
        }
        match candidates.filter(|_| state.multipv > 1) {
            Some(candidates) => {
                for (i, c) in candidates.iter().take(state.multipv).enumerate() {
                    let mut pv = decisions(&c["line"]);
                    if pv.is_empty() {
                        pv = c["move"].as_str().map(|m| vec![m.to_string()]).unwrap_or_default();
                    }
                    lines.push(format!(
                        "info depth {depth}{seldepth} multipv {} {}{tail} pv {}",
                        i + 1,
                        score_text(c, state.show_wdl),
                        pv.join(" ")
                    ));
                }
            }
            None => lines.push(format!(
                "info depth {depth}{seldepth} multipv 1 {}{tail} pv {}",
                score_text(score, state.show_wdl),
                decisions(&m["line"]).join(" ")
            )),
        }
    } else if !tail.is_empty() {
        lines.push(format!("info{tail}"));
    }
    if let Some(text) = m["text"].as_str() {
        lines.push(format!("info string {text}"));
    }
    lines
}

/// What the session writes, read back as JEP messages and written out as UCI.
struct UciOutput {
    out: Arc<Mutex<Box<dyn Write + Send>>>,
    state: Arc<Mutex<State>>,
    buffer: Vec<u8>,
}

impl Write for UciOutput {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.buffer.extend_from_slice(bytes);
        while let Some(end) = self.buffer.iter().position(|&b| b == b'\n') {
            let line: Vec<u8> = self.buffer.drain(..=end).collect();
            let Ok(message) = serde_json::from_slice::<Value>(&line) else { continue };
            let lines = translate(&message, &mut lock(&self.state));
            let mut out = lock(&self.out);
            for line in lines {
                writeln!(out, "{line}")?;
            }
            out.flush()?;
        }
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        lock(&self.out).flush()
    }
}

/// The JEP option message of a `setoption` command, or the error to report.
fn set_option(line: &str, state: &mut State) -> Result<Option<Value>, String> {
    let rest = line.trim().strip_prefix("setoption").unwrap_or("").trim();
    let rest = rest.strip_prefix("name").ok_or("setoption needs a name")?.trim();
    let (name, value) = match rest.find(" value ") {
        Some(at) => (rest[..at].trim(), Some(rest[at + 7..].trim())),
        None => (rest.strip_suffix(" value").unwrap_or(rest).trim(), None),
    };
    if name.eq_ignore_ascii_case("MultiPV") {
        state.multipv = value
            .and_then(|v| v.parse().ok())
            .filter(|&n| (1..=64).contains(&n))
            .ok_or("MultiPV must be from 1 to 64")?;
        return Ok(None);
    }
    if name.eq_ignore_ascii_case("UCI_ShowWDL") {
        state.show_wdl = value == Some("true");
        return Ok(None);
    }
    let option = state
        .options
        .iter()
        .find(|o| o.uci.eq_ignore_ascii_case(name) || o.jep.eq_ignore_ascii_case(name))
        .ok_or_else(|| format!("No such option: {name}"))?;
    let text = value.unwrap_or("");
    let value = match option.spec["kind"].as_str().unwrap_or("") {
        "integer" => {
            json!(text.parse::<i64>().map_err(|_| format!("{name} needs a whole number"))?)
        }
        "number" => json!(text.parse::<f64>().map_err(|_| format!("{name} needs a number"))?),
        "boolean" => json!(text == "true"),
        "action" => Value::Null,
        _ => json!(if text == "<empty>" { "" } else { text }),
    };
    Ok(Some(json!({ "type": "option", "name": option.jep, "value": value })))
}

/// The JEP position message of a `position` command, and the position it leads to.
fn read_position(words: &[&str]) -> Result<(Value, Position, Vec<String>), String> {
    let moves_at = words.iter().position(|w| *w == "moves");
    let fen = match words.get(1) {
        Some(&"startpos") => START_FEN.to_string(),
        Some(&"fen") => words[2..moves_at.unwrap_or(words.len())].join(" "),
        _ => return Err("position needs startpos or fen".into()),
    };
    let start = position_of(&fen)?;
    let mut game = Game::new(start.clone(), Ruleset::JIEQI);
    let mut codes = Vec::new();
    for token in moves_at.map_or(&[][..], |at| &words[at + 1..]) {
        let code = code_of(token, game.position())?;
        game.play(code).map_err(|e| format!("{token}: {e}"))?;
        codes.push(code.to_string());
    }
    let view = if game.turn() == Side::Red { "red" } else { "black" };
    let legal = game.legal_moves().iter().map(ToString::to_string).collect();
    let message =
        json!({ "type": "position", "view": view, "start": start.to_string(), "moves": codes });
    Ok((message, game.position().clone(), legal))
}

/// The JEP go message of a `go` command; `None` with the answer when there is nothing to search.
fn read_go(words: &[&str], id: u64, state: &mut State) -> Result<Value, &'static str> {
    if state.position.is_none() || state.legal.is_empty() {
        return Err("bestmove (none)");
    }
    let number = |key: &str| {
        words
            .iter()
            .position(|w| *w == key)
            .and_then(|i| words.get(i + 1))
            .and_then(|v| v.parse::<i64>().ok())
    };
    let mut allowed: Vec<String> = state.legal.clone();
    if let Some(at) = words.iter().position(|w| *w == "searchmoves") {
        let only: HashSet<String> =
            words[at + 1..].iter().map(|w| w.chars().take(4).collect()).collect();
        allowed.retain(|m| only.contains(m));
    }
    let banned = std::mem::take(&mut state.banned);
    allowed.retain(|m| !banned.contains(m));
    if allowed.is_empty() {
        return Err("bestmove (none)");
    }
    let restricted = allowed.len() < state.legal.len();
    let mut go = json!({ "type": "go", "id": format!("uci{id}") });
    if words.contains(&"infinite") {
        go["infinite"] = json!(true);
    }
    let mut limits = serde_json::Map::new();
    for (key, jep) in [("movetime", "time_ms"), ("depth", "depth"), ("nodes", "nodes")] {
        if let Some(v) = number(key).filter(|&v| v > 0) {
            limits.insert(jep.into(), json!(v));
        }
    }
    if !limits.is_empty() {
        go["limits"] = Value::Object(limits);
    }
    if number("wtime").is_some() || number("btime").is_some() {
        let ms = |key: &str| number(key).unwrap_or(0).max(0);
        let mut clock = json!({
            "red_ms": ms("wtime"), "black_ms": ms("btime"), "red_inc_ms": ms("winc"), "black_inc_ms": ms("binc"),
        });
        if let Some(n) = number("movestogo").filter(|&n| n > 0) {
            clock["moves_to_go"] = json!(n);
        }
        go["clock"] = clock;
    }
    let candidates =
        if restricted { state.multipv.max(allowed.len().min(8)) } else { state.multipv };
    if candidates > 1 || restricted {
        go["candidates"] = json!(candidates);
    }
    state.best.clear();
    state.allowed = restricted.then(|| allowed.into_iter().collect());
    Ok(go)
}

/// A drawing of the position, Pikafish's `d`: the board, the FEN and the JPS.
fn diagram(position: &Position) -> Vec<String> {
    let jps = position.to_string();
    let board = jps.split(' ').next().unwrap_or("");
    let mut lines = Vec::new();
    for (i, row) in board.split('/').enumerate() {
        let mut points = Vec::new();
        for c in row.chars() {
            match c.to_digit(10) {
                Some(n) => points.extend((0..n).map(|_| ".".to_string())),
                None => points.push(dialect_letter(c).unwrap_or(c).to_string()),
            }
        }
        lines.push(format!("{} {}", 9 - i, points.join(" ")));
    }
    lines.push("  a b c d e f g h i".into());
    lines.push(format!("Fen: {}", fen(position)));
    lines.push(format!("JPS: {jps}"));
    lines
}

/// Speaks UCI for `engine` on these lines of input, until `quit` or the end of the input.
pub(crate) fn run_lines<E: Engine>(
    engine: E,
    lines: impl Iterator<Item = String>,
    output: impl Write + Send + 'static,
) -> Result<(), String> {
    let out: Arc<Mutex<Box<dyn Write + Send>>> = Arc::new(Mutex::new(Box::new(output)));
    let state = Arc::new(Mutex::new(State { multipv: 1, ..State::default() }));
    let translator = UciOutput { out: out.clone(), state: state.clone(), buffer: Vec::new() };
    let mut session = Session::new(engine, translator);
    // What the engine is and its options, for `uci` and `setoption`.
    session.handle(r#"{"type":"hello","protocol":"jep","host":{"name":"UCI"}}"#);
    let say = |text: &str| {
        let mut out = lock(&out);
        let _ = writeln!(out, "{text}");
        let _ = out.flush();
    };
    let mut searches = 0u64;
    for line in lines {
        let words: Vec<&str> = line.split_whitespace().collect();
        let Some(&command) = words.first() else { continue };
        if matches!(command, "position" | "go" | "setoption" | "ucinewgame" | "banmoves") {
            // As UCI engines do: a running search ends before these are taken.
            session.idle();
        }
        let message = match command {
            "uci" => {
                let answer = uci_answer(&lock(&state));
                for text in answer {
                    say(&text);
                }
                continue;
            }
            "isready" => json!({ "type": "ping", "id": "isready" }),
            "ucinewgame" => json!({ "type": "newgame", "rules": "jieqi" }),
            "setoption" => match set_option(&line, &mut lock(&state)) {
                Ok(Some(message)) => message,
                Ok(None) => continue,
                Err(error) => {
                    say(&format!("info string ERROR {error}"));
                    continue;
                }
            },
            "position" => match read_position(&words) {
                Ok((message, position, legal)) => {
                    let mut state = lock(&state);
                    state.position = Some(position);
                    state.legal = legal;
                    message
                }
                Err(error) => {
                    lock(&state).position = None;
                    say(&format!("info string ERROR {error}"));
                    continue;
                }
            },
            "banmoves" => {
                lock(&state).banned =
                    words[1..].iter().map(|w| w.chars().take(4).collect()).collect();
                continue;
            }
            "go" => {
                searches += 1;
                let go = read_go(&words, searches, &mut lock(&state));
                match go {
                    Ok(message) => message,
                    Err(answer) => {
                        say(answer);
                        continue;
                    }
                }
            }
            "stop" => json!({ "type": "stop" }),
            "quit" => json!({ "type": "quit" }),
            "d" => {
                let drawing = lock(&state).position.as_ref().map(diagram);
                for text in drawing.unwrap_or_else(|| vec!["info string no position".into()]) {
                    say(&text);
                }
                continue;
            }
            "ponderhit" | "debug" | "register" => continue,
            _ => {
                say(&format!("info string Unknown command: {line}"));
                continue;
            }
        };
        if !session.handle(&message.to_string()) {
            return Ok(());
        }
    }
    session.finish();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jep::{About, Control, run_with};
    use crate::search::{Candidate, Eval, Limits, Report, Root};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc::{Sender, channel};

    /// An engine that ranks the legal moves in the order they are generated, the first best.
    struct Ranked(Arc<Stopped>);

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

    impl Engine for Ranked {
        fn about(&self) -> About {
            About {
                name: "ranked".into(),
                author: "tests".into(),
                version: "1".into(),
                extra: vec![],
                rules: vec!["jieqi".into()],
                views: vec!["red".into(), "black".into(), "public".into()],
                features: vec!["candidates".into(), "line".into()],
            }
        }
        fn options(&self) -> Vec<Value> {
            vec![
                json!({ "name": "threads", "kind": "integer", "default": 1, "min": 1, "max": 8 }),
                json!({ "name": "net", "kind": "string", "default": "" }),
            ]
        }
        fn set_option(&mut self, name: &str, value: &Value) -> Result<(), String> {
            match name {
                "threads" if value.as_u64().is_some_and(|v| (1..=8).contains(&v)) => Ok(()),
                "net" if value.is_string() => Ok(()),
                _ => Err(format!("{name} cannot be {value}")),
            }
        }
        fn new_game(&mut self) {}
        fn control(&self) -> Arc<dyn Control> {
            self.0.clone()
        }
        fn search(
            &mut self,
            root: &Root,
            limits: Limits,
            report: &mut dyn FnMut(Report),
        ) -> Option<(Move, Eval)> {
            let moves =
                root.game.map_or_else(|| root.position.board().legal_moves(), Game::legal_moves);
            let best = *moves.first()?;
            let candidates = moves
                .iter()
                .take(limits.candidates)
                .enumerate()
                .map(|(i, &mv)| Candidate {
                    mv,
                    eval: Eval::ev(0.7 - 0.01 * i as f64),
                    reveals: vec![],
                    captures: vec![],
                    visits: None,
                    line: vec![mv],
                })
                .collect();
            let eval = Eval::ev(0.7);
            report(Report {
                depth: 3,
                seldepth: 5,
                nodes: 100,
                time_ms: 2,
                eval,
                line: vec![best],
                candidates,
            });
            Some((best, eval))
        }
    }

    struct Lines(Sender<String>, Vec<u8>);

    impl Write for Lines {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.1.extend_from_slice(bytes);
            while let Some(end) = self.1.iter().position(|&b| b == b'\n') {
                let line: Vec<u8> = self.1.drain(..=end).collect();
                let _ = self.0.send(String::from_utf8_lossy(&line).trim().to_string());
            }
            Ok(bytes.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    /// Everything the engine says to a UCI host that sends `input`.
    fn uci(input: &str) -> Vec<String> {
        let (sender, lines) = channel();
        run_with(Ranked(Arc::default()), input.as_bytes(), Lines(sender, Vec::new())).unwrap();
        lines.into_iter().collect()
    }

    fn bestmoves(out: &[String]) -> Vec<&str> {
        out.iter().filter_map(|l| l.strip_prefix("bestmove ")).collect()
    }

    #[test]
    fn a_host_that_says_uci_gets_uci() {
        let out = uci(
            "uci\nisready\nsetoption name Threads value 4\nsetoption name EvalFile value C:\\nets\\a.jnn\nisready\n",
        );
        assert_eq!(out[0], "id name ranked 1");
        assert_eq!(out[1], "id author tests");
        assert!(out.contains(&"option name Threads type spin default 1 min 1 max 8".to_string()));
        assert!(out.contains(&"option name EvalFile type string default <empty>".to_string()));
        assert!(out.contains(
            &"option name Move Overhead type spin default 30 min 0 max 10000".to_string()
        ));
        assert!(out.contains(&"option name MultiPV type spin default 1 min 1 max 64".to_string()));
        let ok = out.iter().position(|l| l == "uciok").unwrap();
        assert_eq!(out[ok + 1..], ["readyok", "readyok"]);
        let out =
            uci("uci\nsetoption name Threads value 99\nsetoption name Frobs value 1\nisready\n");
        assert!(out.iter().any(|l| l.starts_with("info string ERROR bad-option")));
        assert!(out.contains(&"info string ERROR No such option: Frobs".to_string()));
    }

    #[test]
    fn positions_with_reveals_and_hidden_captures_are_searched() {
        let out = uci(&format!(
            "uci\nposition fen {START_FEN} moves h2e2Cx b7b0cx h0g2R\nd\ngo depth 3\nposition startpos moves h2e2C b7b0cN\nd\ngo movetime 50\n"
        ));
        let fens: Vec<&str> = out.iter().filter_map(|l| l.strip_prefix("Fen: ")).collect();
        assert_eq!(
            fens,
            [
                "xxxxkxxxx/9/7x1/x1x1x1x1x/9/9/X1X1X1X1X/1X2C1R2/9/XcXXKXX1X b R1A2C1P5N2B2r2a2c1p5n2b2 1 2",
                "xxxxkxxxx/9/7x1/x1x1x1x1x/9/9/X1X1X1X1X/1X2C4/9/XcXXKXXXX w R2A2C1P5N1B2r2a2c1p5n2b2 0 2",
            ]
        );
        let info = out.iter().find(|l| l.starts_with("info depth 3")).unwrap();
        assert!(
            info.starts_with(&format!("info depth 3 seldepth 5 multipv 1 score cp {}", cp(0.7))),
            "{info}"
        );
        assert!(info.contains(" nodes 100 ") && info.contains(" pv "), "{info}");
        assert_eq!(bestmoves(&out).len(), 2);
    }

    #[test]
    fn searchmoves_and_banmoves_restrict_the_answer() {
        let first = bestmoves(&uci("uci\nposition startpos\ngo depth 1\n"))[0].to_string();
        let out = uci(&format!(
            "uci\nposition startpos\ngo depth 1 searchmoves h2e2 b2e2\nbanmoves {first}\ngo depth 1\n"
        ));
        let answers = bestmoves(&out);
        assert!(["h2e2", "b2e2"].contains(&answers[0]), "{answers:?}");
        assert_ne!(answers[1], first);
        let out = uci("uci\nposition startpos\ngo depth 1 searchmoves e0e5\n");
        assert_eq!(bestmoves(&out), ["(none)"]);
    }

    #[test]
    fn multipv_reports_the_best_lines() {
        let out = uci("uci\nsetoption name MultiPV value 3\nposition startpos\ngo depth 1\n");
        let lines: Vec<&String> = out.iter().filter(|l| l.starts_with("info depth")).collect();
        assert_eq!(lines.len(), 3);
        assert!(lines[2].contains(" multipv 3 "));
        assert!(lines[2].contains(&format!("score cp {}", cp(0.68))));
    }

    #[test]
    fn what_cannot_be_read_is_said_and_nothing_is_searched() {
        let out = uci(
            "uci\nposition fen nonsense\ngo depth 1\nposition startpos moves h2e2\ngo depth 1\nfrob\n",
        );
        assert_eq!(out.iter().filter(|l| l.starts_with("info string ERROR")).count(), 2);
        assert_eq!(bestmoves(&out), ["(none)", "(none)"]);
        assert!(out.contains(&"info string Unknown command: frob".to_string()));
    }

    #[test]
    fn positions_read_and_write_the_dialect() {
        let start = Position::start();
        assert_eq!(fen(&start), START_FEN);
        assert_eq!(position_of(START_FEN).unwrap(), start);
        // As AB-JChess and jqe print it: Black's pools first, or `r` for Red.
        let other = "xxxxkxxxx/9/1x5x1/x1x1x1x1x/9/9/X1X1X1X1X/1X5X1/9/XXXXKXXXX r r2a2c2p5n2b2R2A2C2P5N2B2 0 1";
        assert_eq!(position_of(other).unwrap(), start);
        let bare: Position = "R3g4/R8/9/9/9/9/9/9/9/3G5 b - - 0 1".parse::<Jps>().unwrap().position;
        assert_eq!(fen(&bare), "R3k4/R8/9/9/9/9/9/9/9/3K5 b - 0 1");
        assert_eq!(
            position_of("R3k4/R8/9/9/9/9/9/9/9/3K5 b  0 1").unwrap(),
            bare,
            "Pikafish's empty field"
        );
        assert!(position_of("R3k4/R8/9/9/9/9/9/9/9/3K5 x - 0 1").is_err());
        assert!(position_of("Q3k4/R8/9/9/9/9/9/9/9/3K5 b - 0 1").is_err());
    }

    #[test]
    fn moves_read_their_reveals_and_disclosures() {
        let start = Position::start();
        let code = |t: &str| code_of(t, &start).map(|c| c.to_string());
        assert_eq!(code("h2e2C"), Ok("h2e2=C".into()));
        assert_eq!(code("h2e2Cx"), Ok("h2e2=C".into()));
        assert_eq!(code("b2b9C"), Ok("b2b9=C:?".into()));
        assert_eq!(code("b2b9Cx"), Ok("b2b9=C:?".into()));
        assert_eq!(code("b2b9Cn"), Ok("b2b9=C:H".into()));
        assert!(code("h2e2").is_err(), "a dark piece's identity must follow");
        assert!(code("h2e2c").is_err(), "in the mover's case");
        assert!(code("b2b9CN").is_err(), "the victim's identity in its own case");
        assert!(code("h2e2CN").is_err(), "nothing was captured");
        assert!(code("h2e2CNx").is_err());
    }

    #[test]
    fn scores_are_cp_of_the_logit() {
        assert_eq!(cp(0.5), 0);
        assert_eq!(cp(1.0 / (1.0 + (-1.0f64).exp())), 430);
        assert!(cp(1.0) > 3000 && cp(0.0) < -3000);
    }

    #[test]
    fn option_names_and_lines() {
        assert_eq!(uci_name("hash_mb"), "Hash");
        assert_eq!(uci_name("net"), "EvalFile");
        assert_eq!(uci_name("policy_temperature"), "Policy Temperature");
        let o = |spec: Value| UciOption {
            uci: uci_name(spec["name"].as_str().unwrap()),
            jep: String::new(),
            spec,
        };
        let spin =
            o(json!({ "name": "threads", "kind": "integer", "default": 1, "min": 1, "max": 1024 }));
        assert_eq!(
            option_line(&spin).unwrap(),
            "option name Threads type spin default 1 min 1 max 1024"
        );
        let combo = o(
            json!({ "name": "backend", "kind": "choice", "default": "auto", "choices": ["auto", "cpu"] }),
        );
        assert_eq!(
            option_line(&combo).unwrap(),
            "option name Backend type combo default auto var auto var cpu"
        );
        let file = o(json!({ "name": "net", "kind": "string", "default": "" }));
        assert_eq!(option_line(&file).unwrap(), "option name EvalFile type string default <empty>");
    }
}
