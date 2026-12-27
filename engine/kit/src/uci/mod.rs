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
//! it. The engine searches from the view of the side to move. Scores are given as `cp`, 430 times
//! the logit of the expected score, as jqe and AB-JChess count them, so that the bridge of this
//! repository (bridge/uci.js) reads back the expected score the engine reported; a proven result
//! is a `mate`.
//!
//! `searchmoves`, and `banmoves` as Pikafish's hosts send it before `go`, leave the search only some
//! of the moves to choose from.

mod dialect;

use std::io::Write;
use std::sync::{Arc, Mutex};

use jieqi_core::{Game, Move, Piece, Position, Ruleset};
use serde_json::{Map, Value, json};

use crate::jep::{Engine, MAX_CANDIDATES, Session};
use crate::threads::lock;
use dialect::{cp, fen, letter, read_fen, read_move};

/// What a search answers when there is no move to choose.
const NO_MOVE: &str = "bestmove (none)";

/// The host, to which the session's messages go as UCI lines.
struct Host {
    output: Box<dyn Write + Send>,
    /// How many lines of a search it wants to see.
    multipv: usize,
}

impl Host {
    fn say(&mut self, line: &str) {
        let _ = writeln!(self.output, "{line}");
        let _ = self.output.flush();
    }

    /// Passes a message of the session on.
    fn tell(&mut self, message: &Value) {
        let text = |name: &str| message[name].as_str().unwrap_or_default();
        match text("type") {
            // The only ping is the one of `isready`.
            "pong" => self.say("readyok"),
            "info" => self.info(message),
            "move" => self.say(&format!("bestmove {}", text("move"))),
            "resign" => self.say(NO_MOVE),
            "error" => {
                self.say(&format!("info string ERROR {}: {}", text("code"), text("message")));
            }
            _ => {}
        }
    }

    fn info(&mut self, message: &Value) {
        let mut effort = String::new();
        for (name, uci) in [("nodes", "nodes"), ("nps", "nps"), ("time_ms", "time")] {
            effort += &format!(" {uci} {}", message[name]);
        }
        if message["score"].is_null() {
            // Between iterations: how far the search has got.
            return self.say(&format!("info{effort}"));
        }
        let candidates = message["candidates"].as_array().filter(|_| self.multipv > 1);
        let lines: Vec<(&Value, &Value)> = match candidates {
            Some(best) => best.iter().take(self.multipv).map(|c| (c, &c["line"])).collect(),
            None => vec![(&message["score"], &message["line"])],
        };
        for (i, (score, line)) in lines.into_iter().enumerate() {
            let score = match score["kill"].as_i64() {
                Some(kill) => format!("mate {kill}"),
                None => format!("cp {}", cp(score["ev"].as_f64().unwrap_or(0.5))),
            };
            let codes = line.as_array().into_iter().flatten().filter_map(Value::as_str);
            let pv: Vec<&str> = codes.map(|code| &code[..4]).collect();
            self.say(&format!(
                "info depth {} seldepth {} multipv {} score {score}{effort} pv {}",
                message["depth"],
                message["seldepth"],
                i + 1,
                pv.join(" ")
            ));
        }
        if let Some(text) = message["text"].as_str() {
            self.say(&format!("info string {text}"));
        }
    }
}

/// An option of the engine as UCI names it, and as hello describes it.
struct UciOption {
    name: String,
    spec: Value,
}

impl UciOption {
    fn new(spec: &Value) -> UciOption {
        let words = |name: &str| {
            let word = |word: &str| word[..1].to_ascii_uppercase() + &word[1..];
            name.split('_').filter(|w| !w.is_empty()).map(word).collect::<Vec<_>>().join(" ")
        };
        let name = match spec["name"].as_str().unwrap_or_default() {
            "threads" => "Threads".into(),
            "hash_mb" => "Hash".into(),
            "net" => "EvalFile".into(),
            "move_overhead_ms" => "Move Overhead".into(),
            other => words(other),
        };
        UciOption { name, spec: spec.clone() }
    }

    /// The `option` line that offers it.
    fn line(&self) -> String {
        let spec = &self.spec;
        let default = shown(&spec["default"]);
        let kind = match spec["kind"].as_str().unwrap_or_default() {
            "integer" => format!("spin default {default} min {} max {}", spec["min"], spec["max"]),
            "boolean" => format!("check default {default}"),
            "choice" => {
                let choices = spec["choices"].as_array().into_iter().flatten();
                let choices: String =
                    choices.map(|choice| format!(" var {}", shown(choice))).collect();
                format!("combo default {default}{choices}")
            }
            "action" => "button".into(),
            // Text, and numbers that are not whole, which UCI has no kind for.
            _ => format!("string default {default}"),
        };
        format!("option name {} type {kind}", self.name)
    }

    /// The value that `text` gives it, as the session takes it.
    fn read(&self, text: &str) -> Result<Value, String> {
        Ok(match self.spec["kind"].as_str().unwrap_or_default() {
            "integer" => {
                json!(
                    text.parse::<i64>()
                        .map_err(|_| format!("{} needs a whole number", self.name))?
                )
            }
            "number" => {
                json!(text.parse::<f64>().map_err(|_| format!("{} needs a number", self.name))?)
            }
            "boolean" => json!(text == "true"),
            "action" => Value::Null,
            _ => json!(if text == "<empty>" { "" } else { text }),
        })
    }
}

/// An option's value as UCI writes it.
fn shown(value: &Value) -> String {
    match value.as_str() {
        Some("") => "<empty>".into(),
        Some(text) => text.into(),
        None => value.to_string(),
    }
}

/// A session with a host that speaks UCI.
struct Uci<E> {
    session: Session<E>,
    host: Arc<Mutex<Host>>,
    /// The engine's hello.
    hello: Value,
    options: Vec<UciOption>,
    /// The game of the last `position`, if it could be read.
    game: Option<Game>,
    /// The moves the next `go` may not answer with.
    banned: Vec<Move>,
}

impl<E: Engine> Uci<E> {
    fn new(engine: E, output: impl Write + Send + 'static) -> Uci<E> {
        let host = Arc::new(Mutex::new(Host { output: Box::new(output), multipv: 1 }));
        let session = Session::new(engine, {
            let host = host.clone();
            move |message| lock(&host).tell(message)
        });
        let hello = session.hello();
        let options = hello["options"].as_array().into_iter().flatten().map(UciOption::new);
        Uci { options: options.collect(), session, host, hello, game: None, banned: Vec::new() }
    }

    fn say(&self, line: &str) {
        lock(&self.host).say(line);
    }

    /// Handles a command; `false` once the session should end.
    fn handle(&mut self, line: &str) -> bool {
        match self.message(line) {
            Ok(Some(message)) => self.session.handle(&message),
            Ok(None) => true,
            Err(error) => {
                self.say(&format!("info string ERROR {error}"));
                true
            }
        }
    }

    /// The message that a command means for the session, if any.
    fn message(&mut self, line: &str) -> Result<Option<Value>, String> {
        let words: Vec<&str> = line.split_whitespace().collect();
        let (command, rest) = (words[0], &words[1..]);
        if matches!(command, "position" | "go" | "setoption" | "ucinewgame" | "banmoves") {
            // As UCI engines do: a running search ends before these are taken.
            self.session.wait();
        }
        match command {
            "uci" => self.introduce(),
            "isready" => return Ok(Some(json!({ "type": "ping" }))),
            "ucinewgame" => return Ok(Some(json!({ "type": "newgame" }))),
            "setoption" => return self.set_option(line),
            "position" => return self.position(rest).map(Some),
            "banmoves" => self.banned = moves(rest),
            "go" => return Ok(self.go(rest)),
            "stop" | "quit" => return Ok(Some(json!({ "type": command }))),
            "d" => self.draw(),
            "ponderhit" | "debug" | "register" => {}
            _ => self.say(&format!("info string Unknown command: {line}")),
        }
        Ok(None)
    }

    /// Answers `uci`: who the engine is, and its options.
    fn introduce(&self) {
        let engine = &self.hello["engine"];
        let member = |name: &str| engine[name].as_str().unwrap_or_default();
        self.say(&format!("id name {} {}", member("name"), member("version")));
        self.say(&format!("id author {}", member("author")));
        for option in &self.options {
            self.say(&option.line());
        }
        self.say(&format!("option name MultiPV type spin default 1 min 1 max {MAX_CANDIDATES}"));
        self.say("uciok");
    }

    /// `setoption name NAME value VALUE`, either of which may hold spaces.
    fn set_option(&mut self, line: &str) -> Result<Option<Value>, String> {
        let text = line.trim_start_matches("setoption").trim_start();
        let text = text.strip_prefix("name ").ok_or("setoption needs a name")?;
        let (name, value) = match text.split_once(" value ") {
            Some((name, value)) => (name.trim(), value.trim()),
            None => (text.strip_suffix(" value").unwrap_or(text).trim(), ""),
        };
        if name.eq_ignore_ascii_case("MultiPV") {
            let count = value.parse().ok().filter(|n| (1..=MAX_CANDIDATES).contains(n));
            lock(&self.host).multipv =
                count.ok_or_else(|| format!("MultiPV must be from 1 to {MAX_CANDIDATES}"))?;
            return Ok(None);
        }
        let is_named = |option: &&UciOption| {
            let jep = option.spec["name"].as_str().unwrap_or_default();
            name.eq_ignore_ascii_case(&option.name) || name.eq_ignore_ascii_case(jep)
        };
        let option = self.options.iter().find(is_named);
        let option = option.ok_or_else(|| format!("No such option: {name}"))?;
        let value = option.read(value)?;
        Ok(Some(json!({ "type": "option", "name": option.spec["name"], "value": value })))
    }

    /// `position startpos` or `position fen FEN`, either with `moves MOVE...`.
    fn position(&mut self, words: &[&str]) -> Result<Value, String> {
        self.game = None;
        let (start, played) = match words.iter().position(|&word| word == "moves") {
            Some(at) => (&words[..at], &words[at + 1..]),
            None => (words, &[][..]),
        };
        let start = match start {
            ["startpos", ..] => Position::start(),
            ["fen", fen @ ..] => read_fen(&fen.join(" "))?,
            _ => return Err("position needs startpos or fen".into()),
        };
        let mut game = Game::new(start, Ruleset::JIEQI);
        for token in played {
            let code = read_move(token, game.position())?;
            game.play(code).map_err(|e| format!("{token}: {e}"))?;
        }
        let moves: Vec<String> = game.moves().iter().map(|mv| mv.code.to_string()).collect();
        let message = json!({ "type": "position", "view": game.turn().name(),
            "start": game.start().to_string(), "moves": moves });
        self.game = Some(game);
        Ok(message)
    }

    /// `go` with its limits; nothing for the session if there is no move to choose.
    fn go(&mut self, words: &[&str]) -> Option<Value> {
        let after =
            |name: &str| words.iter().position(|&word| word == name).map(|at| &words[at + 1..]);
        let legal = self.game.as_ref().map(|game| game.legal_moves().to_vec()).unwrap_or_default();
        let banned = std::mem::take(&mut self.banned);
        let searched = after("searchmoves").map(moves);
        let mut only = legal.clone();
        only.retain(|mv| {
            !banned.contains(mv) && searched.as_ref().is_none_or(|moves| moves.contains(mv))
        });
        if only.is_empty() {
            self.say(NO_MOVE);
            return None;
        }
        self.session.only = if only.len() < legal.len() { only } else { Vec::new() };

        let number = |name: &str| after(name)?.first()?.parse::<i64>().ok();
        let positive = |name: &str| number(name).filter(|&n| n > 0);
        let mut go = json!({ "type": "go" });
        if words.contains(&"infinite") {
            go["infinite"] = json!(true);
        }
        let limits: Map<String, Value> =
            [("time_ms", "movetime"), ("depth", "depth"), ("nodes", "nodes")]
                .into_iter()
                .filter_map(|(name, uci)| Some((name.to_string(), json!(positive(uci)?))))
                .collect();
        go["limits"] = Value::Object(limits);
        if number("wtime").is_some() || number("btime").is_some() {
            let ms = |name| positive(name).unwrap_or(0);
            go["clock"] = json!({ "red_ms": ms("wtime"), "black_ms": ms("btime"),
                "red_inc_ms": ms("winc"), "black_inc_ms": ms("binc"),
                "moves_to_go": positive("movestogo") });
        }
        let multipv = lock(&self.host).multipv;
        if multipv > 1 {
            go["candidates"] = json!(multipv);
        }
        Some(go)
    }

    /// Draws the position, as Pikafish's `d` does: the board, the FEN and the JPS.
    fn draw(&self) {
        let Some(game) = &self.game else { return self.say("info string no position") };
        let position = game.position();
        for (i, row) in position.board().to_string().split('/').enumerate() {
            let mut points = String::new();
            for c in row.chars() {
                match c.to_digit(10) {
                    Some(empty) => points += &" .".repeat(empty as usize),
                    None => points.extend([' ', Piece::from_letter(c).map_or(c, letter)]),
                }
            }
            self.say(&format!("{}{points}", 9 - i));
        }
        self.say("  a b c d e f g h i");
        self.say(&format!("Fen: {}", fen(position)));
        self.say(&format!("JPS: {position}"));
    }
}

/// The moves among these words, whatever may follow their four letters and digits.
fn moves(words: &[&str]) -> Vec<Move> {
    words.iter().filter_map(|word| Move::parse(word.get(..4)?)).collect()
}

/// Speaks UCI for `engine` on these lines of input, none of them empty, until `quit` or the end of
/// the input.
pub(crate) fn run(
    engine: impl Engine,
    lines: impl Iterator<Item = String>,
    output: impl Write + Send + 'static,
) {
    let mut uci = Uci::new(engine, output);
    for line in lines {
        if !uci.handle(&line) {
            return;
        }
    }
    uci.session.finish();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{BEST, talk};

    /// What the engine answers to a host that says `uci` and then `input`.
    fn uci(input: &str) -> Vec<String> {
        talk(format!("uci\n{input}"))
    }

    /// What follows `start` in every line that starts with it.
    fn after<'a>(lines: &'a [String], start: &str) -> Vec<&'a str> {
        lines.iter().filter_map(|line| line.strip_prefix(start)).collect()
    }

    #[test]
    fn a_host_that_says_uci_gets_uci() {
        let out = uci("isready\nsetoption name Threads value 4\n\
            setoption name EvalFile value C:\\my nets\\a.jnn\nsetoption name net value\nisready\n");
        assert_eq!(
            out,
            [
                "id name ranked 1",
                "id author tests",
                "option name Threads type spin default 1 min 1 max 8",
                "option name EvalFile type string default <empty>",
                "option name Move Overhead type spin default 30 min 0 max 10000",
                "option name MultiPV type spin default 1 min 1 max 64",
                "uciok",
                "readyok",
                "readyok",
            ]
        );
        let out = uci("setoption name Threads value 99\nsetoption name Threads value many\n\
            setoption name Frobs value 1\nsetoption name MultiPV value 0\nsetoption\n");
        assert_eq!(
            after(&out, "info string ERROR "),
            [
                "bad-option: threads cannot be 99",
                "Threads needs a whole number",
                "No such option: Frobs",
                "MultiPV must be from 1 to 64",
                "setoption needs a name",
            ]
        );
    }

    #[test]
    fn positions_with_reveals_and_hidden_captures_are_searched() {
        let start = "xxxxkxxxx/9/1x5x1/x1x1x1x1x/9/9/X1X1X1X1X/1X5X1/9/XXXXKXXXX w \
            R2A2C2P5N2B2r2a2c2p5n2b2 0 1";
        let out = uci(&format!(
            "position fen {start} moves h2e2Cx b7b0cx h0g2R\nd\ngo depth 3\n\
             position startpos moves h2e2C b7b0cN\nd\ngo movetime 50\n"
        ));
        assert_eq!(
            after(&out, "Fen: "),
            [
                "xxxxkxxxx/9/7x1/x1x1x1x1x/9/9/X1X1X1X1X/1X2C1R2/9/XcXXKXX1X b \
             R1A2C1P5N2B2r2a2c1p5n2b2 1 2",
                "xxxxkxxxx/9/7x1/x1x1x1x1x/9/9/X1X1X1X1X/1X2C4/9/XcXXKXXXX w \
             R2A2C1P5N1B2r2a2c1p5n2b2 0 2",
            ]
        );
        assert!(out.contains(&"0 X c X X K X X . X".to_string()), "{out:?}");
        let info = after(&out, "info depth 3 ")[0];
        let [score, line] = ["seldepth 5 multipv 1 score cp ", " nodes 100 nps 100000 time 0 pv "];
        assert!(info.starts_with(&format!("{score}{}{line}", cp(BEST))), "{info}");
        assert_eq!(after(&out, "bestmove ").len(), 2);
    }

    #[test]
    fn searchmoves_and_banmoves_restrict_the_choice() {
        let first = uci("position startpos\ngo depth 1\n");
        let [first] = after(&first, "bestmove ")[..] else { panic!("{first:?}") };
        let out = uci(&format!(
            "position startpos\ngo searchmoves h2e2 b2e2 depth 1\n\
             banmoves {first}\ngo depth 1\ngo depth 1\ngo depth 1 searchmoves e0e5\n"
        ));
        let answers = after(&out, "bestmove ");
        assert!(["h2e2", "b2e2"].contains(&answers[0]), "{answers:?}");
        assert_ne!(answers[1], first);
        // A ban holds for one search.
        assert_eq!(answers[2..], [first, "(none)"]);
        // The lines shown begin with moves it may choose, too.
        let lines = after(&out, "info depth 3 ");
        for (line, best) in lines.iter().zip(answers) {
            assert!(line.contains(&format!(" pv {best}")), "{line}");
        }
    }

    #[test]
    fn multipv_reports_the_best_lines() {
        let out = uci("setoption name MultiPV value 3\nposition startpos\ngo depth 1\n");
        let lines = after(&out, "info depth 3 seldepth 5 multipv ");
        assert_eq!(lines.len(), 3);
        assert!(lines[2].starts_with(&format!("3 score cp {}", cp(BEST - 0.02))), "{lines:?}");
    }

    #[test]
    fn what_cannot_be_read_is_said_and_nothing_is_searched() {
        let out = uci("position fen nonsense\ngo depth 1\n\
            position startpos moves h2e2\ngo depth 1\nd\nfrob the board\n");
        assert_eq!(after(&out, "info string ERROR ").len(), 2);
        assert_eq!(after(&out, "bestmove "), ["(none)", "(none)"]);
        assert_eq!(
            after(&out, "info string "),
            [
                after(&out, "info string ")[0],
                after(&out, "info string ")[1],
                "no position",
                "Unknown command: frob the board",
            ]
        );
    }

    #[test]
    fn options_are_offered_as_uci_writes_them() {
        for (spec, line) in [
            (
                json!({ "name": "policy_temperature", "kind": "number", "default": 1.5 }),
                "option name Policy Temperature type string default 1.5",
            ),
            (
                json!({ "name": "backend", "kind": "choice", "default": "auto",
                    "choices": ["auto", "cpu"] }),
                "option name Backend type combo default auto var auto var cpu",
            ),
            (
                json!({ "name": "ponder", "kind": "boolean", "default": false }),
                "option name Ponder type check default false",
            ),
            (json!({ "name": "clear", "kind": "action" }), "option name Clear type button"),
        ] {
            assert_eq!(UciOption::new(&spec).line(), line);
        }
    }
}
