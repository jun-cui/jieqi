//! A match between any two programs that speak the engine protocol, with this program as the
//! host and arbiter: for measuring an engine against a fixed outside opponent. Every engine's
//! program offers it as its `arena` command ([`command`]).
//!
//! Each game runs on fresh processes, on a seeded layout that both colors play once. Each engine
//! is sent only its own view: the outcome codes of its own captures carry the disclosure, the
//! opponent's carry `:?`. An engine that fails to answer, answers with an illegal move or exits
//! loses the game by forfeit.

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, Instant};

use jieqi_core::{MoveCode, Outcome, Position, Side, View};
use serde_json::{Map, Value, json};

use crate::NETWORK_ENV;
use crate::cli::{option, parse};
use crate::table::{MatchResult, Table};
use crate::threads::run_jobs;

/// How to start one engine and what to tell it.
#[derive(Debug)]
struct EngineSpec {
    /// A name for reports.
    name: String,
    program: String,
    args: Vec<String>,
    /// Its network, which it is told through [`NETWORK_ENV`].
    net: Option<String>,
    /// Options to set after `hello`.
    options: Vec<(String, Value)>,
    /// The `limits` member of every `go`.
    limits: Value,
}

/// A match between engine A and engine B.
struct Arena {
    engines: [EngineSpec; 2],
    /// Layouts, each played twice with the colors reversed.
    pairs: u64,
    /// Games played at once.
    threads: usize,
    /// Layouts come from this seed and the pair's number.
    seed: String,
    /// Games longer than this are draws.
    max_plies: u32,
    /// An engine that takes longer over a move forfeits.
    timeout: Duration,
}

/// An engine that runs, and the messages it has sent.
struct Process {
    child: Child,
    stdin: ChildStdin,
    messages: Receiver<Value>,
}

impl Process {
    /// Starts an engine and sets its options.
    fn start(spec: &EngineSpec) -> Result<Process, String> {
        let mut command = Command::new(&spec.program);
        command.args(&spec.args);
        command.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null());
        if let Some(net) = &spec.net {
            command.env(NETWORK_ENV, net);
        }
        let mut child = command.spawn().map_err(|e| format!("{}: {e}", spec.program))?;
        let stdin = child.stdin.take().expect("a pipe");
        let stdout = child.stdout.take().expect("a pipe");
        let (sender, messages) = channel();
        std::thread::spawn(move || {
            BufReader::new(stdout)
                .lines()
                .map_while(Result::ok)
                .filter_map(|line| serde_json::from_str(&line).ok())
                .try_for_each(|message| sender.send(message))
        });
        let mut process = Process { child, stdin, messages };
        let host = json!({ "name": "jieqi-engine-kit arena" });
        process.send(&json!({ "type": "hello", "protocol": "jep", "host": host }));
        process
            .expect(Duration::from_secs(30), |message| message["type"] == "hello")
            .ok_or_else(|| format!("{} did not say hello", spec.name))?;
        for (name, value) in &spec.options {
            process.send(&json!({ "type": "option", "name": name, "value": value }));
        }
        Ok(process)
    }

    /// Sends a message. An engine that no longer reads is found out when it does not answer.
    fn send(&mut self, message: &Value) {
        let _ = writeln!(self.stdin, "{message}");
        let _ = self.stdin.flush();
    }

    /// The next message for which `test` holds, unless it takes longer than `timeout`.
    fn expect(&self, timeout: Duration, test: impl Fn(&Value) -> bool) -> Option<Value> {
        let deadline = Instant::now() + timeout;
        loop {
            let left = deadline.checked_duration_since(Instant::now())?;
            let message = self.messages.recv_timeout(left).ok()?;
            if test(&message) {
                return Some(message);
            }
        }
    }
}

impl Drop for Process {
    fn drop(&mut self) {
        self.send(&json!({ "type": "quit" }));
        let deadline = Instant::now() + Duration::from_millis(500);
        while Instant::now() < deadline {
            if let Ok(Some(_)) = self.child.try_wait() {
                return;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Arena {
    /// Plays every layout twice, A as Red and as Black, and returns the result from A's side.
    fn run(&self) -> Result<MatchResult, String> {
        // Fail early if an engine cannot start at all.
        for spec in &self.engines {
            Process::start(spec)?;
        }
        let pairs = run_jobs(
            self.pairs,
            self.threads,
            |_| (),
            |(), pair| {
                let seed = format!("{}-{pair}", self.seed);
                let [a, b] = &self.engines;
                Ok::<_, String>([self.play([a, b], &seed)?, self.play([b, a], &seed)?])
            },
        )?;
        let mut result = MatchResult::default();
        pairs.into_iter().for_each(|outcomes| result.add_pair(outcomes));
        Ok(result)
    }

    /// Plays one game, Red's engine first; an error if one of them could not even start.
    fn play(&self, specs: [&EngineSpec; 2], seed: &str) -> Result<Outcome, String> {
        let mut engines = [Process::start(specs[0])?, Process::start(specs[1])?];
        let start = Position::start().to_string();
        for (side, engine) in Side::ALL.into_iter().zip(&mut engines) {
            let side = side.name();
            engine.send(&json!({ "type": "newgame", "rules": "jieqi", "side": side }));
            engine.send(&json!({ "type": "position", "view": side, "start": start, "moves": [] }));
        }
        let mut table = Table::seeded(seed);
        for ply in 0..self.max_plies {
            if table.arbiter.result().is_some() {
                break;
            }
            let us = table.arbiter.turn();
            let engine = &mut engines[us.index()];
            let id = format!("m{ply}");
            engine.send(&json!({ "type": "go", "id": id, "limits": specs[us.index()].limits }));
            let answer = engine.expect(self.timeout, |message| {
                (message["type"] == "move" || message["type"] == "resign") && message["id"] == id
            });
            let chosen = answer
                .and_then(|message| message["move"].as_str()?.parse::<MoveCode>().ok())
                .filter(|code| table.arbiter.legal_moves().contains(&code.mv));
            let Some(code) = chosen else {
                // Resigning, an illegal move (one the repetition rules forbid among them), silence
                // or a crash all lose.
                return Ok(Outcome::win(us.opponent()));
            };
            let played = table.play(code.mv);
            for (side, engine) in Side::ALL.into_iter().zip(&mut engines) {
                let code = played.code_for(View::of(side), table.arbiter.rules());
                engine.send(&json!({ "type": "play", "move": code.to_string() }));
            }
        }
        Ok(table.outcome())
    }
}

/// The `arena` command: plays paired games between `--a CMD` and `--b CMD` and prints the result
/// as JSON. `self` stands for this program. `--net-a FILE` gives A its network (through
/// [`NETWORK_ENV`]); `check_net` reads it first as this engine would, since the engine is told
/// through its environment and its errors go nowhere, and a wrong path would quietly measure
/// another network.
pub fn command(
    args: &[String],
    check_net: impl Fn(&str) -> Result<(), String>,
) -> Result<(), String> {
    let spec = |side: &str| -> Result<EngineSpec, String> {
        let own = |name: &str| option(args, &format!("--{name}-{side}"));
        let command = option(args, &format!("--{side}"))
            .ok_or_else(|| format!("arena needs --{side} CMD"))?;
        let mut words = split_command(command).into_iter();
        let mut program = words.next().ok_or_else(|| format!("--{side} names no program"))?;
        if program == "self" {
            let own = std::env::current_exe().map_err(|e| e.to_string())?;
            program = own.to_string_lossy().into_owned();
        }
        let net = own("net");
        if let Some(net) = net {
            check_net(net)?;
        }
        let options = own("options").unwrap_or_default().split(',');
        let options = options.filter_map(|pair| {
            let (name, value) = pair.split_once('=')?;
            Some((name.to_string(), option_value(value)))
        });
        Ok(EngineSpec {
            name: own("name").unwrap_or(command).to_string(),
            program,
            args: words.collect(),
            net: net.map(String::from),
            options: options.collect(),
            limits: parse_limits(own("limits").unwrap_or("nodes=5000"))?,
        })
    };
    let arena = Arena {
        engines: [spec("a")?, spec("b")?],
        pairs: parse(args, "--games", 100u64)?.div_ceil(2),
        threads: parse(args, "--threads", 4)?,
        seed: option(args, "--seed").unwrap_or("arena").to_string(),
        max_plies: parse(args, "--max-plies", 600)?,
        timeout: Duration::from_millis(parse(args, "--timeout-ms", 60_000)?),
    };
    let start = Instant::now();
    let result = arena.run()?;
    let [a, b] = &arena.engines;
    println!("{}", result.summary(&a.name, &b.name, start.elapsed().as_secs_f64()));
    Ok(())
}

/// An option's value as a command line gives it: a whole number, a number, true or false, or else
/// text.
fn option_value(text: &str) -> Value {
    if let Ok(n) = text.parse::<i64>() {
        json!(n)
    } else if let Ok(x) = text.parse::<f64>() {
        json!(x)
    } else if let Ok(b) = text.parse::<bool>() {
        json!(b)
    } else {
        json!(text)
    }
}

/// Splits a command line into words, honoring double quotes.
fn split_command(text: &str) -> Vec<String> {
    let mut words = Vec::new();
    // `None` between words.
    let mut word: Option<String> = None;
    let mut quoted = false;
    for c in text.chars() {
        match c {
            '"' => {
                quoted = !quoted;
                word.get_or_insert_default();
            }
            c if c.is_whitespace() && !quoted => words.extend(word.take()),
            c => word.get_or_insert_default().push(c),
        }
    }
    words.extend(word);
    words
}

/// Reads `nodes=5000`, `depth=2` or `time=100`, or several of them, into the `limits` of a `go`.
fn parse_limits(text: &str) -> Result<Value, String> {
    let mut limits = Map::new();
    for part in text.split(',').filter(|part| !part.is_empty()) {
        let bad = || format!("bad limit \"{part}\"");
        let (name, value) = part.split_once('=').ok_or_else(bad)?;
        let name = match name {
            "nodes" | "depth" | "time_ms" => name,
            "time" => "time_ms",
            other => return Err(format!("unknown limit \"{other}\"")),
        };
        limits.insert(name.to_string(), json!(value.parse::<u64>().map_err(|_| bad())?));
    }
    Ok(Value::Object(limits))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn option_values_keep_their_kind() {
        assert_eq!(option_value("64"), json!(64));
        assert_eq!(option_value("1.36"), json!(1.36));
        assert_eq!(option_value("true"), json!(true));
        assert_eq!(option_value("auto"), json!("auto"));
    }

    #[test]
    fn commands_split_like_a_shell() {
        for (command, words) in [
            (r#"node "my dir/baseline.js"  --x"#, &["node", "my dir/baseline.js", "--x"][..]),
            ("engine", &["engine"]),
            (r#" engine --name "" "#, &["engine", "--name", ""]),
            (r#"C:\my" "engine.exe"#, &[r"C:\my engine.exe"]),
            ("", &[]),
        ] {
            assert_eq!(split_command(command), words, "{command}");
        }
    }

    #[test]
    fn limits_are_read() {
        assert_eq!(parse_limits("nodes=5000,depth=3"), Ok(json!({ "nodes": 5000, "depth": 3 })));
        assert_eq!(parse_limits("time=100"), Ok(json!({ "time_ms": 100 })));
        for bad in ["speed=3", "nodes", "nodes=many"] {
            assert!(parse_limits(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_program_that_cannot_start_ends_the_match() {
        let args = ["--a", "no such program", "--b", "self"].map(String::from);
        let error = command(&args, |_| Ok(())).unwrap_err();
        assert!(error.starts_with("no: "), "{error}");
        assert!(command(&args[..2], |_| Ok(())).unwrap_err().contains("--b"));
    }
}
