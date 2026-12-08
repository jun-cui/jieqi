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
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, Instant};

use jieqi_core::{MoveCode, Outcome, Position, Side, View};
use serde_json::{Value, json};

use crate::cli::{option, parse};
use crate::rng::Rng;
use crate::table::{MatchResult, Table};
use crate::{NETWORK_ENV, lock};

/// How to start one engine and what to tell it.
#[derive(Clone, Debug)]
pub struct EngineSpec {
    /// A name for reports.
    pub name: String,
    /// The program and its arguments.
    pub command: Vec<String>,
    /// Extra environment variables.
    pub env: Vec<(String, String)>,
    /// Options to set after `hello`.
    pub options: Vec<(String, Value)>,
    /// The `limits` member of every `go`.
    pub limits: Value,
}

struct Process {
    child: Child,
    stdin: ChildStdin,
    lines: Receiver<Value>,
}

impl Process {
    fn start(spec: &EngineSpec) -> Result<Process, String> {
        let (program, args) = spec.command.split_first().ok_or("an empty engine command")?;
        let mut command = Command::new(program);
        command.args(args).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null());
        for (k, v) in &spec.env {
            command.env(k, v);
        }
        let mut child = command.spawn().map_err(|e| format!("{program}: {e}"))?;
        let stdin = child.stdin.take().ok_or("no stdin")?;
        let stdout = child.stdout.take().ok_or("no stdout")?;
        let (sender, lines) = channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let Ok(line) = line else { break };
                if let Ok(value) = serde_json::from_str::<Value>(&line)
                    && sender.send(value).is_err()
                {
                    break;
                }
            }
        });
        Ok(Process { child, stdin, lines })
    }

    fn send(&mut self, message: &Value) -> bool {
        writeln!(self.stdin, "{message}").is_ok() && self.stdin.flush().is_ok()
    }

    fn expect(&self, test: impl Fn(&Value) -> bool, timeout: Duration) -> Option<Value> {
        let deadline = Instant::now() + timeout;
        loop {
            let left = deadline.checked_duration_since(Instant::now())?;
            let message = self.lines.recv_timeout(left).ok()?;
            if test(&message) {
                return Some(message);
            }
        }
    }
}

impl Drop for Process {
    fn drop(&mut self) {
        let _ = self.send(&json!({"type": "quit"}));
        let deadline = Instant::now() + Duration::from_millis(500);
        while Instant::now() < deadline {
            if let Ok(Some(_)) = self.child.try_wait() {
                return;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let _ = self.child.kill();
    }
}

/// Plays one game; returns the outcome, or an error if an engine could not even start.
fn play(
    red: &EngineSpec,
    black: &EngineSpec,
    seed: &str,
    max_plies: u32,
    move_timeout: Duration,
) -> Result<Outcome, String> {
    let specs = [red, black];
    let start = Position::start().to_string();
    let mut engines = Vec::new();
    for (side, spec) in Side::ALL.into_iter().zip(specs) {
        let mut p = Process::start(spec)?;
        p.send(
            &json!({"type": "hello", "protocol": "jep", "host": {"name": "jieqi-engine-kit arena"}}),
        );
        p.expect(|m| m["type"] == "hello", Duration::from_secs(30))
            .ok_or_else(|| format!("{} did not say hello", spec.name))?;
        for (name, value) in &spec.options {
            p.send(&json!({"type": "option", "name": name, "value": value}));
        }
        p.send(&json!({"type": "newgame", "rules": "jieqi", "side": side.name()}));
        p.send(&json!({"type": "position", "view": side.name(), "start": start, "moves": []}));
        engines.push(p);
    }
    let mut rng = Rng::new(0);
    let mut table = Table::new(&mut rng, Some(seed));
    let mut ply = 0u32;
    while table.arbiter.result().is_none() && ply < max_plies {
        let us = table.arbiter.turn();
        let i = us.index();
        let id = format!("m{ply}");
        engines[i].send(&json!({"type": "go", "id": id, "limits": specs[i].limits}));
        let answer = engines[i].expect(
            |m| (m["type"] == "move" || m["type"] == "resign") && m["id"] == id.as_str(),
            move_timeout,
        );
        let decision = answer
            .as_ref()
            .filter(|m| m["type"] == "move")
            .and_then(|m| m["move"].as_str())
            .and_then(|text| text.parse::<MoveCode>().ok())
            .filter(|code| table.arbiter.legal_moves().contains(&code.mv));
        let Some(code) = decision else {
            // Resigning, an illegal move (one the repetition rules forbid among them), silence
            // or a crash all lose.
            return Ok(Outcome::win(us.opponent()));
        };
        table.play(code.mv);
        let played = *table.arbiter.moves().last().expect("a move");
        for side in Side::ALL {
            let code = played.code_for(View::of(side), table.arbiter.rules());
            engines[side.index()].send(&json!({"type": "play", "move": code.to_string()}));
        }
        ply += 1;
    }
    Ok(table.outcome())
}

/// Plays `pairs` layouts twice each, A as Red and as Black, on `threads` games at a time, and
/// returns the result from A's side.
pub fn run(
    a: &EngineSpec,
    b: &EngineSpec,
    pairs: u64,
    threads: usize,
    seed: &str,
    max_plies: u32,
    move_timeout: Duration,
) -> Result<MatchResult, String> {
    // Fail early if an engine cannot start at all.
    for spec in [a, b] {
        let mut p = Process::start(spec)?;
        p.send(&json!({"type": "hello", "protocol": "jep"}));
        p.expect(|m| m["type"] == "hello", Duration::from_secs(30))
            .ok_or_else(|| format!("{} did not say hello", spec.name))?;
    }
    let next = AtomicU64::new(0);
    let result = Mutex::new(MatchResult::default());
    let failure = Mutex::new(None);
    std::thread::scope(|scope| {
        for _ in 0..threads.max(1) {
            scope.spawn(|| {
                loop {
                    let pair = next.fetch_add(1, Ordering::Relaxed);
                    if pair >= pairs {
                        break;
                    }
                    let layout = format!("{seed}-{pair}");
                    let mut outcomes = [Outcome::Draw; 2];
                    for (a_side, outcome) in Side::ALL.into_iter().zip(&mut outcomes) {
                        let (red, black) = if a_side == Side::Red { (a, b) } else { (b, a) };
                        match play(red, black, &layout, max_plies, move_timeout) {
                            Ok(played) => *outcome = played,
                            Err(error) => {
                                *lock(&failure) = Some(error);
                                return;
                            }
                        }
                    }
                    lock(&result).add_pair(outcomes);
                }
            });
        }
    });
    match failure.into_inner().unwrap_or_else(|e| e.into_inner()) {
        Some(error) => Err(error),
        None => Ok(result.into_inner().unwrap_or_else(|e| e.into_inner())),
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
        let command = option(args, &format!("--{side}"))
            .ok_or_else(|| format!("arena needs --{side} CMD"))?;
        let mut words = split_command(command);
        if words.first().map(String::as_str) == Some("self") {
            let exe = std::env::current_exe().map_err(|e| e.to_string())?;
            words[0] = exe.to_string_lossy().into_owned();
        }
        let mut env = Vec::new();
        if let Some(net) = option(args, &format!("--net-{side}")) {
            check_net(net).map_err(|e| format!("{net}: {e}"))?;
            env.push((NETWORK_ENV.to_string(), net.to_string()));
        }
        let mut options = Vec::new();
        for pair in option(args, &format!("--options-{side}")).unwrap_or("").split(',') {
            if let Some((name, value)) = pair.split_once('=') {
                options.push((name.to_string(), option_value(value)));
            }
        }
        let limits =
            parse_limits(option(args, &format!("--limits-{side}")).unwrap_or("nodes=5000"))?;
        let name = option(args, &format!("--name-{side}")).unwrap_or(command).to_string();
        Ok(EngineSpec { name, command: words, env, options, limits })
    };
    let (a, b) = (spec("a")?, spec("b")?);
    let games: u64 = parse(args, "--games", 100)?;
    let threads: usize = parse(args, "--threads", 4)?;
    let max_plies: u32 = parse(args, "--max-plies", 600)?;
    let timeout = Duration::from_millis(parse(args, "--timeout-ms", 60_000)?);
    let seed = option(args, "--seed").unwrap_or("arena");
    let start = Instant::now();
    let result = run(&a, &b, games.div_ceil(2), threads, seed, max_plies, timeout)?;
    println!("{}", result.summary(&a.name, &b.name, start.elapsed().as_secs_f64()));
    Ok(())
}

/// An option's value as a command line gives it: a whole number, a number, true or false, or else
/// text.
fn option_value(text: &str) -> Value {
    if let Ok(n) = text.parse::<i64>() {
        Value::from(n)
    } else if let Ok(x) = text.parse::<f64>() {
        Value::from(x)
    } else if let Ok(b) = text.parse::<bool>() {
        Value::from(b)
    } else {
        Value::from(text)
    }
}

/// Splits a command line into words, honoring double quotes.
pub fn split_command(text: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut word = String::new();
    let mut quoted = false;
    let mut any = false;
    for c in text.chars() {
        match c {
            '"' => {
                quoted = !quoted;
                any = true;
            }
            c if c.is_whitespace() && !quoted => {
                if any || !word.is_empty() {
                    words.push(std::mem::take(&mut word));
                }
                any = false;
            }
            c => word.push(c),
        }
    }
    if any || !word.is_empty() {
        words.push(word);
    }
    words
}

/// Reads `nodes=5000`, `depth=2` or `time=100` into the `limits` of a `go`.
pub fn parse_limits(text: &str) -> Result<Value, String> {
    let mut limits = serde_json::Map::new();
    for part in text.split(',').filter(|p| !p.is_empty()) {
        let (key, value) = part.split_once('=').ok_or_else(|| format!("bad limit \"{part}\""))?;
        let value: u64 = value.parse().map_err(|_| format!("bad limit \"{part}\""))?;
        let key = match key {
            "nodes" => "nodes",
            "depth" => "depth",
            "time" | "time_ms" => "time_ms",
            other => return Err(format!("unknown limit \"{other}\"")),
        };
        limits.insert(key.to_string(), json!(value));
    }
    Ok(Value::Object(limits))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn option_values_keep_their_kind() {
        assert_eq!(option_value("64"), Value::from(64));
        assert_eq!(option_value("1.36"), Value::from(1.36));
        assert_eq!(option_value("true"), Value::from(true));
        assert_eq!(option_value("auto"), Value::from("auto"));
    }

    #[test]
    fn commands_split_like_a_shell() {
        assert_eq!(
            split_command(r#"node "my dir/baseline.js" --x"#),
            ["node", "my dir/baseline.js", "--x"]
        );
        assert_eq!(split_command("engine"), ["engine"]);
        assert_eq!(parse_limits("nodes=5000,depth=3").unwrap(), json!({"nodes": 5000, "depth": 3}));
        assert!(parse_limits("speed=3").is_err());
    }
}
