//! The jieqizero program: the engine protocol on standard input and output, and the tools that
//! train and test it.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use jieqi_core::{Jps, View};
use jieqi_engine_kit::cli::{option, parse};
use jieqi_engine_kit::search::{Limits, Root};
use jieqi_engine_kit::{arena, jep};
use jieqizero::cache::Cache;
use jieqizero::encode::{GLOBALS, HISTORY, Inputs, MAX_EDGES, MAX_MOVES, POINTS, VALUES};
use jieqizero::net::{self, Evaluator, NetFile, Outputs};
use jieqizero::protocol::{JieqiZero, default_net};
use jieqizero::search::line::Context;
use jieqizero::search::play::{self, Stopper};
use jieqizero::search::{Search, Settings};
use jieqizero::selfplay::{Config, Driver, play_out};
use jieqizero::{bench, protocol};

const USAGE: &str = "\
usage: jieqizero [command] [options]

  (no command)        speak the engine protocol (JEP) on standard input and output
  bench [visits]      search a fixed set of positions with a stand-in network; print the
                      signature, which changes exactly when the search does
  search JPS [--visits N] [--net FILE] [--backend B] [--candidates K]
                      search one position and print what the search finds
  selfplay --out FILE [--net FILE] [--games N] [--concurrent N] [--threads N] [--full N]
           [--fast N] [--seed S] [--backend B]
                      play games against itself and write training records
  match --net-a FILE --net-b FILE [--games N] [--concurrent N] [--visits N] [--leaves N]
        [--seed S]
                      play paired games between two networks and print the result as JSON;
                      each game searches --leaves simulations at once (8)
  arena --a CMD --b CMD [--net-a FILE] [--limits-a nodes=800] [--limits-b depth=2]
        [--options-a batch=64] [--games N] [--threads N] [--seed S] ...
                      play paired games between two engine-protocol programs (\"self\" is
                      this one) and print the result as JSON
  net info FILE       print what a network file says about itself
  eval --net FILE --in FILE --out FILE [--backend B] [--repeat N]
                      evaluate a batch of inputs written by the trainer, for verification;
                      with --repeat, also time N more evaluations of it

The network is taken from --net, else from the file named by the environment variable
JIEQI_NET, else from the file jieqizero.jzn next to the program, else the uniform evaluator
is used. --backend is auto (DirectML where there is one), directml or cpu.";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        None => jep::run(JieqiZero::new(default_net(), "auto")),
        Some("bench") => bench_command(&args[1..]),
        Some("search") => search_command(&args[1..]),
        Some("selfplay") => selfplay_command(&args[1..]),
        Some("match") => match_command(&args[1..]),
        Some("arena") => {
            arena::command(&args[1..], |path| NetFile::read(Path::new(path)).map(|_| ()))
        }
        Some("net") => net_command(&args[1..]),
        Some("eval") => eval_command(&args[1..]),
        Some("help" | "--help" | "-h") => {
            println!("{USAGE}");
            Ok(())
        }
        Some(other) => Err(format!("unknown command \"{other}\"\n\n{USAGE}")),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("jieqizero: {message}");
            ExitCode::FAILURE
        }
    }
}

/// The network a command runs: `--net`, else the default one, else none.
fn net_of(args: &[String], name: &str) -> Option<PathBuf> {
    option(args, name).map(PathBuf::from).or_else(default_net)
}

fn evaluator(args: &[String], name: &str) -> Result<std::sync::Arc<dyn Evaluator>, String> {
    let backend = option(args, "--backend").unwrap_or("auto");
    net::load(net_of(args, name).as_deref(), backend)
}

fn bench_command(args: &[String]) -> Result<(), String> {
    let visits: u64 =
        args.first().map_or(Ok(2000), |v| v.parse().map_err(|_| "visits must be a number"))?;
    let (signature, total, ms) = bench::run(visits, |line| println!("{line}"));
    println!("simulations {total}, {} per second", total * 1000 / ms.max(1));
    println!("signature {signature}");
    Ok(())
}

fn search_command(args: &[String]) -> Result<(), String> {
    let text = args.first().ok_or("search needs a position (JPS)")?;
    let jps: Jps = text.parse().map_err(|e| format!("{e}"))?;
    let evaluator = evaluator(args, "--net")?;
    let visits: u64 = parse(args, "--visits", 2000)?;
    let candidates: usize = parse(args, "--candidates", 3)?;
    let view = if jps.layout.is_some() { View::Arbiter } else { View::Public };
    let root = Root {
        view,
        position: &jps.position,
        layout: jps.layout.as_ref(),
        stretch: &[],
        game: None,
    };
    let rules = jieqi_core::Ruleset::JIEQI;
    evaluator.prepare(0);
    let mut search = Search::new(Context::new(&root, rules), Settings::play(), evaluator.history());
    let limits = Limits { nodes: Some(visits), candidates, ..Limits::default() };
    let cache = Cache::with_mb(256);
    let found = play::run(
        &mut search,
        evaluator.as_ref(),
        &cache,
        &limits,
        0,
        &Stopper::default(),
        &mut |report| {
            println!(
                "visits {} depth {} time {} ms ev {:.4} line {}",
                report.nodes,
                report.depth,
                report.time_ms,
                report.eval.ev,
                report.line.iter().map(ToString::to_string).collect::<Vec<_>>().join(" ")
            );
            for c in &report.candidates {
                let reveals: Vec<String> = c
                    .reveals
                    .iter()
                    .map(|r| format!("{}:{:.3}", r.identity.letter(), r.eval.ev))
                    .collect();
                println!(
                    "  {} ev {:.4} visits {} {}",
                    c.mv,
                    c.eval.ev,
                    c.visits.unwrap_or(0),
                    reveals.join(" ")
                );
            }
        },
    )?;
    match found {
        Some((mv, eval)) => println!("best {mv} ev {:.4}", eval.ev),
        None => println!("no legal move"),
    }
    Ok(())
}

fn config_of(args: &[String]) -> Result<Config, String> {
    let defaults = Config::default();
    Ok(Config {
        games: parse(args, "--games", 1000)?,
        concurrent: parse(args, "--concurrent", defaults.concurrent)?,
        threads: parse(args, "--threads", defaults.threads)?,
        full_visits: parse(args, "--full", defaults.full_visits)?,
        fast_visits: parse(args, "--fast", defaults.fast_visits)?,
        seed: parse(args, "--seed", defaults.seed)?,
        leaves: parse(args, "--leaves", defaults.leaves)?,
        ..defaults
    })
}

fn summary(driver: &Driver, seconds: f64) -> serde_json::Value {
    let s = &driver.stats;
    serde_json::json!({
        "games": s.games,
        "positions": s.moves,
        "results": s.results,
        "adjudicated": s.adjudicated,
        "resigned": s.resigned,
        "resign_checks": s.resign_checks,
        "evaluated": s.evaluated,
        "seconds": seconds,
    })
}

fn selfplay_command(args: &[String]) -> Result<(), String> {
    let out = option(args, "--out").ok_or("selfplay needs --out FILE")?;
    let evaluator = evaluator(args, "--net")?;
    let config = config_of(args)?;
    let id = u32::from_str_radix(&evaluator.name().0, 16).unwrap_or(0);
    let history = evaluator.history();
    let mut driver = Driver::new(config, [id, id], [history, history]);
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(out)
        .map_err(|e| format!("{out}: {e}"))?;
    let start = Instant::now();
    play_out(&mut driver, [evaluator.as_ref(), evaluator.as_ref()], |bytes| {
        file.write_all(bytes).map_err(|e| e.to_string())
    })?;
    println!("{}", summary(&driver, start.elapsed().as_secs_f64()));
    Ok(())
}

fn match_command(args: &[String]) -> Result<(), String> {
    let a = evaluator(args, "--net-a")?;
    let b = evaluator(args, "--net-b")?;
    let visits: u32 = parse(args, "--visits", 400)?;
    let mut config = Config {
        full_visits: visits,
        fast_visits: visits,
        full_share: 1.0,
        noise_moves: 0,
        matched: true,
        leaves: parse(args, "--leaves", 8)?,
        harvest_visits: 0,
        ..config_of(args)?
    };
    config.games += config.games % 2;
    let ids = [a.name().0, b.name().0].map(|id| u32::from_str_radix(&id, 16).unwrap_or(0));
    let mut driver = Driver::new(config, ids, [a.history(), b.history()]);
    let start = Instant::now();
    play_out(&mut driver, [a.as_ref(), b.as_ref()], |_| Ok(()))?;
    let names = [option(args, "--net-a").unwrap_or("a"), option(args, "--net-b").unwrap_or("b")];
    println!("{}", driver.result.summary(names[0], names[1], start.elapsed().as_secs_f64()));
    Ok(())
}

fn net_command(args: &[String]) -> Result<(), String> {
    match (args.first().map(String::as_str), args.get(1)) {
        (Some("info"), Some(path)) => {
            let file = NetFile::read(Path::new(path))?;
            println!("id {}", file.id());
            println!("description {}", file.description);
            println!("config {}", file.config);
            println!("model {} bytes", file.model.len());
            Ok(())
        }
        _ => Err("usage: jieqizero net info FILE".into()),
    }
}

/// Reads `n` values of a fixed size from the start of `bytes`.
fn take<'a>(bytes: &mut &'a [u8], n: usize) -> Result<&'a [u8], String> {
    if bytes.len() < n {
        return Err("the input file is too short".into());
    }
    let (head, tail) = bytes.split_at(n);
    *bytes = tail;
    Ok(head)
}

fn eval_command(args: &[String]) -> Result<(), String> {
    let evaluator = evaluator(args, "--net")?;
    let input = option(args, "--in").ok_or("eval needs --in FILE")?;
    let output = option(args, "--out").ok_or("eval needs --out FILE")?;
    let bytes = std::fs::read(input).map_err(|e| format!("{input}: {e}"))?;
    let mut rest = bytes.as_slice();
    let n = u32::from_le_bytes(take(&mut rest, 4)?.try_into().expect("4 bytes")) as usize;
    let mut inputs = Inputs::new(n);
    inputs.len = n;
    inputs.cur.copy_from_slice(take(&mut rest, n * POINTS)?);
    inputs.hist.copy_from_slice(take(&mut rest, n * POINTS * HISTORY)?);
    inputs.feat.copy_from_slice(take(&mut rest, n * POINTS * 2)?);
    let floats = |bytes: &[u8]| -> Vec<f32> {
        bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect()
    };
    inputs.glob = floats(take(&mut rest, n * GLOBALS * 4)?);
    inputs.mix = floats(take(&mut rest, n * 12 * 4)?);
    let edges = take(&mut rest, n * MAX_EDGES * 4)?;
    inputs.edges = edges.as_chunks::<4>().0.iter().map(|&c| i32::from_le_bytes(c)).collect();
    inputs.mfrom.copy_from_slice(take(&mut rest, n * MAX_MOVES)?);
    inputs.mto.copy_from_slice(take(&mut rest, n * MAX_MOVES)?);
    let counts = take(&mut rest, n * 4)?;
    inputs.counts = counts.as_chunks::<2>().0.iter().map(|&c| u16::from_le_bytes(c)).collect();
    let mut outputs = Outputs::new(n);
    let start = Instant::now();
    evaluator.evaluate(&inputs, &mut outputs)?;
    let ms = start.elapsed().as_millis();
    // Timing: the same batch again, once the first evaluation has prepared what it needs.
    let repeat: u32 = parse(args, "--repeat", 0)?;
    let mut repeated_ms = 0.0;
    if repeat > 0 {
        let start = Instant::now();
        for _ in 0..repeat {
            evaluator.evaluate(&inputs, &mut outputs)?;
        }
        repeated_ms = start.elapsed().as_secs_f64() * 1000.0 / f64::from(repeat);
    }
    let mut out = Vec::with_capacity(n * (MAX_MOVES * (VALUES + 1) + 4) * 4);
    for v in
        outputs.policy.iter().chain(&outputs.values).chain(&outputs.wdl).chain(&outputs.moves_left)
    {
        out.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(output, out).map_err(|e| format!("{output}: {e}"))?;
    let mut report = serde_json::json!({ "positions": n, "ms": ms, "net": evaluator.name().0 });
    if repeat > 0 {
        report["repeated_ms"] = serde_json::json!(repeated_ms);
        report["positions_per_second"] = serde_json::json!(n as f64 * 1000.0 / repeated_ms);
    }
    println!("{report}");
    let _ = protocol::NAME;
    Ok(())
}
