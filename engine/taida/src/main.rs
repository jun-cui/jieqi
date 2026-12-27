//! The taida program: the engine protocol on standard input and output, and the tools
//! that train and test it.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use jieqi_engine_kit::cli::{option, parse, parse_optional};
use jieqi_engine_kit::{NETWORK_ENV, arena, jep};
use taida::games::{matches, selfplay, tune};
use taida::nnue::Network;
use taida::protocol::{NETWORK_FILE, Taida};
use taida::search::{Params, bench};
use taida::vary;

const USAGE: &str = "\
usage: taida [command] [options]

  (no command)        speak the engine protocol (JEP) on standard input and output
  bench [depth]       search a fixed set of positions and report the speed
  search JPS [--depth N] [--nodes N] [--net FILE] [--threads N] [--params LIST]
                      search one position and print what the search finds
  selfplay --out FILE [--net FILE] [--games N] [--threads N] [--nodes N] [--samples N] ...
                      play games against itself and write training records, also of N positions
                      from inside the search of each move
  match --net-a FILE --net-b FILE [--games N] [--threads N] [--nodes N] [--seed S]
        [--from FILE,... --from-dark N] ...
                      play paired games between two networks, from the beginning or from
                      positions of recorded games, and print the result as JSON
  arena --a CMD --b CMD [--net-a FILE] [--limits-a nodes=5000] [--limits-b depth=2]
        [--options-a threads=1,hash_mb=16] [--games N] [--threads N] [--seed S] ...
                      play paired games between two engine-protocol programs (\"self\" is
                      this one) and print the result as JSON
  tune --net FILE --tune \"name=start:min:max:c_end,...\" [--iterations N] [--nodes N]
        [--from FILE,... --from-dark N] ...
                      tune search parameters by self-play (SPSA) and print the result
  vary --from FILE,... --out FOLDER [--times N] [--threads N] [--seed S]
                      make new positions from recorded ones by random changes, N for each, to be
                      judged by a teacher
  params              print the search parameters and their values
  net zero --out FILE write a network whose weights are all zero
  net info FILE       print what a network file says about itself

The network is taken from --net, else from the file named by the environment variable
JIEQI_NET, else from the file taida.jnn next to the program, else the zero network is used.";

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some((command, args)) = args.split_first() else {
        jep::run(Taida::new(default_net()));
        return ExitCode::SUCCESS;
    };
    let result = match command.as_str() {
        "bench" => bench(args),
        "search" => search(args),
        "selfplay" => selfplay::command(args),
        "match" => matches::command(args),
        "arena" => arena::command(args, |path| Network::open(path).map(drop)),
        "tune" => tune::command(args),
        "vary" => vary::command(args),
        "params" => {
            for (name, value) in Params::default().values() {
                println!("{name}={value}");
            }
            Ok(())
        }
        "net" => net(args),
        "help" | "--help" | "-h" => {
            println!("{USAGE}");
            Ok(())
        }
        other => Err(format!("unknown command \"{other}\"\n\n{USAGE}")),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("taida: {message}");
            ExitCode::FAILURE
        }
    }
}

/// The network that `JIEQI_NET` names, else the one next to the program, else the zero network.
fn default_net() -> Arc<Network> {
    let named = env::var(NETWORK_ENV).ok();
    let named = named.map(|path| (format!("{NETWORK_ENV} {path}"), PathBuf::from(path)));
    let beside = env::current_exe().ok().map(|program| program.with_file_name(NETWORK_FILE));
    let beside = beside.filter(|path| path.exists());
    let beside = beside.map(|path| (path.display().to_string(), path));
    for (name, path) in [named, beside].into_iter().flatten() {
        match Network::load(path) {
            Ok(net) => return Arc::new(net),
            // The GUI reads this line to say why a network did not load.
            Err(error) => eprintln!("taida: {name}: {error}"),
        }
    }
    Arc::new(Network::zero())
}

/// The network that `--net` names, else the one the engine plays with.
fn net_or_default(args: &[String]) -> Result<Arc<Network>, String> {
    option(args, "--net").map_or_else(|| Ok(default_net()), Network::open)
}

fn bench(args: &[String]) -> Result<(), String> {
    let depth = match args.first() {
        Some(depth) if !depth.starts_with("--") => {
            depth.parse().map_err(|_| format!("bench: cannot read the depth \"{depth}\""))?
        }
        _ => 9,
    };
    let (nodes, ms) = bench::run(net_or_default(args)?, depth, |line| eprintln!("{line}"));
    println!("{nodes} nodes {} nps", nodes * 1000 / ms.max(1));
    Ok(())
}

fn search(args: &[String]) -> Result<(), String> {
    let jps = args.first().ok_or("search needs a position")?;
    let depth = parse_optional(args, "--depth")?;
    let nodes = parse_optional(args, "--nodes")?;
    let threads = parse(args, "--threads", 1)?;
    let params = Params::parse(option(args, "--params").unwrap_or(""))?;
    bench::search_position(net_or_default(args)?, jps, depth, nodes, threads, params)
}

fn net(args: &[String]) -> Result<(), String> {
    match args.first().map(String::as_str) {
        Some("zero") => {
            let out = option(args, "--out").ok_or("net zero needs --out FILE")?;
            fs::write(out, Network::zero().to_bytes()).map_err(|e| format!("{out}: {e}"))
        }
        Some("info") => {
            let net = Network::open(args.get(1).ok_or("net info needs a file")?)?;
            println!("{} {}", net.id(), net.description());
            Ok(())
        }
        _ => Err("net needs a subcommand: zero or info".to_string()),
    }
}
