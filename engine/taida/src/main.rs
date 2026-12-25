//! The taida program: the engine protocol on standard input and output, and the tools
//! that train and test it.

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use jieqi_engine_kit::cli::{option, parse, parse_optional};
use jieqi_engine_kit::{NETWORK_ENV, arena, jep};
use taida::nnue::Network;
use taida::protocol::{NETWORK_FILE, Taida};
use taida::selfplay;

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
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        None => jep::run(Taida::new(default_net())),
        Some("bench") => bench(&args[1..]),
        Some("search") => search(&args[1..]),
        Some("selfplay") => selfplay::selfplay_command(&args[1..]),
        Some("match") => selfplay::match_command(&args[1..]),
        Some("arena") => arena::command(&args[1..], |path| {
            Network::load(path).map(|_| ()).map_err(|e| e.to_string())
        }),
        Some("net") => net_command(&args[1..]),
        Some("tune") => taida::tune::tune_command(&args[1..]),
        Some("vary") => taida::vary::vary_command(&args[1..]),
        Some("params") => {
            for (name, value) in taida::search::Params::default().values() {
                println!("{name}={value}");
            }
            Ok(())
        }
        Some("help" | "--help" | "-h") => {
            println!("{USAGE}");
            Ok(())
        }
        Some(other) => Err(format!("unknown command \"{other}\"\n\n{USAGE}")),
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
    if let Ok(path) = std::env::var(NETWORK_ENV) {
        match Network::load(&path) {
            Ok(net) => return Arc::new(net),
            // The GUI reads this line to say why a network did not load.
            Err(error) => eprintln!("taida: {NETWORK_ENV} {path}: {error}"),
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let path = dir.join(NETWORK_FILE);
        if path.exists() {
            match Network::load(&path) {
                Ok(net) => return Arc::new(net),
                Err(error) => eprintln!("taida: {}: {error}", path.display()),
            }
        }
    }
    Arc::new(Network::zero())
}

fn load_net(args: &[String]) -> Result<Arc<Network>, String> {
    match option(args, "--net") {
        Some(path) => Network::load(path).map(Arc::new).map_err(|e| format!("{path}: {e}")),
        None => Ok(default_net()),
    }
}

fn bench(args: &[String]) -> Result<(), String> {
    let depth: i32 = args.first().and_then(|d| d.parse().ok()).unwrap_or(9);
    let net = load_net(args)?;
    let (nodes, ms) = taida::search::bench::run(net, depth, |line| eprintln!("{line}"));
    println!("{nodes} nodes {} nps", nodes * 1000 / ms.max(1));
    Ok(())
}

fn search(args: &[String]) -> Result<(), String> {
    let jps = args.first().ok_or("search needs a position")?;
    let net = load_net(args)?;
    let depth = parse_optional(args, "--depth")?;
    let nodes = parse_optional(args, "--nodes")?;
    let threads = parse(args, "--threads", 1)?;
    let params = taida::search::Params::parse(option(args, "--params").unwrap_or(""))?;
    taida::search::bench::search_position(net, jps, depth, nodes, threads, params)
}

fn net_command(args: &[String]) -> Result<(), String> {
    match args.first().map(String::as_str) {
        Some("zero") => {
            let out = PathBuf::from(option(args, "--out").ok_or("net zero needs --out FILE")?);
            std::fs::write(&out, Network::zero().to_bytes()).map_err(|e| e.to_string())?;
            Ok(())
        }
        Some("info") => {
            let path = args.get(1).ok_or("net info needs a file")?;
            let net = Network::load(path).map_err(|e| format!("{path}: {e}"))?;
            println!("{} {}", net.id(), net.description());
            Ok(())
        }
        _ => Err("net needs a subcommand: zero or info".to_string()),
    }
}
