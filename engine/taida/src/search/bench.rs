//! A fixed set of searches to measure speed, and a tool to search one position.

use std::sync::Arc;
use std::time::Instant;

use jieqi_core::{Game, Jps, MoveCode, Position, Ruleset, View, seeded_layout};

use jieqi_engine_kit::search::{Limits, Root};

use super::{Iteration, Params, Pool};
use crate::nnue::Network;
use crate::score::{kill_moves, rounded_ev};

/// Positions from a few games of random moves on seeded layouts, as the side to move knows
/// them, with the moves since the last capture or reveal.
pub fn positions() -> Vec<Game> {
    let mut games = Vec::new();
    for g in 0..4 {
        let start = Position::start();
        let layout = seeded_layout(&start, &format!("bench-{g}")).expect("a seed");
        let mut arbiter =
            Game::with_layout(start.clone(), layout, Ruleset::JIEQI).expect("a layout");
        let mut state = 0x2545_F491_4F6C_DD1Du64 ^ g;
        for ply in 0..90 {
            if [0, 6, 14, 24, 40, 60, 89].contains(&ply) {
                let view = View::of(arbiter.turn());
                let mut game = Game::new(start.clone(), Ruleset::JIEQI);
                for code in arbiter.codes_for(view) {
                    game.play(code).expect("a legal move");
                }
                if game.result().is_none() {
                    games.push(game);
                }
            }
            let moves = arbiter.legal_moves();
            if moves.is_empty() {
                break;
            }
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let mv = moves[(state % moves.len() as u64) as usize];
            arbiter.play(MoveCode::decision(mv)).expect("a legal move");
        }
    }
    games
}

/// Searches every bench position to `depth` on one thread and returns the nodes and the time
/// in milliseconds.
pub fn run(net: Arc<Network>, depth: i32, mut log: impl FnMut(String)) -> (u64, u64) {
    let mut engine = Pool::new(net, 1, 64);
    let mut total = 0;
    let start = Instant::now();
    for (i, game) in positions().iter().enumerate() {
        engine.clear();
        let root = Root {
            view: View::of(game.turn()),
            position: game.position(),
            layout: None,
            stretch: game.stretch(),
            game: Some(game),
        };
        let limits = Limits { depth: Some(depth), ..Limits::default() };
        engine.reset_stop();
        let found = engine.search(&root, limits, &mut |_, _, _| {});
        total += found.nodes;
        if let Some(it) = found.iteration {
            let best = &it.moves[0];
            log(format!(
                "{i:2} {:>9} nodes {:>6} ms  {} {:.3}  {}",
                found.nodes,
                found.time_ms,
                best.mv,
                rounded_ev(best.score),
                game.position()
            ));
        }
    }
    (total, start.elapsed().as_millis() as u64)
}

/// Searches one position, printing each iteration.
pub fn search_position(
    net: Arc<Network>,
    jps: &str,
    depth: Option<i32>,
    nodes: Option<u64>,
    threads: usize,
    params: Params,
) -> Result<(), String> {
    let jps: Jps = jps.parse().map_err(|e| format!("{e}"))?;
    let mut engine = Pool::new(net, threads, 256);
    engine.set_params(params);
    let root = Root {
        view: if jps.layout.is_some() { View::Arbiter } else { View::Public },
        position: &jps.position,
        layout: jps.layout.as_ref(),
        stretch: &[],
        game: None,
    };
    // Without either limit, twelve iterations.
    let limits = Limits {
        depth: depth.or_else(|| nodes.is_none().then_some(12)),
        nodes,
        ..Limits::default()
    };
    let mut print = |it: &Iteration, nodes: u64, ms: u64| {
        let best = &it.moves[0];
        let line: Vec<String> = best.pv.iter().map(ToString::to_string).collect();
        let kill = kill_moves(best.score).map(|k| format!(" kill {k}")).unwrap_or_default();
        println!(
            "depth {:2} seldepth {:3} nodes {:>10} time {:>6} nps {:>8} ev {:.4} ({}){kill} {}",
            it.depth,
            it.seldepth,
            nodes,
            ms,
            nodes * 1000 / ms.max(1),
            rounded_ev(best.score),
            best.score,
            line.join(" ")
        );
    };
    engine.reset_stop();
    let found = engine.search(&root, limits, &mut print);
    match found.iteration {
        Some(it) => println!("best {}", it.moves[0].mv),
        None => println!("no legal move"),
    }
    Ok(())
}
