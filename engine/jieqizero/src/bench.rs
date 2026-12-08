//! The bench: fixed searches of fixed positions, with a deterministic stand-in for the network,
//! on one thread. The same signature means the same search, simulation for simulation; the
//! training loop marks a new search on its charts when the signature changes.

use std::time::Instant;

use jieqi_core::{Game, Position, Ruleset, View, seeded_layout};
use jieqi_engine_kit::search::{Limits, Root};

use crate::cache::Cache;
use crate::net::stub::Hashed;
use crate::search::line::Context;
use crate::search::play::{self, Stopper};
use crate::search::tree::Tree;
use crate::search::{Search, Settings};

/// Positions from a few games with seeded layouts and moves, each as its side to move knows it.
pub fn positions() -> Vec<Game> {
    let mut games = Vec::new();
    for g in 0..4u64 {
        let start = Position::start();
        let layout = seeded_layout(&start, &format!("bench-{g}")).expect("a seed");
        let mut arbiter =
            Game::with_layout(start.clone(), layout, Ruleset::JIEQI).expect("a layout");
        let mut state = 0x9E37_79B9_7F4A_7C15u64 ^ g;
        for ply in 0..90 {
            if [0, 7, 15, 26, 41, 62, 89].contains(&ply) {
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
            if moves.is_empty() || arbiter.result().is_some() {
                break;
            }
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let mv = moves[(state % moves.len() as u64) as usize];
            arbiter.play(jieqi_core::MoveCode::decision(mv)).expect("a legal move");
        }
    }
    games
}

/// Searches every bench position with `visits` simulations; returns the signature, the
/// simulations and the milliseconds taken.
pub fn run(visits: u64, mut log: impl FnMut(String)) -> (u64, u64, u64) {
    let start = Instant::now();
    let mut signature = 0u64;
    let mut total = 0u64;
    for (i, game) in positions().iter().enumerate() {
        let root = Root {
            view: View::of(game.turn()),
            position: game.position(),
            layout: None,
            stretch: game.stretch(),
            game: Some(game),
        };
        // Without the proof search, whose thread would make the simulations depend on timing.
        let settings = Settings { proof_budget: 0, ..Settings::play() };
        let mut search = Search::new(Context::new(&root, game.rules()), settings, 3);
        let limits = Limits { nodes: Some(visits), infinite: false, ..Limits::default() };
        let cache = Cache::new(1 << 16);
        let found =
            play::run(&mut search, &Hashed, &cache, &limits, 16, &Stopper::default(), &mut |_| {})
                .expect("the stand-in network never fails");
        let n = u64::from(search.tree.node(Tree::ROOT).n);
        total += n;
        let edges = search.tree.edges(Tree::ROOT).len();
        let mut mix = n ^ (search.tree.nodes.len() as u64) << 20;
        for e in 0..edges {
            mix = mix.wrapping_mul(0x100_0000_01B3) ^ u64::from(search.edge_visits(e));
        }
        signature = signature.wrapping_mul(31).wrapping_add(mix % 1_000_000_007);
        let best = found.map(|(mv, eval)| format!("{mv} {:.4}", eval.ev)).unwrap_or_default();
        log(format!("position {:2}: {n:7} simulations, best {best}", i + 1));
    }
    (signature % 1_000_000_007, total, start.elapsed().as_millis() as u64)
}
