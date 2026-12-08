//! The speed of the board.
//!
//! ```text
//! cargo bench
//! ```
//!
//! The positions are the starting position and some from seeded random games, from a board full
//! of dark pieces to an open endgame. Every figure is the best of several runs.

use std::hint::black_box;
use std::time::Instant;

use jieqi_core::*;

const RUNS: usize = 7;
const ROUNDS: usize = 1 << 20;

struct Case {
    name: String,
    position: Position,
    layout: Layout,
}

/// The starting position, unshuffled, and positions after a number of random moves.
fn cases() -> Vec<Case> {
    let start = Position::start();
    let mut cases = vec![Case {
        name: "start".to_string(),
        position: start.clone(),
        layout: Layout::unshuffled(),
    }];
    let mut words = SeedStream::new("speed").expect("a seed");
    for length in [12, 30, 60, 100] {
        loop {
            let layout = draw_layout(&start, &mut words);
            let mut game = Game::with_layout(start.clone(), layout.clone(), Ruleset::JIEQI)
                .expect("a layout of the start");
            while game.result().is_none() && game.moves().len() < length {
                let mut moves = game.legal_moves();
                // Sorted, so that the order of generation makes no difference.
                moves.sort_by_key(|mv| mv.bits());
                let mv = moves[words.next_word() as usize % moves.len()];
                game.play(mv.into()).expect("a legal move");
            }
            if game.result().is_none() {
                let (name, position) = (format!("after {length} moves"), game.position().clone());
                cases.push(Case { name, position, layout });
                break;
            }
        }
    }
    cases
}

/// The fastest of several timings of `f`, in seconds, and what it returns.
fn best<T>(mut f: impl FnMut() -> T) -> (f64, T) {
    let mut run = || {
        let start = Instant::now();
        let value = black_box(f());
        (start.elapsed().as_secs_f64(), value)
    };
    let first = run();
    (1..RUNS).fold(first, |best, _| {
        let (time, value) = run();
        (best.0.min(time), value)
    })
}

fn table(title: &str, cases: &[Case], depth: u32, count: impl Fn(&Case, u32) -> u64) {
    println!("{title}");
    println!("{:<16} {:>5} {:>12} {:>8} {:>8}", "position", "depth", "count", "ms", "M/s");
    let (mut total_time, mut total_count) = (0.0, 0);
    let row = |name: &str, depth: &str, count: u64, time: f64| {
        let rate = count as f64 / time / 1e6;
        println!("{name:<16} {depth:>5} {count:>12} {:>8.1} {rate:>8.1}", time * 1e3);
    };
    for case in cases {
        let (time, count) = best(|| count(case, depth));
        row(&case.name, &depth.to_string(), count, time);
        total_time += time;
        total_count += count;
    }
    row("total", "", total_count, total_time);
    println!();
}

/// A tree count in which the last move is made as well.
fn every_move_made(board: &mut Board, layout: &Layout, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let mut moves = MoveList::new();
    board.generate(Moves::All, &mut moves);
    let mut count = 0;
    for &mv in &moves {
        let undo = board.make_move(mv, layout.identity(mv.from()));
        count += every_move_made(board, layout, depth - 1);
        board.unmake_move(undo);
    }
    count
}

/// The time of one operation in nanoseconds.
fn nanoseconds(mut operation: impl FnMut(usize)) -> f64 {
    let (time, ()) = best(|| (0..ROUNDS).for_each(&mut operation));
    time * 1e9 / ROUNDS as f64
}

fn single_operations(cases: &[Case]) {
    println!("single operations, ns");
    println!(
        "{:<16} {:>5} {:>9} {:>6} {:>5} {:>12} {:>6} {:>9}",
        "position", "moves", "generate", "count", "any", "make+unmake", "jiang", "is_legal"
    );
    for Case { name, position, layout } in cases {
        let board = position.board();
        let moves = board.legal_moves();
        let mut list = MoveList::new();
        let generate = nanoseconds(|_| {
            list.clear();
            black_box(board).generate(Moves::All, &mut list);
            black_box(&list);
        });
        let count = nanoseconds(|_| {
            black_box(black_box(board).count_legal_moves());
        });
        let any = nanoseconds(|_| {
            black_box(black_box(board).has_legal_move());
        });
        let mut board = board.clone();
        let make = nanoseconds(|i| {
            let mv = black_box(moves[i % moves.len()]);
            let undo = black_box(&mut board).make_move(mv, layout.identity(mv.from()));
            black_box(&mut board).unmake_move(undo);
        });
        let jiang = nanoseconds(|_| {
            let board = black_box(&board);
            black_box(board.is_under_jiang(board.turn()));
        });
        // The legal moves, and as many others.
        let mut words = SeedStream::new("moves").expect("a seed");
        let others = std::iter::repeat_with(|| Move::from_bits(words.next_word() as u16 >> 2));
        let candidates: Vec<Move> =
            moves.iter().copied().chain(others.flatten().take(moves.len())).collect();
        let is_legal = nanoseconds(|i| {
            let mv = black_box(candidates[i % candidates.len()]);
            black_box(black_box(&board).is_legal(mv));
        });
        println!(
            "{name:<16} {:>5} {generate:>9.1} {count:>6.1} {any:>5.1} {make:>12.1} {jiang:>6.1} {is_legal:>9.1}",
            moves.len()
        );
    }
}

fn main() {
    let cases = cases();
    table("tree counts in layout mode", &cases, 5, |case, depth| {
        tree_count_with_layout(&case.position, &case.layout, depth)
    });
    table("tree counts in layout mode, with the last move made", &cases, 4, |case, depth| {
        every_move_made(&mut case.position.board().clone(), &case.layout, depth)
    });
    table("tree counts in chance mode", &cases, 4, |case, depth| tree_count(&case.position, depth));
    single_operations(&cases);
}
