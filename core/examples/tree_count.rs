//! Tree counts split by the first move, to compare another move generator with this one.
//!
//! ```text
//! cargo run --release --example tree_count -- <depth> ["<JPS>"]
//! ```
//!
//! A position with a layout is counted in layout mode, any other in chance mode. Without one it
//! is the starting position.

use std::time::Instant;

use jieqi_core::{Jps, Position, tree_count_by_move, tree_count_by_move_with_layout};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let depth: u32 = args.next().ok_or("usage: tree_count <depth> [\"<JPS>\"]")?.parse()?;
    let jps = match args.next() {
        Some(text) => text.parse()?,
        None => Jps { position: Position::start(), layout: None },
    };
    println!("{jps}\n");
    let start = Instant::now();
    let counts = match &jps.layout {
        Some(layout) => tree_count_by_move_with_layout(&jps.position, layout, depth),
        None => tree_count_by_move(&jps.position, depth),
    };
    let seconds = start.elapsed().as_secs_f64();
    for (mv, count) in &counts {
        println!("{mv}  {count}");
    }
    let total: u64 = counts.iter().map(|(_, count)| count).sum();
    println!("\n{total} in {seconds:.3} s, {:.1} M/s", total as f64 / seconds / 1e6);
    Ok(())
}
