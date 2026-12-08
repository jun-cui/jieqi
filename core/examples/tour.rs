//! The example from the README.

use jieqi_core::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // A position string and the moves since, as an engine receives them.
    let start: Position =
        "xxxxgxxxx/9/1x5x1/x1x1x1x1x/9/9/X1X1X1X1X/1X5X1/9/XXXXGXXXX r A2E2H2R2C2S5 a2e2h2r2c2s5 0 1"
            .parse()?;
    let mut game = Game::new(start, Ruleset::JIEQI);
    for code in ["h2e2=C", "b7b0=C:?"] {
        game.play(code.parse()?)?;
    }

    // A search works on a copy of the position, or of the board alone.
    let mut position = game.position().clone();
    let mut moves = MoveList::new();
    position.board().generate(Moves::All, &mut moves);
    for &mv in &moves {
        if position.board().is_dark(mv.from()) {
            // A reveal is a chance event, with odds that come from the pool.
            for odds in position.pool(position.turn()).odds() {
                let undo = position.make_move(mv, Some(odds.identity), None);
                // ... search, and weigh the result by odds.probability() ...
                position.unmake_move(undo);
            }
        } else {
            let undo = position.make_move(mv, None, None);
            // ... search ...
            position.unmake_move(undo);
        }
    }

    println!("{} legal moves, among them", moves.len());
    for &mv in &moves[..3] {
        let notation = traditional_notation(position.board(), mv.into(), Language::Chinese);
        println!("{mv} {notation}");
    }
    Ok(())
}
