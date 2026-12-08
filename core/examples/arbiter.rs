//! A game between two players who move at random, run by an arbiter.
//!
//! ```text
//! cargo run --example arbiter -- [seed]
//! ```
//!
//! With a seed the game is the same every time. Without one the layout is a secret from the
//! operating system's random source, as in a real game.

use jieqi_core::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let start = Position::start();
    let shuffle = match std::env::args().nth(1) {
        Some(seed) => SealedShuffle::seeded(&start, &seed, Salt::secure())?,
        None => SealedShuffle::secure(&start),
    };
    // Published before the first move.
    println!("{}\n", shuffle.commitment());

    let mut game = Game::with_layout(start, shuffle.layout().clone(), Ruleset::JIEQI)?;
    let mut words = SeedStream::new(shuffle.seed().unwrap_or("players"))?;
    while game.result().is_none() && game.moves().len() < 300 {
        let moves = game.legal_moves();
        let mv = moves[words.next_word() as usize % moves.len()];
        let before = game.position().board().clone();
        let played = *game.play(mv.into())?;
        if game.moves().len() <= 10 {
            // What each player is told.
            let codes = [View::Red, View::Black].map(|view| played.code_for(view, game.rules()));
            println!(
                "{:<12} {:<12} {:<10} {}",
                codes[0].to_string(),
                codes[1].to_string(),
                traditional_notation(&before, played.code, Language::English),
                traditional_notation(&before, played.code, Language::Chinese),
            );
        }
    }
    if game.result().is_none() {
        game.end(GameResult::new(Outcome::Draw, Reason::Agreement).expect("a draw"))?;
    }
    println!("...\n{} after {} moves\n", game.result().expect("over"), game.moves().len());

    for view in View::ALL {
        println!("{:<8} {}", view, game.position_for(view));
    }

    // Publishing the arbiter's record opens the shuffle, and anyone can check the game.
    let record = Record::new(&game, View::Arbiter).with_shuffle(&shuffle);
    let public = record.redacted(View::Public).expect("the narrowest view");
    public.verify(&shuffle.layout().letters(game.start().board()), shuffle.salt())?;
    println!("\n{}", record.to_jgr());
    Ok(())
}
