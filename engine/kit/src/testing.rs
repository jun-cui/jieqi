//! An engine for the tests of the protocols, and a host that says all it has to say at once.

use std::io::{self, Write};
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::sync::{Arc, Mutex};

use jieqi_core::{Game, Move, Ruleset, View};
use serde_json::{Value, json};

use crate::jep::{About, Control, Engine, run_with};
use crate::search::{Candidate, Eval, Limits, Report};
use crate::threads::lock;

/// An engine that ranks the legal moves in the order they are generated, the first best. The time
/// it reports is the longest it might have taken.
#[derive(Default)]
pub(crate) struct Ranked {
    control: Arc<Stopped>,
    games: u32,
}

/// The expected score of the best move; every further one is worth a hundredth less.
pub(crate) const BEST: f64 = 0.35;

#[derive(Default)]
struct Stopped(AtomicBool);

impl Control for Stopped {
    fn reset(&self) {
        self.0.store(false, SeqCst);
    }

    fn stop(&self) {
        self.0.store(true, SeqCst);
    }

    fn nodes(&self) -> u64 {
        1
    }
}

impl Engine for Ranked {
    fn about(&self) -> About {
        About {
            name: "ranked",
            author: "tests",
            version: "1",
            rules: &[Ruleset::JIEQI],
            views: &[View::Red, View::Black, View::Public],
            features: &["candidates", "line"],
            extra: vec![("x_games", json!(self.games))],
        }
    }

    fn options(&self) -> Vec<Value> {
        vec![
            json!({ "name": "threads", "kind": "integer", "default": 1, "min": 1, "max": 8 }),
            json!({ "name": "net", "kind": "string", "default": "" }),
        ]
    }

    fn set_option(&mut self, name: &str, value: &Value) -> Result<(), String> {
        match name {
            "threads" if value.as_u64().is_some_and(|v| (1..=8).contains(&v)) => Ok(()),
            "net" if value.is_string() => Ok(()),
            _ => Err(format!("{name} cannot be {value}")),
        }
    }

    fn new_game(&mut self) {
        self.games += 1;
    }

    fn control(&self) -> Arc<dyn Control> {
        self.control.clone()
    }

    fn search(
        &mut self,
        game: &Game,
        limits: Limits,
        report: &mut dyn FnMut(Report),
    ) -> Option<(Move, Eval)> {
        let mut moves = game.legal_moves().to_vec();
        moves.retain(|mv| limits.only.is_empty() || limits.only.contains(mv));
        let best = *moves.first()?;
        let candidates = moves.iter().take(limits.candidates).enumerate().map(|(i, &mv)| {
            let eval = Eval::ev(BEST - 0.01 * i as f64);
            Candidate { mv, eval, reveals: vec![], line: vec![mv] }
        });
        let eval = Eval::ev(BEST);
        report(Report {
            depth: 3,
            seldepth: 5,
            nodes: 100,
            time_ms: limits.hard_ms.unwrap_or(0),
            eval,
            line: vec![best],
            candidates: candidates.collect(),
        });
        Some((best, eval))
    }
}

/// What an engine writes.
#[derive(Clone, Default)]
struct Transcript(Arc<Mutex<Vec<u8>>>);

impl Write for Transcript {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        lock(&self.0).write(bytes)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Every line the engine says to a host that sends `input` and then nothing more.
pub(crate) fn talk(input: impl AsRef<[u8]>) -> Vec<String> {
    let transcript = Transcript::default();
    run_with(Ranked::default(), input.as_ref(), transcript.clone());
    let bytes = lock(&transcript.0);
    str::from_utf8(&bytes).expect("text").lines().map(String::from).collect()
}
