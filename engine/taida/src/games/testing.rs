//! What the tests of several kinds of games share.

use std::path::PathBuf;
use std::sync::Arc;

use jieqi_core::{Game, Position};
use jieqi_engine_kit::rng::Rng;

use super::selfplay::{Settings, play_game};
use crate::data::Record;
use crate::nnue::Network;
use crate::search::Threads;

/// A player with the zero network and a small table.
pub(crate) fn player() -> Threads {
    Threads::new(Arc::new(Network::zero()), 1, 1)
}

/// A short game by that player with random moves, as `settings` says, and its records.
pub(crate) fn short_game(settings: Settings) -> (Vec<Record>, Game) {
    let settings = Settings { nodes: 200, max_plies: 60, ..settings };
    play_game(&mut player(), &settings, (Position::start(), 0), &mut Rng::new(3))
}

/// A file of records, deleted when it is dropped.
pub(crate) struct RecordFile(PathBuf);

impl RecordFile {
    /// `name` tells apart the files of tests that run at once.
    pub(crate) fn new(name: &str, records: &[Record]) -> RecordFile {
        let path = std::env::temp_dir().join(format!("taida-{name}-{}", std::process::id()));
        std::fs::write(&path, Record::bytes(records)).expect("a file written");
        RecordFile(path)
    }

    pub(crate) fn path(&self) -> &str {
        self.0.to_str().expect("a plain path")
    }
}

impl Drop for RecordFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}
