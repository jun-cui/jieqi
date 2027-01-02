//! Where games start: at the beginning, or at positions of earlier games.

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::sync::Mutex;

use jieqi_core::{Position, Side};
use jieqi_engine_kit::cli::{option, parse};
use jieqi_engine_kit::rng::Rng;
use jieqi_engine_kit::table::Table;
use jieqi_engine_kit::threads::lock;

use crate::data::{Knowledge, RECORD_SIZE, Record, records};
use crate::nnue::fnv1a;
use crate::score::ev;

/// Starts are drawn from this many neighboring records at a time: about the length of a game.
const BLOCK: u64 = 64;

/// How many blocks may hold no start, one after another, before the records are taken to have none.
const MISSES: u32 = 100_000;

/// Where a game starts: a position, and the ply it was reached at.
pub type Start = (Position, u32);

/// Where games start: at the beginning, or at positions from the records of earlier games, their
/// dark pieces dealt anew.
#[derive(Debug, Default)]
pub struct Starts {
    /// The files of records, each with where its own end in the count of them all. Without any,
    /// games start at the beginning.
    files: Vec<(Mutex<File>, u64)>,
    /// The most dark pieces a start may have.
    max_dark: u32,
    /// The share of games that start there, not at the beginning.
    share: f64,
}

impl Starts {
    /// The positions that `--from FILE,FILE,...` names, with `--from-dark` dark pieces or fewer,
    /// for the share `--from-share` of all games; the beginning without the option, and for the
    /// others.
    pub fn from_args(args: &[String]) -> Result<Starts, String> {
        let Some(paths) = option(args, "--from") else { return Ok(Starts::default()) };
        let share = parse(args, "--from-share", 1.0)?;
        Ok(Starts { share, ..Starts::open(paths, parse(args, "--from-dark", 30)?)? })
    }

    pub(super) fn open(paths: &str, max_dark: u32) -> Result<Starts, String> {
        let mut files = Vec::new();
        let mut total = 0;
        for path in paths.split(',') {
            let error = |e| format!("{path}: {e}");
            let file = File::open(path).map_err(error)?;
            total += file.metadata().map_err(error)?.len() / RECORD_SIZE as u64;
            files.push((Mutex::new(file), total));
        }
        Ok(Starts { files, max_dark, share: 1.0 })
    }

    /// Draws a start. A recorded position whose expected score is `e` is taken with a chance of
    /// `4e(1 - e)`: a decided one leads to nothing new.
    pub fn draw(&self, rng: &mut Rng) -> Result<Start, String> {
        if self.files.is_empty() || self.share < 1.0 && rng.next_f64() >= self.share {
            return Ok((Position::start(), 0));
        }
        for _ in 0..MISSES {
            let block = self.block(rng).map_err(|e| format!("--from: {e}"))?;
            let mut open: Vec<Start> = records(&block)
                .filter(|record| {
                    let e = ev(record.score());
                    rng.next_f64() < 4.0 * e * (1.0 - e)
                })
                .filter_map(|record| Some((position(&record)?, record.ply())))
                .filter(|(p, _)| p.board().dark().count() <= self.max_dark && can_be_dealt(p))
                .collect();
            if !open.is_empty() {
                return Ok(open.swap_remove(rng.below(open.len())));
            }
        }
        Err(format!("--from: no open positions with {} dark pieces or fewer", self.max_dark))
    }

    /// The game that `seed` stands for.
    pub fn table(&self, seed: &str) -> Result<Table, String> {
        if self.files.is_empty() {
            return Ok(Table::seeded(seed));
        }
        let mut rng = Rng::new(fnv1a(seed.as_bytes()));
        Ok(Table::dealt(self.draw(&mut rng)?.0, &mut rng))
    }

    /// The bytes of a stretch of records, one at random among all there are.
    fn block(&self, rng: &mut Rng) -> io::Result<Vec<u8>> {
        let total = self.files.last().map_or(0, |&(_, end)| end);
        let index = rng.below(total.max(1) as usize) as u64;
        let which = self.files.partition_point(|&(_, end)| end <= index);
        let start = if which == 0 { 0 } else { self.files[which - 1].1 };
        let first = (index - start) / BLOCK * BLOCK;
        let mut bytes = Vec::with_capacity(BLOCK as usize * RECORD_SIZE);
        if let Some((file, _)) = self.files.get(which) {
            let mut file = lock(file);
            file.seek(SeekFrom::Start(first * RECORD_SIZE as u64))?;
            (&mut *file).take(BLOCK * RECORD_SIZE as u64).read_to_end(&mut bytes)?;
        }
        Ok(bytes)
    }
}

/// The position of a record as the arbiter knows it, if it is a valid one.
fn position(record: &Record) -> Option<Position> {
    let round = u64::from(record.ply()) / 2 + 1;
    Position::new(record.board()?, record.pools(Knowledge::Arbiter), record.limit(), round).ok()
}

/// Whether each pool holds the dark pieces its side has on the board and no more, so that they can
/// be dealt from it. The record of a position from inside a search has the pools as the searching
/// side knew them: with the pieces that side had lost without learning what they were.
fn can_be_dealt(position: &Position) -> bool {
    Side::ALL.into_iter().all(|side| position.pool(side).size() == position.dark_count(side))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::FLAG_SAMPLE;
    use crate::games::selfplay::{Settings, play_game};
    use crate::games::testing::{RecordFile, player, short_game};

    #[test]
    fn games_start_only_from_positions_that_can_be_dealt() {
        let settings = Settings {
            nodes: 200,
            max_plies: 60,
            samples: 2.0,
            sample_nodes: 50,
            ..Settings::default()
        };
        // Pieces lost unseen leave the pools of some samples larger than what is on the board, in
        // one game in four those of all of them, so this takes a few games.
        let mut records = Vec::new();
        for seed in 0..6 {
            let start = (Position::start(), 0);
            let played = play_game(&mut player(), &settings, start, &mut Rng::new(seed));
            records.extend(played.records);
        }
        let (whole, short): (Vec<&Record>, Vec<&Record>) =
            records.iter().partition(|r| can_be_dealt(&position(r).expect("a valid position")));
        assert!(short.len() > 3 && short.iter().all(|r| r.flags() & FLAG_SAMPLE != 0));
        assert!(whole.iter().any(|r| r.flags() & FLAG_SAMPLE != 0));

        let file = RecordFile::new("dealt", &records);
        let starts = Starts::open(file.path(), 30).unwrap();
        for seed in 0..100 {
            starts.table(&format!("start {seed}")).expect("a start");
        }
    }

    #[test]
    fn games_start_from_the_positions_of_earlier_ones() {
        let records = short_game(Settings::default()).records;
        let least = records.iter().map(|r| r.board().expect("valid").dark().count()).min().unwrap();
        let file = RecordFile::new("starts", &records);
        let mut rng = Rng::new(1);
        let starts = Starts::open(file.path(), least).unwrap();
        let (position, ply) = starts.draw(&mut rng).expect("the last positions qualify");
        assert_eq!(position.board().dark().count(), least);
        assert!(Starts::open(file.path(), least - 1).unwrap().draw(&mut rng).is_err());

        let settings = Settings { nodes: 100, max_plies: ply + 5, ..Settings::default() };
        let start = (position.clone(), ply);
        let played = play_game(&mut player(), &settings, start, &mut rng).records;
        assert_eq!(played[0].ply(), ply);
        assert_eq!(played[0].board().as_ref(), Some(position.board()));
        assert_eq!(played[0].pools(Knowledge::Arbiter), position.pools());

        // A seed always stands for the same game, so that both of a match's pair start alike.
        let [one, other] = ["pair"; 2].map(|seed| starts.table(seed).unwrap());
        assert_eq!(one.arbiter.position(), other.arbiter.position());
        assert_eq!(one.arbiter.layout(), other.arbiter.layout());
        assert_eq!(one.arbiter.position().board().dark().count(), least);
    }

    #[test]
    fn without_records_games_start_at_the_beginning() {
        let starts = Starts::from_args(&[]).unwrap();
        assert_eq!(starts.draw(&mut Rng::new(1)), Ok((Position::start(), 0)));
        assert_eq!(starts.table("a").unwrap().arbiter.position(), &Position::start());
    }

    #[test]
    fn a_share_of_the_games_starts_from_earlier_ones() {
        let records = short_game(Settings::default()).records;
        let file = RecordFile::new("share", &records);
        let starts = Starts { share: 0.5, ..Starts::open(file.path(), 30).unwrap() };
        let mut rng = Rng::new(1);
        let earlier = (0..200).filter(|_| starts.draw(&mut rng).unwrap().1 > 0).count();
        assert!((60..=140).contains(&earlier), "{earlier} of 200");
    }
}
