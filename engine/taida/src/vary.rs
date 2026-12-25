//! New positions made from recorded ones, for a teacher to judge (see `train/README.md`).
//!
//! What games and their searches show the network is a small part of what a search will ask it
//! about. A few random changes to a recorded position (a piece taken off the board, one turned
//! into another type, a random move played) make a new one much like those a search meets, and a
//! teacher can say what it is worth without anyone playing it out. The records written here hold
//! no score, no result and no depth.
//!
//! ```text
//! taida vary --from data/gen-0001.jqd,data/gen-0002.jqd --out varied --times 2
//! ```

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use jieqi_core::{Board, Piece, PieceType, Point, Pool, Side};
use jieqi_engine_kit::cli::{option, parse};
use jieqi_engine_kit::rng::Rng;
use serde_json::json;

use crate::data::{FLAG_SAMPLE, RECORD_SIZE, Record, StoredPool, records};
use crate::nnue::{Network, fnv1a};
use crate::pos::Pos;
use crate::search::{Searcher, Shared, available_threads};

/// How often a record's changes are drawn anew when they lead to no position worth judging.
const ATTEMPTS: u32 = 3;

/// A position being changed.
struct Draft {
    pieces: [Option<Piece>; Point::COUNT],
    /// The pools as a record stores them, by [`StoredPool`].
    pools: [Pool; 4],
    turn: Side,
}

impl Draft {
    fn new(record: &Record) -> Draft {
        use StoredPool::*;
        let mut pieces = [None; Point::COUNT];
        for (point, piece) in record.pieces() {
            pieces[point.index()] = Some(piece);
        }
        let pools = [RedOwn, RedTrue, BlackOwn, BlackTrue].map(|pool| record.pool(pool));
        Draft { pieces, pools, turn: record.turn() }
    }

    fn board(&self) -> Option<Board> {
        Board::new(&self.pieces, self.turn).ok()
    }

    /// Changes one thing at random; `None` if that is not possible.
    fn change(&mut self, rng: &mut Rng) -> Option<()> {
        let movable: Vec<(usize, Side, PieceType)> = (self.pieces.iter().enumerate())
            .filter_map(|(at, piece)| match *piece {
                Some(Piece::Revealed(side, t)) if t != PieceType::General => Some((at, side, t)),
                _ => None,
            })
            .collect();
        let kind = rng.below(10);
        if movable.is_empty() || kind >= 6 {
            return self.play(rng);
        }
        let (at, side, was) = movable[rng.below(movable.len())];
        self.pieces[at] = if kind < 3 {
            None
        } else {
            let now = PieceType::IDENTITIES[rng.below(PieceType::IDENTITIES.len())];
            let piece = Some(Piece::Revealed(side, now));
            // Its side has only so many of them, on the board or still unknown.
            let shown = self.pieces.iter().filter(|&&p| p == piece).count() as u32;
            let unknown = self.pools[own_pool(side)].count(now);
            if now == was || shown + unknown >= u32::from(now.owned()) {
                return None;
            }
            piece
        };
        Some(())
    }

    /// Plays a random legal move.
    fn play(&mut self, rng: &mut Rng) -> Option<()> {
        let (us, board) = (self.turn, self.board()?);
        if board.is_under_jiang(us.opponent()) {
            return None;
        }
        let moves = board.legal_moves();
        let mv = *moves.get(rng.below(moves.len().max(1)))?;
        if board.is_dark(mv.to()) {
            // Only the capturer sees what it was.
            self.draw(us.opponent(), false, rng)?;
        }
        let mover = if board.is_dark(mv.from()) {
            Some(Piece::Revealed(us, self.draw(us, true, rng)?))
        } else {
            board.piece(mv.from())
        };
        self.pieces[mv.from().index()] = None;
        self.pieces[mv.to().index()] = mover;
        self.turn = us.opponent();
        Some(())
    }

    /// The identity of one of `side`'s dark pieces, drawn at random, which leaves the board or is
    /// revealed; `owner_sees` whether its owner learns it.
    fn draw(&mut self, side: Side, owner_sees: bool, rng: &mut Rng) -> Option<PieceType> {
        let (own, truth) = (own_pool(side), own_pool(side) + 1);
        let mut n = rng.below(self.pools[truth].size().max(1) as usize) as u32;
        let (identity, _) = self.pools[truth].iter().find(|&(_, count)| {
            let found = n < count;
            n = n.saturating_sub(count);
            found
        })?;
        self.pools[truth].remove(identity);
        if owner_sees {
            if !self.pools[own].contains(identity) {
                return None;
            }
            self.pools[own].remove(identity);
        }
        Some(identity)
    }
}

/// The index of `side`'s pool as it knows it itself; the true one comes after it.
const fn own_pool(side: Side) -> usize {
    match side {
        Side::Red => StoredPool::RedOwn as usize,
        Side::Black => StoredPool::BlackOwn as usize,
    }
}

/// Makes new positions from recorded ones.
struct Changer {
    /// Knows what a capture wins.
    searcher: Searcher,
    rng: Rng,
}

impl Changer {
    fn new(seed: u64) -> Changer {
        let net = Arc::new(Network::zero());
        Changer { searcher: Searcher::new(net, Arc::new(Shared::new(1, 1))), rng: Rng::new(seed) }
    }

    /// A new position made from a recorded one by one to three changes. `None` if they lead to one
    /// that a search would not ask the network about, or could not trust its answer: with a
    /// side under jiang, or a capture that wins something.
    fn vary(&mut self, record: &Record) -> Option<Record> {
        let mut draft = Draft::new(record);
        let changes = match self.rng.below(20) {
            0..10 => 1,
            10..17 => 2,
            _ => 3,
        };
        for _ in 0..changes {
            draft.change(&mut self.rng)?;
        }
        let (board, pools) = (draft.board()?, draft.pools);
        if board.is_under_jiang(board.turn())
            || board.is_under_jiang(board.turn().opponent())
            || board.occupied().count() <= 2
        {
            return None;
        }
        let first = *board.legal_moves().first()?;
        let known = [pools[StoredPool::RedOwn as usize], pools[StoredPool::BlackOwn as usize]];
        self.searcher.set_root_pos(
            Pos::from_parts(board.clone(), known, record.limit()),
            None,
            &[],
        );
        if self.searcher.wins_by_capture() {
            return None;
        }
        Some(Record::new(&board, pools, record.limit(), record.ply(), 0, 0, first, FLAG_SAMPLE))
    }
}

/// Writes positions made from the records of `source` to `out`, `times` as many as there are
/// records but for those that come to nothing. Returns how many it wrote.
fn vary_file(source: &Path, out: &Path, times: f64, seed: u64) -> std::io::Result<u64> {
    let bytes = std::fs::read(source)?;
    // The same file and seed give the same positions, on however many threads.
    let name = source.file_name().unwrap_or_default().to_string_lossy();
    let mut changer = Changer::new(seed ^ fnv1a(name.as_bytes()));
    let mut made = Vec::new();
    for record in records(&bytes) {
        let tries = (times + changer.rng.next_f64()) as u32;
        for _ in 0..tries {
            if let Some(new) = (0..ATTEMPTS).find_map(|_| changer.vary(&record)) {
                made.extend_from_slice(&new.0);
            }
        }
    }
    // Under another name until it is whole.
    let partial = out.with_extension("tmp");
    std::fs::write(&partial, &made)?;
    std::fs::rename(&partial, out)?;
    Ok((made.len() / RECORD_SIZE) as u64)
}

/// `taida vary --from FILE,... --out FOLDER`: a file of new positions, `varied-NAME`, for every
/// file of records.
pub fn vary_command(args: &[String]) -> Result<(), String> {
    let sources: Vec<&Path> = option(args, "--from")
        .ok_or("vary needs --from FILE,...")?
        .split(',')
        .map(|file| Path::new(file.trim()))
        .collect();
    let folder = Path::new(option(args, "--out").ok_or("vary needs --out FOLDER")?);
    let times: f64 = parse(args, "--times", 1.0)?;
    let seed: u64 = parse(args, "--seed", 1)?;
    let threads: usize = parse(args, "--threads", available_threads())?;
    std::fs::create_dir_all(folder).map_err(|e| format!("{}: {e}", folder.display()))?;
    let (next, positions) = (AtomicUsize::new(0), AtomicU64::new(0));
    let work = || {
        while let Some(source) = sources.get(next.fetch_add(1, Ordering::Relaxed)) {
            let name = source.file_name().ok_or("vary needs files")?.to_string_lossy();
            let made = vary_file(source, &folder.join(format!("varied-{name}")), times, seed)
                .map_err(|e| format!("{}: {e}", source.display()))?;
            positions.fetch_add(made, Ordering::Relaxed);
        }
        Ok::<(), String>(())
    };
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads.max(1)).map(|_| scope.spawn(work)).collect();
        workers.into_iter().try_for_each(|w| w.join().expect("a thread panicked"))
    })?;
    println!("{}", json!({ "files": sources.len(), "positions": positions.into_inner() }));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::Knowledge;
    use jieqi_core::{Game, Position, Ruleset, seeded_layout};

    /// Records of a game of random moves.
    fn random_game(seed: &str, plies: u32) -> Vec<Record> {
        let start = Position::start();
        let layout = seeded_layout(&start, seed).unwrap();
        let mut game = Game::with_layout(start, layout, Ruleset::JIEQI).unwrap();
        let mut rng = Rng::new(7);
        let mut out = Vec::new();
        for ply in 0..plies {
            let moves = game.legal_moves();
            if moves.is_empty() || game.result().is_some() {
                break;
            }
            let mv = moves[rng.below(moves.len())];
            let p = game.position_for(jieqi_core::View::Arbiter);
            let red = game.position_for(jieqi_core::View::Red);
            let black = game.position_for(jieqi_core::View::Black);
            let pools = [
                red.pool(Side::Red),
                black.pool(Side::Red),
                black.pool(Side::Black),
                red.pool(Side::Black),
            ];
            out.push(Record::new(p.board(), pools, p.limit_count(), ply, 0, 1, mv, 0));
            game.play(mv.into()).unwrap();
        }
        out
    }

    #[test]
    fn varied_positions_are_sound_and_new() {
        let mut changer = Changer::new(1);
        let mut made = 0;
        for record in random_game("vary", 120) {
            for _ in 0..20 {
                let Some(new) = changer.vary(&record) else { continue };
                made += 1;
                let board = new.board().expect("a valid board");
                assert!(!board.is_under_jiang(Side::Red) && !board.is_under_jiang(Side::Black));
                assert!(new.best().is_some_and(|mv| board.is_legal(mv)));
                assert_eq!((new.result(), new.depth(), new.score()), (None, 0, 0));
                let same = record.pieces().eq(new.pieces()) && record.turn() == new.turn();
                assert!(!same, "{new:?}");
                let (own, truth) = (new.pools(Knowledge::Public), new.pools(Knowledge::Arbiter));
                for side in Side::ALL {
                    let dark = (board.dark() & board.side(side)).count();
                    assert_eq!(truth[side.index()].size(), dark, "{new:?}");
                    for t in PieceType::IDENTITIES {
                        let own = own[side.index()].count(t);
                        assert!(truth[side.index()].count(t) <= own);
                        let shown =
                            new.pieces().filter(|&(_, p)| p == Piece::Revealed(side, t)).count();
                        assert!(shown as u32 + own <= u32::from(t.owned()), "{new:?}");
                    }
                }
            }
        }
        assert!(made > 200, "{made}");
    }
}
