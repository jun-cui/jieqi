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

use std::fs;
use std::io;
use std::iter::repeat_n;
use std::path::Path;

use jieqi_core::{Board, Piece, PieceType, Point, Pool, Side};
use jieqi_engine_kit::cli::{option, parse};
use jieqi_engine_kit::rng::Rng;
use jieqi_engine_kit::threads::{available_threads, run_jobs};
use serde_json::json;

use crate::data::{FLAG_SAMPLE, Judgment, Record, StoredPool, records};
use crate::nnue::fnv1a;
use crate::pos::Pos;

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

    fn pool(&mut self, which: StoredPool) -> &mut Pool {
        &mut self.pools[which as usize]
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
            let unknown = self.pool(StoredPool::own(side)).count(now);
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
            self.draw(us.opponent(), rng)?;
        }
        let mover = if board.is_dark(mv.from()) {
            let identity = self.draw(us, rng)?;
            // Its owner sees it too.
            let own = self.pool(StoredPool::own(us));
            if !own.contains(identity) {
                return None;
            }
            own.remove(identity);
            Some(Piece::Revealed(us, identity))
        } else {
            board.piece(mv.from())
        };
        self.pieces[mv.from().index()] = None;
        self.pieces[mv.to().index()] = mover;
        self.turn = us.opponent();
        Some(())
    }

    /// The identity of one of `side`'s dark pieces, which leaves the board or is revealed, drawn
    /// from its true pool.
    fn draw(&mut self, side: Side, rng: &mut Rng) -> Option<PieceType> {
        let pool = self.pool(StoredPool::truth(side));
        let mut dark = pool.iter().flat_map(|(identity, n)| repeat_n(identity, n as usize));
        let identity = dark.nth(rng.below(pool.size().max(1) as usize))?;
        pool.remove(identity);
        Some(identity)
    }
}

/// A new position made from a recorded one by one to three changes. `None` if they lead to one that
/// a search would not ask the network about, or could not trust its answer: with a side under
/// jiang, or a capture that wins something.
fn vary(record: &Record, rng: &mut Rng) -> Option<Record> {
    let mut draft = Draft::new(record);
    let changes = match rng.below(20) {
        0..10 => 1,
        10..17 => 2,
        _ => 3,
    };
    for _ in 0..changes {
        draft.change(rng)?;
    }
    let (board, pools) = (draft.board()?, draft.pools);
    let [red, black] = Side::ALL;
    if board.is_under_jiang(red) || board.is_under_jiang(black) || board.occupied().count() <= 2 {
        return None;
    }
    // Any move will do where a record has its best.
    let judged = Judgment { best: *board.legal_moves().first()?, score: 0, depth: 0 };
    let known = Side::ALL.map(|side| pools[StoredPool::own(side) as usize]);
    let pos = Pos::from_parts(board, known, record.limit());
    (!pos.wins_by_capture())
        .then(|| Record::new(pos.board(), pools, pos.limit(), record.ply(), judged, FLAG_SAMPLE))
}

/// Writes positions made from the records of `source` to `out`, `times` as many as there are
/// records but for those that come to nothing. Returns how many it wrote.
fn vary_file(source: &Path, out: &Path, times: f64, seed: u64) -> io::Result<u64> {
    let bytes = fs::read(source)?;
    // The same file and seed give the same positions, on however many threads.
    let name = source.file_name().unwrap_or_default().to_string_lossy();
    let mut rng = Rng::new(seed ^ fnv1a(name.as_bytes()));
    let mut made = Vec::new();
    for record in records(&bytes) {
        let tries = (times + rng.next_f64()) as u32;
        for _ in 0..tries {
            made.extend((0..ATTEMPTS).find_map(|_| vary(&record, &mut rng)));
        }
    }
    // Under another name until it is whole.
    let partial = out.with_extension("tmp");
    fs::write(&partial, Record::bytes(&made))?;
    fs::rename(&partial, out)?;
    Ok(made.len() as u64)
}

/// `taida vary --from FILE,... --out FOLDER`: a file of new positions, `varied-NAME`, for every
/// file of records.
pub fn command(args: &[String]) -> Result<(), String> {
    let sources = option(args, "--from").ok_or("vary needs --from FILE,...")?;
    let sources: Vec<&Path> = sources.split(',').map(|file| Path::new(file.trim())).collect();
    let folder = Path::new(option(args, "--out").ok_or("vary needs --out FOLDER")?);
    let times: f64 = parse(args, "--times", 1.0)?;
    let seed: u64 = parse(args, "--seed", 1)?;
    let threads = parse(args, "--threads", available_threads())?;
    fs::create_dir_all(folder).map_err(|e| format!("{}: {e}", folder.display()))?;
    let made = run_jobs(
        sources.len() as u64,
        threads,
        |_| (),
        |(), index| {
            let source = sources[index as usize];
            let name = source.file_name().ok_or("vary needs files")?.to_string_lossy();
            vary_file(source, &folder.join(format!("varied-{name}")), times, seed)
                .map_err(|e| format!("{}: {e}", source.display()))
        },
    )?;
    println!("{}", json!({ "files": sources.len(), "positions": made.iter().sum::<u64>() }));
    Ok(())
}

#[cfg(test)]
mod tests {
    use jieqi_engine_kit::table::Table;

    use super::*;
    use crate::data::Knowledge;

    /// Records of a game of random moves.
    fn random_game(seed: &str, plies: u32) -> Vec<Record> {
        let mut table = Table::seeded(seed);
        let mut rng = Rng::new(7);
        let mut out = Vec::new();
        for ply in 0..plies {
            let moves = table.arbiter.legal_moves();
            if moves.is_empty() {
                break;
            }
            let best = moves[rng.below(moves.len())];
            let (position, judged) =
                (table.arbiter.position(), Judgment { best, score: 0, depth: 1 });
            let limit = position.limit_count();
            out.push(Record::new(position.board(), table.pools(), limit, ply, judged, 0));
            table.play(best);
        }
        out
    }

    #[test]
    fn varied_positions_are_sound_and_new() {
        let mut rng = Rng::new(1);
        let mut made = 0;
        for record in random_game("vary", 120) {
            for _ in 0..20 {
                let Some(new) = vary(&record, &mut rng) else { continue };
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
