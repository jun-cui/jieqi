//! Self-play game records (`.jzg`): whole games as the arbiter saw them, with what each side's
//! search found at each of its moves.
//!
//! A file is a sequence of games, each written whole: `JZG1`, the length of what follows, the
//! game, and a checksum of it. Files can be appended to, concatenated and cut short without
//! damage: a game that is incomplete or does not match its checksum is skipped, and reading goes
//! on at the next `JZG1`.
//!
//! A game holds its starting position (a position string) and layout, the seed it was played
//! from, the result, flags, the ids of the networks that played it, and its moves. Each move is
//! the arbiter's outcome code, which says what was revealed and what was captured, and what the
//! side that moved found in its own view:
//!
//! | bytes      | contents                                                                 |
//! |------------|--------------------------------------------------------------------------|
//! | 4          | from, to, reveal (0 none, 1 to 6 Advisor to Soldier), disclosure (same)  |
//! | 1          | flags: 1 a full search (a policy target), 2 the move was chosen with noise |
//! | 4          | the search's visits                                                      |
//! | 2 × 4      | the root's expected score and draw probability (by its improved policy), the network's, × 65535 |
//! | 2          | the moves the network expected the game to last                          |
//! | 2 + 4n     | the policy target: n moves, each from, to and probability × 65535        |
//! | 2 + 8n     | the root's moves and outcomes the search visited: from, to, identity (0 for a revealed piece's move), 0, value × 65535, visits |
//! | 2          | the search's surprise: how far its policy is from the network's, × 4096   |
//! | 1 + …      | the outcomes of the move played that did not happen but were searched enough: for each, the identity revealed and the one told (0 for none), the expected score and draw probability for the side to move there × 65535, visits, surprise × 4096, and the policy target there as above |
//!
//! The last two rows are in games whose flags have bit 2 set; older games have neither, and read
//! as if no search had been surprised and nothing were harvested.
//!
//! Games whose flags have bit 3 set give the root's value by its improved policy
//! (`Search::improved_value`). Older games gave the average over the root's visits, which in a
//! Gumbel search counts the visits sequential halving spent on moves it then dropped, and so lies
//! well below what the position is worth: the loader takes their values from the moves played
//! instead.

use jieqi_core::{
    Disclosure, Layout, Move, MoveCode, Outcome, PieceType, Point, Position, Reason, Ruleset,
};

use crate::net::fnv1a;

/// The magic number of a game.
pub const MAGIC: &[u8; 4] = b"JZG1";

/// What a side's search found at one move.
#[derive(Clone, Debug, PartialEq)]
pub struct MoveRecord {
    /// The move and its outcome, as the arbiter knows it.
    pub code: MoveCode,
    /// Whether the search was a full one, whose policy is a target.
    pub full: bool,
    /// Whether the move was chosen with Gumbel noise.
    pub noise: bool,
    /// The search's visits.
    pub visits: u32,
    /// The root's expected score, for the side that moved: by its improved policy, or in games
    /// without [`GameRecord::improved_value`] the average over its visits.
    pub root_ev: f32,
    /// The root's draw probability, as `root_ev`.
    pub root_draw: f32,
    /// The network's expected score before searching.
    pub net_ev: f32,
    /// The network's draw probability.
    pub net_draw: f32,
    /// The moves the network expected the game to last.
    pub moves_left: f32,
    /// The improved policy, over the legal moves.
    pub policy: Vec<(Move, f32)>,
    /// For the root's moves and outcomes the search visited: the move, the identity the moving
    /// piece turned out to be (none for a revealed piece's move), the value for the side that
    /// moved, and the visits.
    pub values: Vec<(Move, Option<PieceType>, f32, u32)>,
    /// How much the search changed the network's policy: the Kullback-Leibler divergence of the
    /// improved policy from the prior, in nats, for a full search; 0 otherwise.
    pub surprise: f32,
    /// The outcomes of the move played that did not happen, but that the search visited enough
    /// to learn from.
    pub harvested: Vec<Harvested>,
}

/// What a search found after an outcome of the move played that did not happen: a position the
/// game never reached, seen with the knowledge of the side that searched.
#[derive(Clone, Debug, PartialEq)]
pub struct Harvested {
    /// What the moving piece would have turned out to be.
    pub reveal: Option<PieceType>,
    /// What the captured piece would have turned out to be, when the searching side is told.
    pub told: Option<PieceType>,
    /// The expected score for the side to move there.
    pub ev: f32,
    /// The probability of a draw.
    pub draw: f32,
    /// The visits.
    pub visits: u32,
    /// The surprise of the search there.
    pub surprise: f32,
    /// The improved policy there, over its legal moves.
    pub policy: Vec<(Move, f32)>,
}

/// Bit 2 of a game's flags: its moves carry surprise and harvested outcomes.
const HARVEST_FORMAT: u8 = 4;

/// Bit 3 of a game's flags: its moves' root values are by the improved policy.
const IMPROVED_VALUE: u8 = 8;

/// What [`GameRecord::scan`] reads of a move.
#[derive(Clone, Debug, PartialEq)]
pub struct Scanned {
    /// Whether its search was a full one.
    pub full: bool,
    /// The search's surprise.
    pub surprise: f32,
    /// The surprise of each outcome harvested from it.
    pub harvested: Vec<f32>,
}

/// Reads a game's payload in order.
struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let part = self.b.get(self.at..self.at + n).ok_or("a game cut short")?;
        self.at += n;
        Ok(part)
    }

    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, String> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().expect("4 bytes")))
    }

    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().expect("8 bytes")))
    }

    fn text(&mut self, n: usize) -> Result<&'a str, String> {
        std::str::from_utf8(self.take(n)?).map_err(|e| e.to_string())
    }

    /// A value in [0, 1], × 65535.
    fn unit(&mut self) -> Result<f32, String> {
        Ok(f32::from(self.u16()?) / 65535.0)
    }

    fn surprise(&mut self) -> Result<f32, String> {
        Ok(f32::from(self.u16()?) / 4096.0)
    }

    fn policy(&mut self) -> Result<Vec<(Move, f32)>, String> {
        let n = usize::from(self.u16()?);
        let mut policy = Vec::with_capacity(n);
        for _ in 0..n {
            let e = self.take(4)?;
            let p = f32::from(u16::from_le_bytes([e[2], e[3]])) / 65535.0;
            policy.push((Move::new(point(e[0])?, point(e[1])?), p));
        }
        Ok(policy)
    }
}

/// A game.
#[derive(Clone, Debug, PartialEq)]
pub struct GameRecord {
    /// The ruleset.
    pub rules: Ruleset,
    /// The starting position.
    pub start: Position,
    /// The layout of its dark pieces.
    pub layout: Layout,
    /// The seed the game was played from.
    pub seed: u64,
    /// How it ended.
    pub outcome: Outcome,
    /// Why.
    pub reason: Reason,
    /// Ended by adjudication: cut off, not decided by the rules.
    pub adjudicated: bool,
    /// Resignation was disabled for this game.
    pub resignation_off: bool,
    /// Its moves' root values are by the improved policy, not the average over the root's
    /// visits (see the module's documentation).
    pub improved_value: bool,
    /// The networks that played Red and Black, by id.
    pub nets: [u32; 2],
    /// The moves.
    pub moves: Vec<MoveRecord>,
}

fn identity_code(identity: Option<PieceType>) -> u8 {
    identity.map_or(0, |i| i.index() as u8)
}

fn identity_of(code: u8) -> Result<Option<PieceType>, String> {
    match code {
        0 => Ok(None),
        1..=6 => Ok(Some(PieceType::IDENTITIES[usize::from(code) - 1])),
        _ => Err(format!("bad identity {code}")),
    }
}

fn unit(value: f32) -> u16 {
    (value.clamp(0.0, 1.0) * 65535.0).round() as u16
}

fn surprise_code(surprise: f32) -> u16 {
    (surprise.clamp(0.0, 15.99) * 4096.0).round() as u16
}

fn write_policy(b: &mut Vec<u8>, policy: &[(Move, f32)]) {
    b.extend_from_slice(&(policy.len() as u16).to_le_bytes());
    for &(mv, p) in policy {
        b.push(mv.from().index() as u8);
        b.push(mv.to().index() as u8);
        b.extend_from_slice(&unit(p).to_le_bytes());
    }
}

fn point(index: u8) -> Result<Point, String> {
    Point::from_index(usize::from(index)).ok_or_else(|| format!("bad point {index}"))
}

fn outcome_code(outcome: Outcome) -> u8 {
    match outcome {
        Outcome::RedWin => 0,
        Outcome::Draw => 1,
        Outcome::BlackWin => 2,
    }
}

impl GameRecord {
    /// The game's bytes, framed.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(4096);
        b.push(u8::from(self.rules.open_capture) | u8::from(self.rules.confined) << 1);
        b.push(outcome_code(self.outcome));
        let mut flags = u8::from(self.adjudicated) | u8::from(self.resignation_off) << 1;
        if self.improved_value {
            flags |= IMPROVED_VALUE;
        }
        b.push(flags | HARVEST_FORMAT);
        let reason = self.reason.name().as_bytes();
        b.push(reason.len() as u8);
        b.extend_from_slice(reason);
        let start = self.start.to_string();
        b.extend_from_slice(&(start.len() as u16).to_le_bytes());
        b.extend_from_slice(start.as_bytes());
        let layout = self.layout.letters(self.start.board());
        b.push(layout.len() as u8);
        b.extend_from_slice(layout.as_bytes());
        b.extend_from_slice(&self.seed.to_le_bytes());
        b.extend_from_slice(&self.nets[0].to_le_bytes());
        b.extend_from_slice(&self.nets[1].to_le_bytes());
        b.extend_from_slice(&(self.moves.len() as u32).to_le_bytes());
        for m in &self.moves {
            b.push(m.code.mv.from().index() as u8);
            b.push(m.code.mv.to().index() as u8);
            b.push(identity_code(m.code.reveal));
            b.push(match m.code.disclosure {
                None => 0,
                Some(Disclosure::Told(identity)) => identity.index() as u8,
                Some(Disclosure::Unknown) => 7,
            });
            b.push(u8::from(m.full) | u8::from(m.noise) << 1);
            b.extend_from_slice(&m.visits.to_le_bytes());
            for v in [m.root_ev, m.root_draw, m.net_ev, m.net_draw] {
                b.extend_from_slice(&unit(v).to_le_bytes());
            }
            b.extend_from_slice(&(m.moves_left.clamp(0.0, 65535.0) as u16).to_le_bytes());
            write_policy(&mut b, &m.policy);
            b.extend_from_slice(&(m.values.len() as u16).to_le_bytes());
            for &(mv, identity, value, visits) in &m.values {
                b.push(mv.from().index() as u8);
                b.push(mv.to().index() as u8);
                b.push(identity_code(identity));
                b.push(0);
                b.extend_from_slice(&unit(value).to_le_bytes());
                b.extend_from_slice(&(visits.min(65535) as u16).to_le_bytes());
            }
            b.extend_from_slice(&surprise_code(m.surprise).to_le_bytes());
            b.push(m.harvested.len().min(255) as u8);
            for h in m.harvested.iter().take(255) {
                b.push(identity_code(h.reveal));
                b.push(identity_code(h.told));
                b.extend_from_slice(&unit(h.ev).to_le_bytes());
                b.extend_from_slice(&unit(h.draw).to_le_bytes());
                b.extend_from_slice(&(h.visits.min(65535) as u16).to_le_bytes());
                b.extend_from_slice(&surprise_code(h.surprise).to_le_bytes());
                write_policy(&mut b, &h.policy);
            }
        }
        let mut framed = Vec::with_capacity(b.len() + 12);
        framed.extend_from_slice(MAGIC);
        framed.extend_from_slice(&(b.len() as u32).to_le_bytes());
        framed.extend_from_slice(&b);
        framed.extend_from_slice(&(fnv1a(&b) as u32).to_le_bytes());
        framed
    }

    /// Where the games of `bytes` are: the range of each one's payload, the damaged and the
    /// incomplete left out.
    pub fn frames(bytes: &[u8]) -> Vec<std::ops::Range<usize>> {
        let mut frames = Vec::new();
        let mut at = 0usize;
        while at + 12 <= bytes.len() {
            if &bytes[at..at + 4] != MAGIC {
                at += 1;
                continue;
            }
            let length =
                u32::from_le_bytes(bytes[at + 4..at + 8].try_into().expect("4 bytes")) as usize;
            let end = at + 8 + length + 4;
            if end > bytes.len() {
                break;
            }
            let payload = at + 8..at + 8 + length;
            let checksum = u32::from_le_bytes(bytes[end - 4..end].try_into().expect("4 bytes"));
            if fnv1a(&bytes[payload.clone()]) as u32 == checksum {
                frames.push(payload);
                at = end;
            } else {
                at += 1;
            }
        }
        frames
    }

    /// Reads one game's payload.
    pub fn parse(b: &[u8]) -> Result<GameRecord, String> {
        let mut r = Reader { b, at: 0 };
        let rules = r.u8()?;
        let outcome = match r.u8()? {
            0 => Outcome::RedWin,
            1 => Outcome::Draw,
            2 => Outcome::BlackWin,
            other => return Err(format!("bad outcome {other}")),
        };
        let flags = r.u8()?;
        let n = usize::from(r.u8()?);
        let reason: Reason = r.text(n)?.parse().map_err(|_| "bad reason")?;
        let n = usize::from(r.u16()?);
        let start: Position = r.text(n)?.parse().map_err(|e| format!("bad start: {e}"))?;
        let n = usize::from(r.u8()?);
        let letters = r.text(n)?.to_string();
        let layout = Layout::parse(&letters, start.board()).map_err(|e| e.to_string())?;
        let seed = r.u64()?;
        let red = r.u32()?;
        let black = r.u32()?;
        let count = r.u32()? as usize;
        let harvest_format = flags & HARVEST_FORMAT != 0;
        let mut moves = Vec::with_capacity(count.min(4096));
        for _ in 0..count {
            let head = r.take(5)?;
            let mv = Move::new(point(head[0])?, point(head[1])?);
            let reveal = identity_of(head[2])?;
            let disclosure = match head[3] {
                0 => None,
                7 => Some(Disclosure::Unknown),
                code => Some(Disclosure::Told(identity_of(code)?.ok_or("bad disclosure")?)),
            };
            let search_flags = head[4];
            let visits = r.u32()?;
            let root_ev = r.unit()?;
            let root_draw = r.unit()?;
            let net_ev = r.unit()?;
            let net_draw = r.unit()?;
            let moves_left = f32::from(r.u16()?);
            let policy = r.policy()?;
            let n = usize::from(r.u16()?);
            let mut values = Vec::with_capacity(n);
            for _ in 0..n {
                let e = r.take(4)?;
                let mv = Move::new(point(e[0])?, point(e[1])?);
                let identity = identity_of(e[2])?;
                values.push((mv, identity, r.unit()?, u32::from(r.u16()?)));
            }
            let mut surprise = 0.0;
            let mut harvested = Vec::new();
            if harvest_format {
                surprise = r.surprise()?;
                let n = usize::from(r.u8()?);
                for _ in 0..n {
                    let reveal = identity_of(r.u8()?)?;
                    let told = identity_of(r.u8()?)?;
                    let ev = r.unit()?;
                    let draw = r.unit()?;
                    let visits = u32::from(r.u16()?);
                    let surprise = r.surprise()?;
                    let policy = r.policy()?;
                    harvested.push(Harvested { reveal, told, ev, draw, visits, surprise, policy });
                }
            }
            moves.push(MoveRecord {
                code: MoveCode { mv, reveal, disclosure },
                full: search_flags & 1 != 0,
                noise: search_flags & 2 != 0,
                visits,
                root_ev,
                root_draw,
                net_ev,
                net_draw,
                moves_left,
                policy,
                values,
                surprise,
                harvested,
            });
        }
        Ok(GameRecord {
            rules: Ruleset { open_capture: rules & 1 != 0, confined: rules & 2 != 0 },
            start,
            layout,
            seed,
            outcome,
            reason,
            adjudicated: flags & 1 != 0,
            resignation_off: flags & 2 != 0,
            improved_value: flags & IMPROVED_VALUE != 0,
            nets: [red, black],
            moves,
        })
    }

    /// For each move of a game's payload, without reading the rest: whether its search was a
    /// full one, its surprise, and the surprise of each outcome harvested from it. Quick enough
    /// for the training loader to weigh every position of a window by.
    pub fn scan(b: &[u8]) -> Option<Vec<Scanned>> {
        let mut r = Reader { b, at: 2 };
        let flags = r.u8().ok()?;
        let n = usize::from(r.u8().ok()?);
        r.take(n).ok()?;
        let n = usize::from(r.u16().ok()?);
        r.take(n).ok()?;
        let n = usize::from(r.u8().ok()?);
        r.take(n + 16).ok()?;
        let count = r.u32().ok()? as usize;
        let harvest_format = flags & HARVEST_FORMAT != 0;
        let mut moves = Vec::with_capacity(count.min(4096));
        for _ in 0..count {
            let head = r.take(5).ok()?;
            let full = head[4] & 1 != 0;
            r.take(4 + 10).ok()?;
            let n = usize::from(r.u16().ok()?);
            r.take(4 * n).ok()?;
            let n = usize::from(r.u16().ok()?);
            r.take(8 * n).ok()?;
            let mut scanned = Scanned { full, surprise: 0.0, harvested: Vec::new() };
            if harvest_format {
                scanned.surprise = r.surprise().ok()?;
                let n = usize::from(r.u8().ok()?);
                for _ in 0..n {
                    r.take(2 + 6).ok()?;
                    scanned.harvested.push(r.surprise().ok()?);
                    let n = usize::from(r.u16().ok()?);
                    r.take(4 * n).ok()?;
                }
            }
            moves.push(scanned);
        }
        Some(moves)
    }

    /// The games in `bytes`, skipping any that are damaged or incomplete.
    pub fn read_all(bytes: &[u8]) -> Vec<GameRecord> {
        GameRecord::frames(bytes)
            .into_iter()
            .filter_map(|range| GameRecord::parse(&bytes[range]).ok())
            .collect()
    }

    /// The number of moves of a game, from its payload, without reading the moves.
    pub fn moves_in(b: &[u8]) -> Option<usize> {
        let mut at = 3 + 1 + usize::from(*b.get(3)?);
        let start = usize::from(u16::from_le_bytes([*b.get(at)?, *b.get(at + 1)?]));
        at += 2 + start;
        at += 1 + usize::from(*b.get(at)?) + 8 + 8;
        Some(u32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?) as usize)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jieqi_core::{Game, seeded_layout};

    #[test]
    fn games_round_trip_and_damage_is_skipped() {
        let start = Position::start();
        let layout = seeded_layout(&start, "demo").unwrap();
        let mut game = Game::with_layout(start.clone(), layout.clone(), Ruleset::JIEQI).unwrap();
        let mut moves = Vec::new();
        for text in ["h2h9", "b7b0", "h9g9"] {
            let played = *game.play(text.parse().unwrap()).unwrap();
            moves.push(MoveRecord {
                code: played.code,
                full: moves.len() % 2 == 0,
                noise: true,
                visits: 128,
                root_ev: 0.25,
                root_draw: 0.5,
                net_ev: 0.75,
                net_draw: 0.125,
                moves_left: 77.0,
                policy: vec![(played.code.mv, 0.5)],
                values: vec![(played.code.mv, played.code.reveal, 0.5, 64)],
                surprise: 0.25 * moves.len() as f32,
                harvested: vec![Harvested {
                    reveal: Some(PieceType::Chariot),
                    told: None,
                    // Values a 16-bit fraction holds exactly.
                    ev: 1.0,
                    draw: 0.0,
                    visits: 20,
                    surprise: 1.5,
                    policy: vec![(played.code.mv, 1.0)],
                }],
            });
        }
        let record = GameRecord {
            rules: Ruleset::JIEQI,
            start,
            layout,
            seed: 42,
            outcome: Outcome::Draw,
            reason: Reason::Adjudication,
            adjudicated: true,
            resignation_off: false,
            improved_value: true,
            nets: [1, 2],
            moves,
        };
        // Whether the root values are by the improved policy is kept, and older games read as
        // games that are not.
        let older = GameRecord { improved_value: false, ..record.clone() };
        assert!(!GameRecord::read_all(&older.to_bytes())[0].improved_value);
        let mut bytes = record.to_bytes();
        bytes.extend_from_slice(&record.to_bytes());
        let read = GameRecord::read_all(&bytes);
        assert_eq!(read.len(), 2);
        let frames = GameRecord::frames(&bytes);
        assert_eq!(GameRecord::moves_in(&bytes[frames[0].clone()]), Some(3));
        assert_eq!(read[0].moves[0].code, record.moves[0].code);
        assert_eq!(read[0].moves[1].policy[0].0, record.moves[1].policy[0].0);
        assert_eq!(read[0].moves[2].surprise, 0.5);
        assert_eq!(read[0].moves[1].harvested, record.moves[1].harvested);
        assert_eq!(read[0].layout, record.layout);
        assert!(read[0].improved_value && read[0].adjudicated && !read[0].resignation_off);
        let scanned = GameRecord::scan(&bytes[frames[0].clone()]).expect("a game");
        assert_eq!(scanned.len(), 3);
        assert!(scanned[0].full && !scanned[1].full);
        assert_eq!((scanned[1].surprise, scanned[1].harvested.clone()), (0.25, vec![1.5]));
        // A damaged first game is skipped, the second is still read; a cut one is not.
        bytes[30] ^= 0xFF;
        assert_eq!(GameRecord::read_all(&bytes).len(), 1);
        bytes.truncate(bytes.len() - 3);
        assert_eq!(GameRecord::read_all(&bytes).len(), 0);
    }
}
