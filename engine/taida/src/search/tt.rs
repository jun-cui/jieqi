//! The transposition table, shared by every search thread without locks.
//!
//! Each slot is two 64-bit words: the data, and the key XORed with the data. A thread that reads
//! a slot while another writes it sees a key that does not match and treats the slot as empty,
//! so the table needs no locks and stays free of data races.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

use jieqi_core::Move;

use crate::score::{NONE, Score, from_tt};

/// The evaluation stored with a result that has none, as for a position under jiang.
pub const NO_EVAL: Score = NONE;

/// What a stored score says about the true one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bound {
    /// The true score is at most this.
    Upper = 1,
    /// The true score is at least this.
    Lower = 2,
    /// The true score.
    Exact = 3,
}

impl Bound {
    /// How a node's best score bounds its value: from below once it reached `beta`, exactly if
    /// a move on the main line raised alpha (`exact`), else from above.
    #[inline(always)]
    pub fn of(best: Score, beta: Score, exact: bool) -> Bound {
        if best >= beta {
            Bound::Lower
        } else if exact {
            Bound::Exact
        } else {
            Bound::Upper
        }
    }
}

/// What a slot holds.
#[derive(Clone, Copy, Debug)]
pub struct TtEntry {
    /// The best move found, if any.
    pub mv: Option<Move>,
    /// The score, counted from the node for proven results.
    pub score: Score,
    /// The static evaluation, or [`NO_EVAL`].
    pub eval: Score,
    /// The depth the score was searched to.
    pub depth: i32,
    /// How the score bounds the true one.
    pub bound: Bound,
}

impl TtEntry {
    /// The stored score, counted from the root again, if its bound settles a search of the
    /// window `alpha..beta` at `ply`.
    #[inline(always)]
    pub fn cutoff(&self, ply: usize, alpha: Score, beta: Score) -> Option<Score> {
        let score = from_tt(self.score, ply);
        let settles = match self.bound {
            Bound::Exact => true,
            Bound::Lower => score >= beta,
            Bound::Upper => score <= alpha,
        };
        settles.then_some(score)
    }

    /// The value of the position at `ply`, not under jiang, as far as the entry tells: its score,
    /// counted from the root again, where the bound says that the static evaluation is off, else
    /// that evaluation.
    #[inline(always)]
    pub fn estimate(&self, ply: usize) -> Score {
        let score = from_tt(self.score, ply);
        match self.bound {
            Bound::Exact => score,
            Bound::Lower => score.max(self.eval),
            Bound::Upper => score.min(self.eval),
        }
    }
}

#[derive(Default)]
struct Slot {
    check: AtomicU64,
    data: AtomicU64,
}

#[derive(Default)]
#[repr(C, align(64))]
struct Cluster([Slot; 4]);

/// The table.
pub struct TranspositionTable {
    clusters: Vec<Cluster>,
    generation: AtomicU8,
}

const DEPTH_OFFSET: i32 = 8;

fn pack(
    mv: Option<Move>,
    score: Score,
    eval: Score,
    depth: i32,
    bound: Bound,
    generation: u8,
) -> u64 {
    let mv = mv.map_or(0, |m| m.bits()) as u64;
    let score = score.clamp(i16::MIN as i32, i16::MAX as i32) as i16 as u16 as u64;
    let eval = eval.clamp(i16::MIN as i32, i16::MAX as i32) as i16 as u16 as u64;
    let depth = (depth + DEPTH_OFFSET).clamp(1, 255) as u64;
    let flags = (bound as u64) | u64::from(generation & 0x3F) << 2;
    mv | score << 16 | eval << 32 | depth << 48 | flags << 56
}

fn unpack(data: u64) -> TtEntry {
    let bits = (data & 0xFFFF) as u16;
    let bound = match (data >> 56) & 3 {
        1 => Bound::Upper,
        2 => Bound::Lower,
        _ => Bound::Exact,
    };
    TtEntry {
        mv: if bits == 0 { None } else { Move::from_bits(bits) },
        score: (data >> 16) as u16 as i16 as Score,
        eval: (data >> 32) as u16 as i16 as Score,
        depth: ((data >> 48) & 0xFF) as i32 - DEPTH_OFFSET,
        bound,
    }
}

impl TranspositionTable {
    /// A table of about `mb` mebibytes.
    pub fn new(mb: usize) -> TranspositionTable {
        let count = (mb.max(1) << 20) / std::mem::size_of::<Cluster>();
        let mut clusters = Vec::with_capacity(count);
        clusters.resize_with(count, Cluster::default);
        TranspositionTable { clusters, generation: AtomicU8::new(0) }
    }

    /// Empties the table.
    pub fn clear(&self) {
        for cluster in &self.clusters {
            for slot in &cluster.0 {
                slot.data.store(0, Relaxed);
                slot.check.store(0, Relaxed);
            }
        }
        self.generation.store(0, Relaxed);
    }

    /// Marks the start of a new search, so that older entries give way first.
    pub fn new_search(&self) {
        self.generation.fetch_add(1, Relaxed);
    }

    #[inline(always)]
    fn cluster(&self, key: u64) -> &Cluster {
        let index = ((key as u128 * self.clusters.len() as u128) >> 64) as usize;
        &self.clusters[index]
    }

    /// Starts loading the slots of `key` into the cache, for a probe soon after: the search
    /// calls it as soon as it knows where the next move leads, before the move is even made, so
    /// that the load overlaps the work until the probe.
    #[inline(always)]
    pub fn prefetch(&self, key: u64) {
        #[cfg(target_arch = "x86_64")]
        {
            let cluster: *const Cluster = self.cluster(key);
            // SAFETY: prefetching reads nothing and cannot fault; the address is a valid
            // cluster.
            unsafe {
                core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T0 }>(
                    cluster.cast(),
                );
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = key;
    }

    /// What the table holds for `key`, if anything.
    #[inline]
    pub fn probe(&self, key: u64) -> Option<TtEntry> {
        for slot in &self.cluster(key).0 {
            let data = slot.data.load(Relaxed);
            if data != 0 && slot.check.load(Relaxed) ^ data == key {
                return Some(unpack(data));
            }
        }
        None
    }

    /// Stores a result for `key`.
    #[inline]
    pub fn store(
        &self,
        key: u64,
        mv: Option<Move>,
        score: Score,
        eval: Score,
        depth: i32,
        bound: Bound,
    ) {
        let generation = self.generation.load(Relaxed) & 0x3F;
        let cluster = self.cluster(key);
        let mut target = &cluster.0[0];
        let mut worst = i32::MAX;
        for slot in &cluster.0 {
            let data = slot.data.load(Relaxed);
            if data == 0 || slot.check.load(Relaxed) ^ data == key {
                target = slot;
                if data != 0 {
                    let old = unpack(data);
                    // Keep a deeper result for the same position unless this one is exact.
                    if bound != Bound::Exact
                        && old.depth > depth + 3
                        && old_generation(data) == generation
                    {
                        return;
                    }
                    let mv = mv.or(old.mv);
                    let data = pack(mv, score, eval, depth, bound, generation);
                    slot.data.store(data, Relaxed);
                    slot.check.store(key ^ data, Relaxed);
                    return;
                }
                break;
            }
            let age = i32::from(generation.wrapping_sub(old_generation(data)) & 0x3F);
            let value = unpack(data).depth - 8 * age;
            if value < worst {
                worst = value;
                target = slot;
            }
        }
        let data = pack(mv, score, eval, depth, bound, generation);
        target.data.store(data, Relaxed);
        target.check.store(key ^ data, Relaxed);
    }

    /// Per mille of the slots that hold an entry of the current search, from a sample.
    pub fn hashfull(&self) -> u32 {
        let generation = self.generation.load(Relaxed) & 0x3F;
        let sample = self.clusters.len().min(1000);
        let mut used = 0;
        for cluster in &self.clusters[..sample] {
            for slot in &cluster.0 {
                let data = slot.data.load(Relaxed);
                if data != 0 && old_generation(data) == generation {
                    used += 1;
                }
            }
        }
        (used * 1000 / (sample * 4).max(1)) as u32
    }
}

#[inline(always)]
fn old_generation(data: u64) -> u8 {
    ((data >> 58) & 0x3F) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entries_round_trip() {
        let tt = TranspositionTable::new(1);
        let mv = Move::parse("h2e2");
        tt.store(42, mv, -1234, 77, 9, Bound::Lower);
        let e = tt.probe(42).unwrap();
        assert_eq!((e.mv, e.score, e.eval, e.depth, e.bound), (mv, -1234, 77, 9, Bound::Lower));
        assert!(tt.probe(43).is_none());
        tt.store(42, None, 5, NO_EVAL, -1, Bound::Exact);
        let e = tt.probe(42).unwrap();
        assert_eq!((e.mv, e.score, e.eval, e.depth), (mv, 5, NO_EVAL, -1));
    }
}
