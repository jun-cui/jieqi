//! The evaluation cache: outputs of the network by the hash of their input.
//!
//! Its key is the hash of the input itself (see [`crate::encode::encode`]), so two lookups share
//! an entry exactly when the network would see the same thing. It is shared by every search of
//! a process: self-play's thousand games start from the same position, and to the network their
//! first moves look alike.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use crate::net::Evaluation;

const SHARDS: usize = 64;

/// The cache.
pub struct Cache {
    shards: Vec<Mutex<Shard>>,
    per_shard: usize,
}

#[derive(Default)]
struct Shard {
    recent: HashMap<u64, Arc<Evaluation>>,
    older: HashMap<u64, Arc<Evaluation>>,
}

impl Cache {
    /// A cache of about `entries` evaluations. When a shard is full its older half is dropped,
    /// so entries in use survive.
    pub fn new(entries: usize) -> Cache {
        let per_shard = (entries / SHARDS / 2).max(16);
        Cache { shards: (0..SHARDS).map(|_| Mutex::new(Shard::default())).collect(), per_shard }
    }

    /// A cache of about `mb` MiB.
    pub fn with_mb(mb: usize) -> Cache {
        // About 1.5 KiB an entry: a position's policy and action values with the map's own.
        Cache::new(mb * 1024 * 1024 / 1536)
    }

    fn shard(&self, key: u64) -> std::sync::MutexGuard<'_, Shard> {
        let shard = &self.shards[(key >> 58) as usize % SHARDS];
        shard.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// The evaluation of the input with this hash, if it is kept.
    pub fn get(&self, key: u64) -> Option<Arc<Evaluation>> {
        let mut shard = self.shard(key);
        if let Some(found) = shard.recent.get(&key) {
            return Some(found.clone());
        }
        let found = shard.older.remove(&key)?;
        shard.recent.insert(key, found.clone());
        Some(found)
    }

    /// Keeps an evaluation.
    pub fn put(&self, key: u64, evaluation: Arc<Evaluation>) {
        let per_shard = self.per_shard;
        let mut shard = self.shard(key);
        shard.recent.insert(key, evaluation);
        if shard.recent.len() > per_shard {
            let recent = std::mem::take(&mut shard.recent);
            shard.older = recent;
        }
    }

    /// The evaluations held.
    pub fn len(&self) -> usize {
        self.shards
            .iter()
            .map(|shard| {
                let shard = shard.lock().unwrap_or_else(|p| p.into_inner());
                shard.recent.len() + shard.older.len()
            })
            .sum()
    }

    /// Whether it holds none.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Forgets everything, as after a change of network.
    pub fn clear(&self) {
        for shard in &self.shards {
            let mut shard = shard.lock().unwrap_or_else(|p| p.into_inner());
            shard.recent.clear();
            shard.older.clear();
        }
    }
}
