//! A map of bounded size that drops its least recently used entry when full,
//! for the structural cache ([`crate::cache`]) and the executables of each
//! core (`engine::pjrt`, where dropping an entry drops its PJRT executable).
//! It counts its hits, misses and evictions for the diagnostics.

use std::borrow::Borrow;
use std::collections::HashMap;
use std::hash::Hash;

/// An entry and when it was last used.
struct Slot<V> {
    value: V,
    used: u64,
}

/// What an [`Lru`] holds and has done since it was made.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Stats {
    pub(crate) entries: usize,
    pub(crate) hits: u64,
    pub(crate) misses: u64,
    pub(crate) evictions: u64,
}

impl std::iter::Sum for Stats {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::default(), |a, b| Self {
            entries: a.entries + b.entries,
            hits: a.hits + b.hits,
            misses: a.misses + b.misses,
            evictions: a.evictions + b.evictions,
        })
    }
}

/// A least-recently-used map of at most `capacity` entries.
pub(crate) struct Lru<K, V> {
    entries: HashMap<K, Slot<V>>,
    /// Counts uses, so that the least recently used entry is the one with the
    /// smallest `used`.
    clock: u64,
    /// At least 1.
    capacity: usize,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl<K: Hash + Eq + Clone, V> Lru<K, V> {
    /// An empty map of at most `capacity` entries (at least one).
    pub(crate) fn new(capacity: usize) -> Self {
        let capacity = capacity.max(1);
        Self { entries: HashMap::new(), clock: 0, capacity, hits: 0, misses: 0, evictions: 0 }
    }

    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    /// The value of `key`, which becomes the most recently used.
    pub(crate) fn get<Q>(&mut self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let used = self.tick();
        let Some(slot) = self.entries.get_mut(key) else {
            self.misses += 1;
            return None;
        };
        self.hits += 1;
        slot.used = used;
        Some(&slot.value)
    }

    /// Keeps `value` for `key`, dropping the least recently used entry if the
    /// map is full, and gives it back.
    pub(crate) fn insert(&mut self, key: K, value: V) -> &V {
        if !self.entries.contains_key(&key) && self.entries.len() >= self.capacity {
            let oldest =
                self.entries.iter().min_by_key(|(_, slot)| slot.used).map(|(k, _)| k.clone());
            if let Some(oldest) = oldest {
                self.entries.remove(&oldest);
                self.evictions += 1;
            }
        }
        let used = self.tick();
        &self.entries.entry(key).insert_entry(Slot { value, used }).into_mut().value
    }

    /// The keys held, in no particular order.
    pub(crate) fn keys(&self) -> impl Iterator<Item = &K> {
        self.entries.keys()
    }

    /// The number of entries and the counts so far.
    pub(crate) fn stats(&self) -> Stats {
        Stats {
            entries: self.entries.len(),
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::Lru;

    struct Tracked(Arc<AtomicUsize>);

    impl Drop for Tracked {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn eviction_drops_the_least_recently_used_value() {
        let drops = Arc::new(AtomicUsize::new(0));
        let mut cache = Lru::<String, _>::new(2);
        cache.insert("a".into(), Tracked(drops.clone()));
        cache.insert("b".into(), Tracked(drops.clone()));
        assert!(cache.get("a").is_some());
        cache.insert("c".into(), Tracked(drops.clone()));
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        assert!(cache.get("b").is_none());
        assert!(cache.get("a").is_some());
        let stats = cache.stats();
        assert_eq!((stats.entries, stats.hits, stats.misses, stats.evictions), (2, 2, 1, 1));
        drop(cache);
        assert_eq!(drops.load(Ordering::SeqCst), 3);
    }
}
