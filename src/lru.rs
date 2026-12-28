//! Bounded least-recently-used (LRU) cache shared by directory listings, tree baskets, and remote file blocks.

use std::collections::{HashMap, VecDeque};

/// Keyed LRU cache bounded by both entry count and caller-defined item size (typically bytes).
pub(crate) struct Lru<V> {
    entries: HashMap<u64, Entry<V>>,
    /// Chronological access log `(key, tick)` (oldest first); stale entries are skipped on eviction.
    uses: VecDeque<(u64, u64)>,
    tick: u64,
    size: usize,
}

struct Entry<V> {
    value: V,
    size: usize,
    /// Tick of the most recent access.
    used: u64,
}

impl<V> Default for Lru<V> {
    fn default() -> Self {
        Lru {
            entries: HashMap::new(),
            uses: VecDeque::new(),
            tick: 0,
            size: 0,
        }
    }
}

impl<V: Clone> Lru<V> {
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    /// Sum of sizes of all resident entries.
    pub(crate) fn size(&self) -> usize {
        self.size
    }

    /// Return whether `key` is resident without updating its recency.
    pub(crate) fn contains(&self, key: u64) -> bool {
        self.entries.contains_key(&key)
    }

    pub(crate) fn get(&mut self, key: u64) -> Option<V> {
        let entry = self.entries.get_mut(&key)?;
        self.tick += 1;
        entry.used = self.tick;
        let value = entry.value.clone();
        self.uses.push_back((key, self.tick));
        self.forget_old_uses();
        Some(value)
    }

    /// Insert `value` under `key`, evicting least-recently-used entries until count `<= most` and
    /// total size `<= most_size`. Entries with `size > most_size` are not cached.
    pub(crate) fn insert(
        &mut self,
        key: u64,
        value: V,
        size: usize,
        most: usize,
        most_size: usize,
    ) {
        if size > most_size {
            return;
        }
        self.tick += 1;
        let used = self.tick;
        if let Some(old) = self.entries.insert(key, Entry { value, size, used }) {
            self.size -= old.size;
        }
        self.size += size;
        self.uses.push_back((key, used));
        while self.entries.len() > most || self.size > most_size {
            let Some((key, used)) = self.uses.pop_front() else {
                break;
            };
            if self.entries.get(&key).is_some_and(|e| e.used == used) {
                let dropped = self.entries.remove(&key);
                self.size -= dropped.map_or(0, |entry| entry.size);
            }
        }
        self.forget_old_uses();
    }

    /// Compact stale access-log entries once the log exceeds 4x the live entry count.
    fn forget_old_uses(&mut self) {
        if self.uses.len() > self.entries.len().saturating_mul(4).max(64) {
            let entries = &self.entries;
            self.uses
                .retain(|(key, used)| entries.get(key).is_some_and(|e| e.used == *used));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_value_used_longest_ago_goes_first() {
        let mut lru = Lru::default();
        for key in 0..3 {
            lru.insert(key, key * 10, 10, 3, 100);
        }
        assert_eq!(lru.get(0), Some(0));
        assert!(lru.contains(1), "looking does not use it");
        lru.insert(3, 30, 10, 3, 100); // one too many: 1 goes
        assert_eq!((lru.get(1), lru.len(), lru.size()), (None, 3, 30));
        lru.insert(4, 40, 85, 3, 100); // too large with the others: 2 and 0 go
        assert_eq!((lru.get(2), lru.get(0), lru.get(3)), (None, None, Some(30)));
        assert_eq!(lru.size(), 95);
        lru.insert(5, 50, 101, 3, 100); // larger than everything together may be
        assert_eq!((lru.get(5), lru.get(4)), (None, Some(40)));
        lru.insert(4, 41, 5, 3, 100); // in place of the old one
        assert_eq!((lru.get(4), lru.len(), lru.size()), (Some(41), 2, 15));
    }

    #[test]
    fn uses_do_not_pile_up() {
        let mut lru = Lru::default();
        lru.insert(1, (), 1, 10, 10);
        lru.insert(2, (), 1, 10, 10);
        for _ in 0..10_000 {
            assert!(lru.get(2).is_some());
        }
        assert!(lru.uses.len() <= 65, "{} uses kept", lru.uses.len());
        lru.insert(3, (), 1, 2, 10);
        assert!(!lru.contains(1), "1 was used longest ago");
        assert!(lru.contains(2));
    }
}
