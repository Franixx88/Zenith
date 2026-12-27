//! Shared lock-free transposition table for one or many search threads.
//!
//! Each entry is two relaxed atomic words: `key ^ data` and `data`. A torn or
//! concurrent write fails the XOR check and reads as a miss, so a score is
//! never attributed to another position. Four 16-byte entries share one
//! 64-byte cache line. Entries are matched by the full position key only;
//! repetition and 50-move effects are handled by the search, as in other
//! engines, rather than by splitting scores into history contexts.
use super::{Bound, Entry};
use crate::board::{Move, Piece};
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering::Relaxed},
};

const WAYS: usize = 4;
const VALID: u64 = 1 << 50;

// The only unsafe operation outside the NNUE kernels: a cache hint.
#[allow(unsafe_code)]
mod hint {
    #[inline(always)]
    pub fn prefetch<T>(value: &T) {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: PREFETCHT0 is a hint. It never faults, writes nothing and
        // reads nothing the program observes; SSE is part of x86-64. The
        // address comes from a live reference.
        unsafe {
            use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
            _mm_prefetch::<_MM_HINT_T0>(std::ptr::from_ref(value).cast::<i8>());
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = value;
    }
}

#[repr(C, align(64))]
#[derive(Default)]
struct Bucket {
    slots: [[AtomicU64; 2]; WAYS],
}

impl Bucket {
    fn load(&self, way: usize) -> Entry {
        let check = self.slots[way][0].load(Relaxed);
        let data = self.slots[way][1].load(Relaxed);
        unpack(check ^ data, data)
    }

    fn store(&self, way: usize, entry: Entry) {
        if let Some(data) = pack(entry) {
            self.slots[way][1].store(data, Relaxed);
            self.slots[way][0].store(entry.key ^ data, Relaxed);
        }
    }

    fn clear(&self) {
        for word in self.slots.iter().flatten() {
            word.store(0, Relaxed);
        }
    }
}

pub(super) struct Table {
    buckets: Arc<[Bucket]>,
    mask: usize,
}

pub(super) struct Probe {
    pub entry: Option<Entry>,
    /// The key was absent and all four ways held other positions.
    pub collision: bool,
}

impl Table {
    pub fn new(bytes: usize) -> Self {
        let available = (bytes / std::mem::size_of::<Bucket>()).max(1);
        let buckets = 1usize << (usize::BITS - 1 - available.leading_zeros());
        Self {
            buckets: (0..buckets).map(|_| Bucket::default()).collect(),
            mask: buckets - 1,
        }
    }

    /// Another handle to the same storage, for a Lazy SMP helper.
    pub fn shared_clone(&self) -> Self {
        Self {
            buckets: Arc::clone(&self.buckets),
            mask: self.mask,
        }
    }

    pub fn clear(&self) {
        self.buckets.iter().for_each(Bucket::clear);
    }

    /// Starts loading the bucket of `key` into the cache. The search calls it
    /// as soon as a child's key is known, so the child's probe rarely waits
    /// for memory. Only a hint: it changes no result.
    #[inline]
    pub fn prefetch(&self, key: u64) {
        hint::prefetch(&self.buckets[key as usize & self.mask]);
    }

    pub fn probe(&self, key: u64) -> Probe {
        let bucket = &self.buckets[key as usize & self.mask];
        let mut full = true;
        for way in 0..WAYS {
            let entry = bucket.load(way);
            if entry.valid && entry.key == key {
                return Probe {
                    entry: Some(entry),
                    collision: false,
                };
            }
            full &= entry.valid;
        }
        Probe {
            entry: None,
            collision: full,
        }
    }

    /// Returns true when a valid entry of another position was evicted.
    pub fn write(&self, mut new: Entry) -> bool {
        if pack(new).is_none() {
            return false;
        }
        let bucket = &self.buckets[new.key as usize & self.mask];
        let entries: [Entry; WAYS] = std::array::from_fn(|way| bucket.load(way));
        if let Some(way) = entries
            .iter()
            .position(|old| old.valid && old.key == new.key)
        {
            let old = entries[way];
            if new.best.is_none() {
                new.best = old.best;
            }
            // Keep a much deeper result from this search; remember PV status.
            if old.generation == new.generation
                && old.depth > new.depth + 3
                && new.bound != Bound::Exact
            {
                if new.pv && !old.pv {
                    bucket.store(way, Entry { pv: true, ..old });
                }
                return false;
            }
            new.pv |= old.pv;
            bucket.store(way, new);
            return false;
        }
        let way = entries.iter().position(|e| !e.valid).unwrap_or_else(|| {
            (0..WAYS)
                .min_by_key(|&way| {
                    let old = entries[way];
                    i32::from(old.depth) + 4 * i32::from(old.bound == Bound::Exact)
                        - 8 * i32::from(new.generation.wrapping_sub(old.generation))
                })
                .unwrap()
        });
        bucket.store(way, new);
        entries[way].valid
    }

    #[cfg(test)]
    pub fn iter(&self) -> std::vec::IntoIter<Entry> {
        self.buckets
            .iter()
            .flat_map(|bucket| (0..WAYS).map(|way| bucket.load(way)))
            .collect::<Vec<_>>()
            .into_iter()
    }
}

// data: move 0..15 | score 15..31 | depth 31..39 | generation 39..47 |
// bound 47..49 | pv 49 | valid 50. Out-of-range metadata is rejected.
fn pack(entry: Entry) -> Option<u64> {
    if !entry.valid || !(0..=255).contains(&entry.depth) || i16::try_from(entry.score).is_err() {
        return None;
    }
    let mv = match entry.best {
        None => 0,
        Some(mv) => {
            if mv.from >= 64 || mv.to >= 64 || mv.from == mv.to {
                return None;
            }
            let promotion = match mv.promotion {
                None => 0,
                Some(Piece::Knight) => 1,
                Some(Piece::Bishop) => 2,
                Some(Piece::Rook) => 3,
                Some(Piece::Queen) => 4,
                _ => return None,
            };
            u64::from(mv.from) | (u64::from(mv.to) << 6) | (promotion << 12)
        }
    };
    let bound = match entry.bound {
        Bound::Exact => 0,
        Bound::Lower => 1,
        Bound::Upper => 2,
    };
    Some(
        mv | ((entry.score as i16 as u16 as u64) << 15)
            | ((entry.depth as u64) << 31)
            | (u64::from(entry.generation) << 39)
            | (bound << 47)
            | (u64::from(entry.pv) << 49)
            | VALID,
    )
}

// Total for arbitrary words: a torn pair decodes to some entry whose key does
// not match the probe, or to an invalid entry. Never panics.
fn unpack(key: u64, data: u64) -> Entry {
    if data & VALID == 0 || data >> 51 != 0 {
        return Entry::default();
    }
    let bound = match (data >> 47) & 3 {
        0 => Bound::Exact,
        1 => Bound::Lower,
        2 => Bound::Upper,
        _ => return Entry::default(),
    };
    let encoded = data & 0x7fff;
    let best = if encoded == 0 {
        None
    } else {
        let promotion = match encoded >> 12 {
            0 => None,
            1 => Some(Piece::Knight),
            2 => Some(Piece::Bishop),
            3 => Some(Piece::Rook),
            4 => Some(Piece::Queen),
            _ => return Entry::default(),
        };
        Some(Move {
            from: (encoded & 63) as u8,
            to: ((encoded >> 6) & 63) as u8,
            promotion,
        })
    };
    Entry {
        key,
        score: i32::from((data >> 15) as u16 as i16),
        depth: ((data >> 31) & 255) as i16,
        generation: ((data >> 39) & 255) as u8,
        bound,
        best,
        valid: true,
        pv: data & (1 << 49) != 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn entry(key: u64, generation: u8, depth: i16) -> Entry {
        Entry {
            key,
            generation,
            depth,
            valid: true,
            ..Entry::default()
        }
    }

    #[test]
    fn four_colliding_keys_share_one_cache_line() {
        assert_eq!(std::mem::size_of::<Bucket>(), 64);
        assert_eq!(std::mem::align_of::<Bucket>(), 64);
        let table = Table::new(64);
        for key in 0..4 {
            table.write(entry(key, 0, if key == 0 { 20 } else { 8 }));
        }
        for key in 0..4 {
            assert!(table.probe(key).entry.is_some());
        }
        assert!(table.probe(4).collision);
        let shared = table.shared_clone();
        assert!(shared.probe(3).entry.is_some());
        shared.clear();
        assert!(table.iter().all(|e| !e.valid));
    }

    #[test]
    fn replacement_prefers_aged_shallow_entries_and_wraps_age() {
        let table = Table::new(64);
        table.write(entry(0, 255, 2));
        for key in 1..4 {
            table.write(entry(key, 0, 20));
        }
        assert!(table.write(entry(4, 0, 10)));
        assert!(table.probe(0).entry.is_none());
        for key in 1..=4 {
            assert!(table.probe(key).entry.is_some());
        }
    }

    #[test]
    fn same_key_keeps_deeper_result_move_and_pv_tag() {
        let table = Table::new(64);
        let mv = Move {
            from: 12,
            to: 28,
            promotion: None,
        };
        table.write(Entry {
            score: 123,
            bound: Bound::Lower,
            best: Some(mv),
            ..entry(17, 3, 20)
        });
        table.write(Entry {
            pv: true,
            score: -500,
            bound: Bound::Upper,
            ..entry(17, 3, 2)
        });
        let marked = table.probe(17).entry.unwrap();
        assert!(marked.pv);
        assert_eq!((marked.depth, marked.score), (20, 123));
        table.write(Entry {
            score: 456,
            bound: Bound::Exact,
            ..entry(17, 3, 21)
        });
        let updated = table.probe(17).entry.unwrap();
        assert!(updated.pv);
        assert_eq!((updated.depth, updated.score), (21, 456));
        assert_eq!(updated.best, Some(mv), "a move-less write keeps the move");
        // A new search may overwrite a deep stale entry.
        table.write(Entry {
            score: 7,
            bound: Bound::Upper,
            ..entry(17, 4, 1)
        });
        assert_eq!(table.probe(17).entry.unwrap().score, 7);
    }

    #[test]
    fn packed_fields_roundtrip_and_invalid_ranges_are_rejected() {
        for promotion in [
            None,
            Some(Piece::Knight),
            Some(Piece::Bishop),
            Some(Piece::Rook),
            Some(Piece::Queen),
        ] {
            let e = Entry {
                key: u64::MAX,
                score: -30127,
                depth: 255,
                generation: 255,
                bound: Bound::Upper,
                pv: true,
                best: Some(Move {
                    from: 48,
                    to: 57,
                    promotion,
                }),
                valid: true,
            };
            let data = pack(e).unwrap();
            let decoded = unpack(e.key, data);
            assert_eq!(decoded.key, e.key);
            assert_eq!(decoded.score, e.score);
            assert_eq!(decoded.depth, e.depth);
            assert_eq!(decoded.generation, e.generation);
            assert_eq!(decoded.bound as u8, e.bound as u8);
            assert_eq!(decoded.best, e.best);
            assert_eq!(decoded.pv, e.pv);
        }
        let mut e = entry(0, 0, 256);
        assert!(pack(e).is_none());
        e.depth = -1;
        assert!(pack(e).is_none());
        e.depth = 0;
        e.score = 32768;
        assert!(pack(e).is_none());
        assert!(!unpack(0, pack(entry(0, 0, 1)).unwrap() | (1 << 51)).valid);
        let table = Table::new(64);
        assert!(!table.write(Entry {
            score: 40_000,
            ..entry(9, 0, 3)
        }));
        assert!(table.probe(9).entry.is_none());
    }

    #[test]
    fn mismatched_key_and_data_words_read_as_a_miss() {
        let table = Table::new(64);
        let a = Entry {
            score: 111,
            ..entry(0x1234_5678_9abc_def0, 0, 5)
        };
        let b = Entry {
            score: -222,
            ..entry(0x0fed_cba9_8765_4320, 1, 9)
        };
        table.write(a);
        let bucket = &table.buckets[a.key as usize & table.mask];
        let way = (0..WAYS).find(|&w| bucket.load(w).key == a.key).unwrap();
        // Simulate a torn write: only the data word of `b` landed.
        bucket.slots[way][1].store(pack(b).unwrap(), Relaxed);
        assert!(table.probe(a.key).entry.is_none());
        assert!(table.probe(b.key).entry.is_none());
    }

    #[test]
    fn concurrent_publication_never_accepts_torn_metadata() {
        let table = Table::new(64 * 16);
        let mut handles = vec![];
        for worker in 0..4 {
            let shared = table.shared_clone();
            handles.push(std::thread::spawn(move || {
                for i in 0..20000u64 {
                    let key = ((i * 13 + worker) % 64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                    let small = key >> 58;
                    let e = Entry {
                        score: small as i32 * 97 - 3000,
                        pv: small % 2 == 0,
                        ..entry(key, small as u8, (small % 120 + 1) as i16)
                    };
                    shared.write(e);
                    if let Some(actual) = shared.probe(key).entry {
                        assert_eq!(actual.score, e.score);
                        assert_eq!(actual.depth, e.depth);
                        assert_eq!(actual.generation, e.generation);
                    }
                }
            }));
        }
        for handle in handles {
            handle.join().unwrap();
        }
    }
}
