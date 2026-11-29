//! A lock-free concurrent skip list (Pugh's structure, CAS-linked towers) keyed by any ordered `K`,
//! with a `Record<V>` slot.
//!
//! Nothing is freed until the list drops: not a node, nor a value that another replaced, which a
//! reader may still be reading. A memtable lives only until it's flushed, so what it keeps
//! meanwhile is bounded by that.
//!
//! # Memory ordering
//!
//! A node is published by the `AcqRel` CAS that links it in at level 0, and each higher level's CAS
//! publishes it there; every load of a link is `Acquire`. So a node's key, value pointer and
//! outgoing links, stored `Relaxed` before the CAS that makes it reachable at a level, are seen by
//! whoever follows a link to it. Levels are linked bottom-up, so a reader that reached a node at a
//! higher level has also seen its lower links. A value swapped in is published the same way, by an
//! `AcqRel` swap that readers' `Acquire` loads pair with.
//!
//! `len` orders nothing: it's `Relaxed`, a count for a capacity hint and for deciding when to
//! flush. `highest_used_level` is `AcqRel`, which is more than it needs: a reader that sees a level
//! before its links only reads nulls there. The retired list is pushed with `Release` but only read
//! in `Drop`, whose `&mut self` already orders it after every push, so its loads are `Relaxed`.

use std::ptr;
use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};

const MAX_HEIGHT: usize = 32;

/// What a key holds: its row, or a tombstone marking it deleted.
#[derive(Debug, Clone, PartialEq)]
pub enum Record<V> {
    Present(V),
    Tombstone,
}

/// A tower node for one real key. `next[i]` points to the next node at level `i`, or null at the
/// end of that level's list. `next` is allocated with exactly as many slots as this node's height.
struct Node<K, V> {
    key: K,
    value: AtomicPtr<Record<V>>,
    next: Box<[AtomicPtr<Node<K, V>>]>,
}

impl<K, V> Node<K, V> {
    fn new(key: K, value: Record<V>, height: usize) -> *mut Node<K, V> {
        let next = (0..height).map(|_| AtomicPtr::new(ptr::null_mut())).collect();
        Box::into_raw(Box::new(Node {
            key,
            value: AtomicPtr::new(Box::into_raw(Box::new(value))),
            next,
        }))
    }
}

/// A random height for a new tower, geometrically distributed (P(height > h) = 2^-h), capped at
/// `MAX_HEIGHT`. The number of consecutive low 0-bits in a random word is exactly that
/// distribution, so one random `u32` and a
/// `trailing_zeros()` count gives it directly; setting bit `MAX_HEIGHT - 1`
/// first caps it.
fn random_height() -> usize {
    let bits: u32 = rand::random();
    (bits | (1u32 << (MAX_HEIGHT - 1))).trailing_zeros() as usize + 1
}

/// A predecessor position while walking the list: either the virtual head (before every real key)
/// or a real node.
enum Predecessor<K, V> {
    Head,
    Node(*mut Node<K, V>),
}

// Not derived: the derive would require `K: Copy, V: Copy`, though only a pointer is copied.
impl<K, V> Clone for Predecessor<K, V> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<K, V> Copy for Predecessor<K, V> {}

impl<K, V> Predecessor<K, V> {
    /// The `next` tower slot at `level` for this position.
    fn next(
        self,
        head: &[AtomicPtr<Node<K, V>>; MAX_HEIGHT],
        level: usize,
    ) -> &AtomicPtr<Node<K, V>> {
        match self {
            Predecessor::Head => &head[level],
            // SAFETY: nodes are freed only in `Drop`, which the caller's borrow of the list
            // excludes.
            Predecessor::Node(node) => unsafe { &(*node).next[level] },
        }
    }
}

/// A value another replaced at its key, kept until the list drops.
struct Retired<V> {
    value: *mut Record<V>,
    next: *mut Retired<V>,
}

/// What `find` returns for each level.
type Predecessors<K, V> = [Predecessor<K, V>; MAX_HEIGHT];
type Successors<K, V> = [*mut Node<K, V>; MAX_HEIGHT];

/// Lock-free skip list. `head[i]` is the entry point into level `i`'s list.
pub struct SkipList<K, V> {
    head: [AtomicPtr<Node<K, V>>; MAX_HEIGHT],
    highest_used_level: AtomicUsize,
    len: AtomicUsize,
    /// The values replaced so far, newest first.
    retired: AtomicPtr<Retired<V>>,
}

// SAFETY: the list owns its keys and values, and the raw pointers are to what it owns, so moving it
// to another thread moves only those, which `K: Send, V: Send` allows.
unsafe impl<K: Send, V: Send> Send for SkipList<K, V> {}
// SAFETY: links and value slots only change by atomic operations, and nothing is freed until
// `Drop`. Through `&SkipList`, threads move keys and values in (`Send`), compare keys by reference
// at once (`K: Sync`), and clone keys and values by reference at once (`Sync`).
unsafe impl<K: Send + Sync, V: Send + Sync> Sync for SkipList<K, V> {}

impl<K: Ord, V> SkipList<K, V> {
    #[must_use]
    pub(crate) fn new() -> Self {
        SkipList {
            head: std::array::from_fn(|_| AtomicPtr::new(ptr::null_mut())),
            highest_used_level: AtomicUsize::new(1),
            len: AtomicUsize::new(0),
            retired: AtomicPtr::new(ptr::null_mut()),
        }
    }

    /// Starting from `*predecessor` at `level`, walks right while the next node's key is `< key`.
    /// Returns the first node whose key is `>= key` (the successor, possibly null), having advanced
    /// `*predecessor` to that successor's immediate left neighbor at this level.
    fn walk_to(
        predecessor: &mut Predecessor<K, V>,
        level: usize,
        key: &K,
        head: &[AtomicPtr<Node<K, V>>; MAX_HEIGHT],
    ) -> *mut Node<K, V> {
        let mut current = predecessor.next(head, level).load(Ordering::Acquire);
        // SAFETY: nodes are freed only in `Drop`, which the borrow of `head` excludes, and a node's
        // key never changes once it's linked in.
        while !current.is_null() && unsafe { &(*current).key } < key {
            *predecessor = Predecessor::Node(current);
            current = predecessor.next(head, level).load(Ordering::Acquire);
        }
        current
    }

    /// Finds, for each level, the last position whose key is strictly less than `key`
    /// (`predecessors[i]`) and the first node whose key is `>= key` (`successors[i]`, possibly
    /// null).
    /// Standard lock-free skip list search: walk right while the next key is too small, then drop
    /// down a level.
    fn find(&self, key: &K) -> (Predecessors<K, V>, Successors<K, V>) {
        let mut predecessors = [Predecessor::Head; MAX_HEIGHT];
        let mut successors = [ptr::null_mut(); MAX_HEIGHT];

        let top = self.highest_used_level.load(Ordering::Acquire);
        let mut predecessor = Predecessor::Head;
        for level in (0..top).rev() {
            successors[level] = Self::walk_to(&mut predecessor, level, key, &self.head);
            predecessors[level] = predecessor;
        }
        (predecessors, successors)
    }

    /// Inserts `value` at `key`, or overwrites the value already stored at `key` if one exists.
    pub fn insert(&self, key: K, value: Record<V>) {
        let new_height = random_height();

        let (predecessors, successors) = self.find(&key);

        // Key already present: swap its value pointer in place instead of linking a second node in
        // for the same key.
        let existing = successors[0];
        // SAFETY: nodes are freed only in `Drop`, which `&self` excludes.
        if !existing.is_null() && unsafe { &(*existing).key } == &key {
            let new_value = Box::into_raw(Box::new(value));
            // SAFETY: as above.
            let old_value = unsafe { (*existing).value.swap(new_value, Ordering::AcqRel) };
            self.retire(old_value);
            return;
        }

        // Build a new node. `key` moves into it, so the retry paths below borrow it back out of the
        // node rather than keeping a copy, which also keeps this working for a key type that isn't
        // `Copy`.
        let node = Node::new(key, value, new_height);
        // SAFETY: `node` is not linked in at any level yet, so no other thread can observe it, and
        // its key is never mutated after construction.
        let key = unsafe { &(*node).key };
        let links = unsafe { &(*node).next };
        for (link, successor) in links.iter().zip(successors) {
            // Relaxed: the CAS that links the node in at this level publishes it.
            link.store(successor, Ordering::Relaxed);
        }

        // Level 0 is what makes the insert visible, so it's linked in first and separately from the
        // rest: a lost CAS there can mean another writer raced us for this exact key, in which case
        // there's already a node sitting right where we're looking: overwrite it in place instead
        // of linking a duplicate.
        let mut level_zero_predecessor = predecessors[0];
        let mut level_zero_successor = successors[0];
        loop {
            let inserted = level_zero_predecessor.next(&self.head, 0).compare_exchange(
                level_zero_successor,
                node,
                Ordering::AcqRel,
                Ordering::Acquire,
            );
            if inserted.is_ok() {
                break;
            }
            level_zero_successor = Self::walk_to(&mut level_zero_predecessor, 0, key, &self.head);
            // SAFETY: nodes are freed only in `Drop`, which `&self` excludes.
            if !level_zero_successor.is_null() && unsafe { &(*level_zero_successor).key } == key {
                // SAFETY: `node` was never linked in at any level (level 0 never succeeded), so no
                // other thread can have observed or followed a pointer to it. Recover `value` out
                // of it (rather than cloning) to swap into the existing node.
                let mut node = unsafe { Box::from_raw(node) };
                let value = unsafe { Box::from_raw(*node.value.get_mut()) };
                // SAFETY: nodes are freed only in `Drop`, which `&self` excludes.
                let old_value = unsafe {
                    (*level_zero_successor).value.swap(Box::into_raw(value), Ordering::AcqRel)
                };
                self.retire(old_value);
                return;
            }
            // SAFETY: `node` is still unlinked, so only this thread sees it. Relaxed: the CAS that
            // links it in publishes it.
            unsafe {
                (*node).next[0].store(level_zero_successor, Ordering::Relaxed);
            }
        }

        // The new node is officially in the list! Relaxed: `len` is only a count.
        self.len.fetch_add(1, Ordering::Relaxed);

        // Now that the node is definitely being linked in (not overwriting an existing key), raise
        // the list's visible height if this tower is taller than anything inserted so far, so
        // `find` (here and on other threads) will actually descend through the new top levels once
        // they're linked below.
        let mut highest_used_level = self.highest_used_level.load(Ordering::Acquire);
        while new_height > highest_used_level {
            match self.highest_used_level.compare_exchange_weak(
                highest_used_level,
                new_height,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(observed) => highest_used_level = observed,
            }
        }

        // Link the remaining levels bottom-up. Each is CAS'd in independently, retrying (by
        // re-walking right from the last known predecessor) until it wins.
        for level in 1..new_height {
            let mut predecessor = predecessors[level];
            let mut successor = successors[level];
            loop {
                let inserted = predecessor.next(&self.head, level).compare_exchange(
                    successor,
                    node,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                );
                if inserted.is_ok() {
                    break;
                }
                successor = Self::walk_to(&mut predecessor, level, key, &self.head);
                // SAFETY: `node` is linked in, but freed only in `Drop`, which
                // `&self` excludes; and no reader follows its link at `level`
                // until the CAS above links it in there. Relaxed: that CAS publishes it.
                unsafe {
                    (*node).next[level].store(successor, Ordering::Relaxed);
                }
            }
        }
    }

    /// Keeps `value`, which another just replaced, until the list drops: a reader that loaded it
    /// before may still be reading it.
    fn retire(&self, value: *mut Record<V>) {
        let retired = Box::into_raw(Box::new(Retired { value, next: ptr::null_mut() }));
        // Relaxed: only `Drop` reads the list, and `&mut self` orders it.
        let mut newest = self.retired.load(Ordering::Relaxed);
        loop {
            // SAFETY: `retired` isn't in the list yet, so no other thread can see it.
            unsafe { (*retired).next = newest };
            match self.retired.compare_exchange_weak(
                newest,
                retired,
                Ordering::Release,
                Ordering::Relaxed,
            ) {
                Ok(_) => return,
                Err(observed) => newest = observed,
            }
        }
    }

    /// How many keys the list holds; with inserts in flight, a count of some of them.
    pub fn len(&self) -> usize {
        // Relaxed: a count, which orders nothing.
        self.len.load(Ordering::Relaxed)
    }

    /// Snapshot of all entries in ascending key order. Lock-free readers don't get a linearizable
    /// snapshot for free, so this walks level 0 and returns whatever was linked in at the time each
    /// pointer was read.
    pub fn snapshot(&self) -> Vec<(K, Record<V>)>
    where
        K: Clone,
        V: Clone,
    {
        let mut result = Vec::with_capacity(self.len());
        let mut current = self.head[0].load(Ordering::Acquire);
        while !current.is_null() {
            // SAFETY: nodes and values, even replaced ones, are freed only in `Drop`, which `&self`
            // excludes.
            let value_ptr = unsafe { (*current).value.load(Ordering::Acquire) };
            // SAFETY: as above.
            result.push((unsafe { (*current).key.clone() }, unsafe { (*value_ptr).clone() }));
            // SAFETY: as above.
            current = unsafe { (*current).next[0].load(Ordering::Acquire) };
        }
        result
    }
}

impl<K, V> Drop for SkipList<K, V> {
    fn drop(&mut self) {
        // Relaxed: `&mut self` already orders this after every write.
        let mut current = self.head[0].load(Ordering::Relaxed);
        while !current.is_null() {
            // SAFETY: single-owner drop, no concurrent access can be in flight once `&mut self` is
            // held.
            let node = unsafe { Box::from_raw(current) };
            current = node.next[0].load(Ordering::Relaxed);
            drop(unsafe { Box::from_raw(node.value.load(Ordering::Relaxed)) });
        }
        let mut retired = self.retired.load(Ordering::Relaxed);
        while !retired.is_null() {
            // SAFETY: as above.
            let entry = unsafe { Box::from_raw(retired) };
            drop(unsafe { Box::from_raw(entry.value) });
            retired = entry.next;
        }
    }
}
