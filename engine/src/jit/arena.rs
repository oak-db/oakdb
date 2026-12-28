//! Memory for the strings a compiled loop computes, such as `hex(id)`'s.
//!
//! The loop doesn't know how long a string is until it's written, so it takes two steps:
//!
//! ```text
//! dest = arena_room(arena, 19)     -- room for the longest it could be
//! ...writes "0x2a" at dest...
//! arena_keep(arena, 4)             -- the next string goes right after these 4 bytes
//! ```

/// The most bytes one computed string may take.
pub const MAX_VALUE: usize = 1 << 20;

/// The most bytes the strings of an arena may take, all together.
pub const MAX_BATCH: usize = 32 << 20;

/// The first chunk's size; each later one is at least twice the last.
const FIRST_CHUNK: usize = 64 << 10;

/// The strings computed since the last `reset`, which stay where they were written until the next.
#[derive(Default)]
pub struct Arena {
    /// Where strings are written, one after the other. It never grows, as that would move them:
    /// when one doesn't fit, a larger chunk takes its place.
    chunk: Vec<u8>,
    /// The chunks it took the place of.
    full: Vec<Vec<u8>>,
    /// The bytes of every string, for `MAX_BATCH`.
    total: usize,
}

impl Arena {
    /// Forgets every string. Keeps the largest chunk, so a steady query stops allocating.
    pub(super) fn reset(&mut self) {
        self.chunk.clear();
        self.full.clear();
        self.total = 0;
    }

    /// Where to write a string of up to `max` bytes; `None` past the limits. Until `keep`, the same
    /// room is given again.
    fn room(&mut self, max: usize) -> Option<*mut u8> {
        if max > MAX_VALUE || self.total + max > MAX_BATCH {
            return None;
        }
        if self.chunk.capacity() - self.chunk.len() < max {
            let size = (2 * self.chunk.capacity()).max(FIRST_CHUNK).max(max);
            let full = std::mem::replace(&mut self.chunk, Vec::with_capacity(size));
            self.full.push(full);
        }
        Some(self.chunk.spare_capacity_mut().as_mut_ptr().cast())
    }

    /// Keeps the string written in the last `room`, of `len` bytes.
    ///
    /// # Safety
    /// Those bytes must have been written, and be no more than the room had.
    unsafe fn keep(&mut self, len: usize) {
        // SAFETY: the caller vouches for the bytes.
        unsafe { self.chunk.set_len(self.chunk.len() + len) };
        self.total += len;
    }
}

/// `Arena::room` for the loop: null instead of `None`. Must never panic.
///
/// # Safety
/// `arena` must be the loop's own, used by nothing else meanwhile.
pub(super) unsafe extern "C" fn arena_room(arena: *mut Arena, max: usize) -> *mut u8 {
    // SAFETY: the caller vouches for it.
    let arena = unsafe { &mut *arena };
    arena.room(max).unwrap_or(std::ptr::null_mut())
}

/// `Arena::keep` for the loop.
///
/// # Safety
/// As `arena_room` and `Arena::keep`.
pub(super) unsafe extern "C" fn arena_keep(arena: *mut Arena, len: usize) {
    // SAFETY: the caller vouches for both.
    unsafe { (*arena).keep(len) };
}
