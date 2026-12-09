//! Memory for the strings a compiled loop computes. It's reset before each batch, so a computed
//! string lives until the next one, as a scan block does.

/// The most bytes one computed string may take.
pub const MAX_VALUE: usize = 1 << 20;

/// The most bytes one batch's computed strings may take, all together.
pub const MAX_BATCH: usize = 32 << 20;

/// The first chunk's size; each later one is twice the last.
const FIRST_CHUNK: usize = 64 << 10;

/// Chunks of memory, handed out in order.
#[derive(Default)]
pub struct Arena {
    /// Never resized once allocated, so the strings in them stay put until `reset`.
    chunks: Vec<Box<[u8]>>,
    /// The bytes handed out of the last chunk.
    used: usize,
    /// The bytes handed out since `reset`, for `MAX_BATCH`.
    total: usize,
    /// The size of the last reservation, for `commit`.
    reserved: usize,
}

impl Arena {
    /// Forgets every string. Keeps the largest chunk, so a steady query stops allocating.
    pub fn reset(&mut self) {
        if let Some(largest) = self.chunks.drain(..).max_by_key(|chunk| chunk.len()) {
            self.chunks.push(largest);
        }
        self.used = 0;
        self.total = 0;
        self.reserved = 0;
    }

    /// Room for up to `max` bytes, valid until `reset`; `None` past the limits.
    fn reserve(&mut self, max: usize) -> Option<*mut u8> {
        if max > MAX_VALUE || self.total + max > MAX_BATCH {
            return None;
        }
        let fits = self.chunks.last().is_some_and(|chunk| chunk.len() - self.used >= max);
        if !fits {
            let last = self.chunks.last().map_or(FIRST_CHUNK / 2, |chunk| chunk.len());
            self.chunks.push(vec![0; (2 * last).max(max)].into_boxed_slice());
            self.used = 0;
        }
        let chunk = self.chunks.last_mut()?;
        // In bounds: the chunk has `max` bytes past `used`.
        let start = chunk.get_mut(self.used..)?.as_mut_ptr();
        self.used += max;
        self.total += max;
        self.reserved = max;
        Some(start)
    }

    /// Keeps the first `used` bytes of the last reservation and gives back the rest.
    fn commit(&mut self, used: usize) {
        let unused = self.reserved.saturating_sub(used);
        self.used -= unused;
        self.total -= unused;
        self.reserved = 0;
    }
}

/// `Arena::reserve` for the loop: null instead of `None`. Must never panic.
///
/// # Safety
/// `arena` must be the loop's own, used by nothing else meanwhile.
pub(super) unsafe extern "C" fn arena_reserve(arena: *mut Arena, max: u64) -> *mut u8 {
    // SAFETY: the caller vouches for it.
    let arena = unsafe { &mut *arena };
    usize::try_from(max).ok().and_then(|max| arena.reserve(max)).unwrap_or(std::ptr::null_mut())
}

/// `Arena::commit` for the loop.
///
/// # Safety
/// As `arena_reserve`.
pub(super) unsafe extern "C" fn arena_commit(arena: *mut Arena, used: u64) {
    // SAFETY: the caller vouches for it.
    let arena = unsafe { &mut *arena };
    arena.commit(usize::try_from(used).unwrap_or(usize::MAX));
}
