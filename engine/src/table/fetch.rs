//! Which requests to make for some ranges of a file: one per stretch of them that sit together.

use std::ops::Range;

/// `ranges`, which ascend, merged where one ends where the next starts: the stretches of the file
/// to fetch, a request each.
#[must_use]
pub(super) fn coalesce<'a>(ranges: impl IntoIterator<Item = &'a Range<u64>>) -> Vec<Range<u64>> {
    let mut stretches: Vec<Range<u64>> = Vec::new();
    for range in ranges {
        match stretches.last_mut() {
            Some(stretch) if stretch.end == range.start => stretch.end = range.end,
            _ => stretches.push(range.clone()),
        }
    }
    stretches
}

/// Where each of `ranges` is in `stretches`, as `coalesce` made them of `ranges`: its stretch, and
/// its bytes there.
#[must_use]
pub(super) fn in_stretches(
    ranges: &[Range<u64>],
    stretches: &[Range<u64>],
) -> Vec<(usize, Range<usize>)> {
    ranges
        .iter()
        .map(|range| {
            // Each range is in the stretch that covers it.
            let s = stretches
                .iter()
                .position(|stretch| stretch.start <= range.start && range.end <= stretch.end);
            let s = s.expect("every range is in a stretch");
            let (from, to) = (range.start - stretches[s].start, range.end - stretches[s].start);
            #[allow(clippy::cast_possible_truncation)] // within the bytes fetched
            (s, from as usize..to as usize)
        })
        .collect()
}
