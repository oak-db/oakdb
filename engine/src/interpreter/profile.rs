//! Where a `SELECT`'s time went, for `EXPLAIN ANALYZE`.

use crate::storage::Reads;
use std::fmt::Write;
use std::time::Duration;

/// A `SELECT`'s time outside waiting for sstables, and its row counts.
#[derive(Debug, Default)]
pub(super) struct Profile {
    pub compile: Duration,
    /// Snapshotting the memtable and listing the sstables.
    pub start: Duration,
    /// Pulling rows out of the scan, less waiting for sstables: the merge.
    pub merge: Duration,
    /// The compiled loop.
    pub run: Duration,
    /// Writing the loop's output into the reply's columns.
    pub output: Duration,
    pub scanned: usize,
    /// Rows that passed the filter.
    pub passed: usize,
}

/// One line per step, in the order a row meets them, then the rest of `total`, the query's wall
/// time, that no step accounts for. Then what reading sstables took, which adds up to more than the
/// query waited for it, as they're read at once.
pub(super) fn report(profile: &Profile, reads: &Reads, total: Duration) -> String {
    let steps = [
        ("start scan", profile.start),
        ("compile", profile.compile),
        ("read wait", reads.wait),
        ("merge", profile.merge),
        ("run loop", profile.run),
        ("output", profile.output),
    ];
    let measured: Duration = steps.iter().map(|(_, time)| *time).sum();

    let mut out = String::new();
    let _ = writeln!(out, "rows scanned   {:>10}", profile.scanned);
    let _ = writeln!(out, "rows passed    {:>10}", profile.passed);
    let _ = writeln!(
        out,
        "sstables read  {:>10}   ({} KiB fetched, {} KiB decompressed)",
        reads.sstables,
        reads.fetched / 1024,
        reads.decompressed / 1024,
    );
    let _ = writeln!(
        out,
        "from cache     {:>10}   of {} sections ({} KiB)",
        reads.cached,
        reads.sections,
        reads.cached_size / 1024,
    );
    let _ = writeln!(out, "sstables skipped{:>9}", reads.skipped);
    out.push('\n');
    let other = total.saturating_sub(measured);
    for (step, time) in steps.into_iter().chain([("other", other)]) {
        let share = 100.0 * time.as_secs_f64() / total.as_secs_f64();
        let _ = writeln!(out, "{step:<14} {:>10.3} ms {share:>6.1}%", time.as_secs_f64() * 1000.0);
    }
    let _ = writeln!(out, "{:<14} {:>10.3} ms", "total", total.as_secs_f64() * 1000.0);
    out.push_str("\nreading sstables, added up over every thread:\n");
    for (step, time) in
        [("fetch", reads.fetch), ("decompress", reads.decompress), ("load", reads.load)]
    {
        let _ = writeln!(out, "{step:<14} {:>10.3} ms", time.as_secs_f64() * 1000.0);
    }
    out
}
