//! Where a `SELECT`'s time went, for `EXPLAIN ANALYZE`.

use crate::storage::Reads;
use std::fmt::Write;
use std::ops::AddAssign;
use std::time::Duration;

/// A `SELECT`'s time outside waiting for sstables, and its row counts.
#[derive(Debug, Default)]
pub(super) struct Profile {
    pub compile: Duration,
    /// Snapshotting the memtable and listing the sstables.
    pub start: Duration,
    /// Waiting for the tasks that run the parts (see `Parts`).
    pub part_wait: Duration,
    /// Combining what the parts come to, and computing the group or sorted rows from it.
    pub combine: Duration,
    pub parts: Ran,
}

/// What running parts took, each one's added up, and their row counts.
#[derive(Debug, Default)]
pub(super) struct Ran {
    /// Merging the sources' rows.
    pub merge: Duration,
    /// The compiled loop.
    pub run: Duration,
    /// Writing the loop's output into columns, and sorting it for an `ORDER BY`.
    pub output: Duration,
    pub scanned: usize,
    /// Rows that passed the filter.
    pub passed: usize,
}

impl AddAssign for Ran {
    fn add_assign(&mut self, other: Ran) {
        self.merge += other.merge;
        self.run += other.run;
        self.output += other.output;
        self.scanned += other.scanned;
        self.passed += other.passed;
    }
}

/// One line per step, then the rest of `total`, the query's wall time, that no step accounts for.
/// Then what reading sstables and running the parts took, which adds up to more than the query
/// waited for them, as they're done at once.
pub(super) fn report(profile: &Profile, reads: &Reads, total: Duration) -> String {
    let steps = [
        ("start scan", profile.start),
        ("compile", profile.compile),
        ("read wait", reads.wait),
        ("part wait", profile.part_wait),
        ("combine", profile.combine),
    ];
    let at_once = [
        ("fetch", reads.fetch),
        ("decompress", reads.decompress),
        ("load", reads.load),
        ("merge", profile.parts.merge),
        ("run loop", profile.parts.run),
        ("output", profile.parts.output),
    ];
    let measured: Duration = steps.iter().map(|(_, time)| *time).sum();

    let mut out = String::new();
    let _ = writeln!(out, "rows scanned   {:>10}", profile.parts.scanned);
    let _ = writeln!(out, "rows passed    {:>10}", profile.parts.passed);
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
    out.push_str("\nadded up over every thread:\n");
    for (step, time) in at_once {
        let _ = writeln!(out, "{step:<14} {:>10.3} ms", time.as_secs_f64() * 1000.0);
    }
    out
}
