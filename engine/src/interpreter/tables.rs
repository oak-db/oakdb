//! The tables a `SELECT` reads: one, or two joined.

use super::StatementContext;
use super::ranges;
use super::state::TableState;
use crate::jit::layout::{self, Field, Layout};
use crate::row::DataType;
use crate::storage::{AsofJoin, JoinedScan, KeyRange, Ranges, Scan, Storage};
use language::typed;
use std::io;
use std::sync::Arc;

/// The tables a `SELECT` reads, whose rows have the first's columns, then the joined one's.
pub(super) struct Tables<'a> {
    table: &'a TableState,
    join: Option<(&'a TableState, &'a typed::Join, Arc<AsofJoin>)>,
}

impl<'a> Tables<'a> {
    /// Those `select` reads, of `context`'s.
    pub(super) fn of(select: &'a typed::Select, context: &'a StatementContext) -> Self {
        let table = &**context.table_state(&select.table);
        let join = select.join.as_ref().map(|join| {
            let right = &**context.table_state(&join.table);
            (right, join, Arc::new(table.asof_join(right, join)))
        });
        Tables { table, join }
    }

    /// The type of each column.
    pub(super) fn types(&self) -> Vec<DataType> {
        let mut types = self.table.schema().column_types();
        types.extend(self.join.iter().flat_map(|(right, ..)| right.schema().column_types()));
        types
    }

    /// The fields of a row (see `layout::fields`).
    pub(super) fn fields(&self) -> Vec<Field> {
        match &self.join {
            Some((.., join)) => join.fields.clone(),
            None => layout::fields(self.table.schema()),
        }
    }

    /// Which field is each column's flag; `None` for one that can't be `NULL`.
    pub(super) fn null_flags(&self) -> Vec<Option<usize>> {
        match &self.join {
            Some((.., join)) => join.null_flags.clone(),
            None => layout::null_flags(self.table.schema()),
        }
    }

    /// How the rows a scan points to are laid out; `None` if it gives columns.
    pub(super) fn layout(&self) -> Option<&Layout> {
        let rows = self.join.is_none() && self.table.schema().storage() == Storage::Tabular;
        rows.then(|| self.table.layout())
    }

    /// The columns whose order the rows come in.
    pub(super) fn key(&self) -> &[usize] {
        self.table.schema().key()
    }

    /// Scans the fields `needed` marks, of what's in `ranges`.
    ///
    /// # Errors
    /// As `TableStore::scan_merged`.
    pub(super) async fn scan(&self, needed: &[bool], ranges: &Ranges) -> io::Result<Scan> {
        let Some((right, of, join)) = &self.join else {
            return Ok(Scan::Table(Box::new(self.table.scan(needed, ranges).await?)));
        };
        let (left_needed, right_needed) = join.needed(needed);
        let left_ranges = Ranges {
            keys: ranges.keys.clone(),
            columns: ranges.columns[..self.table.schema().columns().len()].to_vec(),
        };
        let right_ranges = self.right_ranges(right, of, ranges);
        let left = self.table.scan(&left_needed, &left_ranges).await?;
        let right = right.scan(&right_needed, &right_ranges).await?;
        Ok(Scan::Joined(Box::new(JoinedScan::new(Arc::clone(join), needed, left, right))))
    }

    /// What rows of the joined table, `right`, can match rows in `ranges`. A filter on its own
    /// columns doesn't count: it's of the rows that match, which it doesn't choose.
    fn right_ranges(&self, right: &TableState, join: &typed::Join, ranges: &Ranges) -> Ranges {
        let mut of_right = Ranges::all(right.schema().columns().len());
        if ranges.keys == KeyRange::Empty {
            return Ranges { keys: KeyRange::Empty, ..of_right };
        }
        let compared = self.key().iter().zip(right.schema().key()).take(join.equal + 1);
        for (i, (&l, &r)) in compared.enumerate() {
            of_right.columns[r] = ranges.columns[l].clone();
            // The match can be from any time before.
            if i == join.equal {
                of_right.columns[r].low = None;
            }
        }
        of_right.keys = ranges::key_range(&of_right.columns, right.schema().key());
        of_right
    }
}
