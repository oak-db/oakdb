//! The tables a `SELECT` reads: one, or two joined.

use super::StatementContext;
use super::eval;
use super::ranges;
use super::row;
use super::state::TableState;
use crate::error::ExecuteError;
use crate::functions::Bodies;
use crate::table::{AsofJoin, ColumnRange, Compared, JoinedScan, KeyRange, Ranges, Scan};
use language::functions::Functions;
use language::schema::Storage;
use language::typed::{self, Matched};
use std::io;
use std::sync::Arc;
use storage::row::{Layout, RowFields};

/// The tables a `SELECT` reads, whose rows have the first's columns, then the joined one's.
pub(super) struct Tables<'a> {
    table: &'a TableState,
    /// The other table, and how it's joined.
    join: Option<(&'a TableState, Arc<AsofJoin>)>,
}

impl<'a> Tables<'a> {
    /// Those `select` reads, of `context`'s.
    ///
    /// # Errors
    /// If computing a constant of the `ON` fails, or it's `NULL`.
    pub(super) fn of(
        select: &typed::Select,
        context: &'a StatementContext,
    ) -> Result<Self, ExecuteError> {
        let table = &**context.table_state(&select.table);
        let join = match &select.join {
            Some(join) => {
                let right = &**context.table_state(&join.table);
                let compared = compared(join, &context.functions)?;
                Some((right, Arc::new(table.asof_join(right, compared, join))))
            }
            None => None,
        };
        Ok(Tables { table, join })
    }

    /// The fields of a row.
    pub(super) fn fields(&self) -> RowFields {
        match &self.join {
            Some((_, join)) => join.fields.clone(),
            None => RowFields::of(self.table.schema()),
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
        let Some((right, join)) = &self.join else {
            return Ok(Scan::Table(Box::new(self.table.scan(needed, ranges).await?)));
        };
        let (left_needed, right_needed) = join.needed(needed);
        let left_ranges = Ranges {
            keys: ranges.keys.clone(),
            columns: ranges.columns[..self.table.schema().columns().len()].to_vec(),
        };
        let right_ranges = right_ranges(right, join.compared(), ranges);
        let left = self.table.scan(&left_needed, &left_ranges).await?;
        let right = right.scan(&right_needed, &right_ranges).await?;
        Ok(Scan::Joined(Box::new(JoinedScan::new(Arc::clone(join), needed, left, right))))
    }
}

/// What the first columns of the joined table's key are compared with in `join`, its constants
/// computed.
///
/// # Errors
/// If computing one fails, or it's `NULL`.
fn compared(join: &typed::Join, functions: &Functions) -> Result<Vec<Compared>, ExecuteError> {
    let mut bodies = Bodies::default();
    let mut compared = Vec::with_capacity(join.matched.len() + 1);
    for matched in &join.matched {
        compared.push(match matched {
            Matched::Column(c) => Compared::Column(*c),
            Matched::Constant(typed::WrittenExpr { expr, written }) => {
                let expr = eval::prepare(&row::expr(expr), written, functions, &mut bodies)?;
                let what = "a constant in an ON";
                Compared::Constant(eval::not_null(&expr, written, what, &bodies)?)
            }
        });
    }
    compared.push(Compared::Column(join.before));
    Ok(compared)
}

/// What rows of the joined table, `right`, can match rows in `ranges`, of the first table. Its key's
/// first columns are `compared` with these. A filter on its own columns doesn't count: it's of the
/// rows that match, which it doesn't choose.
fn right_ranges(right: &TableState, compared: &[Compared], ranges: &Ranges) -> Ranges {
    let mut of_right = Ranges::all(right.schema().columns().len());
    if ranges.keys == KeyRange::Empty {
        return Ranges { keys: KeyRange::Empty, ..of_right };
    }
    let key = right.schema().key();
    for (&c, compared) in key.iter().zip(compared) {
        of_right.columns[c] = match compared {
            Compared::Column(left) => ranges.columns[*left].clone(),
            Compared::Constant(value) => {
                ColumnRange { low: Some(value.clone()), high: Some(value.clone()) }
            }
        };
    }
    // The match can be from any time before.
    of_right.columns[key[compared.len() - 1]].low = None;
    of_right.keys = ranges::key_range(&of_right.columns, key);
    of_right
}
