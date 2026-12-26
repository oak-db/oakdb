//! What a query with an `OVER` gathers of its tables, by a query of its own, and what it computes from
//! that. A `GatherBuilder` takes the calls one by one, and a `Gather` is ready to compile.

use super::rolling::{Frame, Rolling};
use super::{Gathered, Lag, MAX_ROWS, Source, Window};
use crate::error::ExecuteError;
use crate::functions::Bodies;
use crate::interpreter::{eval, group};
use crate::jit::{self, Rolled, RollingQuery, RowQuery, Slot};
use api::engine::v1::ErrorCode;
use language::functions::Functions;
use language::typed::{self, ValueInput, WindowFunction};
use language::types::DataType;
use std::sync::Arc;
use storage::row::field::Field;
use storage::row::{Layout, RowFields};

/// What to gather for a query's calls with an `OVER`, to compile into a `Window`.
pub(in crate::interpreter) struct Gather {
    /// The tables' fields.
    read: RowFields,
    filter: Option<jit::Expr>,
    /// The values to gather of each row.
    values: Vec<jit::Expr>,
    /// Those values' fields, as `rollings` read them.
    gathered_fields: RowFields,
    /// The bodies of the functions its values call that have one.
    bodies: Bodies,
    /// As `Window`'s.
    gathered: Vec<Gathered>,
    sources: Vec<Source>,
    lags: Vec<Lag>,
    rollings: Vec<PlannedRolling>,
}

/// A `Rolling`, to compile.
struct PlannedRolling {
    frame: Frame,
    partition: Vec<usize>,
    slots: Vec<Slot>,
    /// Each aggregate's value.
    values: Vec<Rolled>,
}

impl Gather {
    /// The tables' rows, laid out as `input`, or runs of columns if it's `None`.
    fn rows<'a>(&'a self, functions: &'a Functions, input: Option<&'a Layout>) -> jit::Source<'a> {
        jit::Source {
            fields: &self.read,
            input,
            filter: self.filter.as_ref(),
            bodies: &self.bodies,
            functions,
        }
    }

    /// The rows gathered.
    fn gathered_rows<'a>(&'a self, functions: &'a Functions) -> jit::Source<'a> {
        jit::Source {
            fields: &self.gathered_fields,
            input: None,
            filter: None,
            bodies: &self.bodies,
            functions,
        }
    }

    /// The query that gathers, over rows laid out as `input`, then one for each of its `rollings`.
    pub(in crate::interpreter) fn queries<'a>(
        &'a self,
        functions: &'a Functions,
        input: Option<&'a Layout>,
    ) -> Vec<jit::Query<'a>> {
        let source = self.rows(functions, input);
        let mut queries = vec![jit::Query { source, output: jit::Output::Rows(&self.values) }];
        for PlannedRolling { slots, values, .. } in &self.rollings {
            let source = self.gathered_rows(functions);
            queries.push(jit::Query { source, output: jit::Output::Rolling { slots, values } });
        }
        queries
    }

    /// Compiles `queries`, each in a thread, for the parts to gather with.
    pub(in crate::interpreter) fn compile(
        &self,
        functions: &Functions,
        input: Option<&Layout>,
    ) -> Result<Window, String> {
        std::thread::scope(|threads| {
            let compiling: Vec<_> = self
                .rollings
                .iter()
                .map(|PlannedRolling { slots, values, .. }| {
                    let source = self.gathered_rows(functions);
                    threads.spawn(move || RollingQuery::compile(source, slots, values))
                })
                .collect();
            let query = RowQuery::compile(self.rows(functions, input), &self.values)?;
            let mut rollings = Vec::with_capacity(self.rollings.len());
            for (rolling, compiling) in self.rollings.iter().zip(compiling) {
                let query = compiling.join().expect("compiling doesn't panic")?;
                rollings.push(Rolling {
                    query: Arc::new(query),
                    frame: rolling.frame,
                    partition: rolling.partition.clone(),
                    values: rolling
                        .values
                        .iter()
                        .map(|value| Field::from(value.data_type))
                        .collect(),
                });
            }
            Ok(Window {
                query: Arc::new(query),
                gathered: self.gathered.clone(),
                fields: self.sources.clone(),
                lags: self.lags.clone(),
                rollings,
            })
        })
    }
}

/// A `Gather` being put together.
pub(in crate::interpreter) struct GatherBuilder<'a> {
    functions: &'a Functions,
    read: RowFields,
    filter: Option<jit::Expr>,
    values: Vec<jit::Expr>,
    bodies: Bodies,
    gathered: Vec<Gathered>,
    lags: Vec<Lag>,
    rollings: Vec<Calls>,
    /// Each call's value, in order.
    calls: Vec<CallValue>,
}

/// The aggregates of the same frames.
struct Calls {
    frame: Frame,
    partition: Vec<usize>,
    /// Of the values gathered.
    aggregates: Vec<typed::Aggregate>,
}

/// Where a call's value is, and its flag.
struct CallValue {
    field: Field,
    value: Source,
    null: Source,
}

impl<'a> GatherBuilder<'a> {
    /// Gathers of the rows of `read` that pass `filter`, which calls `bodies`.
    pub(in crate::interpreter) fn new(
        read: RowFields,
        filter: Option<jit::Expr>,
        functions: &'a Functions,
        bodies: Bodies,
    ) -> Self {
        GatherBuilder {
            functions,
            read,
            filter,
            values: Vec::new(),
            bodies,
            gathered: Vec::new(),
            lags: Vec::new(),
            rollings: Vec::new(),
            calls: Vec::new(),
        }
    }

    /// Adds what `call` needs, over tables whose key is the columns `key`.
    ///
    /// # Errors
    /// If it goes back too many rows, or computing a constant of it fails.
    pub(in crate::interpreter) fn add_call(
        &mut self,
        call: &typed::WindowCall,
        key: &[usize],
    ) -> Result<(), ExecuteError> {
        let partition = key[..call.partition].iter().map(|&c| self.gather(&column(c), true));
        let partition = partition.collect();
        let value = match &call.function {
            WindowFunction::Lag { argument, offset } => {
                self.add_lag(argument, offset.as_ref(), partition)?
            }
            WindowFunction::Aggregate { aggregate, frame } => {
                self.add_aggregate(aggregate, frame, partition)?
            }
        };
        self.calls.push(value);
        Ok(())
    }

    fn add_lag(
        &mut self,
        argument: &typed::Expr<ValueInput>,
        offset: Option<&typed::WrittenExpr>,
        partition: Vec<usize>,
    ) -> Result<CallValue, ExecuteError> {
        let offset = match offset {
            Some(typed::WrittenExpr { expr, written }) => {
                let rows = self.of_row(expr, written)?;
                let rows = eval::row_count(&rows, written, "a lag's rows", &self.bodies)?;
                at_most_max(rows, "a lag")?
            }
            None => 1,
        };
        let value = self.of_row(argument, "lag")?;
        let value = self.gather(&value, true);
        let k = self.lags.len();
        self.lags.push(Lag { value, offset, partition });
        let field = self.gathered[value].field;
        Ok(CallValue { field, value: Source::Lag(k), null: Source::LagNull(k) })
    }

    fn add_aggregate(
        &mut self,
        aggregate: &typed::Aggregate,
        frame: &typed::Frame,
        partition: Vec<usize>,
    ) -> Result<CallValue, ExecuteError> {
        let frame = match *frame {
            typed::Frame::Partition => Frame::Partition,
            typed::Frame::Rows(before) => {
                let before = usize::try_from(before).unwrap_or(usize::MAX);
                Frame::Rows(at_most_max(before, "ROWS")?)
            }
            typed::Frame::Range { column: c, length } => {
                Frame::Range { order: self.gather(&column(c), true), length }
            }
        };
        // It reads its arguments as they're gathered.
        let mut aggregate = aggregate.clone();
        for argument in &mut aggregate.arguments {
            let value = self.of_row(argument, &aggregate.function)?;
            if !value.is_constant() {
                // A partition's total is all that later parts need.
                let shared = frame != Frame::Partition;
                let i = self.gather(&value, shared);
                *argument = typed::Expr::Input(ValueInput::Column(i));
            }
        }
        let field = Field::from(aggregate.signature.result);
        let (rolling, value) = self.roll(frame, partition, aggregate);
        Ok(CallValue {
            field,
            value: Source::Rolled { rolling, value },
            null: Source::RolledNull { rolling, value },
        })
    }

    /// `value`, of a row, for `name`, with its constant parts computed. Adds the bodies it calls.
    fn of_row(
        &mut self,
        value: &typed::Expr<ValueInput>,
        name: &str,
    ) -> Result<jit::Expr, ExecuteError> {
        let value = group::row(value);
        eval::add_bodies(&value, self.functions, &mut self.bodies)?;
        eval::fold(&value, name, &self.bodies)
    }

    /// The place of `value` among those gathered, adding it if it's new. `shared` is as `Gathered`'s.
    fn gather(&mut self, value: &jit::Expr, shared: bool) -> usize {
        let i = self.values.iter().position(|other| other == value).unwrap_or_else(|| {
            let nullable = value.can_be_null(self.functions, &|input| match input {
                jit::Input::Column(c) => self.read.is_nullable(*c),
                _ => false,
            });
            let field = field_of(value, &self.read);
            self.values.push(value.clone());
            self.gathered.push(Gathered { field, nullable, shared: false });
            self.values.len() - 1
        });
        self.gathered[i].shared |= shared;
        i
    }

    /// The place among `rollings` of the one with these frames, adding it if it's new, and that of
    /// `aggregate`, of the values gathered, there.
    fn roll(
        &mut self,
        frame: Frame,
        partition: Vec<usize>,
        aggregate: typed::Aggregate,
    ) -> (usize, usize) {
        let mut rollings = self.rollings.iter();
        let same = |other: &Calls| other.frame == frame && other.partition == partition;
        let r = rollings.position(same).unwrap_or_else(|| {
            self.rollings.push(Calls { frame, partition, aggregates: Vec::new() });
            self.rollings.len() - 1
        });
        self.rollings[r].aggregates.push(aggregate);
        (r, self.rollings[r].aggregates.len() - 1)
    }

    /// The tables' fields with those of the calls: the columns, the calls, the columns' flags, then
    /// one for each call.
    pub(in crate::interpreter) fn with_calls(&self) -> RowFields {
        let (columns, flags) = self.read.all.split_at(self.read.columns().len());
        let calls: Vec<Field> = self.calls.iter().map(|call| call.field).collect();
        let of_calls = vec![Field::from(DataType::Bool); calls.len()];
        let first = columns.len() + calls.len() + flags.len();
        let of_columns =
            self.read.null_flags.iter().map(|flag| flag.map(|flag| flag + calls.len()));
        RowFields {
            all: [columns, &calls, flags, &of_calls].concat(),
            null_flags: of_columns.chain((first..).take(calls.len()).map(Some)).collect(),
        }
    }

    /// What to gather for a query over rows of `fields`, which `with_calls` gave, that reads those
    /// `read` says.
    ///
    /// # Errors
    /// If computing a constant fails.
    pub(in crate::interpreter) fn finish(
        mut self,
        fields: &RowFields,
        read: &[bool],
    ) -> Result<Gather, ExecuteError> {
        let columns = self.read.columns().len();
        let mut sources = vec![Source::Unread; fields.all.len()];
        for c in (0..columns).filter(|&c| read[c]) {
            let i = self.gather(&column(c), false);
            sources[c] = Source::Value(i);
            if let Some(flag) = fields.null_flags[c] {
                sources[flag] = Source::Null(i);
            }
        }
        for (c, call) in (columns..).zip(&self.calls) {
            sources[c] = call.value;
            sources[fields.null_flags[c].expect("a call has a flag")] = call.null;
        }

        let mut rollings = Vec::with_capacity(self.rollings.len());
        for calls in std::mem::take(&mut self.rollings) {
            rollings.push(self.plan_rolling(calls)?);
        }
        Ok(Gather {
            gathered_fields: self.gathered_fields(),
            read: self.read,
            filter: self.filter,
            values: self.values,
            bodies: self.bodies,
            gathered: self.gathered,
            sources,
            lags: self.lags,
            rollings,
        })
    }

    /// The fields of the values gathered: a flag follows for each, even one that can't be `NULL`.
    fn gathered_fields(&self) -> RowFields {
        let count = self.gathered.len();
        let mut all: Vec<Field> = self.gathered.iter().map(|gathered| gathered.field).collect();
        all.resize(2 * count, Field::from(DataType::Bool));
        let flags = self.gathered.iter().zip(count..);
        let null_flags = flags.map(|(gathered, flag)| gathered.nullable.then_some(flag)).collect();
        RowFields { all, null_flags }
    }

    /// What computes `calls`, once every value is gathered. Adds the bodies they call.
    fn plan_rolling(&mut self, calls: Calls) -> Result<PlannedRolling, ExecuteError> {
        let nullable = self.gathered.iter().map(|gathered| gathered.nullable).collect();
        let mut slots = group::Slots::new(self.functions, nullable);
        let mut placed = Vec::with_capacity(calls.aggregates.len());
        for aggregate in &calls.aggregates {
            let read = ValueInput::Aggregate(Box::new(aggregate.clone()));
            placed.push(slots.place(&typed::Expr::Input(read)));
        }
        let slots = slots.all;
        let of_values = placed.iter().flat_map(|(value, of)| [value].into_iter().chain(of));
        for expr in of_values.chain(slots.iter().flat_map(group::slot_values)) {
            eval::add_bodies(expr, self.functions, &mut self.bodies)?;
        }

        let bodies = &self.bodies;
        let slots = slots.iter().map(|slot| group::fold_slot(slot, bodies));
        let slots = slots.collect::<Result<_, _>>()?;
        let mut values = Vec::with_capacity(placed.len());
        for ((value, conditions), aggregate) in placed.iter().zip(&calls.aggregates) {
            values.push(Rolled {
                value: eval::fold(value, &aggregate.function, bodies)?,
                conditions: eval::fold_all(conditions, &aggregate.function, bodies)?,
                data_type: aggregate.signature.result,
            });
        }
        Ok(PlannedRolling { frame: calls.frame, partition: calls.partition, slots, values })
    }
}

/// `rows`, which `what` goes back.
///
/// # Errors
/// If they're more than are kept in memory.
fn at_most_max(rows: usize, what: &str) -> Result<usize, ExecuteError> {
    if rows > MAX_ROWS {
        let message = format!("{what} can't go back {rows} rows, only up to {MAX_ROWS}");
        return Err(ExecuteError::new(ErrorCode::Invalid, message));
    }
    Ok(rows)
}

/// Column `c` of a row.
fn column(c: usize) -> jit::Expr {
    jit::Expr::Input(jit::Input::Column(c))
}

/// How `value`, of a row of `fields`, holds its value: a column as it does, and a computed one in the
/// default place of its type.
fn field_of(value: &jit::Expr, fields: &RowFields) -> Field {
    match value {
        jit::Expr::Input(jit::Input::Column(c)) => fields.columns()[*c],
        value => Field::from(jit::value_type(value, fields)),
    }
}
