//! Checks the calls with an `OVER`, as `lag(price) OVER (PARTITION BY symbol ORDER BY ts)`.

use super::expr::{Table, is_aggregate, no_window};
use crate::duration;
use crate::error::{Error, ErrorKind};
use crate::functions::Functions;
use crate::syntax::{self, ExprKind, FrameStart, FrameUnit, Over, Window, WindowSpec};
use crate::typed::Frame;
use crate::types::DataType;

/// A call with an `OVER`, checked.
pub(crate) struct WindowCall<'t> {
    /// All of it, `lag(price) OVER (...)`, as in the values that read it.
    pub call: syntax::Expr<'t>,
    /// As `typed::WindowCall`'s.
    pub partition: usize,
    pub function: WindowFunction<'t>,
}

/// What a call with an `OVER` computes. As `typed::WindowFunction`, not typed yet.
pub(crate) enum WindowFunction<'t> {
    /// `lag(argument, offset)`.
    Lag { argument: syntax::Expr<'t>, offset: Option<syntax::Expr<'t>> },
    /// `call`, an aggregate without its `OVER`, as `sum(x)`, of the rows of `frame`.
    Aggregate { call: syntax::Expr<'t>, frame: Frame },
}

/// Each call with an `OVER` in `values`, once, of a query of `table` and `filter`.
///
/// # Errors
/// If one isn't a `lag` or an aggregate over rows in the order of the table's key, or a `lag` has no
/// `OVER`.
pub(super) fn calls<'a, 't: 'a>(
    values: impl Iterator<Item = &'a syntax::Expr<'t>>,
    filter: Option<&syntax::Expr<'t>>,
    table: Table<'_, 't>,
    functions: &Functions,
) -> Result<Vec<WindowCall<'t>>, Error<'t>> {
    let mut calls: Vec<WindowCall> = Vec::new();
    for part in values.flat_map(syntax::Expr::walk) {
        let error = |message| Err(Error::new(ErrorKind::Invalid, part.text, message));
        let over = match &part.kind {
            ExprKind::Over(over) => over,
            ExprKind::Call { function, .. }
                if function == "lag" && functions.overloads(function).is_none() =>
            {
                return error(format!(
                    "{part}: it needs an OVER, to say which row comes before, as in {part} OVER \
                     (PARTITION BY symbol ORDER BY ts)"
                ));
            }
            _ => continue,
        };
        let Over { function, arguments, window: Window::Spec(spec) } = &**over else {
            unreachable!("`resolved` puts a window in place of its name");
        };
        let is_lag = function == "lag";
        if !is_lag && !functions.is_aggregate(function) {
            return error(format!("{function} can't have an OVER: only lag and aggregates can"));
        }
        for argument in arguments {
            no_window(argument, "as it's inside another")?;
            if let Some(inner) = argument.walk().find(|inner| is_aggregate(inner, functions)) {
                let message = format!(
                    "{inner}: an aggregate can't be inside a call with an OVER, which reads rows"
                );
                return Err(Error::new(ErrorKind::Invalid, inner.text, message));
            }
        }
        if is_lag {
            lag(part, arguments)?;
        }
        if calls.iter().any(|call| call.call == *part) {
            continue;
        }
        let Order { partition, ties } = order(spec, filter, table)?;
        let function = if is_lag {
            if let Some(frame) = &spec.frame {
                let message = format!("lag reads one row, so it can't have a {}", frame.text);
                return Err(Error::new(ErrorKind::Invalid, frame.text, message));
            }
            // `lag` checked there's one argument, or two.
            let (argument, offset) = (arguments[0].clone(), arguments.get(1).cloned());
            WindowFunction::Lag { argument, offset }
        } else {
            let frame = frame(part, spec, table, ties)?;
            let kind = ExprKind::Call {
                function: function.clone(),
                types: Vec::new(),
                arguments: arguments.clone(),
            };
            WindowFunction::Aggregate { call: syntax::Expr { kind, text: part.text }, frame }
        };
        calls.push(WindowCall { call: part.clone(), partition, function });
    }
    Ok(calls)
}

/// Checks the `arguments` of `call`, a `lag`.
///
/// # Errors
/// If they aren't a value, and how many rows before, the same for every row.
fn lag<'t>(call: &syntax::Expr<'t>, arguments: &[syntax::Expr<'t>]) -> Result<(), Error<'t>> {
    let offset = match arguments {
        [_] => return Ok(()),
        [_, offset] => offset,
        _ => {
            let message = "lag takes a value, and how many rows before, as in lag(price, 2)";
            return Err(Error::new(ErrorKind::Invalid, call.text, message.to_string()));
        }
    };
    if offset.walk().any(|part| matches!(part.kind, ExprKind::Column(_))) {
        let message = format!("{offset}: how many rows before must be the same for every row");
        return Err(Error::new(ErrorKind::Invalid, offset.text, message));
    }
    Ok(())
}

/// The rows of `table` that `call`, an aggregate over `spec`, is of. `ties` is as `Order`'s.
///
/// # Errors
/// If they aren't those up to the current row: a `RANGE` goes on to later ones that tie with it. Or
/// if the frame counts back in something other than its unit's.
fn frame<'t>(
    call: &syntax::Expr<'t>,
    spec: &WindowSpec<'t>,
    table: Table<'_, 't>,
    ties: bool,
) -> Result<Frame, Error<'t>> {
    let error = |text, message| Err(Error::new(ErrorKind::Invalid, text, message));
    // As in standard SQL, it's a `RANGE UNBOUNDED PRECEDING` without one.
    let (unit, start, text) = match &spec.frame {
        Some(frame) => (frame.unit, &frame.start, frame.text),
        None => (FrameUnit::Range, &FrameStart::Unbounded, call.text),
    };
    if unit == FrameUnit::Range && ties {
        let order = &spec.order_by.last().expect("`order` checked there's one").expr;
        let message = format!(
            "a RANGE, which an OVER has if it doesn't say, takes every row with the same {order} \
             together, and {}'s key, {}, can have many: write ROWS, as in ROWS UNBOUNDED PRECEDING",
            table.reference.called(),
            table.key()
        );
        return error(text, message);
    }
    let length = match start {
        FrameStart::Unbounded => return Ok(Frame::Partition),
        FrameStart::CurrentRow => return Ok(Frame::Rows(0)),
        FrameStart::Preceding(length) => length,
    };
    let out_of_range =
        || Error::new(ErrorKind::OutOfRange, length.text, format!("{length} is out of range"));
    if unit == FrameUnit::Rows {
        let ExprKind::DecimalLiteral(rows) = &length.kind else {
            let message = format!("ROWS counts rows, not {length}: write RANGE {length} PRECEDING");
            return error(length.text, message);
        };
        return Ok(Frame::Rows(rows.parse().map_err(|_| out_of_range())?));
    }

    let [order] = &spec.order_by[..] else {
        return error(text, "a RANGE needs an ORDER BY of one column".to_string());
    };
    let order = &order.expr;
    let column = table.column(order).expect("`order` checked it's one");
    let data_type = table.schema.columns()[column].data_type();
    let is_integer = data_type.is_number() && !matches!(data_type, DataType::F32 | DataType::F64);
    let unit = match data_type {
        DataType::Time(unit) => Some(unit.nanoseconds()),
        DataType::Duration => Some(1),
        _ => None,
    };
    let length = match (&length.kind, unit) {
        (ExprKind::DurationLiteral { count, unit }, Some(of_column)) => {
            let nanoseconds = duration::nanoseconds(count, *unit).ok_or_else(out_of_range)?;
            // Two times of whole units are this far apart if they're so in whole units.
            nanoseconds.unsigned_abs() / of_column
        }
        (ExprKind::DecimalLiteral(count), None) if is_integer => {
            count.parse().map_err(|_| out_of_range())?
        }
        (_, Some(_)) => {
            let message = format!("{order} is {data_type}: say how long with a unit, as in 5m");
            return error(length.text, message);
        }
        (_, None) if is_integer => {
            let message = format!("{order} is {data_type}: write a number, as in 60 PRECEDING");
            return error(length.text, message);
        }
        _ => {
            let message = format!(
                "a RANGE can't go back from {order}, a {data_type}: only from a time, a duration or \
                 an integer"
            );
            return error(text, message);
        }
    };
    Ok(Frame::Range { column, length })
}

/// How rows in the order of a table's key are in a window's.
struct Order {
    /// How many of the key's first columns say which partition a row is in.
    partition: usize,
    /// Whether rows of a partition can have the same `ORDER BY` values: the key has more columns.
    ties: bool,
}

/// How rows in the order of `table`'s key are in `spec`'s: the key's first columns must be its
/// partition, and the next ones its order. A column that `filter` fixes to one value may be in
/// either, or left out.
///
/// # Errors
/// If rows in the order of the key aren't in the window's.
fn order<'t>(
    spec: &WindowSpec<'t>,
    filter: Option<&syntax::Expr<'t>>,
    table: Table<'_, 't>,
) -> Result<Order, Error<'t>> {
    let error = |message| Err(Error::new(ErrorKind::Invalid, spec.text, message));
    if spec.order_by.is_empty() {
        let message = "an OVER needs an ORDER BY, to say which row comes before".to_string();
        return error(message);
    }
    if let Some(order) = spec.order_by.iter().find(|order| order.descending) {
        let message = format!("{}: an OVER can't be DESC yet", order.expr);
        return Err(Error::new(ErrorKind::Invalid, order.expr.text, message));
    }

    let fixed = filter.map(|filter| fixed(filter, table)).unwrap_or_default();
    let columns = |values: &mut dyn Iterator<Item = &syntax::Expr<'t>>| -> Option<Vec<usize>> {
        let columns = values.map(|value| table.column(value)).collect::<Option<Vec<usize>>>()?;
        Some(columns.into_iter().filter(|c| !fixed.contains(c)).collect())
    };
    let partition_by = columns(&mut spec.partition_by.iter());
    let order_by = columns(&mut spec.order_by.iter().map(|order| &order.expr));
    let key = table.schema.key();
    if let (Some(partition_by), Some(order_by)) = (partition_by, order_by) {
        let of_partition = |c: &&usize| partition_by.contains(c) || fixed.contains(c);
        let partition = key.iter().take_while(of_partition).count();
        let (first, rest) = key.split_at(partition);
        let mut rest = rest.iter().filter(|c| !fixed.contains(c));
        if partition_by.iter().all(|c| first.contains(c))
            && order_by.iter().all(|c| rest.next() == Some(c))
        {
            return Ok(Order { partition, ties: rest.next().is_some() });
        }
    }
    error(format!(
        "the PARTITION BY, then the ORDER BY, must be the first columns of {}'s key, {}",
        table.reference.called(),
        table.key()
    ))
}

/// The columns of `table` that `filter` fixes to one value, as `symbol = 'A' AND ...` does.
fn fixed(filter: &syntax::Expr, table: Table) -> Vec<usize> {
    let mut fixed = Vec::new();
    let mut parts = vec![filter];
    while let Some(part) = parts.pop() {
        let ExprKind::Call { function, arguments, .. } = &part.kind else { continue };
        match (function.as_str(), &arguments[..]) {
            ("logical_and", arguments) => parts.extend(arguments),
            ("equal", [a, b]) => {
                let is_constant = |expr: &syntax::Expr| {
                    !expr.walk().any(|part| matches!(part.kind, ExprKind::Column(_)))
                };
                fixed.extend(table.column(a).filter(|_| is_constant(b)));
                fixed.extend(table.column(b).filter(|_| is_constant(a)));
            }
            _ => {}
        }
    }
    fixed
}
