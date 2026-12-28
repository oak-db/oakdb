//! A statement once analysed (see `analyze`): checked, and its values typed, resolved against the
//! table's columns, each operation checked to take values of its types. The engine runs it, and
//! computes or compiles its values.

use crate::functions::{Function, Functions, Overloads, Signature};
use crate::schema::TableSchema;
use crate::syntax::Side;
use crate::types::DataType;
use crate::value::Value;

/// A statement, analysed, which the engine runs.
#[derive(Debug)]
pub enum Statement {
    /// Rows to add, each with its values in the table's column order.
    Insert {
        table: String,
        rows: Vec<Vec<WrittenExpr>>,
    },
    /// Rows to delete: those this `SELECT` of their key columns, in the key's order, returns.
    Delete(Select),
    Flush {
        table: String,
    },
    Select(Select),
    /// The machine code a `SELECT` compiles to, instead of its rows.
    Explain(Select),
    /// Runs a `SELECT`, but returns where its time went instead of its rows.
    ExplainAnalyze(Select),
    CreateTable {
        table: String,
        schema: TableSchema,
    },
    DropTable {
        table: String,
    },
    ShowTables,
    DescribeTable {
        table: String,
    },
    /// Every function, by name, sorted.
    ShowFunctions {
        functions: Vec<(String, Overloads)>,
    },
    /// A function.
    DescribeFunction {
        overloads: Overloads,
    },
    /// The function `name` with the versions a `CREATE FUNCTION` adds, checked and typed. The
    /// engine adds it with `Functions::insert`.
    CreateFunction {
        name: String,
        overloads: Overloads,
    },
}

/// A `SELECT`, analysed.
#[derive(Debug)]
pub struct Select {
    pub table: String,
    /// Its columns come after `table`'s: with `n` there, its `i`-th is `Column(n + i)`.
    pub join: Option<Join>,
    /// Its calls with an `OVER`. Their values come after every table's columns, as columns of their
    /// own.
    pub windows: Vec<WindowCall>,
    /// The `WHERE`'s test, of a row.
    pub filter: Option<Expr<ValueInput>>,
    /// The `GROUP BY`'s values, of a row, if its rows are grouped; none for a `SELECT` of
    /// aggregates without one, which makes one group of every row. Its items and `ORDER BY` are
    /// then computed from a group: they read its keys and aggregates, not a row's columns.
    pub group_by: Option<Vec<Expr<ValueInput>>>,
    /// The result's columns.
    pub items: Vec<Item>,
    /// What to sort the result's rows by: the first, then the next where that ties, and so on.
    pub order_by: Vec<OrderItem>,
    /// The most rows the result may have, a `U64`.
    pub limit: Option<WrittenExpr>,
}

/// An `ASOF JOIN`: with each row, the latest row of `table` before it.
#[derive(Debug)]
pub struct Join {
    pub table: String,
    /// What each of the first columns of `table`'s key must be equal to. The next one says which
    /// rows are before.
    pub matched: Vec<Matched>,
    /// The `SELECT`'s table's column it's compared with to say so, of the same type.
    pub before: usize,
    /// Whether a row where those two are equal isn't before.
    pub strict: bool,
    /// Whether a row with none before it stays, with `NULL`s.
    pub left: bool,
}

/// What a column of the joined table's key must be equal to.
#[derive(Debug)]
pub enum Matched {
    /// This column of the `SELECT`'s table, as in `a.symbol = b.symbol`.
    Column(usize),
    /// A constant, as in `b.symbol = 'MSFT'`.
    Constant(WrittenExpr),
}

/// A call with an `OVER`: a value for each row, of those of its partition that the `WHERE` lets
/// through, in the order of the `SELECT`'s table.
#[derive(Debug)]
pub struct WindowCall {
    pub function: WindowFunction,
    /// Rows with the same first `partition` columns of the table's key are of the same partition.
    pub partition: usize,
}

#[derive(Debug)]
pub enum WindowFunction {
    /// `lag(argument, offset)`: its value `offset` rows before, or `NULL` if there's no such row.
    /// `offset` is a `U64`, and one row if it's left out.
    Lag { argument: Expr<ValueInput>, offset: Option<WrittenExpr> },
    /// An aggregate, which has a `MERGE`, of the rows from the start of `frame` to this one.
    Aggregate { aggregate: Aggregate, frame: Frame },
}

/// Where the rows an aggregate with an `OVER` is of start.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Frame {
    /// At the partition's first.
    Partition,
    /// As many rows before.
    Rows(u64),
    /// At the first whose `column`, a time, a duration or an integer of the `SELECT`'s table, is at
    /// most `length` less, in the column's own unit.
    Range { column: usize, length: u64 },
}

/// A column of a `SELECT`'s result.
#[derive(Debug)]
pub struct Item {
    pub value: Expr<ValueInput>,
    /// As written, or as `AS` says.
    pub name: String,
    pub column_type: DataType,
}

/// A value a `SELECT`'s result's rows are sorted by.
#[derive(Debug)]
pub struct OrderItem {
    pub value: Expr<ValueInput>,
    pub descending: bool,
}

/// A value that's the same for every row, as an `INSERT`'s, a `LIMIT`'s or one in an `ON`, and how
/// it was written: to name it where computing it fails.
#[derive(Debug, Clone)]
pub struct WrittenExpr {
    pub expr: Expr<ValueInput>,
    pub written: String,
}

/// A value, checked and typed, that reads `R`: a `ValueInput`, or in an aggregate's body, what
/// that part of it reads (see `Body`).
#[derive(Debug, Clone)]
pub enum Expr<R> {
    /// A value that's the same for every row.
    Constant(Value),
    /// A `NULL` of a type.
    Null(DataType),
    /// `function(arguments)`, of the arguments of `signature`, one of the function's: a native, or
    /// one with a body, which the engine compiles once per query.
    Call { function: String, arguments: Vec<Expr<R>>, signature: Signature },
    /// What it reads.
    Input(R),
}

/// What a value reads, outside an aggregate's body.
#[derive(Debug, Clone, PartialEq)]
pub enum ValueInput {
    /// The row's `i`-th column.
    Column(usize),
    /// In a group's values, the group's `i`-th key.
    Key(usize),
    /// In a group's values, an aggregate's value over the group.
    Aggregate(Box<Aggregate>),
    /// In a function's body, its `i`-th parameter.
    Parameter(usize),
}

/// What a `STEP` reads.
#[derive(Debug, Clone, PartialEq)]
pub enum StepInput {
    /// The `i`-th parameter, of the row.
    Parameter(usize),
    /// A kept aggregate's value before the row, this one's included.
    Aggregate(Aggregate),
}

/// What a `MERGE` reads: an aggregate's value over one of the two groups.
#[derive(Debug, Clone, PartialEq)]
pub struct MergeInput {
    pub side: Side,
    pub aggregate: Aggregate,
}

/// What a constant reads: nothing.
#[derive(Debug, Clone, PartialEq)]
pub enum NoInput {}

/// Equal if they're the same tree. Constants are equal only if they're of the same type and have
/// the same bits, so `0.0` isn't `-0.0`.
impl<R: PartialEq> PartialEq for Expr<R> {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Expr::Constant(a), Expr::Constant(b)) => a.data_type() == b.data_type() && a == b,
            (
                Expr::Call { function, arguments, signature },
                Expr::Call { function: f, arguments: a, signature: s },
            ) => function == f && arguments == a && signature == s,
            (Expr::Null(a), Expr::Null(b)) => a == b,
            (Expr::Input(a), Expr::Input(b)) => a == b,
            _ => false,
        }
    }
}

impl<R> Expr<R> {
    /// Whether it's the same for every row: it reads nothing.
    #[must_use]
    pub fn is_constant(&self) -> bool {
        match self {
            Expr::Constant(_) | Expr::Null(_) => true,
            Expr::Call { arguments, .. } => arguments.iter().all(Expr::is_constant),
            Expr::Input(_) => false,
        }
    }

    /// Whether it can be `NULL`, calling `functions`, where `input` says whether each value it reads
    /// can be.
    pub fn can_be_null(&self, functions: &Functions, input: &impl Fn(&R) -> bool) -> bool {
        match self {
            Expr::Constant(_) => false,
            Expr::Null(_) => true,
            Expr::Input(read) => input(read),
            Expr::Call { function, arguments, signature } => {
                let nulls: Vec<bool> = arguments
                    .iter()
                    .map(|argument| argument.can_be_null(functions, input))
                    .collect();
                call_can_be_null(function, signature, &nulls, functions)
            }
        }
    }

    /// Whether `test` holds for each value it reads.
    pub(crate) fn all_inputs(&self, test: &mut impl FnMut(&R) -> bool) -> bool {
        match self {
            Expr::Constant(_) | Expr::Null(_) => true,
            Expr::Input(input) => test(input),
            Expr::Call { arguments, .. } => {
                arguments.iter().all(|argument| argument.all_inputs(test))
            }
        }
    }

    /// It, with `map(r)` in place of each `Input(r)`.
    pub fn map_inputs<S>(&self, map: &mut impl FnMut(&R) -> Expr<S>) -> Expr<S> {
        match self {
            Expr::Constant(value) => Expr::Constant(value.clone()),
            Expr::Null(data_type) => Expr::Null(*data_type),
            Expr::Call { function, arguments, signature } => Expr::Call {
                function: function.clone(),
                arguments: arguments.iter().map(|argument| argument.map_inputs(map)).collect(),
                signature: signature.clone(),
            },
            Expr::Input(input) => map(input),
        }
    }
}

/// Whether a call of `function`, of `signature`, can be `NULL`, where `nulls` says whether each of
/// its arguments can be. For one with a body, it may say so of some that can't, when only some
/// arguments can.
#[must_use]
pub fn call_can_be_null(
    function: &str,
    signature: &Signature,
    nulls: &[bool],
    functions: &Functions,
) -> bool {
    let any = nulls.contains(&true);
    match functions.version(function, signature) {
        Some(Function { body: Some(_), gives_null, passes_null, .. }) => {
            *gives_null || (any && *passes_null)
        }
        _ => match function {
            "is_null" => false,
            "coalesce" => nulls.iter().all(|&null| null),
            _ => any,
        },
    }
}

impl Expr<ValueInput> {
    /// It, with `arguments[i]` in place of each `Parameter(i)`.
    #[must_use]
    pub fn with_arguments(&self, arguments: &[Expr<ValueInput>]) -> Expr<ValueInput> {
        self.map_inputs(&mut |input| match input {
            ValueInput::Parameter(i) => arguments[*i].clone(),
            _ => Expr::Input(input.clone()),
        })
    }
}

/// A call of the aggregate `function`, of `signature`, over the values `arguments` of each row.
/// `covariance(a, b)` has two arguments, and `count()`, which counts rows, has none. A constant
/// parameter's argument, as `quantile`'s `q`, reads no column (see `Parameter::constant`).
#[derive(Debug, Clone, PartialEq)]
pub struct Aggregate {
    pub function: String,
    pub arguments: Vec<Expr<ValueInput>>,
    pub signature: Signature,
}

impl Aggregate {
    /// It, with `arguments[i]` in place of each `Parameter(i)` of its arguments.
    #[must_use]
    pub fn with_arguments(&self, arguments: &[Expr<ValueInput>]) -> Aggregate {
        Aggregate {
            function: self.function.clone(),
            arguments: self.arguments.iter().map(|value| value.with_arguments(arguments)).collect(),
            signature: self.signature.clone(),
        }
    }
}
