//! Statements and function declarations as written: what `parse_statements` and
//! `parse_declarations` return.

use crate::schema::{ColumnSchema, Compression, Storage};
use crate::types::{DataType, TimeUnit};
use std::fmt;
use std::ops::Range;

/// A statement, as `parse_statements` builds it.
#[derive(Debug)]
pub struct Statement<'t> {
    pub kind: StatementKind<'t>,
    pub text: Text<'t>,
}

#[derive(Debug)]
pub enum StatementKind<'t> {
    Insert {
        table: Name<'t>,
        /// Each of the table's columns once, in the order of the input row's values;
        /// `None` for the table's order.
        columns: Option<Vec<Name<'t>>>,
        rows: Vec<Vec<Expr<'t>>>,
    },
    /// The rows `filter` holds for.
    Delete {
        table: Name<'t>,
        filter: Expr<'t>,
    },
    Flush {
        table: Name<'t>,
    },
    Select(Query<'t>),
    /// Returns the machine code a `SELECT` compiles to, instead of its rows.
    Explain(Query<'t>),
    /// Runs a `SELECT`, and returns where its time went instead of its rows.
    ExplainAnalyze(Query<'t>),
    CreateTable {
        table: Name<'t>,
        columns: Vec<ColumnSchema>,
        /// The key's columns, in the key's order.
        key: Vec<Name<'t>>,
        storage: Storage,
        compression: Compression,
    },
    DropTable {
        table: Name<'t>,
    },
    ShowTables,
    DescribeTable {
        table: Name<'t>,
    },
    ShowFunctions,
    DescribeFunction {
        function: Name<'t>,
    },
    /// `CREATE FUNCTION`: adds a function for later requests, until the engine stops.
    CreateFunction {
        declaration: Declaration<'t>,
    },
}

impl Statement<'_> {
    /// The tables it names.
    #[must_use]
    pub fn tables(&self) -> Vec<&str> {
        match &self.kind {
            StatementKind::Select(query)
            | StatementKind::Explain(query)
            | StatementKind::ExplainAnalyze(query) => {
                let joined = query.join.iter().map(|join| &join.table);
                [&query.table].into_iter().chain(joined).map(|t| t.name.name.as_str()).collect()
            }
            StatementKind::Insert { table, .. }
            | StatementKind::Delete { table, .. }
            | StatementKind::Flush { table }
            | StatementKind::DropTable { table }
            | StatementKind::DescribeTable { table }
            | StatementKind::CreateTable { table, .. } => vec![&table.name],
            StatementKind::ShowTables
            | StatementKind::ShowFunctions
            | StatementKind::DescribeFunction { .. }
            | StatementKind::CreateFunction { .. } => Vec::new(),
        }
    }
}

#[derive(Debug)]
pub struct Query<'t> {
    pub table: TableReference<'t>,
    pub join: Option<Box<Join<'t>>>,
    pub projection: Projection<'t>,
    pub filter: Option<Expr<'t>>,
    pub group_by: Vec<Expr<'t>>,
    /// Those its `WINDOW` names.
    pub windows: Vec<(Name<'t>, WindowSpec<'t>)>,
    pub order_by: Vec<OrderItem<'t>>,
    pub limit: Option<Expr<'t>>,
}

/// A table a `SELECT` reads, and its `AS` name.
#[derive(Debug)]
pub struct TableReference<'t> {
    pub name: Name<'t>,
    pub alias: Option<Name<'t>>,
}

impl TableReference<'_> {
    /// What the `SELECT` calls it: its `AS` name, if it has one.
    pub(crate) fn called(&self) -> &str {
        &self.alias.as_ref().unwrap_or(&self.name).name
    }
}

/// An `ASOF JOIN`: with each row of the `SELECT`'s table, the latest row of this one before it.
#[derive(Debug)]
pub struct Join<'t> {
    pub table: TableReference<'t>,
    /// `LEFT`: a row with none before it stays, with `NULL`s.
    pub left: bool,
    pub on: Expr<'t>,
}

/// What a `SELECT` returns.
#[derive(Debug)]
pub enum Projection<'t> {
    /// The `*`.
    All(Text<'t>),
    Named(Vec<SelectItem<'t>>),
}

/// A value a `SELECT` returns, and its `AS` name.
#[derive(Debug, Clone)]
pub struct SelectItem<'t> {
    pub expr: Expr<'t>,
    pub alias: Option<Name<'t>>,
}

/// The rows a function with an `OVER` reads, around each row: those with the same `partition_by`, in
/// this order.
#[derive(Debug, Clone)]
pub struct WindowSpec<'t> {
    /// The window it adds a `frame` to, by its name: it has no more of its own then.
    pub base: Option<Name<'t>>,
    pub partition_by: Vec<Expr<'t>>,
    pub order_by: Vec<OrderItem<'t>>,
    pub frame: Option<Frame<'t>>,
    pub text: Text<'t>,
}

/// Equal if they say the same: where they're written doesn't count.
impl PartialEq for WindowSpec<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.base == other.base
            && self.partition_by == other.partition_by
            && self.order_by == other.order_by
            && self.frame == other.frame
    }
}

/// Which rows of the partition an aggregate with an `OVER` is of: from `start` to the current row.
#[derive(Debug, Clone)]
pub struct Frame<'t> {
    pub unit: FrameUnit,
    pub start: FrameStart<'t>,
    pub text: Text<'t>,
}

/// As `WindowSpec`'s.
impl PartialEq for Frame<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.unit == other.unit && self.start == other.start
    }
}

/// What a frame counts back in: rows, or the `ORDER BY`'s value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameUnit {
    Rows,
    Range,
}

#[derive(Debug, Clone, PartialEq)]
pub enum FrameStart<'t> {
    /// `UNBOUNDED PRECEDING`: the partition's first row.
    Unbounded,
    CurrentRow,
    /// `19 PRECEDING` or `5m PRECEDING`: the literal.
    Preceding(Expr<'t>),
}

/// A call with an `OVER`, as `lag(price) OVER w`.
#[derive(Debug, Clone, PartialEq)]
pub struct Over<'t> {
    /// Lowercased.
    pub function: String,
    pub arguments: Vec<Expr<'t>>,
    pub window: Window<'t>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Window<'t> {
    /// One that the `SELECT`'s `WINDOW` names.
    Named(Name<'t>),
    Spec(Box<WindowSpec<'t>>),
}

/// A value an `ORDER BY` sorts by.
#[derive(Debug, Clone, PartialEq)]
pub struct OrderItem<'t> {
    pub expr: Expr<'t>,
    pub descending: bool,
}

#[derive(Debug, Clone)]
pub struct Expr<'t> {
    pub kind: ExprKind<'t>,
    pub text: Text<'t>,
}

/// Equal if their trees are equal: where they're written doesn't count.
impl PartialEq for Expr<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.kind == other.kind
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum ExprKind<'t> {
    Column(String),
    DecimalLiteral(String),
    FloatLiteral(String),
    BinaryLiteral(String),
    OctalLiteral(String),
    HexLiteral(String),
    DurationLiteral {
        count: String,
        unit: TimeUnit,
    },
    StringLiteral(String),
    BoolLiteral(bool),
    NullLiteral,
    /// A call, as `sqrt(a)`, `sum(a)`, or `a + b`, which calls `add`.
    Call {
        /// Lowercased.
        function: String,
        /// The variable types written in a turbofish, as in `now::<time(s)>()`.
        types: Vec<DataType>,
        arguments: Vec<Expr<'t>>,
    },
    Over(Box<Over<'t>>),
    /// `t.price`, a table's column, or in a `MERGE`, an aggregate of one side: `LEFT.avg`, or
    /// `RIGHT.count()`. `value` is a `Column` or a `Call`.
    Qualified {
        qualifier: String,
        value: Box<Expr<'t>>,
    },
}

/// The groups a `MERGE` combines: `Left`'s rows come before `Right`'s.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    Left,
    Right,
}

impl Side {
    /// The side a `MERGE` calls `name`.
    pub(crate) fn named(name: &str) -> Option<Side> {
        match name.to_ascii_lowercase().as_str() {
            "left" => Some(Side::Left),
            "right" => Some(Side::Right),
            _ => None,
        }
    }
}

impl<'t> Expr<'t> {
    /// An iterator over this and every value under it.
    pub(crate) fn walk(&self) -> impl Iterator<Item = &Expr<'t>> {
        let mut next = vec![self];
        std::iter::from_fn(move || {
            let expr = next.pop()?;
            next.extend(expr.operands().iter().rev());
            Some(expr)
        })
    }

    /// A call's arguments, `OVER` or not, or a qualified value; none for anything else.
    pub(crate) fn operands(&self) -> &[Expr<'t>] {
        match &self.kind {
            ExprKind::Call { arguments, .. } => arguments,
            ExprKind::Over(over) => &over.arguments,
            ExprKind::Qualified { value, .. } => std::slice::from_ref(value),
            _ => &[],
        }
    }
}

impl fmt::Display for Expr<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.text)
    }
}

/// A table, column or function name.
#[derive(Debug, Clone)]
pub struct Name<'t> {
    pub name: String,
    pub text: Text<'t>,
}

/// Equal if they're the same name: where they're written doesn't count.
impl PartialEq for Name<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name
    }
}

/// A function's declaration.
#[derive(Debug, Clone)]
pub struct Declaration<'t> {
    pub kind: Kind,
    /// Lowercased.
    pub name: Name<'t>,
    /// Its type variables, as `N` in `<N: number>`.
    pub generics: Vec<Generic<'t>>,
    pub parameters: Vec<ParameterDeclaration<'t>>,
    /// The last parameter repeats.
    pub variadic: bool,
    pub result: TypeExpr<'t>,
    pub definition: Definition<'t>,
    /// From its name to its result (e.g. `stddev<N: number>(x N) -> f64`).
    pub signature: Text<'t>,
    /// Its doc comment, if it has one.
    pub doc: Option<String>,
    pub text: Text<'t>,
}

#[derive(Debug, Clone)]
pub enum Definition<'t> {
    /// No body: the engine computes it (e.g. `FUNCTION sqrt<F: float>(x F) -> F;`).
    /// Only `std/` declares these.
    Native,
    /// `{ value [ WHEN when ] }`, computed from its parameters, or an aggregate's from other
    /// aggregates. `NULL` where `when` is false.
    Computed { value: Expr<'t>, when: Option<Expr<'t>> },
    /// `{ START start STEP step [ MERGE merge ] [ EMPTY empty ] }`: an aggregate that keeps its own
    /// value for each group.
    Kept {
        start: Expr<'t>,
        step: Expr<'t>,
        merge: Option<Box<Expr<'t>>>,
        empty: Option<Box<Expr<'t>>>,
    },
}

/// Whether a declaration is a `FUNCTION` or an `AGGREGATE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// One value per row: `ln`, `add`.
    Scalar,
    /// One value per group of rows: `sum`, `stddev`.
    Aggregate,
}

impl fmt::Display for Kind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Kind::Scalar => "scalar",
            Kind::Aggregate => "aggregate",
        })
    }
}

/// A type variable and its types: `N: number`, or `T: number | time`.
#[derive(Debug, Clone)]
pub struct Generic<'t> {
    pub name: Name<'t>,
    /// Each once, in order.
    pub types: Vec<DataType>,
}

/// A parameter, as declared: `x N`, or `q CONST f64`.
#[derive(Debug, Clone)]
pub struct ParameterDeclaration<'t> {
    pub name: Name<'t>,
    pub type_expr: TypeExpr<'t>,
    /// `CONST`: its argument must be the same for every row.
    pub constant: bool,
}

/// A parameter's or a result's type, as written.
#[derive(Debug, Clone)]
pub enum TypeExpr<'t> {
    Type(DataType),
    /// One of the declaration's type variables.
    Variable(Name<'t>),
}

/// Where a text being parsed is from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source<'t> {
    /// A file the engine loads, called `name`.
    File { name: &'t str, text: &'t str },
    /// What a client sent.
    Input(&'t str),
}

impl<'t> Source<'t> {
    #[must_use]
    pub fn text(&self) -> &'t str {
        match self {
            Source::File { text, .. } | Source::Input(text) => text,
        }
    }
}

/// A stretch of a source, as written; errors point at it.
#[derive(Debug, Clone, Copy)]
pub struct Text<'t> {
    source: Source<'t>,
    /// Its byte offsets in the source: from `start` up to, but not including, `end`.
    start: usize,
    end: usize,
}

impl<'t> Text<'t> {
    pub(crate) fn of(source: Source<'t>, bytes: Range<usize>) -> Self {
        Text { source, start: bytes.start, end: bytes.end }
    }

    /// From the start of this to the end of `other`, in the same source.
    pub(crate) fn to(self, other: Text<'t>) -> Self {
        Text { end: other.end, ..self }
    }

    #[must_use]
    pub fn as_str(&self) -> &'t str {
        &self.source.text()[self.start..self.end]
    }

    /// Its first byte's offset in the source.
    #[must_use]
    pub fn start(&self) -> usize {
        self.start
    }

    /// The offset of the byte after its last.
    #[must_use]
    pub fn end(&self) -> usize {
        self.end
    }

    #[must_use]
    pub fn source(&self) -> Source<'t> {
        self.source
    }
}

/// As written, but on one line: each newline becomes a space, so a message that quotes a value
/// written over several lines stays on one line.
impl fmt::Display for Text<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut lines = self.as_str().split('\n');
        if let Some(first) = lines.next() {
            f.write_str(first)?;
        }
        for line in lines {
            write!(f, " {line}")?;
        }
        Ok(())
    }
}
