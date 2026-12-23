//! Compiles a `SELECT` into native code with LLVM: one loop over a batch of rows that filters each
//! row and copies the projected values of the rows that pass.
//!
//! - `layout`: how rows sit in memory.
//! - `query`: emits the loop; `ir` has the IR helpers, and `expr` emits the values.
//! - `rows`, `aggregate`, `groups`, `rolling`: each kind of output, and reading it back.
//! - `arena`: memory for the strings the loop computes.
//! - `machine`: optimises for this CPU and prints assembly; `orc`: loads and runs the code.
//!
//! IR-emitting functions are named `emit_*`.

mod aggregate;
pub(crate) mod arena;
pub(crate) mod expr;
mod groups;
pub(crate) mod ir;
pub mod layout;
mod machine;
mod orc;
mod query;
mod rolling;
mod rows;

pub use expr::column_type;
pub use groups::{AggregateQuery, Aggregates};
pub use orc::Batch;
pub use rolling::{RollingQuery, Split};

/// A value the engine computes or compiles, of a row or of a group (see `interpreter::group`).
pub type Expr = language::typed::Expr<Input>;

/// What a value reads.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Input {
    /// The row's `i`-th column.
    Column(usize),
    /// In a group's values, the group's `i`-th key.
    Key(usize),
    /// In a group's values, slot `k`'s value; in a slot's `STEP`, its value before the row; in its
    /// `MERGE`, see `Kept::merge`.
    Slot(usize),
    /// In a function's body, its `i`-th parameter.
    Parameter(usize),
}

/// A call of the aggregate `function`, of `signature`, over the values `arguments` of each row.
#[derive(Debug, Clone)]
pub struct Aggregate {
    pub function: String,
    pub arguments: Vec<Expr>,
    pub signature: Signature,
}

/// An aggregate a group keeps. Its constant parts are computed before compiling.
#[derive(Debug, Clone)]
pub struct Slot {
    pub aggregate: Aggregate,
    /// Only rows where none of these is `NULL` count for it: the arguments that can be, of the call
    /// it's kept for.
    pub present: Vec<Expr>,
    /// How it keeps its value; `None` for a native, which the engine computes, as `quantile`.
    pub kept: Option<Kept>,
}

/// How a slot keeps its own value: `start` after the group's first row, and `step` after each
/// later one. Both read the row's columns, and `step` the slots' values before the row too.
#[derive(Debug, Clone)]
pub struct Kept {
    pub start: Expr,
    pub step: Expr,
    /// Its value over two groups' rows, without which they can't be merged. `Slot(2 * k)` is slot
    /// `k`'s value over the earlier group, and `Slot(2 * k + 1)` over the later.
    pub merge: Option<Expr>,
    /// Its value over no rows, a constant; without one, it's `NULL`.
    pub empty: Option<Expr>,
}

/// A value of a group of rows, computed from its slots.
#[derive(Debug, Clone)]
pub struct Rolled {
    pub value: Expr,
    /// It's `NULL` unless each of these holds.
    pub conditions: Vec<Expr>,
    pub data_type: DataType,
}
pub use rows::{RowQuery, Rows};

use crate::functions::Bodies;
use crate::row::DataType;
use expr::value_types;
use groups::Key;
use ir::Module;
use language::functions::{Functions, Signature};
use layout::Layout;
use llvm_sys::support::LLVMParseCommandLineOptions;
use llvm_sys::target::{LLVM_InitializeNativeAsmPrinter, LLVM_InitializeNativeTarget};
use machine::TargetMachine;
use orc::Compiled;
use std::sync::{Arc, Once};

/// What to compile.
pub struct Query<'a> {
    /// The type of every column in the batch.
    pub types: &'a [DataType],
    /// How each of a row's fields holds its value (see `layout::fields`).
    pub fields: &'a [layout::Field],
    /// Which field is each column's flag (see `layout::null_flags`).
    pub null_flags: &'a [Option<usize>],
    /// How each row a batch points to is laid out; `None` if batches are columns rather than rows.
    pub input: Option<&'a Layout>,
    /// The rows to keep, a `BOOL` value; every row when `None`.
    pub filter: Option<&'a Expr>,
    /// What to output for the rows that pass.
    pub output: &'a Output,
    /// The bodies of the functions the values call that have one.
    pub bodies: &'a Bodies,
    /// The functions they call.
    pub functions: &'a Functions,
}

impl Query<'_> {
    /// Which of a row's fields the compiled query reads: a scan needs to provide no others.
    #[must_use]
    pub fn reads(&self) -> Vec<bool> {
        let mut read = vec![false; self.fields.len()];
        let mut mark = |value| expr::mark_fields(value, self.null_flags, &mut read);
        if let Some(filter) = self.filter {
            mark(filter);
        }
        let (values, slots): (&[Expr], &[Slot]) = match self.output {
            Output::Rows(values) => (values, &[]),
            Output::OneGroup(slots) | Output::Rolling { slots, .. } => (&[], slots),
            Output::Groups { keys, slots } => (keys, slots),
        };
        for value in values {
            mark(value);
        }
        // A kept slot's START and STEP read only what its arguments do.
        for slot in slots {
            for value in slot.aggregate.arguments.iter().chain(&slot.present) {
                mark(value);
            }
        }
        read
    }

    /// Which field is the flag of each of `values` that can be `NULL`, in the struct the loop writes
    /// them in: an output row, or a group's key.
    fn output_flags(&self, values: &[Expr]) -> Vec<Option<usize>> {
        let nullable = |input: &Input| match input {
            Input::Column(c) => self.null_flags[*c].is_some(),
            _ => false,
        };
        layout::flags_after(values.iter().map(|value| value.can_be_null(self.functions, &nullable)))
    }
}

/// What a query outputs for the rows that pass.
pub enum Output {
    /// Writes these values out, as one output row each.
    Rows(Vec<Expr>),
    /// Updates these slots' accumulators, which persist across batches: every row that passes is
    /// of one group, as in a `SELECT` of aggregates without a `GROUP BY`.
    OneGroup(Vec<Slot>),
    /// Updates these slots' accumulators for the row's group: the rows for which `keys` all come
    /// to the same.
    Groups { keys: Vec<Expr>, slots: Vec<Slot> },
    /// Computes `values`, of these slots, over the rows up to each row. For columns, without a
    /// filter (see `rolling`). Each slot has a `MERGE`.
    Rolling { slots: Vec<Slot>, values: Vec<Rolled> },
}

/// A compiled `Query`, ready to run over batches, by what it outputs.
pub enum CompiledQuery {
    Rows(Arc<RowQuery>),
    Aggregates(Arc<AggregateQuery>),
    Rolling(Arc<RollingQuery>),
}

/// Guards the initialisation of LLVM's code generator for this machine.
static NATIVE_TARGET: Once = Once::new();

/// Initialises LLVM for this machine. Safe to call more than once.
pub fn init() {
    // SAFETY: plain initialisation calls; they report failure as 1.
    NATIVE_TARGET.call_once(|| unsafe {
        assert_eq!(LLVM_InitializeNativeTarget(), 0, "no native LLVM target");
        assert_eq!(LLVM_InitializeNativeAsmPrinter(), 0, "no native LLVM asm printer");
        // `EXPLAIN` prints Intel syntax: `mov rax, [rdi]`, the destination first. LLVM only takes
        // that as a command-line option, which is set once for the process and only changes how
        // assembly is printed.
        let options = [c"engine".as_ptr(), c"-x86-asm-syntax=intel".as_ptr()];
        LLVMParseCommandLineOptions(2, options.as_ptr(), std::ptr::null());
    });
}

/// Compiles `query` into native code.
///
/// # Errors
/// If LLVM fails.
pub fn compile(query: &Query) -> Result<CompiledQuery, String> {
    if let Output::Rolling { .. } = query.output {
        return Ok(CompiledQuery::Rolling(Arc::new(RollingQuery::new(query)?)));
    }
    let (compiled, key_layout) = Compiled::new(query)?;
    Ok(match query.output {
        Output::Rows(exprs) => {
            let null_flags = query.output_flags(exprs);
            CompiledQuery::Rows(Arc::new(RowQuery::new(compiled, exprs, query.types, null_flags)))
        }
        Output::OneGroup(slots) => CompiledQuery::Aggregates(Arc::new(AggregateQuery::new(
            compiled,
            None,
            slots,
            query.types,
        ))),
        Output::Groups { keys, slots } => {
            let key = Key {
                types: value_types(keys, query.types),
                null_flags: query.output_flags(keys),
                layout: key_layout.expect("a query of groups has a key"),
            };
            CompiledQuery::Aggregates(Arc::new(AggregateQuery::new(
                compiled,
                Some(key),
                slots,
                query.types,
            )))
        }
        Output::Rolling { .. } => unreachable!("compiled above"),
    })
}

/// The assembly `compile` would generate for `query`.
///
/// # Errors
/// As `compile`.
pub fn assembly(query: &Query) -> Result<String, String> {
    let machine = TargetMachine::host()?;
    // SAFETY: the module is new, and dropped after the machine is done with it.
    unsafe {
        let module = Module::new(c"query");
        query::build(&machine, module.context, module.module, query)?;
        machine.assembly(module.module)
    }
}
