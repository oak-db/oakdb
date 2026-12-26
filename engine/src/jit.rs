//! Compiles a `SELECT` into native code with LLVM: a loop over a batch of rows that filters them,
//! then outputs or aggregates those that pass.
//!
//! - `structs`: the LLVM types of rows, which `storage::row` lays out.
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
mod machine;
mod orc;
mod query;
mod rolling;
mod rows;
mod structs;

pub use expr::value_type;
pub use groups::{AggregateQuery, Aggregates};
pub use orc::Batch;
pub use rolling::{RollingQuery, Split};
pub use rows::{RowQuery, Rows};

use crate::functions::Bodies;
use ir::Module;
use language::functions::{Functions, Signature};
use language::types::DataType;
use llvm_sys::support::LLVMParseCommandLineOptions;
use llvm_sys::target::{LLVM_InitializeNativeAsmPrinter, LLVM_InitializeNativeTarget};
use machine::TargetMachine;
use std::sync::Once;
use storage::row::field::Field;
use storage::row::{Layout, RowFields};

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

/// The rows a query reads, and what computing values from them needs.
#[derive(Clone, Copy)]
pub struct Source<'a> {
    pub fields: &'a RowFields,
    /// How each row a batch points to is laid out; `None` if batches are columns rather than rows.
    pub input: Option<&'a Layout>,
    /// The rows to keep, a `BOOL` value; every row when `None`.
    pub filter: Option<&'a Expr>,
    /// The bodies of the functions the values call that have one.
    pub bodies: &'a Bodies,
    /// The functions they call.
    pub functions: &'a Functions,
}

impl Source<'_> {
    /// The fields of the struct the loop writes `values` in: an output row, or a group's key.
    fn output_fields(&self, values: &[Expr]) -> RowFields {
        let nullable = |input: &Input| match input {
            Input::Column(c) => self.fields.is_nullable(*c),
            _ => false,
        };
        RowFields::new(values.iter().map(|value| {
            let field = Field::from(value_type(value, self.fields));
            (field, value.can_be_null(self.functions, &nullable))
        }))
    }
}

/// A query of any kind. `RowQuery`, `AggregateQuery` and `RollingQuery` each compile theirs.
pub struct Query<'a> {
    pub source: Source<'a>,
    pub output: Output<'a>,
}

/// What a query outputs for the rows that pass.
#[derive(Clone, Copy)]
pub enum Output<'a> {
    /// See `RowQuery::compile`.
    Rows(&'a [Expr]),
    /// See `AggregateQuery::compile`.
    Aggregates { keys: &'a [Expr], slots: &'a [Slot] },
    /// See `RollingQuery::compile`.
    Rolling { slots: &'a [Slot], values: &'a [Rolled] },
}

impl Query<'_> {
    /// Which of a row's fields the query reads: a scan needs to provide no others.
    #[must_use]
    pub fn reads(&self) -> Vec<bool> {
        let fields = self.source.fields;
        let mut read = vec![false; fields.all.len()];
        let mut mark = |value| expr::mark_fields(value, fields, &mut read);
        if let Some(filter) = self.source.filter {
            mark(filter);
        }
        let (values, slots): (&[Expr], &[Slot]) = match self.output {
            Output::Rows(values) => (values, &[]),
            Output::Aggregates { keys, slots } => (keys, slots),
            Output::Rolling { slots, .. } => (&[], slots),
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

    /// The assembly it compiles to.
    ///
    /// # Errors
    /// If LLVM fails.
    pub fn assembly(&self) -> Result<String, String> {
        let machine = TargetMachine::host()?;
        // SAFETY: the module is new, and dropped after the machine is done with it.
        unsafe {
            let module = Module::new(c"query");
            query::build(&machine, module.context, module.module, self)?;
            machine.assembly(module.module)
        }
    }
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
