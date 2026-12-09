//! Turning a query's IR into native code with LLVM's ORC JIT, and running it over a batch.

use super::Query;
use super::arena::Arena;
use super::expr::passed;
use super::layout::Layout;
use super::machine::{TargetMachine, check};
use super::query::{Layouts, QUERY_SYMBOL, QueryFn, build};
use crate::error::EvaluationError;
use llvm_sys::core::{LLVMDisposeModule, LLVMModuleCreateWithNameInContext};
use llvm_sys::orc2::lljit::{
    LLVMOrcCreateLLJIT, LLVMOrcDisposeLLJIT, LLVMOrcLLJITAddLLVMIRModule,
    LLVMOrcLLJITGetGlobalPrefix, LLVMOrcLLJITGetMainJITDylib, LLVMOrcLLJITLookup, LLVMOrcLLJITRef,
};
use llvm_sys::orc2::{
    LLVMOrcCreateDynamicLibrarySearchGeneratorForProcess, LLVMOrcCreateNewThreadSafeContext,
    LLVMOrcCreateNewThreadSafeModule, LLVMOrcDisposeThreadSafeContext, LLVMOrcJITDylibAddGenerator,
    LLVMOrcThreadSafeContextGetContext,
};
use std::ptr;

/// A batch of rows for a compiled query to run over.
#[derive(Clone, Copy)]
pub enum Batch<'a> {
    /// A pointer to each row, laid out as the query's input.
    Rows(&'a [*const u8]),
    /// `len` rows stored as columns. `pointers[0]` is the deleted flags (one byte per row, nonzero
    /// to skip it); `pointers[1..]` is each column's array. Columns not read may dangle.
    Columns { pointers: &'a [*const u8], len: usize },
}

impl Batch<'_> {
    /// The number of rows, deleted ones included.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Batch::Rows(rows) => rows.len(),
            Batch::Columns { len, .. } => *len,
        }
    }
}

/// A compiled `Query`'s loop, ready to run over batches. It owns the JIT that holds its code.
pub(super) struct Compiled {
    jit: LLVMOrcLLJITRef,
    function: QueryFn,
    /// Whether the loop is over runs of columns rather than rows.
    columnar: bool,
    /// The layout of each output row, or of the accumulators.
    output: Layout,
    /// Boxed, as the loop is handed its address.
    arena: Box<Arena>,
}

// SAFETY: the JIT is only touched to dispose of it, and the compiled function only reads and writes
// the buffers each call is given.
unsafe impl Send for Compiled {}

impl Drop for Compiled {
    fn drop(&mut self) {
        // SAFETY: the JIT is owned by `self`. Disposing only fails on errors in the JIT's own
        // teardown, which a query can do nothing about.
        let _ = check(unsafe { LLVMOrcDisposeLLJIT(self.jit) });
    }
}

impl Compiled {
    /// Compiles `query` in a JIT of its own. Also returns the key's layout, for groups.
    pub(super) fn new(query: &Query) -> Result<(Self, Option<Layout>), String> {
        super::init();
        // SAFETY: the JIT is new, and `Compiled` owns it from here on.
        unsafe {
            // A null builder: the JIT detects the host, as `TargetMachine::host` does.
            let mut jit = ptr::null_mut();
            check(LLVMOrcCreateLLJIT(&raw mut jit, ptr::null_mut()))?;
            let (function, layouts) = match link_process(jit).and_then(|()| add_query(jit, query)) {
                Ok(loaded) => loaded,
                Err(e) => {
                    let _ = check(LLVMOrcDisposeLLJIT(jit));
                    return Err(e);
                }
            };
            let compiled = Compiled {
                jit,
                function,
                columnar: query.columnar,
                output: layouts.output,
                arena: Box::default(),
            };
            Ok((compiled, layouts.key))
        }
    }

    /// The layout of each output row, or of the accumulators.
    pub fn output(&self) -> &Layout {
        &self.output
    }

    /// Runs the loop over `batch` and returns how many rows passed. Each row that passes is written
    /// to `out`, laid out as `output()`; for aggregates, it updates the accumulators in `out`; for
    /// groups, those `groups::group` returns for `out`.
    ///
    /// # Errors
    /// If computing a value failed on some row, which leaves `out` with nothing to read.
    ///
    /// # Panics
    /// If `batch` isn't of the kind the query was compiled for.
    ///
    /// # Safety
    /// `batch` must match the query's input, and `out` must be big enough for the query's output.
    pub unsafe fn run(&mut self, batch: Batch, out: *mut u8) -> Result<usize, EvaluationError> {
        assert_eq!(
            matches!(batch, Batch::Columns { .. }),
            self.columnar,
            "the query was compiled for other batches"
        );
        let pointers = match batch {
            Batch::Rows(rows) => rows,
            Batch::Columns { pointers, .. } => pointers,
        };
        self.arena.reset();
        let arena: *mut Arena = &raw mut *self.arena;
        // SAFETY: the caller vouches for the batch and for `out`, and the arena is the loop's own.
        let result = unsafe { (self.function)(pointers.as_ptr(), batch.len() as u64, out, arena) };
        passed(result)
    }
}

/// Lets the compiled code call functions in this process, such as libc's `memcmp`, by looking up
/// any name the module doesn't define here.
unsafe fn link_process(jit: LLVMOrcLLJITRef) -> Result<(), String> {
    let mut generator = ptr::null_mut();
    unsafe {
        let prefix = LLVMOrcLLJITGetGlobalPrefix(jit);
        check(LLVMOrcCreateDynamicLibrarySearchGeneratorForProcess(
            &raw mut generator,
            prefix,
            None,
            ptr::null_mut(),
        ))?;
        // The JIT's library takes over the generator.
        LLVMOrcJITDylibAddGenerator(LLVMOrcLLJITGetMainJITDylib(jit), generator);
    }
    Ok(())
}

/// Builds `query` into an optimised module, hands it to `jit` and looks up the compiled function,
/// with where it puts what it writes.
unsafe fn add_query(jit: LLVMOrcLLJITRef, query: &Query) -> Result<(QueryFn, Layouts), String> {
    unsafe {
        let thread_safe_context = LLVMOrcCreateNewThreadSafeContext();
        let context = LLVMOrcThreadSafeContextGetContext(thread_safe_context);
        let module = LLVMModuleCreateWithNameInContext(c"query".as_ptr(), context);
        let built =
            TargetMachine::host().and_then(|machine| build(&machine, context, module, query));
        let layouts = match built {
            Ok(layouts) => layouts,
            Err(e) => {
                LLVMDisposeModule(module);
                LLVMOrcDisposeThreadSafeContext(thread_safe_context);
                return Err(e);
            }
        };
        // The thread-safe module takes over the module, and keeps the context alive.
        let thread_safe_module = LLVMOrcCreateNewThreadSafeModule(module, thread_safe_context);
        LLVMOrcDisposeThreadSafeContext(thread_safe_context);
        check(LLVMOrcLLJITAddLLVMIRModule(
            jit,
            LLVMOrcLLJITGetMainJITDylib(jit),
            thread_safe_module,
        ))?;

        let mut address = 0;
        check(LLVMOrcLLJITLookup(jit, &raw mut address, QUERY_SYMBOL.as_ptr()))?;
        let address = usize::try_from(address).expect("an address in this process fits a usize");
        // SAFETY: `QUERY_SYMBOL` is a `QueryFn`, and lives as long as the JIT.
        let function = std::mem::transmute::<usize, QueryFn>(address);
        Ok((function, layouts))
    }
}
