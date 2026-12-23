//! Turning a query's IR into native code with LLVM's ORC JIT, and running it over a batch.

use super::Query;
use super::arena::Arena;
use super::expr::passed;
use super::layout::Layout;
use super::machine::{TargetMachine, check};
use super::query::{Layouts, MERGE_SYMBOL, MergeFn, QUERY_SYMBOL, QueryFn, build};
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
use std::ffi::CStr;
use std::ptr;

/// A batch of rows for a compiled query to run over.
#[derive(Clone, Copy)]
pub enum Batch<'a> {
    /// A pointer to each row, laid out as the query's input.
    Rows(&'a [*const u8]),
    /// `len` rows stored as columns. `pointers[0]` is the deleted flags (one byte per row, nonzero
    /// to skip it); `pointers[1..]` is each field's array (see `layout::fields`). Those
    /// not read may dangle.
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
    /// Merges two groups' accumulators, if the query's can be.
    merge: Option<MergeFn>,
    /// Whether the loop is over runs of columns rather than rows.
    columnar: bool,
    /// The layout of each output row, or of the accumulators.
    output: Layout,
}

// SAFETY: the JIT is only touched to dispose of it, and the compiled functions only read and write
// the buffers each call is given.
unsafe impl Send for Compiled {}
// SAFETY: as above, so any number of threads may call them at once.
unsafe impl Sync for Compiled {}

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
            let (function, merge, layouts) =
                match link_process(jit).and_then(|()| add_query(jit, query)) {
                    Ok(loaded) => loaded,
                    Err(e) => {
                        let _ = check(LLVMOrcDisposeLLJIT(jit));
                        return Err(e);
                    }
                };
            let compiled = Compiled {
                jit,
                function,
                merge,
                columnar: query.input.is_none(),
                output: layouts.output,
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
    /// groups, those `groups::group` returns for `out`. The strings it computes are in `arena`,
    /// which it resets first.
    ///
    /// # Errors
    /// If computing a value failed on some row, which leaves `out` with nothing to read.
    ///
    /// # Panics
    /// If `batch` isn't of the kind the query was compiled for.
    ///
    /// # Safety
    /// `batch` must match the query's input, and `out` must be big enough for the query's output.
    pub unsafe fn run(
        &self,
        batch: Batch,
        out: *mut u8,
        arena: &mut Arena,
    ) -> Result<usize, EvaluationError> {
        assert_eq!(
            matches!(batch, Batch::Columns { .. }),
            self.columnar,
            "the query was compiled for other batches"
        );
        let pointers = match batch {
            Batch::Rows(rows) => rows,
            Batch::Columns { pointers, .. } => pointers,
        };
        arena.reset();
        // SAFETY: the caller vouches for the batch and for `out`, and lends the arena.
        let result = unsafe { (self.function)(pointers.as_ptr(), batch.len() as u64, out, arena) };
        passed(result)
    }

    /// Whether `merge` can merge two groups.
    pub fn merges(&self) -> bool {
        self.merge.is_some()
    }

    /// Merges into `left`, the accumulators of a group that has rows, those of `right`, the same
    /// group's over later rows. Not a native slot's (see `aggregate::append_values`).
    ///
    /// # Errors
    /// If computing a value failed, which leaves `left` with nothing to read.
    ///
    /// # Panics
    /// If the query's accumulators can't be merged.
    ///
    /// # Safety
    /// Both must be laid out as `output()`, as the loop left them.
    pub unsafe fn merge(
        &self,
        left: *mut u8,
        right: *const u8,
        arena: &mut Arena,
    ) -> Result<(), EvaluationError> {
        let merge = self.merge.expect("every aggregate has a MERGE");
        arena.reset();
        // SAFETY: the caller vouches for both, and lends the arena.
        passed(unsafe { merge(left, right, arena) }).map(|_| ())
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

/// Builds `query` into an optimised module, hands it to `jit` and looks up the compiled functions,
/// with where they put what they write.
unsafe fn add_query(
    jit: LLVMOrcLLJITRef,
    query: &Query,
) -> Result<(QueryFn, Option<MergeFn>, Layouts), String> {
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

        let address_of = |symbol: &CStr| -> Result<usize, String> {
            let mut address = 0;
            check(LLVMOrcLLJITLookup(jit, &raw mut address, symbol.as_ptr()))?;
            Ok(usize::try_from(address).expect("an address in this process fits a usize"))
        };
        // SAFETY: `QUERY_SYMBOL` is a `QueryFn`, and lives as long as the JIT.
        let function = std::mem::transmute::<usize, QueryFn>(address_of(QUERY_SYMBOL)?);
        let merge = if layouts.merges {
            // SAFETY: as above; `MERGE_SYMBOL` is a `MergeFn`.
            Some(std::mem::transmute::<usize, MergeFn>(address_of(MERGE_SYMBOL)?))
        } else {
            None
        };
        Ok((function, merge, layouts))
    }
}
