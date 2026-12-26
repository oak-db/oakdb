//! Turning a query's IR into native code with LLVM's ORC JIT, and running it over a batch.

use super::Query;
use super::arena::Arena;
use super::expr::passed;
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
use storage::layout::Layout;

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

/// A JIT that holds the code of a `Query`.
pub(super) struct Jit(LLVMOrcLLJITRef);

/// A compiled `Query`'s loop, ready to run over batches.
pub(super) struct Compiled {
    function: QueryFn,
    /// Merges two groups' accumulators, if the query's can be.
    merge: Option<MergeFn>,
    /// Whether the loop is over runs of columns rather than rows.
    columnar: bool,
    /// The layout of each output row, or of the accumulators.
    output: Layout,
    /// Holds their code.
    _jit: Jit,
}

// SAFETY: the JIT is only touched to dispose of it, and the compiled functions only read and write
// the buffers each call is given.
unsafe impl Send for Jit {}
// SAFETY: as above, so any number of threads may call them at once.
unsafe impl Sync for Jit {}

impl Drop for Jit {
    fn drop(&mut self) {
        // SAFETY: the JIT is owned by `self`. Disposing only fails on errors in the JIT's own
        // teardown, which a query can do nothing about.
        let _ = check(unsafe { LLVMOrcDisposeLLJIT(self.0) });
    }
}

impl Jit {
    /// Compiles `query` in a JIT of its own. Also returns where it puts what it writes.
    pub(super) fn load(query: &Query) -> Result<(Self, Layouts), String> {
        super::init();
        // SAFETY: the JIT is new, and `Jit` owns it from here on.
        unsafe {
            // A null builder: the JIT detects the host, as `TargetMachine::host` does.
            let mut jit = ptr::null_mut();
            check(LLVMOrcCreateLLJIT(&raw mut jit, ptr::null_mut()))?;
            let jit = Jit(jit);
            link_process(jit.0)?;
            let layouts = add_query(jit.0, query)?;
            Ok((jit, layouts))
        }
    }

    /// The function called `symbol`.
    ///
    /// # Errors
    /// If there's none.
    ///
    /// # Safety
    /// It must be an `F`, a function pointer, and not be called once the JIT is dropped.
    pub(super) unsafe fn function<F>(&self, symbol: &CStr) -> Result<F, String> {
        const { assert!(size_of::<F>() == size_of::<usize>()) };
        let mut address = 0;
        // SAFETY: the JIT is alive.
        check(unsafe { LLVMOrcLLJITLookup(self.0, &raw mut address, symbol.as_ptr()) })?;
        let address = usize::try_from(address).expect("an address in this process fits a usize");
        // SAFETY: the caller vouches for its type.
        Ok(unsafe { std::mem::transmute_copy(&address) })
    }
}

impl Compiled {
    /// Compiles `query` in a JIT of its own. Also returns the key's layout, for groups.
    pub(super) fn new(query: &Query) -> Result<(Self, Option<Layout>), String> {
        let (jit, layouts) = Jit::load(query)?;
        // SAFETY: `build` made each symbol a function of its type, and they live as long as the JIT.
        let (function, merge) = unsafe {
            let merge =
                layouts.merges.then(|| jit.function::<MergeFn>(MERGE_SYMBOL)).transpose()?;
            (jit.function::<QueryFn>(QUERY_SYMBOL)?, merge)
        };
        let compiled = Compiled {
            function,
            merge,
            columnar: query.source.input.is_none(),
            output: layouts.output,
            _jit: jit,
        };
        Ok((compiled, layouts.key))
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

/// Builds `query` into an optimised module and hands it to `jit`. Returns where the compiled functions
/// put what they write.
unsafe fn add_query(jit: LLVMOrcLLJITRef, query: &Query) -> Result<Layouts, String> {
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
        Ok(layouts)
    }
}
