//! LLVM's code generator for this machine: optimising a module, and emitting it as assembly. And
//! LLVM's errors as messages.

use llvm_sys::core::{
    LLVMDisposeMemoryBuffer, LLVMDisposeMessage, LLVMGetBufferSize, LLVMGetBufferStart,
    LLVMSetTarget,
};
use llvm_sys::error::{LLVMDisposeErrorMessage, LLVMErrorRef, LLVMGetErrorMessage};
use llvm_sys::prelude::LLVMModuleRef;
use llvm_sys::target::{LLVMDisposeTargetData, LLVMSetModuleDataLayout};
use llvm_sys::target_machine::{
    LLVMCodeGenFileType, LLVMCodeGenOptLevel, LLVMCodeModel, LLVMCreateTargetDataLayout,
    LLVMCreateTargetMachine, LLVMDisposeTargetMachine, LLVMGetDefaultTargetTriple,
    LLVMGetHostCPUFeatures, LLVMGetHostCPUName, LLVMGetTargetFromTriple,
    LLVMGetTargetMachineTriple, LLVMRelocMode, LLVMTargetMachineEmitToMemoryBuffer,
    LLVMTargetMachineRef,
};
use llvm_sys::transforms::pass_builder::{
    LLVMCreatePassBuilderOptions, LLVMDisposePassBuilderOptions,
    LLVMPassBuilderOptionsSetInlinerThreshold, LLVMRunPasses,
};
use std::ffi::{CStr, c_char};
use std::ptr;

/// How big a function's body may be for LLVM to inline a call of it: twice `-O2`'s 225, as most
/// bodies are a few operations whose call costs more than they do.
const INLINE_THRESHOLD: i32 = 500;

/// This machine's code generator, tuned for its CPU.
pub(super) struct TargetMachine(LLVMTargetMachineRef);

impl TargetMachine {
    /// The machine this process runs on: its triple, CPU and features.
    pub fn host() -> Result<Self, String> {
        super::init();
        // SAFETY: the native target is initialised, so LLVM can look it up.
        unsafe {
            let triple = LLVMGetDefaultTargetTriple();
            let mut target = ptr::null_mut();
            let mut message = ptr::null_mut();
            if LLVMGetTargetFromTriple(triple, &raw mut target, &raw mut message) != 0 {
                LLVMDisposeMessage(triple);
                return Err(format!("no LLVM target: {}", take_message(message)));
            }
            let cpu = LLVMGetHostCPUName();
            let features = LLVMGetHostCPUFeatures();
            let machine = LLVMCreateTargetMachine(
                target,
                triple,
                cpu,
                features,
                LLVMCodeGenOptLevel::LLVMCodeGenLevelDefault,
                LLVMRelocMode::LLVMRelocDefault,
                LLVMCodeModel::LLVMCodeModelJITDefault,
            );
            LLVMDisposeMessage(triple);
            LLVMDisposeMessage(cpu);
            LLVMDisposeMessage(features);
            if machine.is_null() {
                return Err("could not create an LLVM target machine".to_string());
            }
            Ok(TargetMachine(machine))
        }
    }

    /// Gives `module` this machine's triple and data layout.
    pub unsafe fn configure(&self, module: LLVMModuleRef) {
        unsafe {
            let triple = LLVMGetTargetMachineTriple(self.0);
            LLVMSetTarget(module, triple);
            LLVMDisposeMessage(triple);
            let layout = LLVMCreateTargetDataLayout(self.0);
            LLVMSetModuleDataLayout(module, layout);
            LLVMDisposeTargetData(layout);
        }
    }

    /// Runs `-O2` on `module`, tuned for this CPU.
    pub unsafe fn optimise(&self, module: LLVMModuleRef) -> Result<(), String> {
        unsafe {
            let options = LLVMCreatePassBuilderOptions();
            LLVMPassBuilderOptionsSetInlinerThreshold(options, INLINE_THRESHOLD);
            let result = check(LLVMRunPasses(module, c"default<O2>".as_ptr(), self.0, options));
            LLVMDisposePassBuilderOptions(options);
            result
        }
    }

    /// `module` compiled to this machine's assembly.
    pub unsafe fn assembly(&self, module: LLVMModuleRef) -> Result<String, String> {
        unsafe {
            let mut message = ptr::null_mut();
            let mut buffer = ptr::null_mut();
            let file_type = LLVMCodeGenFileType::LLVMAssemblyFile;
            if LLVMTargetMachineEmitToMemoryBuffer(
                self.0,
                module,
                file_type,
                &raw mut message,
                &raw mut buffer,
            ) != 0
            {
                return Err(format!("could not emit assembly: {}", take_message(message)));
            }
            let start = LLVMGetBufferStart(buffer).cast::<u8>();
            let bytes = std::slice::from_raw_parts(start, LLVMGetBufferSize(buffer));
            let text = String::from_utf8_lossy(bytes).into_owned();
            LLVMDisposeMemoryBuffer(buffer);
            Ok(text)
        }
    }
}

impl Drop for TargetMachine {
    fn drop(&mut self) {
        // SAFETY: the machine is owned by `self`.
        unsafe { LLVMDisposeTargetMachine(self.0) };
    }
}

/// Turns an LLVM error into `Err(message)`, and frees it.
pub(super) fn check(error: LLVMErrorRef) -> Result<(), String> {
    if error.is_null() {
        return Ok(());
    }
    // SAFETY: a non-null error owns its message until disposed.
    unsafe {
        let message = LLVMGetErrorMessage(error);
        let text = CStr::from_ptr(message).to_string_lossy().into_owned();
        LLVMDisposeErrorMessage(message);
        Err(text)
    }
}

/// A message LLVM allocated, as a string, and frees it.
///
/// # Safety
/// `message` must be null, or a string LLVM allocated that nothing uses afterwards.
pub(super) unsafe fn take_message(message: *mut c_char) -> String {
    if message.is_null() {
        return String::new();
    }
    // SAFETY: the caller vouches that LLVM allocated it, for us to dispose of.
    unsafe {
        let text = CStr::from_ptr(message).to_string_lossy().into_owned();
        LLVMDisposeMessage(message);
        text
    }
}
