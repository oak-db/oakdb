//! Helpers shared by everything that emits IR: one method per instruction, so an emitter reads like
//! the C it compiles.
//!
//! Every `unsafe fn` that emits IR, here and in the modules that use these, has the same contract:
//! `ir`'s builder is positioned in a block of a function in `ir.module`, and every value and type
//! passed belongs to `ir.context`.

use language::types::DataType;
use language::value::ValueRef;
use llvm_sys::core::{
    LLVMAddAttributeAtIndex, LLVMAddFunction, LLVMAddGlobal, LLVMBuildAShr, LLVMBuildAdd,
    LLVMBuildAlloca, LLVMBuildAnd, LLVMBuildCall2, LLVMBuildCast, LLVMBuildExtractValue,
    LLVMBuildFAdd, LLVMBuildFCmp, LLVMBuildFDiv, LLVMBuildFMul, LLVMBuildFNeg, LLVMBuildFRem,
    LLVMBuildFSub, LLVMBuildICmp, LLVMBuildInBoundsGEP2, LLVMBuildInsertValue, LLVMBuildLShr,
    LLVMBuildLoad2, LLVMBuildMul, LLVMBuildNot, LLVMBuildOr, LLVMBuildSDiv, LLVMBuildSRem,
    LLVMBuildSelect, LLVMBuildShl, LLVMBuildStore, LLVMBuildStructGEP2, LLVMBuildSub,
    LLVMBuildUDiv, LLVMBuildURem, LLVMBuildXor, LLVMConstInt, LLVMConstIntOfArbitraryPrecision,
    LLVMConstIntToPtr, LLVMConstReal, LLVMConstStringInContext2, LLVMContextCreate,
    LLVMContextDispose, LLVMCreateBuilderInContext, LLVMCreateEnumAttribute, LLVMDisposeBuilder,
    LLVMDisposeModule, LLVMDoubleTypeInContext, LLVMFloatTypeInContext, LLVMFunctionType,
    LLVMGetEnumAttributeKindForName, LLVMGetIntrinsicDeclaration, LLVMGetNamedFunction,
    LLVMGetUndef, LLVMInt1TypeInContext, LLVMInt8TypeInContext, LLVMInt16TypeInContext,
    LLVMInt32TypeInContext, LLVMInt64TypeInContext, LLVMInt128TypeInContext, LLVMIntrinsicGetType,
    LLVMLookupIntrinsicID, LLVMModuleCreateWithNameInContext, LLVMPointerTypeInContext,
    LLVMSetAlignment, LLVMSetGlobalConstant, LLVMSetInitializer, LLVMSetLinkage,
    LLVMStructTypeInContext, LLVMTypeOf, LLVMVoidTypeInContext,
};
use llvm_sys::prelude::{LLVMBuilderRef, LLVMContextRef, LLVMModuleRef, LLVMTypeRef, LLVMValueRef};
use llvm_sys::{LLVMIntPredicate, LLVMLinkage, LLVMOpcode, LLVMRealPredicate};
use std::ffi::{CStr, c_char};

/// The name of an instruction's result: none, so LLVM numbers it.
const NO_NAME: *const c_char = c"".as_ptr();

/// A context and a module in it, disposed of together.
pub(super) struct Module {
    pub context: LLVMContextRef,
    pub module: LLVMModuleRef,
}

impl Module {
    /// An empty module called `name`, in a context of its own.
    pub unsafe fn new(name: &CStr) -> Self {
        unsafe {
            let context = LLVMContextCreate();
            Module { context, module: LLVMModuleCreateWithNameInContext(name.as_ptr(), context) }
        }
    }
}

impl Drop for Module {
    fn drop(&mut self) {
        // SAFETY: both are owned by `self`, and the module goes first.
        unsafe {
            LLVMDisposeModule(self.module);
            LLVMContextDispose(self.context);
        }
    }
}

/// A builder, the module it emits into, and the types the generated code uses, all in one context.
pub(crate) struct Ir {
    pub context: LLVMContextRef,
    pub module: LLVMModuleRef,
    pub builder: LLVMBuilderRef,
    pub i1: LLVMTypeRef,
    pub i8: LLVMTypeRef,
    pub i16: LLVMTypeRef,
    pub i32: LLVMTypeRef,
    pub i64: LLVMTypeRef,
    pub i128: LLVMTypeRef,
    pub float: LLVMTypeRef,
    pub double: LLVMTypeRef,
    pub pointer: LLVMTypeRef,
    /// What a function that returns nothing returns.
    pub void: LLVMTypeRef,
}

/// Emits `left op right`, for each instruction listed.
macro_rules! binary {
    ($($name:ident => $build:ident),* $(,)?) => {
        $(
            pub unsafe fn $name(&self, left: LLVMValueRef, right: LLVMValueRef) -> LLVMValueRef {
                unsafe { $build(self.builder, left, right, NO_NAME) }
            }
        )*
    };
}

impl Ir {
    /// A builder emitting into `module`, in `context`; both must outlive it.
    pub unsafe fn new(context: LLVMContextRef, module: LLVMModuleRef) -> Self {
        unsafe {
            Ir {
                context,
                module,
                builder: LLVMCreateBuilderInContext(context),
                i1: LLVMInt1TypeInContext(context),
                i8: LLVMInt8TypeInContext(context),
                i16: LLVMInt16TypeInContext(context),
                i32: LLVMInt32TypeInContext(context),
                i64: LLVMInt64TypeInContext(context),
                i128: LLVMInt128TypeInContext(context),
                float: LLVMFloatTypeInContext(context),
                double: LLVMDoubleTypeInContext(context),
                pointer: LLVMPointerTypeInContext(context, 0),
                void: LLVMVoidTypeInContext(context),
            }
        }
    }

    /// The LLVM type of a value of `data_type`: a `float` or `double`, an integer of its width
    /// whatever its sign, or a `TEXT`'s or `BLOB`'s `{ ptr, i64 }`.
    pub fn type_of(&self, data_type: DataType) -> LLVMTypeRef {
        match (data_type, data_type.bits()) {
            (DataType::F32, _) => self.float,
            (DataType::F64, _) => self.double,
            (_, Some(8)) => self.i8,
            (_, Some(16)) => self.i16,
            (_, Some(32)) => self.i32,
            (_, Some(128)) => self.i128,
            (_, Some(_)) => self.i64,
            // A pointer and a length, packed as `storage` writes a reference.
            (_, None) => {
                let mut fields = [self.pointer, self.i32];
                // SAFETY: its fields are types of this context.
                unsafe { LLVMStructTypeInContext(self.context, fields.as_mut_ptr(), 2, 1) }
            }
        }
    }

    /// The struct of `fields`, in order, as LLVM pads it.
    pub unsafe fn struct_type(&self, fields: &[LLVMTypeRef]) -> LLVMTypeRef {
        let mut fields = fields.to_vec();
        let count = u32::try_from(fields.len()).expect("a struct has few fields");
        unsafe { LLVMStructTypeInContext(self.context, fields.as_mut_ptr(), count, 0) }
    }

    /// The integer constant `n` of `ty`, which LLVM truncates to its width.
    #[allow(clippy::unused_self)] // A method, as every other constant is.
    pub unsafe fn const_int(&self, ty: LLVMTypeRef, n: u64) -> LLVMValueRef {
        unsafe { LLVMConstInt(ty, n, 0) }
    }

    /// The `i64` constant `n`.
    pub unsafe fn const_i64(&self, n: u64) -> LLVMValueRef {
        unsafe { self.const_int(self.i64, n) }
    }

    /// The constant `value`, of its type: a number, `BOOL`, `TIME`, `DURATION` or `UUID`.
    ///
    /// # Panics
    /// For a string, as `type_of`.
    pub unsafe fn constant(&self, value: ValueRef) -> LLVMValueRef {
        let ty = self.type_of(value.data_type());
        unsafe {
            match value {
                ValueRef::F32(value) => LLVMConstReal(ty, f64::from(value)),
                ValueRef::F64(value) => LLVMConstReal(ty, value),
                // A signed integer as its two's complement bits, which LLVM truncates to the
                // type's width.
                ValueRef::I8(value) => self.const_int(ty, i64::from(value).cast_unsigned()),
                ValueRef::I16(value) => self.const_int(ty, i64::from(value).cast_unsigned()),
                ValueRef::I32(value) => self.const_int(ty, i64::from(value).cast_unsigned()),
                ValueRef::I64(value) | ValueRef::Duration(value) => {
                    self.const_int(ty, value.cast_unsigned())
                }
                ValueRef::U8(value) => self.const_int(ty, value.into()),
                ValueRef::U16(value) => self.const_int(ty, value.into()),
                ValueRef::U32(value) => self.const_int(ty, value.into()),
                ValueRef::U64(value) | ValueRef::Time { time: value, .. } => {
                    self.const_int(ty, value)
                }
                ValueRef::Bool(value) => self.const_int(ty, value.into()),
                ValueRef::Uuid(value) => {
                    // The C API takes a constant this wide as 64-bit words, the lowest first.
                    #[allow(clippy::cast_possible_truncation)]
                    let words = [value as u64, (value >> 64) as u64];
                    LLVMConstIntOfArbitraryPrecision(ty, 2, words.as_ptr())
                }
                ValueRef::Text(_) | ValueRef::Blob(_) => {
                    unreachable!("a string or bytes have no width")
                }
            }
        }
    }

    /// The constant `value` of the integer type `number_type`, which must hold it.
    pub unsafe fn const_integer(&self, number_type: DataType, value: i64) -> LLVMValueRef {
        unsafe { self.const_int(self.type_of(number_type), value.cast_unsigned()) }
    }

    /// The constant `value` of the float type `ty`.
    #[allow(clippy::unused_self)] // A method, as every other constant is.
    pub unsafe fn const_real(&self, ty: LLVMTypeRef, value: f64) -> LLVMValueRef {
        unsafe { LLVMConstReal(ty, value) }
    }

    /// `bytes`, as a constant in the module.
    pub unsafe fn constant_bytes(&self, bytes: &[u8]) -> LLVMValueRef {
        unsafe {
            let constant =
                LLVMConstStringInContext2(self.context, bytes.as_ptr().cast(), bytes.len(), 1);
            let global = LLVMAddGlobal(self.module, LLVMTypeOf(constant), c"literal".as_ptr());
            LLVMSetInitializer(global, constant);
            LLVMSetGlobalConstant(global, 1);
            LLVMSetLinkage(global, LLVMLinkage::LLVMPrivateLinkage);
            global
        }
    }

    binary! {
        add => LLVMBuildAdd,
        sub => LLVMBuildSub,
        mul => LLVMBuildMul,
        udiv => LLVMBuildUDiv,
        sdiv => LLVMBuildSDiv,
        urem => LLVMBuildURem,
        srem => LLVMBuildSRem,
        and => LLVMBuildAnd,
        shl => LLVMBuildShl,
        or => LLVMBuildOr,
        xor => LLVMBuildXor,
        ashr => LLVMBuildAShr,
        lshr => LLVMBuildLShr,
        fadd => LLVMBuildFAdd,
        fsub => LLVMBuildFSub,
        fmul => LLVMBuildFMul,
        fdiv => LLVMBuildFDiv,
        frem => LLVMBuildFRem,
    }

    /// Emits `!value`, of every bit.
    pub unsafe fn not(&self, value: LLVMValueRef) -> LLVMValueRef {
        unsafe { LLVMBuildNot(self.builder, value, NO_NAME) }
    }

    /// Emits `-value`, for a float.
    pub unsafe fn fneg(&self, value: LLVMValueRef) -> LLVMValueRef {
        unsafe { LLVMBuildFNeg(self.builder, value, NO_NAME) }
    }

    /// Emits the `i1` `left predicate right`, of integers or pointers.
    pub unsafe fn icmp(
        &self,
        predicate: LLVMIntPredicate,
        left: LLVMValueRef,
        right: LLVMValueRef,
    ) -> LLVMValueRef {
        unsafe { LLVMBuildICmp(self.builder, predicate, left, right, NO_NAME) }
    }

    /// Emits the `i1` `left predicate right`, of floats.
    pub unsafe fn fcmp(
        &self,
        predicate: LLVMRealPredicate,
        left: LLVMValueRef,
        right: LLVMValueRef,
    ) -> LLVMValueRef {
        unsafe { LLVMBuildFCmp(self.builder, predicate, left, right, NO_NAME) }
    }

    /// Emits whether `flag`, a `BOOL`'s `i8`, is true, as an `i1`.
    pub unsafe fn is_true(&self, flag: LLVMValueRef) -> LLVMValueRef {
        unsafe { self.icmp(LLVMIntPredicate::LLVMIntNE, flag, self.const_int(self.i8, 0)) }
    }

    /// Emits `condition ? then : otherwise`, for the `i1` `condition`.
    pub unsafe fn select(
        &self,
        condition: LLVMValueRef,
        then: LLVMValueRef,
        otherwise: LLVMValueRef,
    ) -> LLVMValueRef {
        unsafe { LLVMBuildSelect(self.builder, condition, then, otherwise, NO_NAME) }
    }

    /// Emits the conversion `op` of `value` to `ty`: `LLVMTrunc`, `LLVMSIToFP`, `LLVMBitCast` and
    /// the like.
    pub unsafe fn cast(
        &self,
        op: LLVMOpcode,
        value: LLVMValueRef,
        ty: LLVMTypeRef,
    ) -> LLVMValueRef {
        unsafe { LLVMBuildCast(self.builder, op, value, ty, NO_NAME) }
    }

    /// Emits the integer `value` widened to `ty`, keeping its sign if `signed`.
    pub unsafe fn extend(
        &self,
        value: LLVMValueRef,
        ty: LLVMTypeRef,
        signed: bool,
    ) -> LLVMValueRef {
        let op = if signed { LLVMOpcode::LLVMSExt } else { LLVMOpcode::LLVMZExt };
        unsafe { self.cast(op, value, ty) }
    }

    /// Emits the read of field `index` of the struct value `aggregate`.
    pub unsafe fn extract_value(&self, aggregate: LLVMValueRef, index: u32) -> LLVMValueRef {
        unsafe { LLVMBuildExtractValue(self.builder, aggregate, index, NO_NAME) }
    }

    /// A `{ ptr, len }` string, as a `TEXT` or `BLOB` field holds it. `len` is an `i32`.
    pub unsafe fn string(&self, pointer: LLVMValueRef, len: LLVMValueRef) -> LLVMValueRef {
        unsafe {
            let string = LLVMGetUndef(self.type_of(DataType::Text));
            self.insert_value(self.insert_value(string, pointer, 0), len, 1)
        }
    }

    /// Emits the struct value `aggregate` with field `index` set to `value`.
    pub unsafe fn insert_value(
        &self,
        aggregate: LLVMValueRef,
        value: LLVMValueRef,
        index: u32,
    ) -> LLVMValueRef {
        unsafe { LLVMBuildInsertValue(self.builder, aggregate, value, index, NO_NAME) }
    }

    /// The address of element `index` of the `element`-typed array at `base`.
    pub unsafe fn gep(
        &self,
        element: LLVMTypeRef,
        base: LLVMValueRef,
        index: LLVMValueRef,
    ) -> LLVMValueRef {
        let mut indices = [index];
        unsafe {
            LLVMBuildInBoundsGEP2(self.builder, element, base, indices.as_mut_ptr(), 1, NO_NAME)
        }
    }

    /// The address of `field` in element `index` of the array of `struct_type` at `array`: C's
    /// `&array[index].field`.
    pub unsafe fn field(
        &self,
        struct_type: LLVMTypeRef,
        array: LLVMValueRef,
        index: LLVMValueRef,
        field: usize,
    ) -> LLVMValueRef {
        unsafe { self.struct_field(struct_type, self.gep(struct_type, array, index), field) }
    }

    /// The address of `field` in the `struct_type` at `address`: C's `&address->field`.
    pub unsafe fn struct_field(
        &self,
        struct_type: LLVMTypeRef,
        address: LLVMValueRef,
        field: usize,
    ) -> LLVMValueRef {
        let field = u32::try_from(field).expect("a struct has few fields");
        unsafe { LLVMBuildStructGEP2(self.builder, struct_type, address, field, NO_NAME) }
    }

    // Loads and stores in a batch are unaligned: its bytes are a `Vec<u8>`, whose buffer only
    // promises an alignment of 1. On x86 an unaligned access costs the same as an aligned one.

    /// Loads a `ty` from `address` in a batch.
    pub unsafe fn load(&self, ty: LLVMTypeRef, address: LLVMValueRef) -> LLVMValueRef {
        unsafe {
            let load = LLVMBuildLoad2(self.builder, ty, address, NO_NAME);
            LLVMSetAlignment(load, 1);
            load
        }
    }

    /// Stores `value` at `address` in a batch.
    pub unsafe fn store(&self, value: LLVMValueRef, address: LLVMValueRef) {
        unsafe { LLVMSetAlignment(LLVMBuildStore(self.builder, value, address), 1) };
    }

    /// Emits a local of `ty`, for the function's entry block, which LLVM keeps in a register.
    pub unsafe fn alloca(&self, ty: LLVMTypeRef, name: &CStr) -> LLVMValueRef {
        unsafe { LLVMBuildAlloca(self.builder, ty, name.as_ptr()) }
    }

    /// Loads a `ty` from the local `local`, which is aligned, unlike a batch.
    pub unsafe fn load_local(&self, ty: LLVMTypeRef, local: LLVMValueRef) -> LLVMValueRef {
        unsafe { LLVMBuildLoad2(self.builder, ty, local, NO_NAME) }
    }

    /// Stores `value` in the local `local`.
    pub unsafe fn store_local(&self, value: LLVMValueRef, local: LLVMValueRef) {
        unsafe { LLVMBuildStore(self.builder, value, local) };
    }

    /// Emits a call of `function`, of `function_type`, with `arguments`.
    pub unsafe fn call(
        &self,
        function_type: LLVMTypeRef,
        function: LLVMValueRef,
        arguments: &[LLVMValueRef],
    ) -> LLVMValueRef {
        let mut arguments = arguments.to_vec();
        let count = u32::try_from(arguments.len()).expect("a function has few arguments");
        unsafe {
            LLVMBuildCall2(
                self.builder,
                function_type,
                function,
                arguments.as_mut_ptr(),
                count,
                NO_NAME,
            )
        }
    }

    /// The type of a function returning `returns` and taking `params`.
    #[allow(clippy::unused_self)] // A method, as every other type is.
    pub unsafe fn function_type(
        &self,
        returns: LLVMTypeRef,
        params: &[LLVMTypeRef],
    ) -> LLVMTypeRef {
        let mut params = params.to_vec();
        let count = u32::try_from(params.len()).expect("a function has few parameters");
        unsafe { LLVMFunctionType(returns, params.as_mut_ptr(), count, 0) }
    }

    /// Gives `function` the attribute `name`, at `index`: 0 is its result, `n` its `n`-th
    /// parameter, and `u32::MAX` the function itself.
    pub unsafe fn add_attribute(&self, function: LLVMValueRef, index: u32, name: &CStr) {
        unsafe {
            let kind = LLVMGetEnumAttributeKindForName(name.as_ptr(), name.count_bytes());
            LLVMAddAttributeAtIndex(
                function,
                index,
                LLVMCreateEnumAttribute(self.context, kind, 0),
            );
        }
    }

    /// Declares the libc function `name` once, and returns it with its type. The JIT finds it in
    /// this process.
    pub unsafe fn libc(
        &self,
        name: &CStr,
        returns: LLVMTypeRef,
        params: &[LLVMTypeRef],
    ) -> (LLVMValueRef, LLVMTypeRef) {
        unsafe {
            let function_type = self.function_type(returns, params);
            let mut function = LLVMGetNamedFunction(self.module, name.as_ptr());
            if function.is_null() {
                function = LLVMAddFunction(self.module, name.as_ptr(), function_type);
            }
            (function, function_type)
        }
    }

    /// Emits a call of the Rust function at `address` in this process, which returns `returns` and
    /// takes `params`, with `arguments`.
    pub unsafe fn call_native(
        &self,
        address: usize,
        returns: LLVMTypeRef,
        params: &[LLVMTypeRef],
        arguments: &[LLVMValueRef],
    ) -> LLVMValueRef {
        unsafe {
            let function = LLVMConstIntToPtr(self.const_i64(address as u64), self.pointer);
            self.call(self.function_type(returns, params), function, arguments)
        }
    }

    /// Emits a call of the LLVM intrinsic `name`, for values of `value_type`, with `arguments`.
    pub unsafe fn intrinsic(
        &self,
        name: &CStr,
        value_type: LLVMTypeRef,
        arguments: &[LLVMValueRef],
    ) -> LLVMValueRef {
        unsafe {
            let id = LLVMLookupIntrinsicID(name.as_ptr(), name.count_bytes());
            let mut overloads = [value_type];
            let function = LLVMGetIntrinsicDeclaration(self.module, id, overloads.as_mut_ptr(), 1);
            let function_type = LLVMIntrinsicGetType(self.context, id, overloads.as_mut_ptr(), 1);
            self.call(function_type, function, arguments)
        }
    }
}

impl Drop for Ir {
    fn drop(&mut self) {
        // SAFETY: the builder is owned by `self`.
        unsafe { LLVMDisposeBuilder(self.builder) };
    }
}
