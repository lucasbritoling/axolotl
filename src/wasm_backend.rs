use std::collections::{HashMap, HashSet};

use wasm_encoder::{
    BlockType, CodeSection, ConstExpr, ElementSection, Elements, EntityType, ExportKind,
    ExportSection, Function, FunctionSection, GlobalSection, GlobalType, ImportSection,
    Instruction, MemArg, MemorySection, MemoryType, Module, RefType, TableSection, TableType,
    TypeSection, ValType,
};

use wasmi::{Caller, Config, Engine, Linker, Module as WasmiModule, Store, TrapCode};

use crate::ir::{AnfExpr, FnDef, FnId, Imm, Operand, ProgramIr, Rhs};

use crate::kernel::KernelError;
use crate::term::{BuiltinOp, PrimKind, PrimVal, TermRef};

/// WASI-style capability allowlist governing which external `%World` symbols (`TermRef`)
/// a compiled WebAssembly module is permitted to import.
#[derive(Debug, Clone)]
pub enum CapabilityPolicy {
    /// Permits only the explicitly allowlisted external CAS references.
    AllowSet(HashSet<TermRef>),
    /// Permits all external references (intended for trusted local execution/tests).
    AllowAll,
}

impl CapabilityPolicy {
    pub fn deny_all() -> Self {
        Self::AllowSet(HashSet::new())
    }

    pub fn is_allowed(&self, term_ref: &TermRef) -> bool {
        match self {
            Self::AllowAll => true,
            Self::AllowSet(set) => set.contains(term_ref),
        }
    }
}

/// Return value and extra I/O fuel cost charged by an `ExternalHost` call across the `%World` boundary.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct HostCallResult {
    pub value: i64,
    pub io_fuel_cost: u64,
}

/// Host environment interface handling imported `%World` calls with isolated linear memory access
/// and deterministic fuel metering.
pub trait ExternalHost {
    /// When `false` (default), the host only receives the unallocated memory slice above `heap_ptr`,
    /// protecting guest closures and heap structures from unauthorized host reads.
    fn allow_heap_read(&self, _term_ref: TermRef) -> bool {
        false
    }

    fn call_external(
        &mut self,
        term_ref: TermRef,
        args: &[i64],
        linear_memory: &mut [u8],
    ) -> Result<HostCallResult, KernelError>;
}

struct NoopExternalHost;

impl ExternalHost for NoopExternalHost {
    fn call_external(
        &mut self,
        _term_ref: TermRef,
        _args: &[i64],
        _linear_memory: &mut [u8],
    ) -> Result<HostCallResult, KernelError> {
        Ok(HostCallResult {
            value: 0,
            io_fuel_cost: 0,
        })
    }
}

/// Compiles a validated `ProgramIr` into a standalone WebAssembly binary after verifying
/// that every imported external reference is authorized by `policy`.
pub fn compile_program_to_wasm_with_policy(
    program: &ProgramIr,
    policy: &CapabilityPolicy,
) -> Result<Vec<u8>, KernelError> {
    for ext in &program.external_functions {
        if !policy.is_allowed(&ext.term_ref) {
            return Err(KernelError::ExternalLookupFailed(format!(
                "unauthorized capability: {:?}",
                ext.term_ref.0
            )));
        }
    }
    compile_program_to_wasm_unchecked(program)
}

pub fn compile_program_to_wasm(program: &ProgramIr) -> Result<Vec<u8>, KernelError> {
    compile_program_to_wasm_with_policy(program, &CapabilityPolicy::AllowAll)
}

fn compile_program_to_wasm_unchecked(program: &ProgramIr) -> Result<Vec<u8>, KernelError> {
    let mut types = TypeSection::new();
    let mut imports = ImportSection::new();
    let mut functions = FunctionSection::new();
    let mut tables = TableSection::new();
    let mut memories = MemorySection::new();
    let mut globals = GlobalSection::new();
    let mut exports = ExportSection::new();
    let mut element_section = ElementSection::new();

    let mut codes = CodeSection::new();

    const TYPE_CLOSURE_FN: u32 = 0;
    types
        .ty()
        .function([ValType::I64, ValType::I64], [ValType::I64]);

    const TYPE_MAIN_FN: u32 = 1;
    types.ty().function([], [ValType::I64]);

    const TYPE_EXT_FN: u32 = 2;
    types.ty().function([ValType::I64], [ValType::I64]);

    let mut ext_fn_to_wasm_idx: HashMap<FnId, u32> = HashMap::new();
    let mut next_wasm_fn_idx: u32 = 0;
    for ext in &program.external_functions {
        let import_name = format!("ext_{}", ext.fn_id.0);
        imports.import("env", &import_name, EntityType::Function(TYPE_EXT_FN));
        ext_fn_to_wasm_idx.insert(ext.fn_id, next_wasm_fn_idx);
        next_wasm_fn_idx += 1;
    }

    let mut lifted_fn_to_wasm_idx: HashMap<FnId, u32> = HashMap::new();
    let mut lifted_fn_to_table_idx: HashMap<FnId, u32> = HashMap::new();
    let mut table_fn_indices: Vec<u32> = Vec::with_capacity(program.functions.len());

    for (table_pos, fn_def) in program.functions.iter().enumerate() {
        let wasm_idx = next_wasm_fn_idx;
        next_wasm_fn_idx += 1;
        let t_idx = table_pos as u32;

        lifted_fn_to_wasm_idx.insert(fn_def.id, wasm_idx);
        lifted_fn_to_table_idx.insert(fn_def.id, t_idx);
        table_fn_indices.push(wasm_idx);
        functions.function(TYPE_CLOSURE_FN);
    }

    let main_wasm_idx = next_wasm_fn_idx;
    functions.function(TYPE_MAIN_FN);

    let table_len = table_fn_indices.len() as u64;
    tables.table(TableType {
        element_type: RefType::FUNCREF,
        minimum: table_len,
        maximum: Some(table_len),
        table64: false,
        shared: false,
    });

    memories.memory(MemoryType {
        minimum: 1,
        maximum: Some(256),
        memory64: false,
        shared: false,
        page_size_log2: None,
    });

    const GLOBAL_HEAP_PTR: u32 = 0;
    globals.global(
        GlobalType {
            val_type: ValType::I32,
            mutable: true,
            shared: false,
        },
        &ConstExpr::i32_const(0x1000),
    );

    exports.export("memory", ExportKind::Memory, 0);
    exports.export("main", ExportKind::Func, main_wasm_idx);
    exports.export("heap_ptr", ExportKind::Global, GLOBAL_HEAP_PTR);

    if !table_fn_indices.is_empty() {
        element_section.active(
            Some(0),
            &ConstExpr::i32_const(0),
            Elements::Functions(std::borrow::Cow::Borrowed(&table_fn_indices)),
        );
    }

    let ctx = EmitContext {
        lifted_fn_to_wasm_idx: &lifted_fn_to_wasm_idx,
        lifted_fn_to_table_idx: &lifted_fn_to_table_idx,
        ext_fn_to_wasm_idx: &ext_fn_to_wasm_idx,
        global_heap_ptr: GLOBAL_HEAP_PTR,
        type_closure_fn: TYPE_CLOSURE_FN,
    };

    for fn_def in &program.functions {
        let wasm_fn = emit_lifted_fn(fn_def, &ctx)?;
        codes.function(&wasm_fn);
    }

    let main_fn = emit_main_fn(program, &ctx)?;
    codes.function(&main_fn);

    let mut module = Module::new();
    module
        .section(&types)
        .section(&imports)
        .section(&functions)
        .section(&tables)
        .section(&memories)
        .section(&globals)
        .section(&exports)
        .section(&element_section)
        .section(&codes);

    Ok(module.finish())
}

struct EmitContext<'a> {
    lifted_fn_to_wasm_idx: &'a HashMap<FnId, u32>,
    lifted_fn_to_table_idx: &'a HashMap<FnId, u32>,
    ext_fn_to_wasm_idx: &'a HashMap<FnId, u32>,
    global_heap_ptr: u32,
    type_closure_fn: u32,
}

struct ScratchLocals {
    base_ir_local: u32,
    tmp_addr_local: u32,
    loop_idx_local: u32,
    loop_limit_local: u32,
    loop_acc_local: u32,
    step_fn_closure_local: u32,
    ih_closure_local: u32,
}

fn emit_lifted_fn(fn_def: &FnDef, ctx: &EmitContext<'_>) -> Result<Function, KernelError> {
    let base_ir_local = 2u32;
    let extra_start = base_ir_local + fn_def.num_locals;
    let scratch = ScratchLocals {
        base_ir_local,
        tmp_addr_local: extra_start,
        loop_idx_local: extra_start + 1,
        loop_limit_local: extra_start + 2,
        loop_acc_local: extra_start + 3,
        step_fn_closure_local: extra_start + 4,
        ih_closure_local: extra_start + 5,
    };

    let mut locals = Vec::with_capacity((fn_def.num_locals + 6) as usize);
    for _ in 0..fn_def.num_locals {
        locals.push((1, ValType::I64));
    }
    locals.push((1, ValType::I32));
    for _ in 0..5 {
        locals.push((1, ValType::I64));
    }

    let mut func = Function::new(locals);

    for (i, _cap) in fn_def.captures.iter().enumerate() {
        let offset = ((i + 1) * 8) as u64;
        func.instruction(&Instruction::LocalGet(0));
        func.instruction(&Instruction::I32WrapI64);
        func.instruction(&Instruction::I64Load(MemArg {
            offset,
            align: 3,
            target: wasm_encoder::MemArgTarget::Memory(0),
            ordering: None,
        }));
        func.instruction(&Instruction::LocalSet(base_ir_local + i as u32));
    }

    if let Some(param_id) = fn_def.param {
        func.instruction(&Instruction::LocalGet(1));
        func.instruction(&Instruction::LocalSet(base_ir_local + param_id.0));
    }

    emit_anf_expr(&mut func, &fn_def.body, &scratch, ctx)?;
    func.instruction(&Instruction::End);
    Ok(func)
}

fn emit_main_fn(program: &ProgramIr, ctx: &EmitContext<'_>) -> Result<Function, KernelError> {
    let base_ir_local = 0u32;
    let extra_start = base_ir_local + program.main_locals;
    let scratch = ScratchLocals {
        base_ir_local,
        tmp_addr_local: extra_start,
        loop_idx_local: extra_start + 1,
        loop_limit_local: extra_start + 2,
        loop_acc_local: extra_start + 3,
        step_fn_closure_local: extra_start + 4,
        ih_closure_local: extra_start + 5,
    };

    let mut locals = Vec::with_capacity((program.main_locals + 6) as usize);
    for _ in 0..program.main_locals {
        locals.push((1, ValType::I64));
    }
    locals.push((1, ValType::I32));
    for _ in 0..5 {
        locals.push((1, ValType::I64));
    }

    let mut func = Function::new(locals);
    emit_anf_expr(&mut func, &program.main, &scratch, ctx)?;
    func.instruction(&Instruction::End);
    Ok(func)
}

fn emit_alloc_string_bytes(
    func: &mut Function,
    bytes: &[u8],
    scratch: &ScratchLocals,
    ctx: &EmitContext<'_>,
) {
    let len = bytes.len() as i32;
    let aligned_len = (len + 7) & !7;
    let alloc_bytes = aligned_len.max(8);

    func.instruction(&Instruction::GlobalGet(ctx.global_heap_ptr));
    func.instruction(&Instruction::I32Const(alloc_bytes));
    func.instruction(&Instruction::I32Add);
    func.instruction(&Instruction::LocalSet(scratch.tmp_addr_local));

    func.instruction(&Instruction::Block(BlockType::Empty));
    func.instruction(&Instruction::Loop(BlockType::Empty));
    func.instruction(&Instruction::LocalGet(scratch.tmp_addr_local));
    func.instruction(&Instruction::MemorySize(0));
    func.instruction(&Instruction::I32Const(16));
    func.instruction(&Instruction::I32Shl);
    func.instruction(&Instruction::I32LeU);
    func.instruction(&Instruction::BrIf(1));
    func.instruction(&Instruction::I32Const(1));
    func.instruction(&Instruction::MemoryGrow(0));
    func.instruction(&Instruction::I32Const(-1));
    func.instruction(&Instruction::I32Eq);
    func.instruction(&Instruction::If(BlockType::Empty));
    func.instruction(&Instruction::Unreachable);
    func.instruction(&Instruction::End);
    func.instruction(&Instruction::Br(0));
    func.instruction(&Instruction::End);
    func.instruction(&Instruction::End);

    func.instruction(&Instruction::GlobalGet(ctx.global_heap_ptr));
    func.instruction(&Instruction::LocalGet(scratch.tmp_addr_local));
    func.instruction(&Instruction::GlobalSet(ctx.global_heap_ptr));
    func.instruction(&Instruction::LocalSet(scratch.tmp_addr_local));

    for (i, &byte) in bytes.iter().enumerate() {
        func.instruction(&Instruction::LocalGet(scratch.tmp_addr_local));
        func.instruction(&Instruction::I32Const(byte as i32));
        func.instruction(&Instruction::I32Store8(MemArg {
            offset: i as u64,
            align: 0,
            target: wasm_encoder::MemArgTarget::Memory(0),
            ordering: None,
        }));
    }

    func.instruction(&Instruction::LocalGet(scratch.tmp_addr_local));
    func.instruction(&Instruction::I64ExtendI32U);
    func.instruction(&Instruction::I64Const(32));
    func.instruction(&Instruction::I64Shl);
    func.instruction(&Instruction::I64Const(len as i64));
    func.instruction(&Instruction::I64Or);
}

fn emit_bump_alloc_i32_tos(func: &mut Function, scratch: &ScratchLocals, ctx: &EmitContext<'_>) {
    func.instruction(&Instruction::GlobalGet(ctx.global_heap_ptr));
    func.instruction(&Instruction::I32Add);
    func.instruction(&Instruction::LocalTee(scratch.tmp_addr_local));

    func.instruction(&Instruction::GlobalGet(ctx.global_heap_ptr));
    func.instruction(&Instruction::I32LtU);
    func.instruction(&Instruction::If(BlockType::Empty));
    func.instruction(&Instruction::Unreachable);
    func.instruction(&Instruction::End);

    func.instruction(&Instruction::Block(BlockType::Empty));
    func.instruction(&Instruction::Loop(BlockType::Empty));
    func.instruction(&Instruction::LocalGet(scratch.tmp_addr_local));
    func.instruction(&Instruction::MemorySize(0));
    func.instruction(&Instruction::I32Const(16));
    func.instruction(&Instruction::I32Shl);
    func.instruction(&Instruction::I32LeU);
    func.instruction(&Instruction::BrIf(1));
    func.instruction(&Instruction::I32Const(1));
    func.instruction(&Instruction::MemoryGrow(0));
    func.instruction(&Instruction::I32Const(-1));
    func.instruction(&Instruction::I32Eq);
    func.instruction(&Instruction::If(BlockType::Empty));
    func.instruction(&Instruction::Unreachable);
    func.instruction(&Instruction::End);
    func.instruction(&Instruction::Br(0));
    func.instruction(&Instruction::End);
    func.instruction(&Instruction::End);

    func.instruction(&Instruction::GlobalGet(ctx.global_heap_ptr));
    func.instruction(&Instruction::LocalGet(scratch.tmp_addr_local));
    func.instruction(&Instruction::GlobalSet(ctx.global_heap_ptr));
    func.instruction(&Instruction::LocalSet(scratch.tmp_addr_local));
    func.instruction(&Instruction::LocalGet(scratch.tmp_addr_local));
}

fn emit_check_ptr_local(func: &mut Function, ptr_local: u32) {
    func.instruction(&Instruction::LocalGet(ptr_local));
    func.instruction(&Instruction::I64Const(0x1000));
    func.instruction(&Instruction::I64LtU);
    func.instruction(&Instruction::If(BlockType::Empty));
    func.instruction(&Instruction::Unreachable);
    func.instruction(&Instruction::End);
}

fn emit_alloc_pair_from_locals(
    func: &mut Function,
    first_local: u32,
    second_local: u32,
    scratch: &ScratchLocals,
    ctx: &EmitContext<'_>,
) {
    func.instruction(&Instruction::I32Const(16));
    emit_bump_alloc_i32_tos(func, scratch, ctx);
    func.instruction(&Instruction::LocalSet(scratch.tmp_addr_local));

    func.instruction(&Instruction::LocalGet(scratch.tmp_addr_local));
    func.instruction(&Instruction::LocalGet(first_local));
    func.instruction(&Instruction::I64Store(MemArg {
        offset: 0,
        align: 3,
        target: wasm_encoder::MemArgTarget::Memory(0),
        ordering: None,
    }));

    func.instruction(&Instruction::LocalGet(scratch.tmp_addr_local));
    func.instruction(&Instruction::LocalGet(second_local));
    func.instruction(&Instruction::I64Store(MemArg {
        offset: 8,
        align: 3,
        target: wasm_encoder::MemArgTarget::Memory(0),
        ordering: None,
    }));

    func.instruction(&Instruction::LocalGet(scratch.tmp_addr_local));
    func.instruction(&Instruction::I64ExtendI32U);
}

fn emit_operand(func: &mut Function, op: &Operand, scratch: &ScratchLocals, ctx: &EmitContext<'_>) {
    match op {
        Operand::Local(id) => {
            func.instruction(&Instruction::LocalGet(scratch.base_ir_local + id.0));
        }
        Operand::Imm(Imm::Unit) | Operand::Imm(Imm::NatZero) | Operand::Imm(Imm::External(_)) => {
            func.instruction(&Instruction::I64Const(0));
        }
        Operand::Imm(Imm::Bool(b)) => {
            func.instruction(&Instruction::I64Const(if *b { 1 } else { 0 }));
        }
        Operand::Imm(Imm::StringLit(s)) => {
            emit_alloc_string_bytes(func, s.as_bytes(), scratch, ctx);
        }
        Operand::Imm(Imm::Prim(prim)) => match prim {
            PrimVal::U8(b) => {
                func.instruction(&Instruction::I64Const(*b as i64));
            }
            PrimVal::I32(n) => {
                func.instruction(&Instruction::I64Const(*n as i64));
            }
            PrimVal::I64(n) => {
                func.instruction(&Instruction::I64Const(*n));
            }
            PrimVal::U64(n) => {
                func.instruction(&Instruction::I64Const(*n as i64));
            }
            PrimVal::F64Bits(bits) => {
                func.instruction(&Instruction::I64Const(*bits as i64));
            }
            PrimVal::StringDyn(s) => {
                emit_alloc_string_bytes(func, s.as_bytes(), scratch, ctx);
            }
        },
    }
}

fn emit_call_closure_from_locals(
    func: &mut Function,
    closure_local: u32,
    arg_local: u32,
    tmp_addr_local: u32,
    ctx: &EmitContext<'_>,
) {
    func.instruction(&Instruction::LocalGet(closure_local));
    func.instruction(&Instruction::I64Const(0x1000));
    func.instruction(&Instruction::I64LtU);
    func.instruction(&Instruction::If(BlockType::Empty));
    func.instruction(&Instruction::Unreachable);
    func.instruction(&Instruction::End);

    func.instruction(&Instruction::LocalGet(closure_local));
    func.instruction(&Instruction::I32WrapI64);
    func.instruction(&Instruction::LocalSet(tmp_addr_local));

    func.instruction(&Instruction::LocalGet(closure_local));
    func.instruction(&Instruction::LocalGet(arg_local));

    func.instruction(&Instruction::LocalGet(tmp_addr_local));
    func.instruction(&Instruction::I64Load(MemArg {
        offset: 0,
        align: 3,
        target: wasm_encoder::MemArgTarget::Memory(0),
        ordering: None,
    }));

    func.instruction(&Instruction::I32WrapI64);
    func.instruction(&Instruction::CallIndirect {
        type_index: ctx.type_closure_fn,
        table_index: 0,
    });
}

fn emit_anf_expr(
    func: &mut Function,
    expr: &AnfExpr,
    scratch: &ScratchLocals,
    ctx: &EmitContext<'_>,
) -> Result<(), KernelError> {
    match expr {
        AnfExpr::Return(op) => {
            emit_operand(func, op, scratch, ctx);
            Ok(())
        }
        AnfExpr::Let { local, rhs, body } => {
            emit_rhs(func, rhs, scratch, ctx)?;
            func.instruction(&Instruction::LocalSet(scratch.base_ir_local + local.0));
            emit_anf_expr(func, body, scratch, ctx)
        }
    }
}

fn emit_prim_op(
    func: &mut Function,
    op: &BuiltinOp,
    args: &[Operand],
    scratch: &ScratchLocals,
    ctx: &EmitContext<'_>,
) -> Result<(), KernelError> {
    let a0 = scratch.loop_idx_local;
    let a1 = scratch.loop_limit_local;
    let a2 = scratch.loop_acc_local;
    let a3 = scratch.step_fn_closure_local;
    let a4 = scratch.ih_closure_local;

    let load_args = |func: &mut Function, count: usize| -> Result<(), KernelError> {
        if args.len() < count {
            return Err(KernelError::TypeMismatch);
        }
        let locals = [a0, a1, a2, a3, a4];
        for i in 0..count {
            emit_operand(func, &args[i], scratch, ctx);
            func.instruction(&Instruction::LocalSet(locals[i]));
        }
        Ok(())
    };

    match op {
        BuiltinOp::Add(kind)
        | BuiltinOp::Sub(kind)
        | BuiltinOp::Mul(kind)
        | BuiltinOp::Div(kind)
        | BuiltinOp::Rem(kind) => {
            load_args(func, 2)?;
            match kind {
                PrimKind::U8 => {
                    func.instruction(&Instruction::LocalGet(a0));
                    func.instruction(&Instruction::I32WrapI64);
                    func.instruction(&Instruction::I32Const(0xFF));
                    func.instruction(&Instruction::I32And);
                    func.instruction(&Instruction::LocalGet(a1));
                    func.instruction(&Instruction::I32WrapI64);
                    func.instruction(&Instruction::I32Const(0xFF));
                    func.instruction(&Instruction::I32And);
                    match op {
                        BuiltinOp::Add(_) => func.instruction(&Instruction::I32Add),
                        BuiltinOp::Sub(_) => func.instruction(&Instruction::I32Sub),
                        BuiltinOp::Mul(_) => func.instruction(&Instruction::I32Mul),
                        BuiltinOp::Div(_) => func.instruction(&Instruction::I32DivU),
                        BuiltinOp::Rem(_) => func.instruction(&Instruction::I32RemU),
                        _ => unreachable!(),
                    };
                    func.instruction(&Instruction::I32Const(0xFF));
                    func.instruction(&Instruction::I32And);
                    func.instruction(&Instruction::I64ExtendI32U);
                }
                PrimKind::I32 => {
                    func.instruction(&Instruction::LocalGet(a0));
                    func.instruction(&Instruction::I32WrapI64);
                    func.instruction(&Instruction::LocalGet(a1));
                    func.instruction(&Instruction::I32WrapI64);
                    match op {
                        BuiltinOp::Add(_) => func.instruction(&Instruction::I32Add),
                        BuiltinOp::Sub(_) => func.instruction(&Instruction::I32Sub),
                        BuiltinOp::Mul(_) => func.instruction(&Instruction::I32Mul),
                        BuiltinOp::Div(_) => func.instruction(&Instruction::I32DivS),
                        BuiltinOp::Rem(_) => func.instruction(&Instruction::I32RemS),
                        _ => unreachable!(),
                    };
                    func.instruction(&Instruction::I64ExtendI32S);
                }
                PrimKind::I64 => {
                    func.instruction(&Instruction::LocalGet(a0));
                    func.instruction(&Instruction::LocalGet(a1));
                    match op {
                        BuiltinOp::Add(_) => func.instruction(&Instruction::I64Add),
                        BuiltinOp::Sub(_) => func.instruction(&Instruction::I64Sub),
                        BuiltinOp::Mul(_) => func.instruction(&Instruction::I64Mul),
                        BuiltinOp::Div(_) => func.instruction(&Instruction::I64DivS),
                        BuiltinOp::Rem(_) => func.instruction(&Instruction::I64RemS),
                        _ => unreachable!(),
                    };
                }
                PrimKind::U64 => {
                    func.instruction(&Instruction::LocalGet(a0));
                    func.instruction(&Instruction::LocalGet(a1));
                    match op {
                        BuiltinOp::Add(_) => func.instruction(&Instruction::I64Add),
                        BuiltinOp::Sub(_) => func.instruction(&Instruction::I64Sub),
                        BuiltinOp::Mul(_) => func.instruction(&Instruction::I64Mul),
                        BuiltinOp::Div(_) => func.instruction(&Instruction::I64DivU),
                        BuiltinOp::Rem(_) => func.instruction(&Instruction::I64RemU),
                        _ => unreachable!(),
                    };
                }
                PrimKind::F64 => match op {
                    BuiltinOp::Add(_) => {
                        func.instruction(&Instruction::LocalGet(a0));
                        func.instruction(&Instruction::F64ReinterpretI64);
                        func.instruction(&Instruction::LocalGet(a1));
                        func.instruction(&Instruction::F64ReinterpretI64);
                        func.instruction(&Instruction::F64Add);
                        func.instruction(&Instruction::I64ReinterpretF64);
                    }
                    BuiltinOp::Sub(_) => {
                        func.instruction(&Instruction::LocalGet(a0));
                        func.instruction(&Instruction::F64ReinterpretI64);
                        func.instruction(&Instruction::LocalGet(a1));
                        func.instruction(&Instruction::F64ReinterpretI64);
                        func.instruction(&Instruction::F64Sub);
                        func.instruction(&Instruction::I64ReinterpretF64);
                    }
                    BuiltinOp::Mul(_) => {
                        func.instruction(&Instruction::LocalGet(a0));
                        func.instruction(&Instruction::F64ReinterpretI64);
                        func.instruction(&Instruction::LocalGet(a1));
                        func.instruction(&Instruction::F64ReinterpretI64);
                        func.instruction(&Instruction::F64Mul);
                        func.instruction(&Instruction::I64ReinterpretF64);
                    }
                    BuiltinOp::Div(_) => {
                        func.instruction(&Instruction::LocalGet(a0));
                        func.instruction(&Instruction::F64ReinterpretI64);
                        func.instruction(&Instruction::LocalGet(a1));
                        func.instruction(&Instruction::F64ReinterpretI64);
                        func.instruction(&Instruction::F64Div);
                        func.instruction(&Instruction::I64ReinterpretF64);
                    }
                    BuiltinOp::Rem(_) => {
                        func.instruction(&Instruction::LocalGet(a0));
                        func.instruction(&Instruction::F64ReinterpretI64);
                        func.instruction(&Instruction::LocalGet(a0));
                        func.instruction(&Instruction::F64ReinterpretI64);
                        func.instruction(&Instruction::LocalGet(a1));
                        func.instruction(&Instruction::F64ReinterpretI64);
                        func.instruction(&Instruction::F64Div);
                        func.instruction(&Instruction::F64Trunc);
                        func.instruction(&Instruction::LocalGet(a1));
                        func.instruction(&Instruction::F64ReinterpretI64);
                        func.instruction(&Instruction::F64Mul);
                        func.instruction(&Instruction::F64Sub);
                        func.instruction(&Instruction::I64ReinterpretF64);
                    }
                    _ => unreachable!(),
                },
                _ => return Err(KernelError::TypeMismatch),
            }
            Ok(())
        }

        BuiltinOp::BitAnd(kind)
        | BuiltinOp::BitOr(kind)
        | BuiltinOp::BitXor(kind)
        | BuiltinOp::Shl(kind)
        | BuiltinOp::Shr(kind) => {
            load_args(func, 2)?;
            match kind {
                PrimKind::U8 => {
                    func.instruction(&Instruction::LocalGet(a0));
                    func.instruction(&Instruction::I32WrapI64);
                    func.instruction(&Instruction::I32Const(0xFF));
                    func.instruction(&Instruction::I32And);
                    func.instruction(&Instruction::LocalGet(a1));
                    func.instruction(&Instruction::I32WrapI64);
                    match op {
                        BuiltinOp::BitAnd(_) => func.instruction(&Instruction::I32And),
                        BuiltinOp::BitOr(_) => func.instruction(&Instruction::I32Or),
                        BuiltinOp::BitXor(_) => func.instruction(&Instruction::I32Xor),
                        BuiltinOp::Shl(_) => {
                            func.instruction(&Instruction::I32Const(7));
                            func.instruction(&Instruction::I32And);
                            func.instruction(&Instruction::I32Shl)
                        }
                        BuiltinOp::Shr(_) => {
                            func.instruction(&Instruction::I32Const(7));
                            func.instruction(&Instruction::I32And);
                            func.instruction(&Instruction::I32ShrU)
                        }
                        _ => unreachable!(),
                    };
                    func.instruction(&Instruction::I32Const(0xFF));
                    func.instruction(&Instruction::I32And);
                    func.instruction(&Instruction::I64ExtendI32U);
                }
                PrimKind::I32 => {
                    func.instruction(&Instruction::LocalGet(a0));
                    func.instruction(&Instruction::I32WrapI64);
                    func.instruction(&Instruction::LocalGet(a1));
                    func.instruction(&Instruction::I32WrapI64);
                    match op {
                        BuiltinOp::BitAnd(_) => func.instruction(&Instruction::I32And),
                        BuiltinOp::BitOr(_) => func.instruction(&Instruction::I32Or),
                        BuiltinOp::BitXor(_) => func.instruction(&Instruction::I32Xor),
                        BuiltinOp::Shl(_) => func.instruction(&Instruction::I32Shl),
                        BuiltinOp::Shr(_) => func.instruction(&Instruction::I32ShrS),
                        _ => unreachable!(),
                    };
                    func.instruction(&Instruction::I64ExtendI32S);
                }
                PrimKind::I64 => {
                    func.instruction(&Instruction::LocalGet(a0));
                    func.instruction(&Instruction::LocalGet(a1));
                    match op {
                        BuiltinOp::BitAnd(_) => func.instruction(&Instruction::I64And),
                        BuiltinOp::BitOr(_) => func.instruction(&Instruction::I64Or),
                        BuiltinOp::BitXor(_) => func.instruction(&Instruction::I64Xor),
                        BuiltinOp::Shl(_) => func.instruction(&Instruction::I64Shl),
                        BuiltinOp::Shr(_) => func.instruction(&Instruction::I64ShrS),
                        _ => unreachable!(),
                    };
                }
                PrimKind::U64 => {
                    func.instruction(&Instruction::LocalGet(a0));
                    func.instruction(&Instruction::LocalGet(a1));
                    match op {
                        BuiltinOp::BitAnd(_) => func.instruction(&Instruction::I64And),
                        BuiltinOp::BitOr(_) => func.instruction(&Instruction::I64Or),
                        BuiltinOp::BitXor(_) => func.instruction(&Instruction::I64Xor),
                        BuiltinOp::Shl(_) => func.instruction(&Instruction::I64Shl),
                        BuiltinOp::Shr(_) => func.instruction(&Instruction::I64ShrU),
                        _ => unreachable!(),
                    };
                }
                _ => return Err(KernelError::TypeMismatch),
            }
            Ok(())
        }

        BuiltinOp::Eq(kind) | BuiltinOp::Lt(kind) | BuiltinOp::Le(kind) => {
            load_args(func, 2)?;
            match kind {
                PrimKind::U8 => {
                    func.instruction(&Instruction::LocalGet(a0));
                    func.instruction(&Instruction::I32WrapI64);
                    func.instruction(&Instruction::I32Const(0xFF));
                    func.instruction(&Instruction::I32And);
                    func.instruction(&Instruction::LocalGet(a1));
                    func.instruction(&Instruction::I32WrapI64);
                    func.instruction(&Instruction::I32Const(0xFF));
                    func.instruction(&Instruction::I32And);
                    match op {
                        BuiltinOp::Eq(_) => func.instruction(&Instruction::I32Eq),
                        BuiltinOp::Lt(_) => func.instruction(&Instruction::I32LtU),
                        BuiltinOp::Le(_) => func.instruction(&Instruction::I32LeU),
                        _ => unreachable!(),
                    };
                    func.instruction(&Instruction::I64ExtendI32U);
                }
                PrimKind::I32 => {
                    func.instruction(&Instruction::LocalGet(a0));
                    func.instruction(&Instruction::I32WrapI64);
                    func.instruction(&Instruction::LocalGet(a1));
                    func.instruction(&Instruction::I32WrapI64);
                    match op {
                        BuiltinOp::Eq(_) => func.instruction(&Instruction::I32Eq),
                        BuiltinOp::Lt(_) => func.instruction(&Instruction::I32LtS),
                        BuiltinOp::Le(_) => func.instruction(&Instruction::I32LeS),
                        _ => unreachable!(),
                    };
                    func.instruction(&Instruction::I64ExtendI32U);
                }
                PrimKind::I64 => {
                    func.instruction(&Instruction::LocalGet(a0));
                    func.instruction(&Instruction::LocalGet(a1));
                    match op {
                        BuiltinOp::Eq(_) => func.instruction(&Instruction::I64Eq),
                        BuiltinOp::Lt(_) => func.instruction(&Instruction::I64LtS),
                        BuiltinOp::Le(_) => func.instruction(&Instruction::I64LeS),
                        _ => unreachable!(),
                    };
                    func.instruction(&Instruction::I64ExtendI32U);
                }
                PrimKind::U64 => {
                    func.instruction(&Instruction::LocalGet(a0));
                    func.instruction(&Instruction::LocalGet(a1));
                    match op {
                        BuiltinOp::Eq(_) => func.instruction(&Instruction::I64Eq),
                        BuiltinOp::Lt(_) => func.instruction(&Instruction::I64LtU),
                        BuiltinOp::Le(_) => func.instruction(&Instruction::I64LeU),
                        _ => unreachable!(),
                    };
                    func.instruction(&Instruction::I64ExtendI32U);
                }
                PrimKind::F64 => {
                    func.instruction(&Instruction::LocalGet(a0));
                    func.instruction(&Instruction::F64ReinterpretI64);
                    func.instruction(&Instruction::LocalGet(a1));
                    func.instruction(&Instruction::F64ReinterpretI64);
                    match op {
                        BuiltinOp::Eq(_) => func.instruction(&Instruction::F64Eq),
                        BuiltinOp::Lt(_) => func.instruction(&Instruction::F64Lt),
                        BuiltinOp::Le(_) => func.instruction(&Instruction::F64Le),
                        _ => unreachable!(),
                    };
                    func.instruction(&Instruction::I64ExtendI32U);
                }
                _ => return Err(KernelError::TypeMismatch),
            }
            Ok(())
        }

        BuiltinOp::BytesNew => {
            load_args(func, 1)?;

            func.instruction(&Instruction::LocalGet(a0));
            func.instruction(&Instruction::I64Const(0));
            func.instruction(&Instruction::I64LtS);
            func.instruction(&Instruction::LocalGet(a0));
            func.instruction(&Instruction::I64Const(0x7FFF_FFF0));
            func.instruction(&Instruction::I64GtU);
            func.instruction(&Instruction::I32Or);
            func.instruction(&Instruction::If(BlockType::Empty));
            func.instruction(&Instruction::Unreachable);
            func.instruction(&Instruction::End);

            func.instruction(&Instruction::LocalGet(a0));
            func.instruction(&Instruction::I32WrapI64);
            func.instruction(&Instruction::I32Const(7));
            func.instruction(&Instruction::I32Add);
            func.instruction(&Instruction::I32Const(!7));
            func.instruction(&Instruction::I32And);
            func.instruction(&Instruction::I32Const(8));
            func.instruction(&Instruction::I32Add);
            emit_bump_alloc_i32_tos(func, scratch, ctx);
            func.instruction(&Instruction::LocalSet(scratch.tmp_addr_local));

            func.instruction(&Instruction::LocalGet(scratch.tmp_addr_local));
            func.instruction(&Instruction::LocalGet(a0));
            func.instruction(&Instruction::I64Store(MemArg {
                offset: 0,
                align: 3,
                target: wasm_encoder::MemArgTarget::Memory(0),
                ordering: None,
            }));

            func.instruction(&Instruction::I64Const(0));
            func.instruction(&Instruction::LocalSet(a1));
            func.instruction(&Instruction::Block(BlockType::Empty));
            func.instruction(&Instruction::Loop(BlockType::Empty));
            func.instruction(&Instruction::LocalGet(a1));
            func.instruction(&Instruction::LocalGet(a0));
            func.instruction(&Instruction::I64GeU);
            func.instruction(&Instruction::BrIf(1));

            func.instruction(&Instruction::LocalGet(scratch.tmp_addr_local));
            func.instruction(&Instruction::I64ExtendI32U);
            func.instruction(&Instruction::LocalGet(a1));
            func.instruction(&Instruction::I64Add);
            func.instruction(&Instruction::I32WrapI64);
            func.instruction(&Instruction::I32Const(0));
            func.instruction(&Instruction::I32Store8(MemArg {
                offset: 8,
                align: 0,
                target: wasm_encoder::MemArgTarget::Memory(0),
                ordering: None,
            }));

            func.instruction(&Instruction::LocalGet(a1));
            func.instruction(&Instruction::I64Const(1));
            func.instruction(&Instruction::I64Add);
            func.instruction(&Instruction::LocalSet(a1));
            func.instruction(&Instruction::Br(0));
            func.instruction(&Instruction::End);
            func.instruction(&Instruction::End);

            func.instruction(&Instruction::LocalGet(scratch.tmp_addr_local));
            func.instruction(&Instruction::I64ExtendI32U);
            Ok(())
        }

        BuiltinOp::BytesLen | BuiltinOp::ArrLen => {
            load_args(func, 1)?;
            emit_check_ptr_local(func, a0);
            func.instruction(&Instruction::LocalGet(a0));
            func.instruction(&Instruction::I32WrapI64);
            func.instruction(&Instruction::I64Load(MemArg {
                offset: 0,
                align: 3,
                target: wasm_encoder::MemArgTarget::Memory(0),
                ordering: None,
            }));
            func.instruction(&Instruction::LocalSet(a1));
            emit_alloc_pair_from_locals(func, a1, a0, scratch, ctx);
            Ok(())
        }

        BuiltinOp::BytesGetU8 => {
            load_args(func, 2)?;
            emit_check_ptr_local(func, a0);

            func.instruction(&Instruction::LocalGet(a0));
            func.instruction(&Instruction::I32WrapI64);
            func.instruction(&Instruction::I64Load(MemArg {
                offset: 0,
                align: 3,
                target: wasm_encoder::MemArgTarget::Memory(0),
                ordering: None,
            }));
            func.instruction(&Instruction::LocalSet(a2));

            func.instruction(&Instruction::LocalGet(a1));
            func.instruction(&Instruction::LocalGet(a2));
            func.instruction(&Instruction::I64GeU);
            func.instruction(&Instruction::If(BlockType::Empty));
            func.instruction(&Instruction::Unreachable);
            func.instruction(&Instruction::End);

            func.instruction(&Instruction::LocalGet(a0));
            func.instruction(&Instruction::LocalGet(a1));
            func.instruction(&Instruction::I64Add);
            func.instruction(&Instruction::I32WrapI64);
            func.instruction(&Instruction::I32Load8U(MemArg {
                offset: 8,
                align: 0,
                target: wasm_encoder::MemArgTarget::Memory(0),
                ordering: None,
            }));
            func.instruction(&Instruction::I64ExtendI32U);
            func.instruction(&Instruction::LocalSet(a3));
            emit_alloc_pair_from_locals(func, a3, a0, scratch, ctx);
            Ok(())
        }

        BuiltinOp::BytesSetU8 => {
            load_args(func, 3)?;
            emit_check_ptr_local(func, a0);
            func.instruction(&Instruction::LocalGet(a0));
            func.instruction(&Instruction::I32WrapI64);
            func.instruction(&Instruction::I64Load(MemArg {
                offset: 0,
                align: 3,
                target: wasm_encoder::MemArgTarget::Memory(0),
                ordering: None,
            }));
            func.instruction(&Instruction::LocalSet(a3));
            func.instruction(&Instruction::LocalGet(a1));
            func.instruction(&Instruction::LocalGet(a3));
            func.instruction(&Instruction::I64GeU);
            func.instruction(&Instruction::If(BlockType::Empty));
            func.instruction(&Instruction::Unreachable);
            func.instruction(&Instruction::End);

            func.instruction(&Instruction::LocalGet(a0));
            func.instruction(&Instruction::LocalGet(a1));
            func.instruction(&Instruction::I64Add);
            func.instruction(&Instruction::I32WrapI64);
            func.instruction(&Instruction::LocalGet(a2));
            func.instruction(&Instruction::I32WrapI64);
            func.instruction(&Instruction::I32Store8(MemArg {
                offset: 8,
                align: 0,
                target: wasm_encoder::MemArgTarget::Memory(0),
                ordering: None,
            }));
            func.instruction(&Instruction::LocalGet(a0));
            Ok(())
        }

        BuiltinOp::BytesSlice => {
            load_args(func, 3)?;
            emit_check_ptr_local(func, a0);

            func.instruction(&Instruction::LocalGet(a0));
            func.instruction(&Instruction::I32WrapI64);
            func.instruction(&Instruction::I64Load(MemArg {
                offset: 0,
                align: 3,
                target: wasm_encoder::MemArgTarget::Memory(0),
                ordering: None,
            }));
            func.instruction(&Instruction::LocalSet(a3));

            func.instruction(&Instruction::LocalGet(a1));
            func.instruction(&Instruction::LocalGet(a3));
            func.instruction(&Instruction::I64GtU);
            func.instruction(&Instruction::LocalGet(a2));
            func.instruction(&Instruction::LocalGet(a3));
            func.instruction(&Instruction::LocalGet(a1));
            func.instruction(&Instruction::I64Sub);
            func.instruction(&Instruction::I64GtU);
            func.instruction(&Instruction::I32Or);
            func.instruction(&Instruction::If(BlockType::Empty));
            func.instruction(&Instruction::Unreachable);
            func.instruction(&Instruction::End);

            func.instruction(&Instruction::LocalGet(a2));
            func.instruction(&Instruction::I32WrapI64);
            func.instruction(&Instruction::I32Const(7));
            func.instruction(&Instruction::I32Add);
            func.instruction(&Instruction::I32Const(!7));
            func.instruction(&Instruction::I32And);
            func.instruction(&Instruction::I32Const(8));
            func.instruction(&Instruction::I32Add);
            emit_bump_alloc_i32_tos(func, scratch, ctx);
            func.instruction(&Instruction::LocalSet(scratch.tmp_addr_local));

            func.instruction(&Instruction::LocalGet(scratch.tmp_addr_local));
            func.instruction(&Instruction::LocalGet(a2));
            func.instruction(&Instruction::I64Store(MemArg {
                offset: 0,
                align: 3,
                target: wasm_encoder::MemArgTarget::Memory(0),
                ordering: None,
            }));

            func.instruction(&Instruction::I64Const(0));
            func.instruction(&Instruction::LocalSet(a4));
            func.instruction(&Instruction::Block(BlockType::Empty));
            func.instruction(&Instruction::Loop(BlockType::Empty));
            func.instruction(&Instruction::LocalGet(a4));
            func.instruction(&Instruction::LocalGet(a2));
            func.instruction(&Instruction::I64GeU);
            func.instruction(&Instruction::BrIf(1));

            func.instruction(&Instruction::LocalGet(scratch.tmp_addr_local));
            func.instruction(&Instruction::I64ExtendI32U);
            func.instruction(&Instruction::LocalGet(a4));
            func.instruction(&Instruction::I64Add);
            func.instruction(&Instruction::I32WrapI64);

            func.instruction(&Instruction::LocalGet(a0));
            func.instruction(&Instruction::LocalGet(a1));
            func.instruction(&Instruction::I64Add);
            func.instruction(&Instruction::LocalGet(a4));
            func.instruction(&Instruction::I64Add);
            func.instruction(&Instruction::I32WrapI64);
            func.instruction(&Instruction::I32Load8U(MemArg {
                offset: 8,
                align: 0,
                target: wasm_encoder::MemArgTarget::Memory(0),
                ordering: None,
            }));
            func.instruction(&Instruction::I32Store8(MemArg {
                offset: 8,
                align: 0,
                target: wasm_encoder::MemArgTarget::Memory(0),
                ordering: None,
            }));

            func.instruction(&Instruction::LocalGet(a4));
            func.instruction(&Instruction::I64Const(1));
            func.instruction(&Instruction::I64Add);
            func.instruction(&Instruction::LocalSet(a4));
            func.instruction(&Instruction::Br(0));
            func.instruction(&Instruction::End);
            func.instruction(&Instruction::End);

            func.instruction(&Instruction::LocalGet(scratch.tmp_addr_local));
            func.instruction(&Instruction::I64ExtendI32U);
            func.instruction(&Instruction::LocalSet(a4));
            emit_alloc_pair_from_locals(func, a4, a0, scratch, ctx);
            Ok(())
        }

        BuiltinOp::BytesFreeze | BuiltinOp::ArrFreeze => {
            load_args(func, 1)?;
            emit_check_ptr_local(func, a0);
            func.instruction(&Instruction::LocalGet(a0));
            Ok(())
        }

        BuiltinOp::BytesDrop | BuiltinOp::ArrDrop => {
            load_args(func, 1)?;
            emit_check_ptr_local(func, a0);
            func.instruction(&Instruction::I64Const(0));
            Ok(())
        }

        BuiltinOp::ArrNew => {
            load_args(func, 2)?;
            func.instruction(&Instruction::LocalGet(a0));
            func.instruction(&Instruction::I64Const(0));
            func.instruction(&Instruction::I64LtS);
            func.instruction(&Instruction::LocalGet(a0));
            func.instruction(&Instruction::I64Const(0x0FFF_FFF0));
            func.instruction(&Instruction::I64GtU);
            func.instruction(&Instruction::I32Or);
            func.instruction(&Instruction::If(BlockType::Empty));
            func.instruction(&Instruction::Unreachable);
            func.instruction(&Instruction::End);

            func.instruction(&Instruction::LocalGet(a0));
            func.instruction(&Instruction::I32WrapI64);
            func.instruction(&Instruction::I32Const(8));
            func.instruction(&Instruction::I32Mul);
            func.instruction(&Instruction::I32Const(8));
            func.instruction(&Instruction::I32Add);
            emit_bump_alloc_i32_tos(func, scratch, ctx);
            func.instruction(&Instruction::LocalSet(scratch.tmp_addr_local));

            func.instruction(&Instruction::LocalGet(scratch.tmp_addr_local));
            func.instruction(&Instruction::LocalGet(a0));
            func.instruction(&Instruction::I64Store(MemArg {
                offset: 0,
                align: 3,
                target: wasm_encoder::MemArgTarget::Memory(0),
                ordering: None,
            }));

            func.instruction(&Instruction::I64Const(0));
            func.instruction(&Instruction::LocalSet(a2));
            func.instruction(&Instruction::Block(BlockType::Empty));
            func.instruction(&Instruction::Loop(BlockType::Empty));
            func.instruction(&Instruction::LocalGet(a2));
            func.instruction(&Instruction::LocalGet(a0));
            func.instruction(&Instruction::I64GeU);
            func.instruction(&Instruction::BrIf(1));

            func.instruction(&Instruction::LocalGet(scratch.tmp_addr_local));
            func.instruction(&Instruction::I64ExtendI32U);
            func.instruction(&Instruction::LocalGet(a2));
            func.instruction(&Instruction::I64Const(8));
            func.instruction(&Instruction::I64Mul);
            func.instruction(&Instruction::I64Add);
            func.instruction(&Instruction::I32WrapI64);
            func.instruction(&Instruction::LocalGet(a1));
            func.instruction(&Instruction::I64Store(MemArg {
                offset: 8,
                align: 3,
                target: wasm_encoder::MemArgTarget::Memory(0),
                ordering: None,
            }));

            func.instruction(&Instruction::LocalGet(a2));
            func.instruction(&Instruction::I64Const(1));
            func.instruction(&Instruction::I64Add);
            func.instruction(&Instruction::LocalSet(a2));
            func.instruction(&Instruction::Br(0));
            func.instruction(&Instruction::End);
            func.instruction(&Instruction::End);

            func.instruction(&Instruction::LocalGet(scratch.tmp_addr_local));
            func.instruction(&Instruction::I64ExtendI32U);
            Ok(())
        }

        BuiltinOp::ArrGet => {
            load_args(func, 2)?;
            emit_check_ptr_local(func, a0);
            func.instruction(&Instruction::LocalGet(a0));
            func.instruction(&Instruction::I32WrapI64);
            func.instruction(&Instruction::I64Load(MemArg {
                offset: 0,
                align: 3,
                target: wasm_encoder::MemArgTarget::Memory(0),
                ordering: None,
            }));
            func.instruction(&Instruction::LocalSet(a2));
            func.instruction(&Instruction::LocalGet(a1));
            func.instruction(&Instruction::LocalGet(a2));
            func.instruction(&Instruction::I64GeU);
            func.instruction(&Instruction::If(BlockType::Empty));
            func.instruction(&Instruction::Unreachable);
            func.instruction(&Instruction::End);

            func.instruction(&Instruction::LocalGet(a0));
            func.instruction(&Instruction::LocalGet(a1));
            func.instruction(&Instruction::I64Const(8));
            func.instruction(&Instruction::I64Mul);
            func.instruction(&Instruction::I64Add);
            func.instruction(&Instruction::I32WrapI64);
            func.instruction(&Instruction::I64Load(MemArg {
                offset: 8,
                align: 3,
                target: wasm_encoder::MemArgTarget::Memory(0),
                ordering: None,
            }));
            func.instruction(&Instruction::LocalSet(a3));
            emit_alloc_pair_from_locals(func, a3, a0, scratch, ctx);
            Ok(())
        }

        BuiltinOp::ArrSet => {
            load_args(func, 3)?;
            emit_check_ptr_local(func, a0);
            func.instruction(&Instruction::LocalGet(a0));
            func.instruction(&Instruction::I32WrapI64);
            func.instruction(&Instruction::I64Load(MemArg {
                offset: 0,
                align: 3,
                target: wasm_encoder::MemArgTarget::Memory(0),
                ordering: None,
            }));
            func.instruction(&Instruction::LocalSet(a3));
            func.instruction(&Instruction::LocalGet(a1));
            func.instruction(&Instruction::LocalGet(a3));
            func.instruction(&Instruction::I64GeU);
            func.instruction(&Instruction::If(BlockType::Empty));
            func.instruction(&Instruction::Unreachable);
            func.instruction(&Instruction::End);

            func.instruction(&Instruction::LocalGet(a0));
            func.instruction(&Instruction::LocalGet(a1));
            func.instruction(&Instruction::I64Const(8));
            func.instruction(&Instruction::I64Mul);
            func.instruction(&Instruction::I64Add);
            func.instruction(&Instruction::I32WrapI64);
            func.instruction(&Instruction::LocalGet(a2));
            func.instruction(&Instruction::I64Store(MemArg {
                offset: 8,
                align: 3,
                target: wasm_encoder::MemArgTarget::Memory(0),
                ordering: None,
            }));
            func.instruction(&Instruction::LocalGet(a0));
            Ok(())
        }

        BuiltinOp::StrLenBytes => {
            load_args(func, 1)?;
            func.instruction(&Instruction::LocalGet(a0));
            func.instruction(&Instruction::I64Const(0xFFFF_FFFF));
            func.instruction(&Instruction::I64And);
            Ok(())
        }

        BuiltinOp::StrConcat => {
            load_args(func, 2)?;

            func.instruction(&Instruction::LocalGet(a0));
            func.instruction(&Instruction::I64Const(0xFFFF_FFFF));
            func.instruction(&Instruction::I64And);
            func.instruction(&Instruction::LocalSet(a2));

            func.instruction(&Instruction::LocalGet(a1));
            func.instruction(&Instruction::I64Const(0xFFFF_FFFF));
            func.instruction(&Instruction::I64And);
            func.instruction(&Instruction::LocalSet(a3));

            func.instruction(&Instruction::LocalGet(a0));
            func.instruction(&Instruction::I64Const(32));
            func.instruction(&Instruction::I64ShrU);
            func.instruction(&Instruction::LocalSet(a0));

            func.instruction(&Instruction::LocalGet(a1));
            func.instruction(&Instruction::I64Const(32));
            func.instruction(&Instruction::I64ShrU);
            func.instruction(&Instruction::LocalSet(a1));

            func.instruction(&Instruction::LocalGet(a2));
            func.instruction(&Instruction::LocalGet(a3));
            func.instruction(&Instruction::I64Add);
            func.instruction(&Instruction::LocalTee(a4));
            func.instruction(&Instruction::I64Const(0xFFFF_FFFF));
            func.instruction(&Instruction::I64GtU);
            func.instruction(&Instruction::If(BlockType::Empty));
            func.instruction(&Instruction::Unreachable);
            func.instruction(&Instruction::End);

            func.instruction(&Instruction::LocalGet(a4));
            func.instruction(&Instruction::I32WrapI64);
            func.instruction(&Instruction::I32Const(7));
            func.instruction(&Instruction::I32Add);
            func.instruction(&Instruction::I32Const(!7));
            func.instruction(&Instruction::I32And);
            func.instruction(&Instruction::LocalTee(scratch.tmp_addr_local));
            func.instruction(&Instruction::I32Const(8));
            func.instruction(&Instruction::LocalGet(scratch.tmp_addr_local));
            func.instruction(&Instruction::I32Const(8));
            func.instruction(&Instruction::I32GtU);
            func.instruction(&Instruction::Select);

            emit_bump_alloc_i32_tos(func, scratch, ctx);
            func.instruction(&Instruction::LocalSet(scratch.tmp_addr_local));

            func.instruction(&Instruction::I64Const(0));
            func.instruction(&Instruction::LocalSet(a4));
            func.instruction(&Instruction::Block(BlockType::Empty));
            func.instruction(&Instruction::Loop(BlockType::Empty));
            func.instruction(&Instruction::LocalGet(a4));
            func.instruction(&Instruction::LocalGet(a2));
            func.instruction(&Instruction::I64GeU);
            func.instruction(&Instruction::BrIf(1));

            func.instruction(&Instruction::LocalGet(scratch.tmp_addr_local));
            func.instruction(&Instruction::I64ExtendI32U);
            func.instruction(&Instruction::LocalGet(a4));
            func.instruction(&Instruction::I64Add);
            func.instruction(&Instruction::I32WrapI64);

            func.instruction(&Instruction::LocalGet(a0));
            func.instruction(&Instruction::LocalGet(a4));
            func.instruction(&Instruction::I64Add);
            func.instruction(&Instruction::I32WrapI64);
            func.instruction(&Instruction::I32Load8U(MemArg {
                offset: 0,
                align: 0,
                target: wasm_encoder::MemArgTarget::Memory(0),
                ordering: None,
            }));
            func.instruction(&Instruction::I32Store8(MemArg {
                offset: 0,
                align: 0,
                target: wasm_encoder::MemArgTarget::Memory(0),
                ordering: None,
            }));

            func.instruction(&Instruction::LocalGet(a4));
            func.instruction(&Instruction::I64Const(1));
            func.instruction(&Instruction::I64Add);
            func.instruction(&Instruction::LocalSet(a4));
            func.instruction(&Instruction::Br(0));
            func.instruction(&Instruction::End);
            func.instruction(&Instruction::End);

            func.instruction(&Instruction::I64Const(0));
            func.instruction(&Instruction::LocalSet(a4));
            func.instruction(&Instruction::Block(BlockType::Empty));
            func.instruction(&Instruction::Loop(BlockType::Empty));
            func.instruction(&Instruction::LocalGet(a4));
            func.instruction(&Instruction::LocalGet(a3));
            func.instruction(&Instruction::I64GeU);
            func.instruction(&Instruction::BrIf(1));

            func.instruction(&Instruction::LocalGet(scratch.tmp_addr_local));
            func.instruction(&Instruction::I64ExtendI32U);
            func.instruction(&Instruction::LocalGet(a2));
            func.instruction(&Instruction::I64Add);
            func.instruction(&Instruction::LocalGet(a4));
            func.instruction(&Instruction::I64Add);
            func.instruction(&Instruction::I32WrapI64);

            func.instruction(&Instruction::LocalGet(a1));
            func.instruction(&Instruction::LocalGet(a4));
            func.instruction(&Instruction::I64Add);
            func.instruction(&Instruction::I32WrapI64);
            func.instruction(&Instruction::I32Load8U(MemArg {
                offset: 0,
                align: 0,
                target: wasm_encoder::MemArgTarget::Memory(0),
                ordering: None,
            }));
            func.instruction(&Instruction::I32Store8(MemArg {
                offset: 0,
                align: 0,
                target: wasm_encoder::MemArgTarget::Memory(0),
                ordering: None,
            }));

            func.instruction(&Instruction::LocalGet(a4));
            func.instruction(&Instruction::I64Const(1));
            func.instruction(&Instruction::I64Add);
            func.instruction(&Instruction::LocalSet(a4));
            func.instruction(&Instruction::Br(0));
            func.instruction(&Instruction::End);
            func.instruction(&Instruction::End);

            func.instruction(&Instruction::LocalGet(scratch.tmp_addr_local));
            func.instruction(&Instruction::I64ExtendI32U);
            func.instruction(&Instruction::I64Const(32));
            func.instruction(&Instruction::I64Shl);
            func.instruction(&Instruction::LocalGet(a2));
            func.instruction(&Instruction::LocalGet(a3));
            func.instruction(&Instruction::I64Add);
            func.instruction(&Instruction::I64Or);
            Ok(())
        }

        BuiltinOp::StrSlice => {
            load_args(func, 3)?;

            func.instruction(&Instruction::LocalGet(a0));
            func.instruction(&Instruction::I64Const(0xFFFF_FFFF));
            func.instruction(&Instruction::I64And);
            func.instruction(&Instruction::LocalSet(a3));

            func.instruction(&Instruction::LocalGet(a1));
            func.instruction(&Instruction::LocalGet(a3));
            func.instruction(&Instruction::I64GtU);
            func.instruction(&Instruction::LocalGet(a2));
            func.instruction(&Instruction::LocalGet(a3));
            func.instruction(&Instruction::LocalGet(a1));
            func.instruction(&Instruction::I64Sub);
            func.instruction(&Instruction::I64GtU);
            func.instruction(&Instruction::I32Or);
            func.instruction(&Instruction::If(BlockType::Empty));
            func.instruction(&Instruction::Unreachable);
            func.instruction(&Instruction::End);

            func.instruction(&Instruction::LocalGet(a0));
            func.instruction(&Instruction::I64Const(32));
            func.instruction(&Instruction::I64ShrU);
            func.instruction(&Instruction::LocalGet(a1));
            func.instruction(&Instruction::I64Add);
            func.instruction(&Instruction::I64Const(0xFFFF_FFFF));
            func.instruction(&Instruction::I64And);
            func.instruction(&Instruction::I64Const(32));
            func.instruction(&Instruction::I64Shl);
            func.instruction(&Instruction::LocalGet(a2));
            func.instruction(&Instruction::I64Const(0xFFFF_FFFF));
            func.instruction(&Instruction::I64And);
            func.instruction(&Instruction::I64Or);
            Ok(())
        }

        BuiltinOp::StrFromBytes => {
            load_args(func, 1)?;
            emit_check_ptr_local(func, a0);

            func.instruction(&Instruction::LocalGet(a0));
            func.instruction(&Instruction::I32WrapI64);
            func.instruction(&Instruction::I64Load(MemArg {
                offset: 0,
                align: 3,
                target: wasm_encoder::MemArgTarget::Memory(0),
                ordering: None,
            }));
            func.instruction(&Instruction::LocalSet(a1));

            func.instruction(&Instruction::LocalGet(a1));
            func.instruction(&Instruction::I64Const(0xFFFF_FFFF));
            func.instruction(&Instruction::I64GtU);
            func.instruction(&Instruction::If(BlockType::Empty));
            func.instruction(&Instruction::Unreachable);
            func.instruction(&Instruction::End);

            func.instruction(&Instruction::LocalGet(a1));
            func.instruction(&Instruction::I32WrapI64);
            func.instruction(&Instruction::I32Const(7));
            func.instruction(&Instruction::I32Add);
            func.instruction(&Instruction::I32Const(!7));
            func.instruction(&Instruction::I32And);
            func.instruction(&Instruction::LocalTee(scratch.tmp_addr_local));
            func.instruction(&Instruction::I32Const(8));
            func.instruction(&Instruction::LocalGet(scratch.tmp_addr_local));
            func.instruction(&Instruction::I32Const(8));
            func.instruction(&Instruction::I32GtU);
            func.instruction(&Instruction::Select);

            emit_bump_alloc_i32_tos(func, scratch, ctx);
            func.instruction(&Instruction::LocalSet(scratch.tmp_addr_local));

            func.instruction(&Instruction::I64Const(0));
            func.instruction(&Instruction::LocalSet(a2));
            func.instruction(&Instruction::Block(BlockType::Empty));
            func.instruction(&Instruction::Loop(BlockType::Empty));
            func.instruction(&Instruction::LocalGet(a2));
            func.instruction(&Instruction::LocalGet(a1));
            func.instruction(&Instruction::I64GeU);
            func.instruction(&Instruction::BrIf(1));

            func.instruction(&Instruction::LocalGet(scratch.tmp_addr_local));
            func.instruction(&Instruction::I64ExtendI32U);
            func.instruction(&Instruction::LocalGet(a2));
            func.instruction(&Instruction::I64Add);
            func.instruction(&Instruction::I32WrapI64);

            func.instruction(&Instruction::LocalGet(a0));
            func.instruction(&Instruction::LocalGet(a2));
            func.instruction(&Instruction::I64Add);
            func.instruction(&Instruction::I32WrapI64);
            func.instruction(&Instruction::I32Load8U(MemArg {
                offset: 8,
                align: 0,
                target: wasm_encoder::MemArgTarget::Memory(0),
                ordering: None,
            }));
            func.instruction(&Instruction::I32Store8(MemArg {
                offset: 0,
                align: 0,
                target: wasm_encoder::MemArgTarget::Memory(0),
                ordering: None,
            }));

            func.instruction(&Instruction::LocalGet(a2));
            func.instruction(&Instruction::I64Const(1));
            func.instruction(&Instruction::I64Add);
            func.instruction(&Instruction::LocalSet(a2));
            func.instruction(&Instruction::Br(0));
            func.instruction(&Instruction::End);
            func.instruction(&Instruction::End);

            func.instruction(&Instruction::LocalGet(scratch.tmp_addr_local));
            func.instruction(&Instruction::I64ExtendI32U);
            func.instruction(&Instruction::I64Const(32));
            func.instruction(&Instruction::I64Shl);
            func.instruction(&Instruction::LocalGet(a1));
            func.instruction(&Instruction::I64Or);
            func.instruction(&Instruction::LocalSet(a3));

            emit_alloc_pair_from_locals(func, a3, a0, scratch, ctx);
            Ok(())
        }
    }
}

fn emit_rhs(
    func: &mut Function,
    rhs: &Rhs,
    scratch: &ScratchLocals,
    ctx: &EmitContext<'_>,
) -> Result<(), KernelError> {
    match rhs {
        Rhs::Atom(op) => {
            emit_operand(func, op, scratch, ctx);
            Ok(())
        }
        Rhs::NatSucc(op) => {
            emit_operand(func, op, scratch, ctx);
            func.instruction(&Instruction::I64Const(1));
            func.instruction(&Instruction::I64Add);
            Ok(())
        }
        Rhs::PrimOp { op, args } => emit_prim_op(func, op, args, scratch, ctx),
        Rhs::CallDirect { fn_id, args } => {
            func.instruction(&Instruction::I64Const(0));
            if let Some(first_arg) = args.first() {
                emit_operand(func, first_arg, scratch, ctx);
            } else {
                func.instruction(&Instruction::I64Const(0));
            }
            let wasm_idx = *ctx
                .lifted_fn_to_wasm_idx
                .get(fn_id)
                .ok_or(KernelError::TypeMismatch)?;
            func.instruction(&Instruction::Call(wasm_idx));
            Ok(())
        }
        Rhs::CallExternal { fn_id, args, .. } => {
            if let Some(first_arg) = args.first() {
                emit_operand(func, first_arg, scratch, ctx);
            } else {
                func.instruction(&Instruction::I64Const(0));
            }
            let wasm_idx = *ctx
                .ext_fn_to_wasm_idx
                .get(fn_id)
                .ok_or(KernelError::TypeMismatch)?;
            func.instruction(&Instruction::Call(wasm_idx));
            Ok(())
        }
        Rhs::MakeClosure {
            fn_id, captures, ..
        } => {
            let table_idx = *ctx
                .lifted_fn_to_table_idx
                .get(fn_id)
                .ok_or(KernelError::TypeMismatch)?;
            let total_bytes = i32::try_from((1 + captures.len()) * 8)
                .map_err(|_| KernelError::StepLimitExceeded)?;

            func.instruction(&Instruction::GlobalGet(ctx.global_heap_ptr));
            func.instruction(&Instruction::I32Const(total_bytes));
            func.instruction(&Instruction::I32Add);
            func.instruction(&Instruction::LocalTee(scratch.tmp_addr_local));

            func.instruction(&Instruction::GlobalGet(ctx.global_heap_ptr));
            func.instruction(&Instruction::I32LtU);
            func.instruction(&Instruction::If(BlockType::Empty));
            func.instruction(&Instruction::Unreachable);
            func.instruction(&Instruction::End);

            func.instruction(&Instruction::Block(BlockType::Empty));
            func.instruction(&Instruction::Loop(BlockType::Empty));
            func.instruction(&Instruction::LocalGet(scratch.tmp_addr_local));
            func.instruction(&Instruction::MemorySize(0));
            func.instruction(&Instruction::I32Const(16));
            func.instruction(&Instruction::I32Shl);
            func.instruction(&Instruction::I32LeU);
            func.instruction(&Instruction::BrIf(1));

            func.instruction(&Instruction::I32Const(1));
            func.instruction(&Instruction::MemoryGrow(0));
            func.instruction(&Instruction::I32Const(-1));
            func.instruction(&Instruction::I32Eq);
            func.instruction(&Instruction::If(BlockType::Empty));
            func.instruction(&Instruction::Unreachable);
            func.instruction(&Instruction::End);

            func.instruction(&Instruction::Br(0));
            func.instruction(&Instruction::End);
            func.instruction(&Instruction::End);

            func.instruction(&Instruction::GlobalGet(ctx.global_heap_ptr));
            func.instruction(&Instruction::LocalGet(scratch.tmp_addr_local));
            func.instruction(&Instruction::GlobalSet(ctx.global_heap_ptr));
            func.instruction(&Instruction::LocalSet(scratch.tmp_addr_local));

            func.instruction(&Instruction::LocalGet(scratch.tmp_addr_local));
            func.instruction(&Instruction::I64Const(table_idx as i64));
            func.instruction(&Instruction::I64Store(MemArg {
                offset: 0,
                align: 3,
                target: wasm_encoder::MemArgTarget::Memory(0),
                ordering: None,
            }));

            for (i, cap_op) in captures.iter().enumerate() {
                func.instruction(&Instruction::LocalGet(scratch.tmp_addr_local));
                emit_operand(func, cap_op, scratch, ctx);
                func.instruction(&Instruction::I64Store(MemArg {
                    offset: ((i + 1) * 8) as u64,
                    align: 3,
                    target: wasm_encoder::MemArgTarget::Memory(0),
                    ordering: None,
                }));
            }

            func.instruction(&Instruction::LocalGet(scratch.tmp_addr_local));
            func.instruction(&Instruction::I64ExtendI32U);
            Ok(())
        }
        Rhs::CallClosure { callee, arg, .. } => {
            emit_operand(func, callee, scratch, ctx);
            func.instruction(&Instruction::I64Const(0x1000));
            func.instruction(&Instruction::I64LtU);
            func.instruction(&Instruction::If(BlockType::Empty));
            func.instruction(&Instruction::Unreachable);
            func.instruction(&Instruction::End);

            emit_operand(func, callee, scratch, ctx);
            func.instruction(&Instruction::I32WrapI64);
            func.instruction(&Instruction::LocalSet(scratch.tmp_addr_local));

            emit_operand(func, callee, scratch, ctx);
            emit_operand(func, arg, scratch, ctx);

            func.instruction(&Instruction::LocalGet(scratch.tmp_addr_local));
            func.instruction(&Instruction::I64Load(MemArg {
                offset: 0,
                align: 3,
                target: wasm_encoder::MemArgTarget::Memory(0),
                ordering: None,
            }));
            func.instruction(&Instruction::I32WrapI64);
            func.instruction(&Instruction::CallIndirect {
                type_index: ctx.type_closure_fn,
                table_index: 0,
            });
            Ok(())
        }
        Rhs::BoolElim {
            scrutinee,
            on_false,
            on_true,
        } => {
            emit_operand(func, scrutinee, scratch, ctx);
            func.instruction(&Instruction::I32WrapI64);
            func.instruction(&Instruction::If(BlockType::Result(ValType::I64)));
            emit_anf_expr(func, on_true, scratch, ctx)?;
            func.instruction(&Instruction::Else);
            emit_anf_expr(func, on_false, scratch, ctx)?;
            func.instruction(&Instruction::End);
            Ok(())
        }
        Rhs::NatElim {
            scrutinee,
            on_zero,
            on_succ,
        } => {
            func.instruction(&Instruction::LocalGet(scratch.loop_idx_local));
            func.instruction(&Instruction::LocalGet(scratch.loop_limit_local));
            func.instruction(&Instruction::LocalGet(scratch.loop_acc_local));

            emit_anf_expr(func, on_zero, scratch, ctx)?;
            func.instruction(&Instruction::LocalSet(scratch.loop_acc_local));

            func.instruction(&Instruction::I64Const(0));
            func.instruction(&Instruction::LocalSet(scratch.loop_idx_local));

            emit_operand(func, scrutinee, scratch, ctx);
            func.instruction(&Instruction::LocalSet(scratch.loop_limit_local));

            func.instruction(&Instruction::Block(BlockType::Empty));
            func.instruction(&Instruction::Loop(BlockType::Empty));

            func.instruction(&Instruction::LocalGet(scratch.loop_idx_local));
            func.instruction(&Instruction::LocalGet(scratch.loop_limit_local));
            func.instruction(&Instruction::I64GeS);
            func.instruction(&Instruction::BrIf(1));

            emit_anf_expr(func, on_succ, scratch, ctx)?;
            func.instruction(&Instruction::LocalSet(scratch.step_fn_closure_local));

            emit_call_closure_from_locals(
                func,
                scratch.step_fn_closure_local,
                scratch.loop_idx_local,
                scratch.tmp_addr_local,
                ctx,
            );
            func.instruction(&Instruction::LocalSet(scratch.ih_closure_local));

            emit_call_closure_from_locals(
                func,
                scratch.ih_closure_local,
                scratch.loop_acc_local,
                scratch.tmp_addr_local,
                ctx,
            );
            func.instruction(&Instruction::LocalSet(scratch.loop_acc_local));

            func.instruction(&Instruction::LocalGet(scratch.loop_idx_local));
            func.instruction(&Instruction::I64Const(1));
            func.instruction(&Instruction::I64Add);
            func.instruction(&Instruction::LocalSet(scratch.loop_idx_local));

            func.instruction(&Instruction::Br(0));
            func.instruction(&Instruction::End);
            func.instruction(&Instruction::End);

            func.instruction(&Instruction::LocalGet(scratch.loop_acc_local));
            func.instruction(&Instruction::LocalSet(scratch.step_fn_closure_local));

            func.instruction(&Instruction::LocalSet(scratch.loop_acc_local));
            func.instruction(&Instruction::LocalSet(scratch.loop_limit_local));
            func.instruction(&Instruction::LocalSet(scratch.loop_idx_local));

            func.instruction(&Instruction::LocalGet(scratch.step_fn_closure_local));
            Ok(())
        }
        Rhs::MakePair(fst, snd) => {
            func.instruction(&Instruction::GlobalGet(ctx.global_heap_ptr));
            func.instruction(&Instruction::I32Const(16));
            func.instruction(&Instruction::I32Add);
            func.instruction(&Instruction::LocalTee(scratch.tmp_addr_local));

            func.instruction(&Instruction::GlobalGet(ctx.global_heap_ptr));
            func.instruction(&Instruction::I32LtU);
            func.instruction(&Instruction::If(BlockType::Empty));
            func.instruction(&Instruction::Unreachable);
            func.instruction(&Instruction::End);

            func.instruction(&Instruction::Block(BlockType::Empty));
            func.instruction(&Instruction::Loop(BlockType::Empty));
            func.instruction(&Instruction::LocalGet(scratch.tmp_addr_local));
            func.instruction(&Instruction::MemorySize(0));
            func.instruction(&Instruction::I32Const(16));
            func.instruction(&Instruction::I32Shl);
            func.instruction(&Instruction::I32LeU);
            func.instruction(&Instruction::BrIf(1));

            func.instruction(&Instruction::I32Const(1));
            func.instruction(&Instruction::MemoryGrow(0));
            func.instruction(&Instruction::I32Const(-1));
            func.instruction(&Instruction::I32Eq);
            func.instruction(&Instruction::If(BlockType::Empty));
            func.instruction(&Instruction::Unreachable);
            func.instruction(&Instruction::End);

            func.instruction(&Instruction::Br(0));
            func.instruction(&Instruction::End);
            func.instruction(&Instruction::End);

            func.instruction(&Instruction::GlobalGet(ctx.global_heap_ptr));
            func.instruction(&Instruction::LocalGet(scratch.tmp_addr_local));
            func.instruction(&Instruction::GlobalSet(ctx.global_heap_ptr));
            func.instruction(&Instruction::LocalSet(scratch.tmp_addr_local));

            func.instruction(&Instruction::LocalGet(scratch.tmp_addr_local));
            emit_operand(func, fst, scratch, ctx);
            func.instruction(&Instruction::I64Store(MemArg {
                offset: 0,
                align: 3,
                target: wasm_encoder::MemArgTarget::Memory(0),
                ordering: None,
            }));

            func.instruction(&Instruction::LocalGet(scratch.tmp_addr_local));
            emit_operand(func, snd, scratch, ctx);
            func.instruction(&Instruction::I64Store(MemArg {
                offset: 8,
                align: 3,
                target: wasm_encoder::MemArgTarget::Memory(0),
                ordering: None,
            }));

            func.instruction(&Instruction::LocalGet(scratch.tmp_addr_local));
            func.instruction(&Instruction::I64ExtendI32U);
            Ok(())
        }
        Rhs::ProjFst(pair_op) => {
            emit_operand(func, pair_op, scratch, ctx);
            func.instruction(&Instruction::I64Eqz);
            func.instruction(&Instruction::If(BlockType::Result(ValType::I64)));
            func.instruction(&Instruction::I64Const(0));
            func.instruction(&Instruction::Else);
            emit_operand(func, pair_op, scratch, ctx);
            func.instruction(&Instruction::I64Const(0x1000));
            func.instruction(&Instruction::I64LtU);
            func.instruction(&Instruction::If(BlockType::Empty));
            func.instruction(&Instruction::Unreachable);
            func.instruction(&Instruction::End);

            emit_operand(func, pair_op, scratch, ctx);
            func.instruction(&Instruction::I32WrapI64);
            func.instruction(&Instruction::I64Load(MemArg {
                offset: 0,
                align: 3,
                target: wasm_encoder::MemArgTarget::Memory(0),
                ordering: None,
            }));
            func.instruction(&Instruction::End);
            Ok(())
        }
        Rhs::ProjSnd(pair_op) => {
            emit_operand(func, pair_op, scratch, ctx);
            func.instruction(&Instruction::I64Eqz);
            func.instruction(&Instruction::If(BlockType::Result(ValType::I64)));
            func.instruction(&Instruction::I64Const(0));
            func.instruction(&Instruction::Else);
            emit_operand(func, pair_op, scratch, ctx);
            func.instruction(&Instruction::I64Const(0x1000));
            func.instruction(&Instruction::I64LtU);
            func.instruction(&Instruction::If(BlockType::Empty));
            func.instruction(&Instruction::Unreachable);
            func.instruction(&Instruction::End);

            emit_operand(func, pair_op, scratch, ctx);
            func.instruction(&Instruction::I32WrapI64);
            func.instruction(&Instruction::I64Load(MemArg {
                offset: 8,
                align: 3,
                target: wasm_encoder::MemArgTarget::Memory(0),
                ordering: None,
            }));
            func.instruction(&Instruction::End);
            Ok(())
        }
        Rhs::Unreachable => {
            func.instruction(&Instruction::Unreachable);
            func.instruction(&Instruction::I64Const(0));
            Ok(())
        }
        Rhs::MakeCtor { tag, fields } => {
            if fields.is_empty() {
                if *tag >= 0x1000 {
                    return Err(KernelError::InvalidInductiveIndex);
                }
                func.instruction(&Instruction::I64Const(*tag as i64));
                return Ok(());
            }

            let byte_size = i32::try_from((fields.len() + 1) * 8)
                .map_err(|_| KernelError::StepLimitExceeded)?;
            func.instruction(&Instruction::GlobalGet(ctx.global_heap_ptr));
            func.instruction(&Instruction::I32Const(byte_size));
            func.instruction(&Instruction::I32Add);
            func.instruction(&Instruction::LocalTee(scratch.tmp_addr_local));

            func.instruction(&Instruction::GlobalGet(ctx.global_heap_ptr));
            func.instruction(&Instruction::I32LtU);
            func.instruction(&Instruction::If(BlockType::Empty));
            func.instruction(&Instruction::Unreachable);
            func.instruction(&Instruction::End);

            func.instruction(&Instruction::Block(BlockType::Empty));
            func.instruction(&Instruction::Loop(BlockType::Empty));
            func.instruction(&Instruction::LocalGet(scratch.tmp_addr_local));
            func.instruction(&Instruction::MemorySize(0));
            func.instruction(&Instruction::I32Const(16));
            func.instruction(&Instruction::I32Shl);
            func.instruction(&Instruction::I32LeU);
            func.instruction(&Instruction::BrIf(1));

            func.instruction(&Instruction::I32Const(1));
            func.instruction(&Instruction::MemoryGrow(0));
            func.instruction(&Instruction::I32Const(-1));
            func.instruction(&Instruction::I32Eq);
            func.instruction(&Instruction::If(BlockType::Empty));
            func.instruction(&Instruction::Unreachable);
            func.instruction(&Instruction::End);

            func.instruction(&Instruction::Br(0));
            func.instruction(&Instruction::End);
            func.instruction(&Instruction::End);

            func.instruction(&Instruction::GlobalGet(ctx.global_heap_ptr));
            func.instruction(&Instruction::LocalGet(scratch.tmp_addr_local));
            func.instruction(&Instruction::GlobalSet(ctx.global_heap_ptr));
            func.instruction(&Instruction::LocalSet(scratch.tmp_addr_local));

            func.instruction(&Instruction::LocalGet(scratch.tmp_addr_local));
            func.instruction(&Instruction::I64Const(*tag as i64));
            func.instruction(&Instruction::I64Store(MemArg {
                offset: 0,
                align: 3,
                target: wasm_encoder::MemArgTarget::Memory(0),
                ordering: None,
            }));

            for (idx, field_op) in fields.iter().enumerate() {
                func.instruction(&Instruction::LocalGet(scratch.tmp_addr_local));
                emit_operand(func, field_op, scratch, ctx);
                func.instruction(&Instruction::I64Store(MemArg {
                    offset: ((idx + 1) * 8) as u64,
                    align: 3,
                    target: wasm_encoder::MemArgTarget::Memory(0),
                    ordering: None,
                }));
            }

            func.instruction(&Instruction::LocalGet(scratch.tmp_addr_local));
            func.instruction(&Instruction::I64ExtendI32U);
            Ok(())
        }
        Rhs::CtorTag(scrutinee) => {
            emit_operand(func, scrutinee, scratch, ctx);
            func.instruction(&Instruction::I64Const(0x1000));
            func.instruction(&Instruction::I64LtU);
            func.instruction(&Instruction::If(BlockType::Result(ValType::I64)));
            emit_operand(func, scrutinee, scratch, ctx);
            func.instruction(&Instruction::Else);
            emit_operand(func, scrutinee, scratch, ctx);
            func.instruction(&Instruction::I32WrapI64);
            func.instruction(&Instruction::I64Load(MemArg {
                offset: 0,
                align: 3,
                target: wasm_encoder::MemArgTarget::Memory(0),
                ordering: None,
            }));
            func.instruction(&Instruction::End);
            Ok(())
        }
        Rhs::CtorField {
            scrutinee,
            field_idx,
        } => {
            emit_operand(func, scrutinee, scratch, ctx);
            func.instruction(&Instruction::I64Const(0x1000));
            func.instruction(&Instruction::I64LtU);
            func.instruction(&Instruction::If(BlockType::Empty));
            func.instruction(&Instruction::Unreachable);
            func.instruction(&Instruction::End);

            emit_operand(func, scrutinee, scratch, ctx);
            func.instruction(&Instruction::I32WrapI64);
            func.instruction(&Instruction::I64Load(MemArg {
                offset: ((*field_idx as u64) + 1) * 8,
                align: 3,
                target: wasm_encoder::MemArgTarget::Memory(0),
                ordering: None,
            }));
            Ok(())
        }
        Rhs::SwitchTag { tag, branches } => {
            if branches.is_empty() {
                func.instruction(&Instruction::Unreachable);
                func.instruction(&Instruction::I64Const(0));
                return Ok(());
            }

            let n = branches.len();
            func.instruction(&Instruction::Block(BlockType::Result(ValType::I64)));
            func.instruction(&Instruction::Block(BlockType::Empty));
            for _ in 0..n {
                func.instruction(&Instruction::Block(BlockType::Empty));
            }

            emit_operand(func, tag, scratch, ctx);
            func.instruction(&Instruction::I32WrapI64);
            let targets: Vec<u32> = (0..(n as u32)).collect();
            func.instruction(&Instruction::BrTable(targets.into(), n as u32));

            for (k, br_expr) in branches.iter().enumerate() {
                func.instruction(&Instruction::End);
                emit_anf_expr(func, br_expr, scratch, ctx)?;
                let depth_to_result = (n - k) as u32;
                func.instruction(&Instruction::Br(depth_to_result));
            }

            func.instruction(&Instruction::End);
            func.instruction(&Instruction::Unreachable);
            func.instruction(&Instruction::End);
            Ok(())
        }
        Rhs::CallSelf { fn_id, arg, .. } => {
            func.instruction(&Instruction::LocalGet(0));
            emit_operand(func, arg, scratch, ctx);
            let wasm_idx = *ctx
                .lifted_fn_to_wasm_idx
                .get(fn_id)
                .ok_or(KernelError::TypeMismatch)?;
            func.instruction(&Instruction::Call(wasm_idx));
            Ok(())
        }
    }
}

/// Executes a compiled WebAssembly module inside `wasmi` with a deterministic instruction `fuel_budget`.
pub fn execute_wasm_with_fuel(
    wasm_bytes: &[u8],
    program: &ProgramIr,
    fuel_budget: u64,
) -> Result<i64, KernelError> {
    let mut noop = NoopExternalHost;
    execute_wasm_with_fuel_and_host(wasm_bytes, program, fuel_budget, &mut noop)
}

/// Executes a compiled WebAssembly module inside `wasmi` with deterministic fuel metering,
/// capability-isolated linear memory slices, and typed `ExternalHost` error propagation.
pub fn execute_wasm_with_fuel_and_host<H: ExternalHost>(
    wasm_bytes: &[u8],
    program: &ProgramIr,
    fuel_budget: u64,
    host: &mut H,
) -> Result<i64, KernelError> {
    struct HostState<'a, H> {
        host: &'a mut H,
        error: Option<KernelError>,
    }

    let mut config = Config::default();
    config.consume_fuel(true);

    let engine = Engine::new(&config);
    let module = WasmiModule::new(&engine, wasm_bytes)
        .map_err(|e| KernelError::ExternalLookupFailed(format!("wasm parse/validate: {e}")))?;

    let mut store = Store::new(&engine, HostState { host, error: None });
    store
        .set_fuel(fuel_budget)
        .map_err(|e| KernelError::ExternalLookupFailed(format!("set_fuel: {e}")))?;

    let mut linker = Linker::<HostState<'_, H>>::new(&engine);
    for ext in &program.external_functions {
        let import_name = format!("ext_{}", ext.fn_id.0);
        let term_ref = ext.term_ref;
        linker
            .func_wrap(
                "env",
                &import_name,
                move |mut caller: Caller<'_, HostState<'_, H>>,
                      arg: i64|
                      -> Result<i64, wasmi::Error> {
                    let heap_end = caller
                        .get_export("heap_ptr")
                        .and_then(|e| e.into_global())
                        .and_then(|g| g.get(&caller).i32())
                        .map(|v| v.max(0) as usize)
                        .unwrap_or(0x1000);
                    let mem_export = caller.get_export("memory").and_then(|e| e.into_memory());
                    let call_res = if let Some(mem) = mem_export {
                        let (mem_bytes, state) = mem.data_and_store_mut(&mut caller);
                        if state.host.allow_heap_read(term_ref) {
                            state.host.call_external(term_ref, &[arg], mem_bytes)
                        } else {
                            let safe_start = heap_end.min(mem_bytes.len());
                            state
                                .host
                                .call_external(term_ref, &[arg], &mut mem_bytes[safe_start..])
                        }
                    } else {
                        let mut empty = [];
                        caller
                            .data_mut()
                            .host
                            .call_external(term_ref, &[arg], &mut empty)
                    };

                    match call_res {
                        Ok(HostCallResult {
                            value,
                            io_fuel_cost,
                        }) => {
                            if io_fuel_cost > 0 {
                                let remaining = caller.get_fuel().unwrap_or(0);
                                if remaining < io_fuel_cost {
                                    caller.data_mut().error = Some(KernelError::StepLimitExceeded);
                                    return Err(wasmi::Error::new("out of fuel on io boundary"));
                                }
                                let _ = caller.set_fuel(remaining - io_fuel_cost);
                            }
                            Ok(value)
                        }
                        Err(kerr) => {
                            caller.data_mut().error = Some(kerr);
                            Err(wasmi::Error::new("external host error"))
                        }
                    }
                },
            )
            .map_err(|e| KernelError::ExternalLookupFailed(format!("link external: {e}")))?;
    }

    let instance = linker
        .instantiate_and_start(&mut store, &module)
        .map_err(|e| KernelError::ExternalLookupFailed(format!("instantiate: {e}")))?;

    let main_fn = instance
        .get_typed_func::<(), i64>(&store, "main")
        .map_err(|e| KernelError::ExternalLookupFailed(format!("get main: {e}")))?;

    match main_fn.call(&mut store, ()) {
        Ok(result) => Ok(result),
        Err(err) => {
            if let Some(host_err) = store.data_mut().error.take() {
                Err(host_err)
            } else if matches!(err.as_trap_code(), Some(TrapCode::OutOfFuel)) {
                Err(KernelError::StepLimitExceeded)
            } else {
                Err(KernelError::ExternalLookupFailed(format!(
                    "wasm trap: {err}"
                )))
            }
        }
    }
}

pub fn compile_and_run_term_with_fuel(
    term: &crate::term::Term,
    fuel_budget: u64,
) -> Result<i64, KernelError> {
    let mut builder = crate::ir::IrBuilder::new();
    let program = builder.lower_term(term)?;
    let wasm_bytes = compile_program_to_wasm(&program)?;
    execute_wasm_with_fuel(&wasm_bytes, &program, fuel_budget)
}

pub fn compile_and_run_string_with_fuel(
    term: &crate::term::Term,
    fuel_budget: u64,
) -> Result<String, KernelError> {
    let mut builder = crate::ir::IrBuilder::new();
    let program = builder.lower_term(term)?;
    let wasm_bytes = compile_program_to_wasm(&program)?;

    let mut config = Config::default();
    config.consume_fuel(true);
    let engine = Engine::new(&config);
    let module = WasmiModule::new(&engine, &wasm_bytes)
        .map_err(|e| KernelError::ExternalLookupFailed(format!("wasm parse/validate: {e}")))?;

    let mut store = Store::new(&engine, ());
    store
        .set_fuel(fuel_budget)
        .map_err(|e| KernelError::ExternalLookupFailed(format!("set_fuel: {e}")))?;

    let linker = Linker::<()>::new(&engine);
    let instance = linker
        .instantiate_and_start(&mut store, &module)
        .map_err(|e| KernelError::ExternalLookupFailed(format!("instantiate: {e}")))?;

    let main_fn = instance
        .get_typed_func::<(), i64>(&store, "main")
        .map_err(|e| KernelError::ExternalLookupFailed(format!("get main: {e}")))?;

    let packed = main_fn
        .call(&mut store, ())
        .map_err(|_| KernelError::StepLimitExceeded)? as u64;

    let ptr = (packed >> 32) as usize;
    let len = (packed & 0xFFFF_FFFF) as usize;

    let mem = instance
        .get_export(&store, "memory")
        .and_then(|e| e.into_memory())
        .ok_or_else(|| KernelError::ExternalLookupFailed("missing Wasm memory".into()))?;

    let data = mem.data(&store);
    let end = ptr.checked_add(len).ok_or(KernelError::TypeMismatch)?;
    if end > data.len() {
        return Err(KernelError::TypeMismatch);
    }

    let text = std::str::from_utf8(&data[ptr..end])
        .map_err(|_| KernelError::TypeMismatch)?
        .to_string();
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::{Context, infer};
    use crate::term::{Multiplicity, Term};

    fn nat_lit(n: usize) -> Term {
        let mut t = Term::NatZero;
        for _ in 0..n {
            t = Term::NatSucc(Box::new(t));
        }
        t
    }

    #[test]
    fn test_wasm_nat_addition_via_iterative_loop() {
        let add_step = Term::Lam {
            mult: Multiplicity::Omega,
            domain: Box::new(Term::NatTy),
            body: Box::new(Term::Lam {
                mult: Multiplicity::Omega,
                domain: Box::new(Term::NatTy),
                body: Box::new(Term::NatSucc(Box::new(Term::Var(0)))),
            }),
        };
        let two_plus_three = Term::NatElim {
            motive: Box::new(Term::NatTy),
            on_zero: Box::new(nat_lit(3)),
            on_succ: Box::new(add_step),
            scrutinee: Box::new(nat_lit(2)),
        };

        let mut ctx = Context::new();
        assert_eq!(
            infer(&mut ctx, &two_plus_three, Multiplicity::Omega).unwrap(),
            Term::NatTy
        );

        let result = compile_and_run_term_with_fuel(&two_plus_three, 50_000)
            .expect("execução Wasm de NatElim deve ter sucesso");
        assert_eq!(result, 5);
    }

    #[test]
    fn test_wasm_closure_capture_and_call_indirect() {
        let inner_lam = Term::Lam {
            mult: Multiplicity::Omega,
            domain: Box::new(Term::BoolTy),
            body: Box::new(Term::BoolElim {
                motive: Box::new(Term::NatTy),
                on_false: Box::new(nat_lit(10)),
                on_true: Box::new(nat_lit(20)),
                scrutinee: Box::new(Term::Var(1)),
            }),
        };
        let outer_lam = Term::Lam {
            mult: Multiplicity::Omega,
            domain: Box::new(Term::BoolTy),
            body: Box::new(Term::App {
                mult: Multiplicity::Omega,
                func: Box::new(inner_lam),
                arg: Box::new(Term::BoolFalse),
            }),
        };
        let app = Term::App {
            mult: Multiplicity::Omega,
            func: Box::new(outer_lam),
            arg: Box::new(Term::BoolTrue),
        };

        let mut ctx = Context::new();
        assert_eq!(
            infer(&mut ctx, &app, Multiplicity::Omega).unwrap(),
            Term::NatTy
        );

        let result = compile_and_run_term_with_fuel(&app, 50_000)
            .expect("closure com captura deve executar via call_indirect");
        assert_eq!(result, 20);
    }

    #[test]
    fn test_wasm_fuel_exhaustion_returns_step_limit_exceeded() {
        let id_step = Term::Lam {
            mult: Multiplicity::Omega,
            domain: Box::new(Term::NatTy),
            body: Box::new(Term::Lam {
                mult: Multiplicity::Omega,
                domain: Box::new(Term::NatTy),
                body: Box::new(Term::Var(0)),
            }),
        };
        let loop_50 = Term::NatElim {
            motive: Box::new(Term::NatTy),
            on_zero: Box::new(Term::NatZero),
            on_succ: Box::new(id_step),
            scrutinee: Box::new(nat_lit(50)),
        };

        let res = compile_and_run_term_with_fuel(&loop_50, 5);
        assert_eq!(res, Err(KernelError::StepLimitExceeded));
    }

    #[test]
    fn test_wasm_multi_capture_and_external_host_error_propagation() {
        use crate::cas::Cid32;

        let inner = Term::Lam {
            mult: Multiplicity::Omega,
            domain: Box::new(Term::BoolTy),
            body: Box::new(Term::BoolElim {
                motive: Box::new(Term::NatTy),
                on_false: Box::new(Term::NatZero),
                on_true: Box::new(Term::Var(1)),
                scrutinee: Box::new(Term::Var(2)),
            }),
        };
        let lam_b = Term::Lam {
            mult: Multiplicity::Omega,
            domain: Box::new(Term::NatTy),
            body: Box::new(Term::App {
                mult: Multiplicity::Omega,
                func: Box::new(inner),
                arg: Box::new(Term::BoolFalse),
            }),
        };
        let lam_a = Term::Lam {
            mult: Multiplicity::Omega,
            domain: Box::new(Term::BoolTy),
            body: Box::new(lam_b),
        };
        let full = Term::App {
            mult: Multiplicity::Omega,
            func: Box::new(Term::App {
                mult: Multiplicity::Omega,
                func: Box::new(lam_a),
                arg: Box::new(Term::BoolTrue),
            }),
            arg: Box::new(nat_lit(42)),
        };

        let mut ctx = Context::new();
        assert_eq!(
            infer(&mut ctx, &full, Multiplicity::Omega).unwrap(),
            Term::NatTy
        );
        assert_eq!(compile_and_run_term_with_fuel(&full, 50_000).unwrap(), 42);

        struct FailingHost;
        impl ExternalHost for FailingHost {
            fn call_external(
                &mut self,
                _ref: TermRef,
                _args: &[i64],
                _linear_memory: &mut [u8],
            ) -> Result<HostCallResult, KernelError> {
                Err(KernelError::ExternalLookupFailed("host denied".into()))
            }
        }

        let ext_app = Term::App {
            mult: Multiplicity::Omega,
            func: Box::new(Term::External(TermRef(Cid32([0xAA; 32])))),
            arg: Box::new(nat_lit(7)),
        };
        let mut builder = crate::ir::IrBuilder::new();
        let prog = builder.lower_term(&ext_app).unwrap();
        let wasm = compile_program_to_wasm(&prog).unwrap();
        let mut host = FailingHost;
        let err = execute_wasm_with_fuel_and_host(&wasm, &prog, 50_000, &mut host);
        assert_eq!(
            err,
            Err(KernelError::ExternalLookupFailed("host denied".into()))
        );
    }

    #[test]
    fn test_world_capability_policy_memory_and_io_fuel_metering() {
        use crate::cas::Cid32;

        let trusted_cap = TermRef(Cid32([0x11; 32]));
        let untrusted_cap = TermRef(Cid32([0x99; 32]));

        let call_trusted = Term::App {
            mult: Multiplicity::Omega,
            func: Box::new(Term::External(trusted_cap)),
            arg: Box::new(nat_lit(4)),
        };

        let mut builder = crate::ir::IrBuilder::new();
        let prog = builder.lower_term(&call_trusted).unwrap();

        assert!(matches!(
            compile_program_to_wasm_with_policy(&prog, &CapabilityPolicy::deny_all()),
            Err(KernelError::ExternalLookupFailed(_))
        ));

        let mut allowed = HashSet::new();
        allowed.insert(trusted_cap);
        let policy = CapabilityPolicy::AllowSet(allowed);
        let wasm = compile_program_to_wasm_with_policy(&prog, &policy).unwrap();

        struct IoHost;
        impl ExternalHost for IoHost {
            fn call_external(
                &mut self,
                term_ref: TermRef,
                args: &[i64],
                linear_memory: &mut [u8],
            ) -> Result<HostCallResult, KernelError> {
                assert_eq!(term_ref, TermRef(Cid32([0x11; 32])));
                let val = args[0];
                linear_memory[1024..1032].copy_from_slice(&val.to_le_bytes());
                Ok(HostCallResult {
                    value: val * 10,
                    io_fuel_cost: 500,
                })
            }
        }

        let mut host = IoHost;
        let ok_res = execute_wasm_with_fuel_and_host(&wasm, &prog, 1_000, &mut host).unwrap();
        assert_eq!(ok_res, 40);

        let oom_fuel = execute_wasm_with_fuel_and_host(&wasm, &prog, 100, &mut host);
        assert_eq!(oom_fuel, Err(KernelError::StepLimitExceeded));

        let call_untrusted = Term::App {
            mult: Multiplicity::Omega,
            func: Box::new(Term::External(untrusted_cap)),
            arg: Box::new(nat_lit(1)),
        };
        let mut b2 = crate::ir::IrBuilder::new();
        let prog2 = b2.lower_term(&call_untrusted).unwrap();
        assert!(matches!(
            compile_program_to_wasm_with_policy(&prog2, &policy),
            Err(KernelError::ExternalLookupFailed(_))
        ));
    }
    #[test]
    fn test_wasm_erasure_of_eq_elim_proofs_and_zero_args_with_live_captures() {
        let proof_param_ty = Term::EqTy {
            ty: Box::new(Term::NatTy),
            lhs: Box::new(Term::Var(0)),
            rhs: Box::new(Term::Var(0)),
        };

        let eq_elim_body = Term::EqElim {
            motive: Box::new(Term::NatTy),
            on_refl: Box::new(Term::NatSucc(Box::new(Term::Var(1)))),

            lhs: Box::new(Term::Var(1)),
            rhs: Box::new(Term::Var(1)),
            proof: Box::new(Term::Var(0)),
        };
        let inner_lam_p = Term::Lam {
            mult: Multiplicity::Zero,
            domain: Box::new(proof_param_ty),
            body: Box::new(eq_elim_body),
        };
        let mid_lam_x = Term::Lam {
            mult: Multiplicity::Omega,
            domain: Box::new(Term::NatTy),
            body: Box::new(inner_lam_p),
        };

        let outer_lam_t = Term::Lam {
            mult: Multiplicity::Zero,
            domain: Box::new(Term::Universe(0)),
            body: Box::new(mid_lam_x),
        };

        let app_t = Term::App {
            mult: Multiplicity::Zero,
            func: Box::new(outer_lam_t),
            arg: Box::new(Term::NatTy),
        };
        let app_x = Term::App {
            mult: Multiplicity::Omega,
            func: Box::new(app_t),
            arg: Box::new(nat_lit(41)),
        };
        let full_term = Term::App {
            mult: Multiplicity::Zero,
            func: Box::new(app_x),
            arg: Box::new(Term::Refl {
                ty: Box::new(Term::NatTy),
                term: Box::new(nat_lit(41)),
            }),
        };

        let mut ctx = Context::new();
        assert_eq!(
            infer(&mut ctx, &full_term, Multiplicity::Omega).unwrap(),
            Term::NatTy
        );

        let result = compile_and_run_term_with_fuel(&full_term, 50_000)
            .expect("termo com EqElim e argumentos Zero deve executar no Wasm");
        assert_eq!(result, 42);
    }
}
