use std::collections::{HashMap, HashSet};

use crate::kernel::KernelError;
use crate::term::{BuiltinOp, Multiplicity, PrimVal, Term, TermRef};

#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LocalId(pub u32);

#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FnId(pub u32);

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Imm {
    Unit,
    Bool(bool),
    NatZero,
    StringLit(String),
    Prim(PrimVal),
    External(TermRef),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Operand {
    Local(LocalId),
    Imm(Imm),
}

/// Right-hand side of an Administrative Normal Form (`AnfExpr::Let`) binding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Rhs {
    Atom(Operand),
    NatSucc(Operand),
    PrimOp {
        op: BuiltinOp,
        args: Vec<Operand>,
    },
    /// Direct call to a lifted top-level function by `FnId`.
    CallDirect {
        fn_id: FnId,
        args: Vec<Operand>,
    },
    /// Call to an imported external CAS symbol registered in `ProgramIr::external_functions`.
    CallExternal {
        term_ref: TermRef,
        fn_id: FnId,
        args: Vec<Operand>,
    },
    /// Indirect call through a heap-allocated closure `(fn_id, env_ptr)` with a single argument.
    CallClosure {
        callee: Operand,
        arg: Operand,
        mult: Multiplicity,
    },
    /// Heap-allocates a closure record pairing `fn_id` with its compacted free-variable captures.
    MakeClosure {
        fn_id: FnId,
        mult: Multiplicity,
        captures: Vec<Operand>,
    },
    BoolElim {
        scrutinee: Operand,
        on_false: Box<AnfExpr>,
        on_true: Box<AnfExpr>,
    },
    NatElim {
        scrutinee: Operand,
        on_zero: Box<AnfExpr>,
        on_succ: Box<AnfExpr>,
    },
    MakePair(Operand, Operand),
    ProjFst(Operand),
    ProjSnd(Operand),
    Unreachable,
    MakeCtor {
        tag: u32,
        fields: Vec<Operand>,
    },
    CtorTag(Operand),
    CtorField {
        scrutinee: Operand,
        field_idx: u32,
    },
    SwitchTag {
        tag: Operand,
        branches: Vec<AnfExpr>,
    },

    CallSelf {
        fn_id: FnId,
        captures: Vec<Operand>,
        arg: Operand,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AnfExpr {
    Return(Operand),
    Let {
        local: LocalId,
        rhs: Rhs,
        body: Box<AnfExpr>,
    },
}

/// Top-level lifted function definition produced after QTT erasure and environment compaction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FnDef {
    pub id: FnId,
    /// Live computational variables captured from enclosing scopes (loaded from `env_ptr` at entry).
    pub captures: Vec<LocalId>,
    /// Formal runtime parameter (`None` when erased, e.g., `Multiplicity::Zero` or `%World`).
    pub param: Option<LocalId>,
    pub mult: Multiplicity,
    pub body: AnfExpr,
    /// Total number of local variable slots (`LocalId`) allocated in `body`.
    pub num_locals: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternalFnDecl {
    pub fn_id: FnId,
    pub term_ref: TermRef,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProgramIr {
    pub functions: Vec<FnDef>,
    pub external_functions: Vec<ExternalFnDecl>,
    pub main: AnfExpr,
    pub main_locals: u32,
}

impl ProgramIr {
    /// Post-lowering structural translation validator: verifies closed `LocalId` scoping,
    /// exact capture arities on `MakeClosure`/`CallSelf`, and absence of unwrapped `Imm::External`.
    pub fn validate(&self) -> Result<(), KernelError> {
        let cap_counts: HashMap<FnId, usize> = self
            .functions
            .iter()
            .map(|f| (f.id, f.captures.len()))
            .collect();
        let ext_ids: HashSet<FnId> = self.external_functions.iter().map(|e| e.fn_id).collect();

        fn check_op(op: &Operand, max_locals: u32) -> Result<(), KernelError> {
            match op {
                Operand::Local(id) => {
                    if id.0 >= max_locals {
                        return Err(KernelError::UnboundVariable(id.0));
                    }
                    Ok(())
                }
                Operand::Imm(Imm::External(_)) => Err(KernelError::TypeMismatch),
                Operand::Imm(_) => Ok(()),
            }
        }

        fn check_expr(
            expr: &AnfExpr,
            max_locals: u32,
            cap_counts: &HashMap<FnId, usize>,
            ext_ids: &HashSet<FnId>,
        ) -> Result<(), KernelError> {
            match expr {
                AnfExpr::Return(op) => check_op(op, max_locals),
                AnfExpr::Let { local, rhs, body } => {
                    if local.0 >= max_locals {
                        return Err(KernelError::UnboundVariable(local.0));
                    }
                    match rhs {
                        Rhs::Atom(op) | Rhs::NatSucc(op) | Rhs::ProjFst(op) | Rhs::ProjSnd(op) => {
                            check_op(op, max_locals)?
                        }
                        Rhs::PrimOp { args, .. } => {
                            for a in args {
                                check_op(a, max_locals)?;
                            }
                        }
                        Rhs::MakePair(a, b) => {
                            check_op(a, max_locals)?;
                            check_op(b, max_locals)?;
                        }
                        Rhs::Unreachable => {}
                        Rhs::MakeCtor { fields, .. } => {
                            for f in fields {
                                check_op(f, max_locals)?;
                            }
                        }
                        Rhs::CtorTag(op) | Rhs::CtorField { scrutinee: op, .. } => {
                            check_op(op, max_locals)?;
                        }
                        Rhs::SwitchTag { tag, branches } => {
                            check_op(tag, max_locals)?;
                            for br in branches {
                                check_expr(br, max_locals, cap_counts, ext_ids)?;
                            }
                        }
                        Rhs::CallSelf {
                            fn_id,
                            captures,
                            arg,
                        } => {
                            let expected =
                                cap_counts.get(fn_id).ok_or(KernelError::TypeMismatch)?;
                            if captures.len() != *expected {
                                return Err(KernelError::TypeMismatch);
                            }
                            for c in captures {
                                check_op(c, max_locals)?;
                            }
                            check_op(arg, max_locals)?;
                        }

                        Rhs::CallDirect { fn_id, args } => {
                            if !cap_counts.contains_key(fn_id) {
                                return Err(KernelError::TypeMismatch);
                            }
                            for a in args {
                                check_op(a, max_locals)?;
                            }
                        }
                        Rhs::CallExternal { fn_id, args, .. } => {
                            if !ext_ids.contains(fn_id) {
                                return Err(KernelError::TypeMismatch);
                            }
                            for a in args {
                                check_op(a, max_locals)?;
                            }
                        }
                        Rhs::CallClosure { callee, arg, .. } => {
                            check_op(callee, max_locals)?;
                            check_op(arg, max_locals)?;
                        }
                        Rhs::MakeClosure {
                            fn_id, captures, ..
                        } => {
                            let expected =
                                cap_counts.get(fn_id).ok_or(KernelError::TypeMismatch)?;
                            if captures.len() != *expected {
                                return Err(KernelError::TypeMismatch);
                            }
                            for c in captures {
                                check_op(c, max_locals)?;
                            }
                        }
                        Rhs::BoolElim {
                            scrutinee,
                            on_false,
                            on_true,
                        } => {
                            check_op(scrutinee, max_locals)?;
                            check_expr(on_false, max_locals, cap_counts, ext_ids)?;
                            check_expr(on_true, max_locals, cap_counts, ext_ids)?;
                        }
                        Rhs::NatElim {
                            scrutinee,
                            on_zero,
                            on_succ,
                        } => {
                            check_op(scrutinee, max_locals)?;
                            check_expr(on_zero, max_locals, cap_counts, ext_ids)?;
                            check_expr(on_succ, max_locals, cap_counts, ext_ids)?;
                        }
                    }
                    check_expr(body, max_locals, cap_counts, ext_ids)
                }
            }
        }

        for f in &self.functions {
            let min_locals = (f.captures.len() + usize::from(f.param.is_some())) as u32;
            if f.num_locals < min_locals {
                return Err(KernelError::TypeMismatch);
            }
            if let Some(p) = f.param {
                if p.0 >= f.num_locals {
                    return Err(KernelError::UnboundVariable(p.0));
                }
            }
            check_expr(&f.body, f.num_locals, &cap_counts, &ext_ids)?;
        }

        check_expr(&self.main, self.main_locals, &cap_counts, &ext_ids)
    }
}

#[derive(Debug, Clone)]
enum EnvSlot {
    Erased,
    Live(LocalId),
}

struct LocalAlloc {
    next: u32,
}

impl LocalAlloc {
    fn new(start: u32) -> Self {
        Self { next: start }
    }

    fn fresh(&mut self) -> LocalId {
        let id = LocalId(self.next);
        self.next += 1;
        id
    }

    fn count(&self) -> u32 {
        self.next
    }
}

#[derive(Debug, Clone)]
enum ErasedExpr {
    Unit,
    Bool(bool),
    NatZero,
    StringLit(String),
    Prim(PrimVal),
    NatSucc(Box<ErasedExpr>),
    PrimOp {
        op: BuiltinOp,
        args: Vec<ErasedExpr>,
    },
    Local(LocalId),
    External(TermRef),
    Lambda {
        fn_id: FnId,
        mult: Multiplicity,
        param: LocalId,
        body: Box<ErasedExpr>,
        free_captures: Vec<LocalId>,
    },
    App {
        mult: Multiplicity,
        func: Box<ErasedExpr>,
        arg: Box<ErasedExpr>,
    },
    BoolElim {
        scrutinee: Box<ErasedExpr>,
        on_false: Box<ErasedExpr>,
        on_true: Box<ErasedExpr>,
    },
    NatElim {
        scrutinee: Box<ErasedExpr>,
        on_zero: Box<ErasedExpr>,
        on_succ: Box<ErasedExpr>,
    },
    Pair(Box<ErasedExpr>, Box<ErasedExpr>),
    SigmaElim {
        scrutinee: Box<ErasedExpr>,
        x_slot: EnvSlot,
        y_slot: EnvSlot,
        body: Box<ErasedExpr>,
    },
    UnitElim {
        scrutinee: Box<ErasedExpr>,
        body: Box<ErasedExpr>,
    },
    EmptyElim {
        scrutinee: Option<Box<ErasedExpr>>,
    },
    Ctor {
        tag: u32,
        fields: Vec<ErasedExpr>,
    },
    IndElim {
        scrutinee: Box<ErasedExpr>,
        branches: Vec<ErasedExpr>,
        branch_arities: Vec<usize>,
    },

    Fix {
        fn_id: FnId,
        free_captures: Vec<LocalId>,
    },
}

pub struct IrBuilder {
    functions: Vec<FnDef>,
    external_fns: HashMap<TermRef, FnId>,
    external_order: Vec<ExternalFnDecl>,
    next_fn_id: u32,
}

impl Default for IrBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl IrBuilder {
    pub fn new() -> Self {
        Self {
            functions: Vec::new(),
            external_fns: HashMap::new(),
            external_order: Vec::new(),
            next_fn_id: 0,
        }
    }

    fn alloc_fn_id(&mut self) -> FnId {
        let id = FnId(self.next_fn_id);
        self.next_fn_id += 1;
        id
    }

    fn intern_external_fn(&mut self, term_ref: TermRef) -> FnId {
        if let Some(&existing) = self.external_fns.get(&term_ref) {
            return existing;
        }
        let fn_id = self.alloc_fn_id();
        self.external_fns.insert(term_ref, fn_id);
        self.external_order.push(ExternalFnDecl { fn_id, term_ref });
        fn_id
    }

    /// Generates a lifted wrapper `(env, arg) -> CallExternal(r, arg)` so `Term::External(r)`
    /// can be passed as a first-class closure value.
    fn eta_wrap_external(&mut self, r: TermRef) -> FnId {
        let ext_fn_id = self.intern_external_fn(r);
        let wrapper_id = self.alloc_fn_id();
        let param_local = LocalId(0);
        let res_local = LocalId(1);
        let body = AnfExpr::Let {
            local: res_local,
            rhs: Rhs::CallExternal {
                term_ref: r,
                fn_id: ext_fn_id,
                args: vec![Operand::Local(param_local)],
            },
            body: Box::new(AnfExpr::Return(Operand::Local(res_local))),
        };
        self.functions.push(FnDef {
            id: wrapper_id,
            captures: Vec::new(),
            param: Some(param_local),
            mult: Multiplicity::Omega,
            body,
            num_locals: 2,
        });
        wrapper_id
    }

    /// Lowers a type-checked `Term` into `ProgramIr` (QTT erasure, closure environment compaction,
    /// lambda lifting, and ANF linearization) and runs `ProgramIr::validate`.
    pub fn lower_term(&mut self, root: &Term) -> Result<ProgramIr, KernelError> {
        let mut root_alloc = LocalAlloc::new(0);
        let env: Vec<EnvSlot> = Vec::new();
        let erased = self.erase_term_iterative(root, &env, &mut root_alloc)?;
        let main = self.anf_expr(&erased, &mut root_alloc)?;
        let main_locals = root_alloc.count();

        let program = ProgramIr {
            functions: std::mem::take(&mut self.functions),
            external_functions: std::mem::take(&mut self.external_order),
            main,
            main_locals,
        };
        program.validate()?;
        Ok(program)
    }

    fn lookup_db<'a>(env: &'a [EnvSlot], db_idx: u32) -> Result<&'a EnvSlot, KernelError> {
        let idx = db_idx as usize;
        if idx >= env.len() {
            return Err(KernelError::UnboundVariable(db_idx));
        }
        Ok(&env[env.len() - 1 - idx])
    }

    /// Heap-iterative QTT erasure and lambda lifting pass that strips `Zero`-multiplicity
    /// arguments, type annotations, equality proofs, and phantom `%World` tokens.
    fn erase_term_iterative(
        &mut self,
        root: &Term,
        init_env: &[EnvSlot],
        root_alloc: &mut LocalAlloc,
    ) -> Result<ErasedExpr, KernelError> {
        enum Frame<'a> {
            Enter(&'a Term, Vec<EnvSlot>, bool),
            BuildNatSucc,
            BuildPrimOp {
                op: BuiltinOp,
                n_args: usize,
            },
            BuildAppLive(Multiplicity),
            BuildBoolElim,
            BuildNatElim,
            BuildPair,
            BuildSigmaElim {
                x_slot: EnvSlot,
                y_slot: EnvSlot,
            },
            BuildUnitElim,
            BuildEmptyElim,
            BuildCtor {
                tag: u32,
                n_fields: usize,
            },
            BuildIndElim {
                branch_arities: Vec<usize>,
            },

            FinishFix {
                fn_id: FnId,
                self_slot: LocalId,
                outer_locals_map: HashMap<LocalId, LocalId>,
                fn_alloc: LocalAlloc,
            },
            FinishLam {
                mult: Multiplicity,
                param_slot: EnvSlot,
                fn_param: LocalId,
                outer_locals_map: HashMap<LocalId, LocalId>,
                fn_alloc: LocalAlloc,
            },
        }

        let mut stack: Vec<Frame<'_>> = vec![Frame::Enter(root, init_env.to_vec(), true)];
        let mut results: Vec<ErasedExpr> = Vec::new();

        while let Some(frame) = stack.pop() {
            match frame {
                Frame::Enter(term, env, is_root_scope) => match term {
                    Term::Var(idx) => {
                        let slot = Self::lookup_db(&env, *idx)?.clone();
                        match slot {
                            EnvSlot::Erased => results.push(ErasedExpr::Unit),
                            EnvSlot::Live(local) => results.push(ErasedExpr::Local(local)),
                        }
                    }

                    Term::Universe(_)
                    | Term::Pi { .. }
                    | Term::BoolTy
                    | Term::NatTy
                    | Term::EqTy { .. }
                    | Term::Refl { .. }
                    | Term::WorldTy
                    | Term::StringTy
                    | Term::PrimTy(_) => results.push(ErasedExpr::Unit),

                    Term::BoolFalse => results.push(ErasedExpr::Bool(false)),
                    Term::BoolTrue => results.push(ErasedExpr::Bool(true)),
                    Term::NatZero => results.push(ErasedExpr::NatZero),
                    Term::StringLit(s) => results.push(ErasedExpr::StringLit(s.clone())),
                    Term::PrimLit(v) => results.push(ErasedExpr::Prim(v.clone())),
                    Term::External(r) => {
                        let _ = self.intern_external_fn(*r);
                        results.push(ErasedExpr::External(*r));
                    }

                    Term::NatSucc(pred) => {
                        stack.push(Frame::BuildNatSucc);
                        stack.push(Frame::Enter(pred, env, is_root_scope));
                    }

                    Term::PrimOp { op, args, .. } => {
                        stack.push(Frame::BuildPrimOp {
                            op: *op,
                            n_args: args.len(),
                        });
                        for arg in args.iter().rev() {
                            stack.push(Frame::Enter(arg, env.clone(), is_root_scope));
                        }
                    }

                    Term::Lam { mult, domain, body } => match mult {
                        Multiplicity::Zero => {
                            let mut next_env = env;
                            next_env.push(EnvSlot::Erased);
                            stack.push(Frame::Enter(body, next_env, is_root_scope));
                        }
                        Multiplicity::One | Multiplicity::Omega => {
                            let alloc_ref = if is_root_scope {
                                &mut *root_alloc
                            } else {
                                &mut *root_alloc
                            };
                            let param_slot = if matches!(**domain, Term::WorldTy) {
                                EnvSlot::Erased
                            } else {
                                EnvSlot::Live(alloc_ref.fresh())
                            };

                            let mut fn_alloc = LocalAlloc::new(0);
                            let fn_param = match param_slot {
                                EnvSlot::Live(_) => fn_alloc.fresh(),
                                EnvSlot::Erased => LocalId(0),
                            };

                            let mut outer_locals_map: HashMap<LocalId, LocalId> = HashMap::new();
                            let mut lifted_env: Vec<EnvSlot> = Vec::with_capacity(env.len() + 1);
                            for slot in &env {
                                match slot {
                                    EnvSlot::Erased => lifted_env.push(EnvSlot::Erased),
                                    EnvSlot::Live(orig) => {
                                        let mapped = *outer_locals_map
                                            .entry(*orig)
                                            .or_insert_with(|| fn_alloc.fresh());
                                        lifted_env.push(EnvSlot::Live(mapped));
                                    }
                                }
                            }
                            lifted_env.push(match param_slot {
                                EnvSlot::Erased => EnvSlot::Erased,
                                EnvSlot::Live(_) => EnvSlot::Live(fn_param),
                            });

                            stack.push(Frame::FinishLam {
                                mult: *mult,
                                param_slot,
                                fn_param,
                                outer_locals_map,
                                fn_alloc,
                            });
                            stack.push(Frame::Enter(body, lifted_env, false));
                        }
                    },

                    Term::App { mult, func, arg } => {
                        if matches!(mult, Multiplicity::Zero) {
                            stack.push(Frame::Enter(func, env, is_root_scope));
                        } else {
                            stack.push(Frame::BuildAppLive(*mult));
                            stack.push(Frame::Enter(arg, env.clone(), is_root_scope));
                            stack.push(Frame::Enter(func, env, is_root_scope));
                        }
                    }

                    Term::BoolElim {
                        on_false,
                        on_true,
                        scrutinee,
                        ..
                    } => {
                        stack.push(Frame::BuildBoolElim);
                        stack.push(Frame::Enter(on_true, env.clone(), is_root_scope));
                        stack.push(Frame::Enter(on_false, env.clone(), is_root_scope));
                        stack.push(Frame::Enter(scrutinee, env, is_root_scope));
                    }

                    Term::NatElim {
                        on_zero,
                        on_succ,
                        scrutinee,
                        ..
                    } => {
                        stack.push(Frame::BuildNatElim);
                        stack.push(Frame::Enter(on_succ, env.clone(), is_root_scope));
                        stack.push(Frame::Enter(on_zero, env.clone(), is_root_scope));
                        stack.push(Frame::Enter(scrutinee, env, is_root_scope));
                    }

                    Term::EqElim { on_refl, .. } => {
                        stack.push(Frame::Enter(on_refl, env, is_root_scope));
                    }
                    Term::Sigma { .. } | Term::UnitTy | Term::UnitVal | Term::EmptyTy => {
                        results.push(ErasedExpr::Unit);
                    }
                    Term::Pair { mult, fst, snd, .. } => {
                        stack.push(Frame::BuildPair);
                        stack.push(Frame::Enter(snd, env.clone(), is_root_scope));
                        if matches!(mult, Multiplicity::Zero) {
                            results.push(ErasedExpr::Unit);
                        } else {
                            stack.push(Frame::Enter(fst, env, is_root_scope));
                        }
                    }
                    Term::SigmaElim {
                        body, scrutinee, ..
                    } => {
                        let x_local = root_alloc.fresh();
                        let y_local = root_alloc.fresh();
                        let x_slot = EnvSlot::Live(x_local);
                        let y_slot = EnvSlot::Live(y_local);
                        let mut body_env = env.clone();
                        body_env.push(x_slot.clone());
                        body_env.push(y_slot.clone());
                        stack.push(Frame::BuildSigmaElim { x_slot, y_slot });
                        stack.push(Frame::Enter(body, body_env, is_root_scope));
                        stack.push(Frame::Enter(scrutinee, env, is_root_scope));
                    }
                    Term::UnitElim {
                        body, scrutinee, ..
                    } => {
                        stack.push(Frame::BuildUnitElim);
                        stack.push(Frame::Enter(body, env.clone(), is_root_scope));
                        stack.push(Frame::Enter(scrutinee, env, is_root_scope));
                    }
                    Term::EmptyElim {
                        mult, scrutinee, ..
                    } => {
                        if matches!(mult, Multiplicity::Zero) {
                            results.push(ErasedExpr::EmptyElim { scrutinee: None });
                        } else {
                            stack.push(Frame::BuildEmptyElim);
                            stack.push(Frame::Enter(scrutinee, env, is_root_scope));
                        }
                    }
                    Term::IndTy { .. } => {
                        results.push(ErasedExpr::Unit);
                    }
                    Term::Ctor { ctor_idx, args, .. } => {
                        stack.push(Frame::BuildCtor {
                            tag: *ctor_idx,
                            n_fields: args.len(),
                        });
                        for (mult, arg) in args.iter().rev() {
                            if matches!(mult, Multiplicity::Zero) {
                                results.push(ErasedExpr::Unit);
                            } else {
                                stack.push(Frame::Enter(arg, env.clone(), is_root_scope));
                            }
                        }
                    }
                    Term::IndElim {
                        branches,
                        scrutinee,
                        ..
                    } => {
                        let branch_arities: Vec<usize> = branches
                            .iter()
                            .map(|br| {
                                let mut count = 0usize;
                                let mut cur = br;
                                while let Term::Lam { body, .. } = cur {
                                    count += 1;
                                    cur = body;
                                }
                                count
                            })
                            .collect();
                        stack.push(Frame::BuildIndElim { branch_arities });
                        for br in branches.iter().rev() {
                            stack.push(Frame::Enter(br, env.clone(), is_root_scope));
                        }
                        stack.push(Frame::Enter(scrutinee, env, is_root_scope));
                    }

                    Term::Fix { body, .. } => {
                        let fn_id = self.alloc_fn_id();
                        let mut fn_alloc = LocalAlloc::new(0);
                        let mut outer_locals_map: HashMap<LocalId, LocalId> = HashMap::new();
                        let mut lifted_env: Vec<EnvSlot> = Vec::with_capacity(env.len() + 1);
                        for slot in &env {
                            match slot {
                                EnvSlot::Erased => lifted_env.push(EnvSlot::Erased),
                                EnvSlot::Live(orig) => {
                                    let mapped = *outer_locals_map
                                        .entry(*orig)
                                        .or_insert_with(|| fn_alloc.fresh());
                                    lifted_env.push(EnvSlot::Live(mapped));
                                }
                            }
                        }
                        let self_slot = fn_alloc.fresh();
                        lifted_env.push(EnvSlot::Live(self_slot));

                        stack.push(Frame::FinishFix {
                            fn_id,
                            self_slot,
                            outer_locals_map,
                            fn_alloc,
                        });
                        stack.push(Frame::Enter(body, lifted_env, false));
                    }
                },

                Frame::BuildNatSucc => {
                    let pred = results.pop().unwrap();
                    results.push(ErasedExpr::NatSucc(Box::new(pred)));
                }

                Frame::BuildPrimOp { op, n_args } => {
                    let mut args = Vec::with_capacity(n_args);
                    for _ in 0..n_args {
                        args.push(results.pop().unwrap());
                    }
                    args.reverse();
                    results.push(ErasedExpr::PrimOp { op, args });
                }

                Frame::FinishLam {
                    mult,
                    param_slot,
                    fn_param,
                    outer_locals_map,
                    fn_alloc,
                } => {
                    let raw_body = results.pop().unwrap();
                    let mut used_locals = HashSet::new();
                    collect_used_locals(&raw_body, &mut used_locals);

                    let mut used_outer: Vec<(LocalId, LocalId)> = outer_locals_map
                        .into_iter()
                        .filter(|(_, temp_local)| used_locals.contains(temp_local))
                        .collect();

                    used_outer.sort_by_key(|(_, temp_local)| *temp_local);

                    let mut clean_alloc = LocalAlloc::new(0);
                    let mut captures: Vec<LocalId> = Vec::with_capacity(used_outer.len());
                    let mut capture_remaps: HashMap<LocalId, LocalId> = HashMap::new();

                    for (orig_local, temp_local) in used_outer {
                        let clean_cap = clean_alloc.fresh();
                        captures.push(orig_local);
                        capture_remaps.insert(temp_local, clean_cap);
                    }

                    let param_opt = match param_slot {
                        EnvSlot::Live(_) => {
                            let clean_param = clean_alloc.fresh();
                            capture_remaps.insert(fn_param, clean_param);
                            Some(clean_param)
                        }
                        EnvSlot::Erased => None,
                    };

                    let old_prefix_count = fn_alloc.count();
                    for old_id in 0..old_prefix_count {
                        let old_local = LocalId(old_id);
                        capture_remaps
                            .entry(old_local)
                            .or_insert_with(|| clean_alloc.fresh());
                    }

                    let remapped_body = remap_locals(raw_body, &capture_remaps);
                    let anf_body = self.anf_expr(&remapped_body, &mut clean_alloc)?;
                    let fn_id = self.alloc_fn_id();

                    self.functions.push(FnDef {
                        id: fn_id,
                        captures: captures.clone(),
                        param: param_opt,
                        mult,
                        body: anf_body,
                        num_locals: clean_alloc.count(),
                    });

                    results.push(ErasedExpr::Lambda {
                        fn_id,
                        mult,
                        param: param_opt.unwrap_or(LocalId(0)),
                        body: Box::new(remapped_body),
                        free_captures: captures,
                    });
                }

                Frame::BuildAppLive(mult) => {
                    let arg = results.pop().unwrap();
                    let func = results.pop().unwrap();
                    results.push(ErasedExpr::App {
                        mult,
                        func: Box::new(func),
                        arg: Box::new(arg),
                    });
                }

                Frame::BuildBoolElim => {
                    let on_true = results.pop().unwrap();
                    let on_false = results.pop().unwrap();
                    let scrutinee = results.pop().unwrap();
                    results.push(ErasedExpr::BoolElim {
                        scrutinee: Box::new(scrutinee),
                        on_false: Box::new(on_false),
                        on_true: Box::new(on_true),
                    });
                }

                Frame::BuildNatElim => {
                    let on_succ = results.pop().unwrap();
                    let on_zero = results.pop().unwrap();
                    let scrutinee = results.pop().unwrap();
                    results.push(ErasedExpr::NatElim {
                        scrutinee: Box::new(scrutinee),
                        on_zero: Box::new(on_zero),
                        on_succ: Box::new(on_succ),
                    });
                }
                Frame::BuildPair => {
                    let snd = results.pop().unwrap();
                    let fst = results.pop().unwrap();
                    results.push(ErasedExpr::Pair(Box::new(fst), Box::new(snd)));
                }
                Frame::BuildSigmaElim { x_slot, y_slot } => {
                    let body = results.pop().unwrap();
                    let scrutinee = results.pop().unwrap();
                    results.push(ErasedExpr::SigmaElim {
                        scrutinee: Box::new(scrutinee),
                        x_slot,
                        y_slot,
                        body: Box::new(body),
                    });
                }
                Frame::BuildUnitElim => {
                    let body = results.pop().unwrap();
                    let scrutinee = results.pop().unwrap();
                    results.push(ErasedExpr::UnitElim {
                        scrutinee: Box::new(scrutinee),
                        body: Box::new(body),
                    });
                }
                Frame::BuildEmptyElim => {
                    let scrutinee = results.pop().unwrap();
                    results.push(ErasedExpr::EmptyElim {
                        scrutinee: Some(Box::new(scrutinee)),
                    });
                }
                Frame::BuildCtor { tag, n_fields } => {
                    let mut fields = Vec::with_capacity(n_fields);
                    for _ in 0..n_fields {
                        fields.push(results.pop().unwrap());
                    }
                    fields.reverse();
                    results.push(ErasedExpr::Ctor { tag, fields });
                }
                Frame::BuildIndElim { branch_arities } => {
                    let mut branches = Vec::with_capacity(branch_arities.len());
                    for _ in 0..branch_arities.len() {
                        branches.push(results.pop().unwrap());
                    }
                    branches.reverse();
                    let scrutinee = results.pop().unwrap();
                    results.push(ErasedExpr::IndElim {
                        scrutinee: Box::new(scrutinee),
                        branches,
                        branch_arities,
                    });
                }

                Frame::FinishFix {
                    fn_id,
                    self_slot,
                    outer_locals_map,
                    fn_alloc,
                } => {
                    let raw_body = results.pop().unwrap();
                    let mut used_locals = HashSet::new();
                    collect_used_locals(&raw_body, &mut used_locals);

                    let mut used_outer: Vec<(LocalId, LocalId)> = outer_locals_map
                        .into_iter()
                        .filter(|(_, temp_local)| used_locals.contains(temp_local))
                        .collect();
                    used_outer.sort_by_key(|(_, temp_local)| *temp_local);

                    let mut clean_alloc = LocalAlloc::new(0);
                    let mut captures: Vec<LocalId> = Vec::with_capacity(used_outer.len());
                    let mut capture_remaps: HashMap<LocalId, LocalId> = HashMap::new();

                    for (orig_local, temp_local) in used_outer {
                        let clean_cap = clean_alloc.fresh();
                        captures.push(orig_local);
                        capture_remaps.insert(temp_local, clean_cap);
                    }

                    let clean_self = clean_alloc.fresh();
                    capture_remaps.insert(self_slot, clean_self);

                    let old_prefix_count = fn_alloc.count();
                    for old_id in 0..old_prefix_count {
                        let old_local = LocalId(old_id);
                        capture_remaps
                            .entry(old_local)
                            .or_insert_with(|| clean_alloc.fresh());
                    }

                    let remapped_body = remap_locals(raw_body, &capture_remaps);

                    let cap_ops: Vec<Operand> = (0..captures.len())
                        .map(|i| Operand::Local(LocalId(i as u32)))
                        .collect();
                    let inner_anf = self.anf_expr(&remapped_body, &mut clean_alloc)?;
                    let fn_body = AnfExpr::Let {
                        local: clean_self,
                        rhs: Rhs::MakeClosure {
                            fn_id,
                            mult: Multiplicity::Omega,
                            captures: cap_ops,
                        },
                        body: Box::new(inner_anf),
                    };

                    self.functions.push(FnDef {
                        id: fn_id,
                        captures: captures.clone(),
                        param: None,
                        mult: Multiplicity::Omega,
                        body: fn_body,
                        num_locals: clean_alloc.count(),
                    });

                    results.push(ErasedExpr::Fix {
                        fn_id,
                        free_captures: captures,
                    });
                }
            }
        }

        Ok(results.pop().unwrap())
    }

    fn anf_expr(
        &mut self,
        expr: &ErasedExpr,
        alloc: &mut LocalAlloc,
    ) -> Result<AnfExpr, KernelError> {
        match expr {
            ErasedExpr::Unit => Ok(AnfExpr::Return(Operand::Imm(Imm::Unit))),
            ErasedExpr::Bool(b) => Ok(AnfExpr::Return(Operand::Imm(Imm::Bool(*b)))),
            ErasedExpr::NatZero => Ok(AnfExpr::Return(Operand::Imm(Imm::NatZero))),
            ErasedExpr::StringLit(s) => {
                Ok(AnfExpr::Return(Operand::Imm(Imm::StringLit(s.clone()))))
            }
            ErasedExpr::Prim(v) => Ok(AnfExpr::Return(Operand::Imm(Imm::Prim(v.clone())))),
            ErasedExpr::Local(id) => Ok(AnfExpr::Return(Operand::Local(*id))),
            ErasedExpr::External(r) => {
                let wrapper_fn_id = self.eta_wrap_external(*r);
                let closure_local = alloc.fresh();
                Ok(AnfExpr::Let {
                    local: closure_local,
                    rhs: Rhs::MakeClosure {
                        fn_id: wrapper_fn_id,
                        mult: Multiplicity::Omega,
                        captures: Vec::new(),
                    },
                    body: Box::new(AnfExpr::Return(Operand::Local(closure_local))),
                })
            }

            ErasedExpr::NatSucc(pred) => {
                let (pred_op, wrap_pred) = self.anf_operand(pred, alloc)?;
                let out = alloc.fresh();
                let leaf = AnfExpr::Let {
                    local: out,
                    rhs: Rhs::NatSucc(pred_op),
                    body: Box::new(AnfExpr::Return(Operand::Local(out))),
                };
                Ok(wrap_pred(leaf))
            }

            ErasedExpr::PrimOp { op, args } => {
                let mut arg_ops = Vec::with_capacity(args.len());
                let mut wrappers: Vec<Box<dyn FnOnce(AnfExpr) -> AnfExpr>> =
                    Vec::with_capacity(args.len());
                for a in args {
                    let (op_a, wrap_a) = self.anf_operand(a, alloc)?;
                    arg_ops.push(op_a);
                    wrappers.push(wrap_a);
                }
                let out = alloc.fresh();
                let mut node = AnfExpr::Let {
                    local: out,
                    rhs: Rhs::PrimOp {
                        op: *op,
                        args: arg_ops,
                    },
                    body: Box::new(AnfExpr::Return(Operand::Local(out))),
                };
                for w in wrappers.into_iter().rev() {
                    node = w(node);
                }
                Ok(node)
            }

            ErasedExpr::Lambda {
                fn_id,
                mult,
                free_captures,
                ..
            } => {
                let caps_ops: Vec<Operand> = free_captures
                    .iter()
                    .map(|&cap_local| Operand::Local(cap_local))
                    .collect();

                let closure_local = alloc.fresh();
                Ok(AnfExpr::Let {
                    local: closure_local,
                    rhs: Rhs::MakeClosure {
                        fn_id: *fn_id,
                        mult: *mult,
                        captures: caps_ops,
                    },
                    body: Box::new(AnfExpr::Return(Operand::Local(closure_local))),
                })
            }

            ErasedExpr::App { mult, func, arg } => match &**func {
                ErasedExpr::External(r) => {
                    let r = *r;
                    let (arg_op, wrap_arg) = self.anf_operand(arg, alloc)?;
                    let res_local = alloc.fresh();
                    let fn_id = self.intern_external_fn(r);
                    let leaf = AnfExpr::Let {
                        local: res_local,
                        rhs: Rhs::CallExternal {
                            term_ref: r,
                            fn_id,
                            args: vec![arg_op],
                        },
                        body: Box::new(AnfExpr::Return(Operand::Local(res_local))),
                    };
                    Ok(wrap_arg(leaf))
                }
                ErasedExpr::App {
                    func: inner_fn,
                    arg: first_arg,
                    ..
                } if matches!(**inner_fn, ErasedExpr::External(_)) => {
                    let ErasedExpr::External(r) = **inner_fn else {
                        unreachable!()
                    };
                    let (arg1_op, wrap_arg1) = self.anf_operand(first_arg, alloc)?;
                    let (arg2_op, wrap_arg2) = self.anf_operand(arg, alloc)?;
                    let res_local = alloc.fresh();
                    let fn_id = self.intern_external_fn(r);
                    let leaf = AnfExpr::Let {
                        local: res_local,
                        rhs: Rhs::CallExternal {
                            term_ref: r,
                            fn_id,
                            args: vec![arg1_op, arg2_op],
                        },
                        body: Box::new(AnfExpr::Return(Operand::Local(res_local))),
                    };
                    Ok(wrap_arg1(wrap_arg2(leaf)))
                }
                _ => {
                    let (fn_op, wrap_fn) = self.anf_operand(func, alloc)?;
                    let (arg_op, wrap_arg) = self.anf_operand(arg, alloc)?;
                    let res_local = alloc.fresh();
                    let leaf = AnfExpr::Let {
                        local: res_local,
                        rhs: Rhs::CallClosure {
                            callee: fn_op,
                            arg: arg_op,
                            mult: *mult,
                        },
                        body: Box::new(AnfExpr::Return(Operand::Local(res_local))),
                    };
                    Ok(wrap_fn(wrap_arg(leaf)))
                }
            },

            ErasedExpr::BoolElim {
                scrutinee,
                on_false,
                on_true,
            } => {
                let (scrut_op, wrap_scrut) = self.anf_operand(scrutinee, alloc)?;
                let false_anf = self.anf_expr(on_false, alloc)?;
                let true_anf = self.anf_expr(on_true, alloc)?;
                let res_local = alloc.fresh();

                let leaf = AnfExpr::Let {
                    local: res_local,
                    rhs: Rhs::BoolElim {
                        scrutinee: scrut_op,
                        on_false: Box::new(false_anf),
                        on_true: Box::new(true_anf),
                    },
                    body: Box::new(AnfExpr::Return(Operand::Local(res_local))),
                };
                Ok(wrap_scrut(leaf))
            }

            ErasedExpr::NatElim {
                scrutinee,
                on_zero,
                on_succ,
            } => {
                let (scrut_op, wrap_scrut) = self.anf_operand(scrutinee, alloc)?;
                let zero_anf = self.anf_expr(on_zero, alloc)?;
                let succ_anf = self.anf_expr(on_succ, alloc)?;
                let res_local = alloc.fresh();

                let leaf = AnfExpr::Let {
                    local: res_local,
                    rhs: Rhs::NatElim {
                        scrutinee: scrut_op,
                        on_zero: Box::new(zero_anf),
                        on_succ: Box::new(succ_anf),
                    },
                    body: Box::new(AnfExpr::Return(Operand::Local(res_local))),
                };
                Ok(wrap_scrut(leaf))
            }
            ErasedExpr::Pair(fst, snd) => {
                let (fst_op, wrap_fst) = self.anf_operand(fst, alloc)?;
                let (snd_op, wrap_snd) = self.anf_operand(snd, alloc)?;
                let out = alloc.fresh();
                let leaf = AnfExpr::Let {
                    local: out,
                    rhs: Rhs::MakePair(fst_op, snd_op),
                    body: Box::new(AnfExpr::Return(Operand::Local(out))),
                };
                Ok(wrap_fst(wrap_snd(leaf)))
            }
            ErasedExpr::SigmaElim {
                scrutinee,
                x_slot,
                y_slot,
                body,
            } => {
                let (scrut_op, wrap_scrut) = self.anf_operand(scrutinee, alloc)?;
                let mut body_anf = self.anf_expr(body, alloc)?;
                if let EnvSlot::Live(y_local) = y_slot {
                    body_anf = AnfExpr::Let {
                        local: *y_local,
                        rhs: Rhs::ProjSnd(scrut_op.clone()),
                        body: Box::new(body_anf),
                    };
                }
                if let EnvSlot::Live(x_local) = x_slot {
                    body_anf = AnfExpr::Let {
                        local: *x_local,
                        rhs: Rhs::ProjFst(scrut_op),
                        body: Box::new(body_anf),
                    };
                }
                Ok(wrap_scrut(body_anf))
            }
            ErasedExpr::UnitElim { scrutinee, body } => {
                let (_scrut_op, wrap_scrut) = self.anf_operand(scrutinee, alloc)?;
                let body_anf = self.anf_expr(body, alloc)?;
                Ok(wrap_scrut(body_anf))
            }
            ErasedExpr::EmptyElim { scrutinee } => {
                let out = alloc.fresh();
                let leaf = AnfExpr::Let {
                    local: out,
                    rhs: Rhs::Unreachable,
                    body: Box::new(AnfExpr::Return(Operand::Local(out))),
                };
                if let Some(scrut) = scrutinee {
                    let (_scrut_op, wrap_scrut) = self.anf_operand(scrut, alloc)?;
                    Ok(wrap_scrut(leaf))
                } else {
                    Ok(leaf)
                }
            }
            ErasedExpr::Ctor { tag, fields } => {
                let mut field_ops = Vec::with_capacity(fields.len());
                let mut wrappers: Vec<Box<dyn FnOnce(AnfExpr) -> AnfExpr>> =
                    Vec::with_capacity(fields.len());
                for f in fields {
                    let (op, wrap) = self.anf_operand(f, alloc)?;
                    field_ops.push(op);
                    wrappers.push(wrap);
                }
                let out = alloc.fresh();
                let mut node = AnfExpr::Let {
                    local: out,
                    rhs: Rhs::MakeCtor {
                        tag: *tag,
                        fields: field_ops,
                    },
                    body: Box::new(AnfExpr::Return(Operand::Local(out))),
                };
                for w in wrappers.into_iter().rev() {
                    node = w(node);
                }
                Ok(node)
            }
            ErasedExpr::IndElim {
                scrutinee,
                branches,
                branch_arities,
            } => {
                if branches.is_empty() {
                    let out = alloc.fresh();
                    let (_scr_op, wrap_scr) = self.anf_operand(scrutinee, alloc)?;
                    return Ok(wrap_scr(AnfExpr::Let {
                        local: out,
                        rhs: Rhs::Unreachable,
                        body: Box::new(AnfExpr::Return(Operand::Local(out))),
                    }));
                }

                let (scr_op, wrap_scr) = self.anf_operand(scrutinee, alloc)?;
                let tag_local = alloc.fresh();
                let res_local = alloc.fresh();

                let mut branch_anfs = Vec::with_capacity(branches.len());
                for (br, &arity) in branches.iter().zip(branch_arities.iter()) {
                    let br_anf = self.anf_expr(br, alloc)?;
                    if arity == 0 {
                        branch_anfs.push(br_anf);
                    } else {
                        let fn_local = alloc.fresh();
                        let mut steps: Vec<(LocalId, Rhs)> = Vec::new();
                        let mut acc_callee = fn_local;
                        for f_idx in 0..arity {
                            let f_loc = alloc.fresh();
                            steps.push((
                                f_loc,
                                Rhs::CtorField {
                                    scrutinee: scr_op.clone(),
                                    field_idx: f_idx as u32,
                                },
                            ));
                            let next_callee = alloc.fresh();
                            steps.push((
                                next_callee,
                                Rhs::CallClosure {
                                    callee: Operand::Local(acc_callee),
                                    arg: Operand::Local(f_loc),
                                    mult: Multiplicity::Omega,
                                },
                            ));
                            acc_callee = next_callee;
                        }

                        let mut applied = AnfExpr::Return(Operand::Local(acc_callee));
                        for (loc, rhs) in steps.into_iter().rev() {
                            applied = AnfExpr::Let {
                                local: loc,
                                rhs,
                                body: Box::new(applied),
                            };
                        }

                        fn bind_anf_result(
                            expr: AnfExpr,
                            target: LocalId,
                            cont: AnfExpr,
                        ) -> AnfExpr {
                            match expr {
                                AnfExpr::Return(op) => AnfExpr::Let {
                                    local: target,
                                    rhs: Rhs::Atom(op),
                                    body: Box::new(cont),
                                },
                                AnfExpr::Let { local, rhs, body } => AnfExpr::Let {
                                    local,
                                    rhs,
                                    body: Box::new(bind_anf_result(*body, target, cont)),
                                },
                            }
                        }

                        branch_anfs.push(bind_anf_result(br_anf, fn_local, applied));
                    }
                }

                let switch = AnfExpr::Let {
                    local: tag_local,
                    rhs: Rhs::CtorTag(scr_op),
                    body: Box::new(AnfExpr::Let {
                        local: res_local,
                        rhs: Rhs::SwitchTag {
                            tag: Operand::Local(tag_local),
                            branches: branch_anfs,
                        },
                        body: Box::new(AnfExpr::Return(Operand::Local(res_local))),
                    }),
                };
                Ok(wrap_scr(switch))
            }
            ErasedExpr::Fix {
                fn_id,
                free_captures,
            } => {
                let closure_local = alloc.fresh();
                let res_local = alloc.fresh();
                let caps_ops: Vec<Operand> = free_captures
                    .iter()
                    .map(|&cap_local| Operand::Local(cap_local))
                    .collect();
                Ok(AnfExpr::Let {
                    local: closure_local,
                    rhs: Rhs::MakeClosure {
                        fn_id: *fn_id,
                        mult: Multiplicity::Omega,
                        captures: caps_ops,
                    },
                    body: Box::new(AnfExpr::Let {
                        local: res_local,
                        rhs: Rhs::CallClosure {
                            callee: Operand::Local(closure_local),
                            arg: Operand::Imm(Imm::Unit),
                            mult: Multiplicity::Omega,
                        },
                        body: Box::new(AnfExpr::Return(Operand::Local(res_local))),
                    }),
                })
            }
        }
    }

    fn anf_operand(
        &mut self,
        expr: &ErasedExpr,
        alloc: &mut LocalAlloc,
    ) -> Result<(Operand, Box<dyn FnOnce(AnfExpr) -> AnfExpr>), KernelError> {
        match expr {
            ErasedExpr::Unit => Ok((Operand::Imm(Imm::Unit), Box::new(|b| b))),
            ErasedExpr::Bool(b) => Ok((Operand::Imm(Imm::Bool(*b)), Box::new(|b| b))),
            ErasedExpr::NatZero => Ok((Operand::Imm(Imm::NatZero), Box::new(|b| b))),
            ErasedExpr::StringLit(s) => {
                Ok((Operand::Imm(Imm::StringLit(s.clone())), Box::new(|b| b)))
            }
            ErasedExpr::Prim(v) => Ok((Operand::Imm(Imm::Prim(v.clone())), Box::new(|b| b))),
            ErasedExpr::Local(id) => Ok((Operand::Local(*id), Box::new(|b| b))),
            complex => {
                let anf = self.anf_expr(complex, alloc)?;
                let tmp = alloc.fresh();
                let op = Operand::Local(tmp);
                Ok((
                    op,
                    Box::new(move |cont| {
                        fn splice_anf(expr: AnfExpr, tmp: LocalId, cont: AnfExpr) -> AnfExpr {
                            match expr {
                                AnfExpr::Return(ret_op) => AnfExpr::Let {
                                    local: tmp,
                                    rhs: Rhs::Atom(ret_op),
                                    body: Box::new(cont),
                                },
                                AnfExpr::Let { local, rhs, body } => match *body {
                                    AnfExpr::Return(Operand::Local(x)) if x == local => {
                                        AnfExpr::Let {
                                            local: tmp,
                                            rhs,
                                            body: Box::new(cont),
                                        }
                                    }
                                    other => AnfExpr::Let {
                                        local,
                                        rhs,
                                        body: Box::new(splice_anf(other, tmp, cont)),
                                    },
                                },
                            }
                        }
                        splice_anf(anf, tmp, cont)
                    }),
                ))
            }
        }
    }
}

fn collect_used_locals(expr: &ErasedExpr, out: &mut HashSet<LocalId>) {
    match expr {
        ErasedExpr::Local(id) => {
            out.insert(*id);
        }
        ErasedExpr::NatSucc(p) => collect_used_locals(p, out),
        ErasedExpr::PrimOp { args, .. } => {
            for a in args {
                collect_used_locals(a, out);
            }
        }
        ErasedExpr::Lambda {
            body,
            free_captures,
            ..
        } => {
            for c in free_captures {
                out.insert(*c);
            }
            collect_used_locals(body, out);
        }
        ErasedExpr::App { func, arg, .. } => {
            collect_used_locals(func, out);
            collect_used_locals(arg, out);
        }
        ErasedExpr::BoolElim {
            scrutinee,
            on_false,
            on_true,
        } => {
            collect_used_locals(scrutinee, out);
            collect_used_locals(on_false, out);
            collect_used_locals(on_true, out);
        }
        ErasedExpr::NatElim {
            scrutinee,
            on_zero,
            on_succ,
        } => {
            collect_used_locals(scrutinee, out);
            collect_used_locals(on_zero, out);
            collect_used_locals(on_succ, out);
        }
        ErasedExpr::Pair(fst, snd) => {
            collect_used_locals(fst, out);
            collect_used_locals(snd, out);
        }
        ErasedExpr::SigmaElim {
            scrutinee,
            x_slot,
            y_slot,
            body,
        } => {
            collect_used_locals(scrutinee, out);
            let mut inner = HashSet::new();
            collect_used_locals(body, &mut inner);
            if let EnvSlot::Live(x) = x_slot {
                inner.remove(x);
            }
            if let EnvSlot::Live(y) = y_slot {
                inner.remove(y);
            }
            out.extend(inner);
        }
        ErasedExpr::UnitElim { scrutinee, body } => {
            collect_used_locals(scrutinee, out);
            collect_used_locals(body, out);
        }
        ErasedExpr::EmptyElim { scrutinee } => {
            if let Some(s) = scrutinee {
                collect_used_locals(s, out);
            }
        }
        ErasedExpr::Ctor { fields, .. } => {
            for f in fields {
                collect_used_locals(f, out);
            }
        }
        ErasedExpr::IndElim {
            scrutinee,
            branches,
            ..
        } => {
            collect_used_locals(scrutinee, out);
            for b in branches {
                collect_used_locals(b, out);
            }
        }

        ErasedExpr::Fix { free_captures, .. } => {
            for c in free_captures {
                out.insert(*c);
            }
        }
        ErasedExpr::Unit
        | ErasedExpr::Bool(_)
        | ErasedExpr::NatZero
        | ErasedExpr::StringLit(_)
        | ErasedExpr::Prim(_)
        | ErasedExpr::External(_) => {}
    }
}

fn remap_locals(expr: ErasedExpr, map: &HashMap<LocalId, LocalId>) -> ErasedExpr {
    if map.is_empty() {
        return expr;
    }
    match expr {
        ErasedExpr::Local(id) => ErasedExpr::Local(*map.get(&id).unwrap_or(&id)),
        ErasedExpr::NatSucc(p) => ErasedExpr::NatSucc(Box::new(remap_locals(*p, map))),
        ErasedExpr::PrimOp { op, args } => ErasedExpr::PrimOp {
            op,
            args: args.into_iter().map(|a| remap_locals(a, map)).collect(),
        },
        ErasedExpr::Lambda {
            fn_id,
            mult,
            param,
            body,
            free_captures,
        } => ErasedExpr::Lambda {
            fn_id,
            mult,
            param: *map.get(&param).unwrap_or(&param),
            body: Box::new(remap_locals(*body, map)),
            free_captures: free_captures
                .into_iter()
                .map(|c| *map.get(&c).unwrap_or(&c))
                .collect(),
        },
        ErasedExpr::App { mult, func, arg } => ErasedExpr::App {
            mult,
            func: Box::new(remap_locals(*func, map)),
            arg: Box::new(remap_locals(*arg, map)),
        },
        ErasedExpr::BoolElim {
            scrutinee,
            on_false,
            on_true,
        } => ErasedExpr::BoolElim {
            scrutinee: Box::new(remap_locals(*scrutinee, map)),
            on_false: Box::new(remap_locals(*on_false, map)),
            on_true: Box::new(remap_locals(*on_true, map)),
        },
        ErasedExpr::NatElim {
            scrutinee,
            on_zero,
            on_succ,
        } => ErasedExpr::NatElim {
            scrutinee: Box::new(remap_locals(*scrutinee, map)),
            on_zero: Box::new(remap_locals(*on_zero, map)),
            on_succ: Box::new(remap_locals(*on_succ, map)),
        },
        ErasedExpr::Pair(fst, snd) => ErasedExpr::Pair(
            Box::new(remap_locals(*fst, map)),
            Box::new(remap_locals(*snd, map)),
        ),
        ErasedExpr::SigmaElim {
            scrutinee,
            x_slot,
            y_slot,
            body,
        } => {
            let new_x = match x_slot {
                EnvSlot::Live(id) => EnvSlot::Live(*map.get(&id).unwrap_or(&id)),
                EnvSlot::Erased => EnvSlot::Erased,
            };
            let new_y = match y_slot {
                EnvSlot::Live(id) => EnvSlot::Live(*map.get(&id).unwrap_or(&id)),
                EnvSlot::Erased => EnvSlot::Erased,
            };
            ErasedExpr::SigmaElim {
                scrutinee: Box::new(remap_locals(*scrutinee, map)),
                x_slot: new_x,
                y_slot: new_y,
                body: Box::new(remap_locals(*body, map)),
            }
        }
        ErasedExpr::UnitElim { scrutinee, body } => ErasedExpr::UnitElim {
            scrutinee: Box::new(remap_locals(*scrutinee, map)),
            body: Box::new(remap_locals(*body, map)),
        },
        ErasedExpr::EmptyElim { scrutinee } => ErasedExpr::EmptyElim {
            scrutinee: scrutinee.map(|s| Box::new(remap_locals(*s, map))),
        },
        ErasedExpr::Ctor { tag, fields } => ErasedExpr::Ctor {
            tag,
            fields: fields.into_iter().map(|f| remap_locals(f, map)).collect(),
        },
        ErasedExpr::IndElim {
            scrutinee,
            branches,
            branch_arities,
        } => ErasedExpr::IndElim {
            scrutinee: Box::new(remap_locals(*scrutinee, map)),
            branches: branches.into_iter().map(|b| remap_locals(b, map)).collect(),
            branch_arities,
        },

        ErasedExpr::Fix {
            fn_id,
            free_captures,
        } => ErasedExpr::Fix {
            fn_id,
            free_captures: free_captures
                .into_iter()
                .map(|c| *map.get(&c).unwrap_or(&c))
                .collect(),
        },
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cas::Cid32;
    use crate::kernel::{Context, infer};

    #[test]
    fn test_distinct_lambdas_with_same_captures_get_distinct_fn_ids() {
        let lam_true = Term::Lam {
            mult: Multiplicity::Omega,
            domain: Box::new(Term::BoolTy),
            body: Box::new(Term::BoolTrue),
        };
        let lam_false = Term::Lam {
            mult: Multiplicity::Omega,
            domain: Box::new(Term::BoolTy),
            body: Box::new(Term::BoolFalse),
        };

        let inner_app_false = Term::App {
            mult: Multiplicity::Omega,
            func: Box::new(lam_false),
            arg: Box::new(Term::Var(0)),
        };
        let inner_app_true = Term::App {
            mult: Multiplicity::Omega,
            func: Box::new(lam_true),
            arg: Box::new(inner_app_false),
        };
        let outer_lam = Term::Lam {
            mult: Multiplicity::Omega,
            domain: Box::new(Term::BoolTy),
            body: Box::new(inner_app_true),
        };
        let full_term = Term::App {
            mult: Multiplicity::Omega,
            func: Box::new(outer_lam),
            arg: Box::new(Term::BoolTrue),
        };

        let mut ctx = Context::new();
        assert_eq!(
            infer(&mut ctx, &full_term, Multiplicity::Omega).unwrap(),
            Term::BoolTy
        );

        let mut builder = IrBuilder::new();
        let ir = builder.lower_term(&full_term).unwrap();
        let ids: HashSet<FnId> = ir.functions.iter().map(|f| f.id).collect();
        assert_eq!(ids.len(), ir.functions.len());
        assert!(ir.functions.len() >= 2);
    }

    #[test]
    fn test_external_app_uses_registered_sequential_fn_id() {
        let ext_ref = TermRef(Cid32([0xFF; 32]));
        let app_ext = Term::App {
            mult: Multiplicity::Omega,
            func: Box::new(Term::External(ext_ref)),
            arg: Box::new(Term::BoolTrue),
        };

        let mut builder = IrBuilder::new();
        let ir = builder.lower_term(&app_ext).unwrap();
        assert_eq!(ir.external_functions.len(), 1);
        assert_eq!(ir.external_functions[0].fn_id, FnId(0));
        assert_eq!(ir.external_functions[0].term_ref, ext_ref);
    }
}
