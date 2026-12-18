use std::collections::HashSet;

use crate::cas::{CasError, CasStore, InductiveBlock};
use crate::nbe::{EnvId, NbeMachine, Neutral};
use crate::term::{BuiltinOp, IndRef, Multiplicity, PrimKind, Term, TermRef};

/// Maximum reduction steps allowed per NbE normalization query inside the TCB.
pub const MAX_EVAL_STEPS: usize = 100_000;
/// Maximum transitive lookup depth for `Term::External` references to prevent stack/cycle DoS.
pub const MAX_EXTERNAL_DEPTH: usize = 128;

/// Errors raised by the Trusted Computing Base (TCB) type checker and evaluator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KernelError {
    UnboundVariable(u32),
    TypeMismatch,
    ExpectedPi,
    ExpectedUniverse,
    MultiplicityMismatch {
        expected: Multiplicity,
        actual: Multiplicity,
    },
    LinearityViolation,
    StepLimitExceeded,
    ExternalLookupFailed(String),
    ExternalCycleDetected,
    NonStrictlyPositiveInductive,
    UniverseInconsistency,
    InvalidInductiveIndex,
    NonTotalInErasedContext,
}

impl From<CasError> for KernelError {
    fn from(err: CasError) -> Self {
        KernelError::ExternalLookupFailed(format!("{err:?}"))
    }
}

/// QTT semiring multiplication (`0 * _ = 0`, `1 * m = m`, `ω * ω = ω`).
pub fn mult_scale(a: Multiplicity, b: Multiplicity) -> Multiplicity {
    match (a, b) {
        (Multiplicity::Zero, _) | (_, Multiplicity::Zero) => Multiplicity::Zero,
        (Multiplicity::One, m) | (m, Multiplicity::One) => m,
        (Multiplicity::Omega, Multiplicity::Omega) => Multiplicity::Omega,
    }
}

#[derive(Debug, Clone)]
pub struct Binding {
    pub ty: Term,
    pub mult: Multiplicity,

    pub used: u32,
}

/// Typing context indexed in reverse (top of stack = De Bruijn index `0`),
/// tracking linear resource consumption and logical contradiction (`EmptyElim`) per branch.
#[derive(Debug, Clone, Default)]
pub struct Context {
    bindings: Vec<Binding>,
    /// True once the current branch has eliminated `EmptyTy` under non-zero multiplicity.
    pub impossible: bool,
}

impl Context {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, ty: Term, mult: Multiplicity) {
        self.bindings.push(Binding { ty, mult, used: 0 });
    }

    pub fn pop(&mut self) -> Result<Binding, KernelError> {
        self.bindings.pop().ok_or(KernelError::TypeMismatch)
    }

    pub fn len(&self) -> usize {
        self.bindings.len()
    }

    pub fn get(&self, db_idx: u32) -> Result<&Binding, KernelError> {
        let len = self.bindings.len();
        let idx = db_idx as usize;
        if idx >= len {
            return Err(KernelError::UnboundVariable(db_idx));
        }
        Ok(&self.bindings[len - 1 - idx])
    }

    fn get_mut(&mut self, db_idx: u32) -> Result<&mut Binding, KernelError> {
        let len = self.bindings.len();
        let idx = db_idx as usize;
        if idx >= len {
            return Err(KernelError::UnboundVariable(db_idx));
        }
        Ok(&mut self.bindings[len - 1 - idx])
    }

    /// Records a variable occurrence under required multiplicity `req_mult`,
    /// enforcing QTT erasure (`Zero`) and exact linear usage (`One`).
    pub fn use_var(&mut self, db_idx: u32, req_mult: Multiplicity) -> Result<(), KernelError> {
        if matches!(req_mult, Multiplicity::Zero) {
            return Ok(());
        }

        let binding_mult = self.get(db_idx)?.mult;
        if matches!(binding_mult, Multiplicity::Zero) {
            return Err(KernelError::LinearityViolation);
        }
        if matches!(binding_mult, Multiplicity::One) && matches!(req_mult, Multiplicity::Omega) {
            return Err(KernelError::LinearityViolation);
        }

        let b = self.get_mut(db_idx)?;
        b.used = b.used.saturating_add(1);
        if matches!(binding_mult, Multiplicity::One) && b.used > 1 {
            return Err(KernelError::LinearityViolation);
        }

        Ok(())
    }

    pub fn check_top_linearity(&self, binding: &Binding) -> Result<(), KernelError> {
        if self.impossible {
            return Ok(());
        }
        match binding.mult {
            Multiplicity::One if binding.used != 1 => Err(KernelError::LinearityViolation),
            _ => Ok(()),
        }
    }

    /// Ensures both branches of a binary elimination consume identical sets of `One` variables,
    /// propagating `impossible` only when both branches are unreachable.
    pub fn reconcile_linear_branches(
        &mut self,
        branch_a: &Context,
        branch_b: &Context,
    ) -> Result<(), KernelError> {
        if self.bindings.len() != branch_a.bindings.len()
            || self.bindings.len() != branch_b.bindings.len()
        {
            return Err(KernelError::TypeMismatch);
        }

        if branch_a.impossible && branch_b.impossible {
            self.impossible = true;
            return Ok(());
        }

        if branch_a.impossible {
            for (dst, src) in self.bindings.iter_mut().zip(branch_b.bindings.iter()) {
                dst.used = src.used;
            }
            self.impossible = false;
            return Ok(());
        }

        if branch_b.impossible {
            for (dst, src) in self.bindings.iter_mut().zip(branch_a.bindings.iter()) {
                dst.used = src.used;
            }
            self.impossible = false;
            return Ok(());
        }

        for i in 0..self.bindings.len() {
            let m = self.bindings[i].mult;
            let ua = branch_a.bindings[i].used;
            let ub = branch_b.bindings[i].used;
            if matches!(m, Multiplicity::One) {
                if ua != ub || ua > 1 {
                    return Err(KernelError::LinearityViolation);
                }
                self.bindings[i].used = ua;
            } else {
                self.bindings[i].used = self.bindings[i].used.max(ua.max(ub));
            }
        }

        Ok(())
    }

    /// N-ary linearity reconciliation across constructor branches of `IndElim`.
    pub fn reconcile_linear_branches_nary(
        &mut self,
        branches: &[Context],
    ) -> Result<(), KernelError> {
        let mut first_realizable: Option<&Context> = None;
        for b in branches {
            if b.bindings.len() != self.bindings.len() {
                return Err(KernelError::TypeMismatch);
            }
            if b.impossible {
                continue;
            }
            match first_realizable {
                None => first_realizable = Some(b),
                Some(ref_ctx) => {
                    for i in 0..self.bindings.len() {
                        let m = self.bindings[i].mult;
                        let u_ref = ref_ctx.bindings[i].used;
                        let u_cur = b.bindings[i].used;
                        if matches!(m, Multiplicity::One) && (u_ref != u_cur || u_cur > 1) {
                            return Err(KernelError::LinearityViolation);
                        }
                    }
                }
            }
        }

        let Some(winner) = first_realizable else {
            self.impossible = true;
            return Ok(());
        };

        self.impossible = false;
        for i in 0..self.bindings.len() {
            let m = self.bindings[i].mult;
            if matches!(m, Multiplicity::One) {
                self.bindings[i].used = winner.bindings[i].used;
            } else {
                let max_u = branches
                    .iter()
                    .filter(|b| !b.impossible)
                    .map(|b| b.bindings[i].used)
                    .max()
                    .unwrap_or(self.bindings[i].used);
                self.bindings[i].used = self.bindings[i].used.max(max_u);
            }
        }

        Ok(())
    }

    /// Prevents unrestricted (`Omega`) functions or recursive steps from capturing
    /// outer linear (`One`) bindings.
    pub fn enforce_no_linear_capture_above(
        &self,
        before_used: &[u32],
        fn_mult: Multiplicity,
        req_mult: Multiplicity,
    ) -> Result<(), KernelError> {
        if matches!(req_mult, Multiplicity::Zero) || self.impossible {
            return Ok(());
        }
        if matches!(fn_mult, Multiplicity::Omega) || matches!(req_mult, Multiplicity::Omega) {
            for (b, &prev) in self.bindings.iter().zip(before_used.iter()) {
                if matches!(b.mult, Multiplicity::One) && b.used > prev {
                    return Err(KernelError::LinearityViolation);
                }
            }
        }
        Ok(())
    }
}

/// Returns `true` if a value of type `ty` can transitively contain a linear buffer
/// (`PrimKind::Bytes` or `PrimKind::MutArray`), which must never be shared under `Omega`.
fn holds_linear_buffer(
    ctx_len: usize,
    ty: &Term,
    cas: Option<&CasStore>,
) -> Result<bool, KernelError> {
    let mut stack = vec![(ty.clone(), ctx_len)];
    let mut seen_inductives: HashSet<[u8; 32]> = HashSet::new();
    while let Some((t, depth)) = stack.pop() {
        match normalize_in_ctx_with_cas(depth, &t, MAX_EVAL_STEPS, cas)? {
            Term::PrimTy(PrimKind::Bytes | PrimKind::MutArray) => return Ok(true),
            Term::Sigma {
                mult,
                fst_ty,
                snd_ty,
            } => {
                if !matches!(mult, Multiplicity::Zero) {
                    stack.push((*fst_ty, depth));
                }
                stack.push((*snd_ty, depth + 1));
            }
            Term::IndTy { decl, params, .. } => {
                stack.extend(params.into_iter().map(|p| (p, depth)));
                if let (IndRef::External(r), Some(store)) = (decl, cas) {
                    if seen_inductives.insert(r.0.0) {
                        for ind in store.get_inductive_block(r.0)?.decls {
                            for ctor in &ind.ctors {
                                for (i, field) in ctor.fields.iter().enumerate() {
                                    if !matches!(field.mult, Multiplicity::Zero) {
                                        stack.push((
                                            replace_local_ind_refs(&field.ty, 0, r),
                                            ind.num_params as usize + i,
                                        ));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            Term::BoolElim {
                on_false, on_true, ..
            } => {
                stack.push((*on_false, depth));
                stack.push((*on_true, depth));
            }
            Term::NatElim {
                on_zero, on_succ, ..
            } => {
                stack.push((*on_zero, depth));
                stack.push((*on_succ, depth));
            }
            Term::IndElim { branches, .. } => {
                for br in branches {
                    stack.push((br, depth));
                }
            }
            Term::EqElim { on_refl, .. } => {
                stack.push((*on_refl, depth));
            }
            Term::SigmaElim { body, .. } => {
                stack.push((*body, depth + 2));
            }
            Term::UnitElim { body, .. } => {
                stack.push((*body, depth));
            }
            Term::Lam { body, .. } => {
                stack.push((*body, depth + 1));
            }
            _ => {}
        }
    }
    Ok(false)
}

fn reject_shared_buffer(
    ctx_len: usize,
    mult: Multiplicity,
    ty: &Term,
    cas: Option<&CasStore>,
) -> Result<(), KernelError> {
    if matches!(mult, Multiplicity::Omega) && holds_linear_buffer(ctx_len, ty, cas)? {
        return Err(KernelError::LinearityViolation);
    }
    Ok(())
}

fn term_has_fix(term: &Term, cas: Option<&CasStore>) -> Result<bool, KernelError> {
    let mut vis = HashSet::new();
    external_term_contains_fix(term, cas, &mut vis)
}

#[allow(dead_code)]
fn contains_fix(term: &Term) -> bool {
    let mut stack = vec![term];
    while let Some(t) = stack.pop() {
        match t {
            Term::Fix { .. } => return true,
            Term::Var(_)
            | Term::Universe(_)
            | Term::BoolTy
            | Term::BoolFalse
            | Term::BoolTrue
            | Term::NatTy
            | Term::NatZero
            | Term::WorldTy
            | Term::External(_)
            | Term::UnitTy
            | Term::UnitVal
            | Term::EmptyTy
            | Term::StringTy
            | Term::StringLit(_)
            | Term::PrimTy(_)
            | Term::PrimLit(_) => {}
            Term::Pi {
                domain, codomain, ..
            } => {
                stack.push(domain);
                stack.push(codomain);
            }
            Term::Lam { domain, body, .. } => {
                stack.push(domain);
                stack.push(body);
            }
            Term::App { func, arg, .. } => {
                stack.push(func);
                stack.push(arg);
            }
            Term::NatSucc(p) => stack.push(p),
            Term::BoolElim {
                motive,
                on_false,
                on_true,
                scrutinee,
            } => {
                stack.push(motive);
                stack.push(on_false);
                stack.push(on_true);
                stack.push(scrutinee);
            }
            Term::NatElim {
                motive,
                on_zero,
                on_succ,
                scrutinee,
            } => {
                stack.push(motive);
                stack.push(on_zero);
                stack.push(on_succ);
                stack.push(scrutinee);
            }
            Term::EqTy { ty, lhs, rhs } => {
                stack.push(ty);
                stack.push(lhs);
                stack.push(rhs);
            }
            Term::Refl { ty, term } => {
                stack.push(ty);
                stack.push(term);
            }
            Term::EqElim {
                motive,
                on_refl,
                lhs,
                rhs,
                proof,
            } => {
                stack.push(motive);
                stack.push(on_refl);
                stack.push(lhs);
                stack.push(rhs);
                stack.push(proof);
            }
            Term::Sigma { fst_ty, snd_ty, .. } => {
                stack.push(fst_ty);
                stack.push(snd_ty);
            }
            Term::Pair { ty, fst, snd, .. } => {
                stack.push(ty);
                stack.push(fst);
                stack.push(snd);
            }
            Term::SigmaElim {
                motive,
                body,
                scrutinee,
            }
            | Term::UnitElim {
                motive,
                body,
                scrutinee,
            } => {
                stack.push(motive);
                stack.push(body);
                stack.push(scrutinee);
            }
            Term::EmptyElim {
                motive, scrutinee, ..
            } => {
                stack.push(motive);
                stack.push(scrutinee);
            }
            Term::IndTy {
                params, indices, ..
            } => {
                stack.extend(params);
                stack.extend(indices);
            }
            Term::Ctor { params, args, .. } => {
                stack.extend(params);
                for (_, a) in args {
                    stack.push(a);
                }
            }
            Term::IndElim {
                params,
                motive,
                branches,
                scrutinee,
                ..
            } => {
                stack.extend(params);
                stack.push(motive);
                stack.extend(branches);
                stack.push(scrutinee);
            }
            Term::PrimOp {
                type_args, args, ..
            } => {
                stack.extend(type_args);
                stack.extend(args);
            }
        }
    }
    false
}

fn external_term_contains_fix(
    term: &Term,
    cas: Option<&CasStore>,
    visited: &mut HashSet<[u8; 32]>,
) -> Result<bool, KernelError> {
    let mut stack = vec![term.clone()];
    while let Some(t) = stack.pop() {
        match t {
            Term::Fix { .. } => return Ok(true),
            Term::External(r) => {
                if let Some(store) = cas {
                    if visited.insert(r.0.0) {
                        let ext_node: Term = store.get_node(r.0)?;
                        stack.push(ext_node);
                    }
                }
            }
            Term::Var(_)
            | Term::Universe(_)
            | Term::BoolTy
            | Term::BoolFalse
            | Term::BoolTrue
            | Term::NatTy
            | Term::NatZero
            | Term::WorldTy
            | Term::UnitTy
            | Term::UnitVal
            | Term::EmptyTy
            | Term::StringTy
            | Term::StringLit(_)
            | Term::PrimTy(_)
            | Term::PrimLit(_) => {}
            Term::Pi {
                domain, codomain, ..
            } => {
                stack.push(*domain);
                stack.push(*codomain);
            }
            Term::Lam { domain, body, .. } => {
                stack.push(*domain);
                stack.push(*body);
            }
            Term::App { func, arg, .. } => {
                stack.push(*func);
                stack.push(*arg);
            }
            Term::NatSucc(p) => stack.push(*p),
            Term::BoolElim {
                motive,
                on_false,
                on_true,
                scrutinee,
            } => {
                stack.push(*motive);
                stack.push(*on_false);
                stack.push(*on_true);
                stack.push(*scrutinee);
            }
            Term::NatElim {
                motive,
                on_zero,
                on_succ,
                scrutinee,
            } => {
                stack.push(*motive);
                stack.push(*on_zero);
                stack.push(*on_succ);
                stack.push(*scrutinee);
            }
            Term::EqTy { ty, lhs, rhs } => {
                stack.push(*ty);
                stack.push(*lhs);
                stack.push(*rhs);
            }
            Term::Refl { ty, term } => {
                stack.push(*ty);
                stack.push(*term);
            }
            Term::EqElim {
                motive,
                on_refl,
                lhs,
                rhs,
                proof,
            } => {
                stack.push(*motive);
                stack.push(*on_refl);
                stack.push(*lhs);
                stack.push(*rhs);
                stack.push(*proof);
            }
            Term::Sigma { fst_ty, snd_ty, .. } => {
                stack.push(*fst_ty);
                stack.push(*snd_ty);
            }
            Term::Pair { ty, fst, snd, .. } => {
                stack.push(*ty);
                stack.push(*fst);
                stack.push(*snd);
            }
            Term::SigmaElim {
                motive,
                body,
                scrutinee,
            }
            | Term::UnitElim {
                motive,
                body,
                scrutinee,
            } => {
                stack.push(*motive);
                stack.push(*body);
                stack.push(*scrutinee);
            }
            Term::EmptyElim {
                motive, scrutinee, ..
            } => {
                stack.push(*motive);
                stack.push(*scrutinee);
            }
            Term::IndTy {
                params, indices, ..
            } => {
                stack.extend(params);
                stack.extend(indices);
            }
            Term::Ctor { params, args, .. } => {
                stack.extend(params);
                for (_, a) in args {
                    stack.push(a);
                }
            }
            Term::IndElim {
                params,
                motive,
                branches,
                scrutinee,
                ..
            } => {
                stack.extend(params);
                stack.push(*motive);
                stack.extend(branches);
                stack.push(*scrutinee);
            }
            Term::PrimOp {
                type_args, args, ..
            } => {
                stack.extend(type_args);
                stack.extend(args);
            }
        }
    }
    Ok(false)
}

fn occurs_universe(term: &Term) -> bool {
    let mut stack = vec![term];
    while let Some(t) = stack.pop() {
        match t {
            Term::Universe(_) => return true,
            Term::Var(_)
            | Term::WorldTy
            | Term::BoolTy
            | Term::BoolFalse
            | Term::BoolTrue
            | Term::NatTy
            | Term::NatZero
            | Term::External(_)
            | Term::UnitTy
            | Term::UnitVal
            | Term::EmptyTy
            | Term::StringTy
            | Term::StringLit(_)
            | Term::PrimTy(_)
            | Term::PrimLit(_) => {}
            Term::Pi {
                domain, codomain, ..
            } => {
                stack.push(domain);
                stack.push(codomain);
            }
            Term::Lam { domain, body, .. } => {
                stack.push(domain);
                stack.push(body);
            }
            Term::App { func, arg, .. } => {
                stack.push(func);
                stack.push(arg);
            }
            Term::NatSucc(p) => stack.push(p),
            Term::BoolElim {
                motive,
                on_false,
                on_true,
                scrutinee,
            } => {
                stack.push(motive);
                stack.push(on_false);
                stack.push(on_true);
                stack.push(scrutinee);
            }
            Term::NatElim {
                motive,
                on_zero,
                on_succ,
                scrutinee,
            } => {
                stack.push(motive);
                stack.push(on_zero);
                stack.push(on_succ);
                stack.push(scrutinee);
            }
            Term::EqTy { ty, lhs, rhs } => {
                stack.push(ty);
                stack.push(lhs);
                stack.push(rhs);
            }
            Term::Refl { ty, term } => {
                stack.push(ty);
                stack.push(term);
            }
            Term::EqElim {
                motive,
                on_refl,
                lhs,
                rhs,
                proof,
            } => {
                stack.push(motive);
                stack.push(on_refl);
                stack.push(lhs);
                stack.push(rhs);
                stack.push(proof);
            }
            Term::Sigma { fst_ty, snd_ty, .. } => {
                stack.push(fst_ty);
                stack.push(snd_ty);
            }
            Term::Pair { ty, fst, snd, .. } => {
                stack.push(ty);
                stack.push(fst);
                stack.push(snd);
            }
            Term::SigmaElim {
                motive,
                body,
                scrutinee,
            }
            | Term::UnitElim {
                motive,
                body,
                scrutinee,
            } => {
                stack.push(motive);
                stack.push(body);
                stack.push(scrutinee);
            }
            Term::EmptyElim {
                motive, scrutinee, ..
            } => {
                stack.push(motive);
                stack.push(scrutinee);
            }
            Term::IndTy {
                params, indices, ..
            } => {
                stack.extend(params);
                stack.extend(indices);
            }
            Term::Ctor { params, args, .. } => {
                stack.extend(params);
                for (_, a) in args {
                    stack.push(a);
                }
            }
            Term::IndElim {
                params,
                motive,
                branches,
                scrutinee,
                ..
            } => {
                stack.extend(params);
                stack.push(motive);
                stack.extend(branches);
                stack.push(scrutinee);
            }
            Term::Fix { ty, body } => {
                stack.push(ty);
                stack.push(body);
            }
            Term::PrimOp {
                type_args, args, ..
            } => {
                stack.extend(type_args);
                stack.extend(args);
            }
        }
    }
    false
}

pub(crate) fn occurs_world_ty(term: &Term) -> bool {
    let mut stack = vec![term];
    while let Some(t) = stack.pop() {
        match t {
            Term::WorldTy => return true,
            Term::Var(_)
            | Term::Universe(_)
            | Term::BoolTy
            | Term::BoolFalse
            | Term::BoolTrue
            | Term::NatTy
            | Term::NatZero
            | Term::External(_)
            | Term::UnitTy
            | Term::UnitVal
            | Term::EmptyTy
            | Term::StringTy
            | Term::StringLit(_)
            | Term::PrimTy(_)
            | Term::PrimLit(_) => {}
            Term::Pi {
                domain, codomain, ..
            } => {
                stack.push(domain);
                stack.push(codomain);
            }
            Term::Lam { domain, body, .. } => {
                stack.push(domain);
                stack.push(body);
            }
            Term::App { func, arg, .. } => {
                stack.push(func);
                stack.push(arg);
            }
            Term::NatSucc(p) => stack.push(p),
            Term::BoolElim {
                motive,
                on_false,
                on_true,
                scrutinee,
            } => {
                stack.push(motive);
                stack.push(on_false);
                stack.push(on_true);
                stack.push(scrutinee);
            }
            Term::NatElim {
                motive,
                on_zero,
                on_succ,
                scrutinee,
            } => {
                stack.push(motive);
                stack.push(on_zero);
                stack.push(on_succ);
                stack.push(scrutinee);
            }
            Term::EqTy { ty, lhs, rhs } => {
                stack.push(ty);
                stack.push(lhs);
                stack.push(rhs);
            }
            Term::Refl { ty, term } => {
                stack.push(ty);
                stack.push(term);
            }
            Term::EqElim {
                motive,
                on_refl,
                lhs,
                rhs,
                proof,
            } => {
                stack.push(motive);
                stack.push(on_refl);
                stack.push(lhs);
                stack.push(rhs);
                stack.push(proof);
            }
            Term::Sigma { fst_ty, snd_ty, .. } => {
                stack.push(fst_ty);
                stack.push(snd_ty);
            }
            Term::Pair { ty, fst, snd, .. } => {
                stack.push(ty);
                stack.push(fst);
                stack.push(snd);
            }
            Term::SigmaElim {
                motive,
                body,
                scrutinee,
            }
            | Term::UnitElim {
                motive,
                body,
                scrutinee,
            } => {
                stack.push(motive);
                stack.push(body);
                stack.push(scrutinee);
            }
            Term::EmptyElim {
                motive, scrutinee, ..
            } => {
                stack.push(motive);
                stack.push(scrutinee);
            }
            Term::IndTy {
                params, indices, ..
            } => {
                stack.extend(params);
                stack.extend(indices);
            }
            Term::Ctor { params, args, .. } => {
                stack.extend(params);
                for (_, a) in args {
                    stack.push(a);
                }
            }
            Term::IndElim {
                params,
                motive,
                branches,
                scrutinee,
                ..
            } => {
                stack.extend(params);
                stack.push(motive);
                stack.extend(branches);
                stack.push(scrutinee);
            }
            Term::Fix { ty, body } => {
                stack.push(ty);
                stack.push(body);
            }
            Term::PrimOp {
                type_args, args, ..
            } => {
                stack.extend(type_args);
                stack.extend(args);
            }
        }
    }
    false
}

enum ShiftWork<'a> {
    Enter(&'a Term, u32),
    BuildPi(Multiplicity),
    BuildLam(Multiplicity),
    BuildApp(Multiplicity),
    BuildBoolElim,
    BuildNatSucc,
    BuildNatElim,
    BuildEqTy,
    BuildRefl,
    BuildEqElim,
    BuildSigma(Multiplicity),
    BuildPair(Multiplicity),
    BuildSigmaElim,
    BuildUnitElim,
    BuildEmptyElim(Multiplicity),
    BuildIndTy {
        decl: IndRef,
        n_params: usize,
        n_indices: usize,
    },
    BuildCtor {
        decl: IndRef,
        ctor_idx: u32,
        n_params: usize,
        mults: Vec<Multiplicity>,
    },
    BuildIndElim {
        decl: IndRef,
        n_params: usize,
        n_branches: usize,
    },
    BuildFix,
    BuildPrimOp {
        op: BuiltinOp,
        n_type_args: usize,
        n_args: usize,
    },
}

/// Heap-iterative De Bruijn index shift (`idx >= cutoff` shifted by `+delta`),
/// accounting for `num_indices + 1` binders in `IndElim.motive`.
pub fn shift_with_cas(
    term: &Term,
    cutoff: u32,
    delta: u32,
    cas: Option<&CasStore>,
) -> Result<Term, KernelError> {
    if delta == 0 {
        return Ok(term.clone());
    }

    let mut work = vec![ShiftWork::Enter(term, cutoff)];
    let mut results: Vec<Term> = Vec::new();

    while let Some(item) = work.pop() {
        match item {
            ShiftWork::Enter(t, c) => match t {
                Term::Var(idx) => {
                    if *idx >= c {
                        results.push(Term::Var(
                            idx.checked_add(delta).ok_or(KernelError::TypeMismatch)?,
                        ));
                    } else {
                        results.push(Term::Var(*idx));
                    }
                }
                Term::Universe(u) => results.push(Term::Universe(*u)),
                Term::Pi {
                    mult,
                    domain,
                    codomain,
                } => {
                    work.push(ShiftWork::BuildPi(*mult));
                    work.push(ShiftWork::Enter(codomain, c + 1));
                    work.push(ShiftWork::Enter(domain, c));
                }
                Term::Lam { mult, domain, body } => {
                    work.push(ShiftWork::BuildLam(*mult));
                    work.push(ShiftWork::Enter(body, c + 1));
                    work.push(ShiftWork::Enter(domain, c));
                }
                Term::App { mult, func, arg } => {
                    work.push(ShiftWork::BuildApp(*mult));
                    work.push(ShiftWork::Enter(arg, c));
                    work.push(ShiftWork::Enter(func, c));
                }
                Term::BoolTy => results.push(Term::BoolTy),
                Term::BoolFalse => results.push(Term::BoolFalse),
                Term::BoolTrue => results.push(Term::BoolTrue),
                Term::BoolElim {
                    motive,
                    on_false,
                    on_true,
                    scrutinee,
                } => {
                    work.push(ShiftWork::BuildBoolElim);
                    work.push(ShiftWork::Enter(scrutinee, c));
                    work.push(ShiftWork::Enter(on_true, c));
                    work.push(ShiftWork::Enter(on_false, c));
                    work.push(ShiftWork::Enter(motive, c + 1));
                }
                Term::NatTy => results.push(Term::NatTy),
                Term::NatZero => results.push(Term::NatZero),
                Term::NatSucc(pred) => {
                    work.push(ShiftWork::BuildNatSucc);
                    work.push(ShiftWork::Enter(pred, c));
                }
                Term::NatElim {
                    motive,
                    on_zero,
                    on_succ,
                    scrutinee,
                } => {
                    work.push(ShiftWork::BuildNatElim);
                    work.push(ShiftWork::Enter(scrutinee, c));
                    work.push(ShiftWork::Enter(on_succ, c));
                    work.push(ShiftWork::Enter(on_zero, c));
                    work.push(ShiftWork::Enter(motive, c + 1));
                }
                Term::EqTy { ty, lhs, rhs } => {
                    work.push(ShiftWork::BuildEqTy);
                    work.push(ShiftWork::Enter(rhs, c));
                    work.push(ShiftWork::Enter(lhs, c));
                    work.push(ShiftWork::Enter(ty, c));
                }
                Term::Refl { ty, term } => {
                    work.push(ShiftWork::BuildRefl);
                    work.push(ShiftWork::Enter(term, c));
                    work.push(ShiftWork::Enter(ty, c));
                }
                Term::EqElim {
                    motive,
                    on_refl,
                    lhs,
                    rhs,
                    proof,
                } => {
                    work.push(ShiftWork::BuildEqElim);
                    work.push(ShiftWork::Enter(proof, c));
                    work.push(ShiftWork::Enter(rhs, c));
                    work.push(ShiftWork::Enter(lhs, c));
                    work.push(ShiftWork::Enter(on_refl, c));
                    work.push(ShiftWork::Enter(motive, c + 2));
                }
                Term::WorldTy => results.push(Term::WorldTy),
                Term::External(r) => results.push(Term::External(*r)),
                Term::StringTy => results.push(Term::StringTy),
                Term::StringLit(s) => results.push(Term::StringLit(s.clone())),

                Term::Sigma {
                    mult,
                    fst_ty,
                    snd_ty,
                } => {
                    work.push(ShiftWork::BuildSigma(*mult));
                    work.push(ShiftWork::Enter(snd_ty, c + 1));
                    work.push(ShiftWork::Enter(fst_ty, c));
                }
                Term::Pair { mult, ty, fst, snd } => {
                    work.push(ShiftWork::BuildPair(*mult));
                    work.push(ShiftWork::Enter(snd, c));
                    work.push(ShiftWork::Enter(fst, c));
                    work.push(ShiftWork::Enter(ty, c));
                }
                Term::SigmaElim {
                    motive,
                    body,
                    scrutinee,
                } => {
                    work.push(ShiftWork::BuildSigmaElim);
                    work.push(ShiftWork::Enter(scrutinee, c));
                    work.push(ShiftWork::Enter(body, c + 2));
                    work.push(ShiftWork::Enter(motive, c + 1));
                }
                Term::UnitTy => results.push(Term::UnitTy),
                Term::UnitVal => results.push(Term::UnitVal),
                Term::UnitElim {
                    motive,
                    body,
                    scrutinee,
                } => {
                    work.push(ShiftWork::BuildUnitElim);
                    work.push(ShiftWork::Enter(scrutinee, c));
                    work.push(ShiftWork::Enter(body, c));
                    work.push(ShiftWork::Enter(motive, c + 1));
                }
                Term::EmptyTy => results.push(Term::EmptyTy),
                Term::EmptyElim {
                    mult,
                    motive,
                    scrutinee,
                } => {
                    work.push(ShiftWork::BuildEmptyElim(*mult));
                    work.push(ShiftWork::Enter(scrutinee, c));
                    work.push(ShiftWork::Enter(motive, c + 1));
                }
                Term::IndTy {
                    decl,
                    params,
                    indices,
                } => {
                    work.push(ShiftWork::BuildIndTy {
                        decl: *decl,
                        n_params: params.len(),
                        n_indices: indices.len(),
                    });
                    for idx_t in indices.iter().rev() {
                        work.push(ShiftWork::Enter(idx_t, c));
                    }
                    for p in params.iter().rev() {
                        work.push(ShiftWork::Enter(p, c));
                    }
                }
                Term::Ctor {
                    decl,
                    ctor_idx,
                    params,
                    args,
                } => {
                    let mults: Vec<Multiplicity> = args.iter().map(|(m, _)| *m).collect();
                    work.push(ShiftWork::BuildCtor {
                        decl: *decl,
                        ctor_idx: *ctor_idx,
                        n_params: params.len(),
                        mults,
                    });
                    for (_, arg) in args.iter().rev() {
                        work.push(ShiftWork::Enter(arg, c));
                    }
                    for p in params.iter().rev() {
                        work.push(ShiftWork::Enter(p, c));
                    }
                }
                Term::IndElim {
                    decl,
                    params,
                    motive,
                    branches,
                    scrutinee,
                } => {
                    let num_indices = resolve_ind_num_indices(*decl, cas)?;
                    work.push(ShiftWork::BuildIndElim {
                        decl: *decl,
                        n_params: params.len(),
                        n_branches: branches.len(),
                    });
                    work.push(ShiftWork::Enter(scrutinee, c));
                    for br in branches.iter().rev() {
                        work.push(ShiftWork::Enter(br, c));
                    }
                    work.push(ShiftWork::Enter(motive, c + num_indices + 1));
                    for p in params.iter().rev() {
                        work.push(ShiftWork::Enter(p, c));
                    }
                }
                Term::PrimTy(k) => results.push(Term::PrimTy(*k)),
                Term::PrimLit(v) => results.push(Term::PrimLit(v.clone())),
                Term::PrimOp {
                    op,
                    type_args,
                    args,
                } => {
                    work.push(ShiftWork::BuildPrimOp {
                        op: *op,
                        n_type_args: type_args.len(),
                        n_args: args.len(),
                    });
                    for t in type_args.iter().chain(args).rev() {
                        work.push(ShiftWork::Enter(t, c));
                    }
                }
                Term::Fix { ty, body } => {
                    work.push(ShiftWork::BuildFix);
                    work.push(ShiftWork::Enter(body, c + 1));
                    work.push(ShiftWork::Enter(ty, c));
                }
            },
            ShiftWork::BuildPi(mult) => {
                let codomain = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let domain = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                results.push(Term::Pi {
                    mult,
                    domain,
                    codomain,
                });
            }
            ShiftWork::BuildLam(mult) => {
                let body = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let domain = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                results.push(Term::Lam { mult, domain, body });
            }
            ShiftWork::BuildApp(mult) => {
                let arg = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let func = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                results.push(Term::App { mult, func, arg });
            }
            ShiftWork::BuildBoolElim => {
                let scrutinee = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let on_true = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let on_false = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let motive = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                results.push(Term::BoolElim {
                    motive,
                    on_false,
                    on_true,
                    scrutinee,
                });
            }
            ShiftWork::BuildNatSucc => {
                let pred = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                results.push(Term::NatSucc(pred));
            }
            ShiftWork::BuildNatElim => {
                let scrutinee = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let on_succ = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let on_zero = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let motive = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                results.push(Term::NatElim {
                    motive,
                    on_zero,
                    on_succ,
                    scrutinee,
                });
            }
            ShiftWork::BuildEqTy => {
                let rhs = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let lhs = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let ty = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                results.push(Term::EqTy { ty, lhs, rhs });
            }
            ShiftWork::BuildRefl => {
                let term = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let ty = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                results.push(Term::Refl { ty, term });
            }
            ShiftWork::BuildEqElim => {
                let proof = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let rhs = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let lhs = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let on_refl = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let motive = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                results.push(Term::EqElim {
                    motive,
                    on_refl,
                    lhs,
                    rhs,
                    proof,
                });
            }
            ShiftWork::BuildSigma(mult) => {
                let snd_ty = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let fst_ty = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                results.push(Term::Sigma {
                    mult,
                    fst_ty,
                    snd_ty,
                });
            }
            ShiftWork::BuildPair(mult) => {
                let snd = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let fst = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let ty = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                results.push(Term::Pair { mult, ty, fst, snd });
            }
            ShiftWork::BuildSigmaElim => {
                let scrutinee = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let body = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let motive = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                results.push(Term::SigmaElim {
                    motive,
                    body,
                    scrutinee,
                });
            }
            ShiftWork::BuildUnitElim => {
                let scrutinee = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let body = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let motive = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                results.push(Term::UnitElim {
                    motive,
                    body,
                    scrutinee,
                });
            }
            ShiftWork::BuildEmptyElim(mult) => {
                let scrutinee = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let motive = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                results.push(Term::EmptyElim {
                    mult,
                    motive,
                    scrutinee,
                });
            }
            ShiftWork::BuildIndTy {
                decl,
                n_params,
                n_indices,
            } => {
                let mut indices = Vec::with_capacity(n_indices);
                for _ in 0..n_indices {
                    indices.push(results.pop().ok_or(KernelError::TypeMismatch)?);
                }
                indices.reverse();
                let mut params = Vec::with_capacity(n_params);
                for _ in 0..n_params {
                    params.push(results.pop().ok_or(KernelError::TypeMismatch)?);
                }
                params.reverse();
                results.push(Term::IndTy {
                    decl,
                    params,
                    indices,
                });
            }
            ShiftWork::BuildCtor {
                decl,
                ctor_idx,
                n_params,
                mults,
            } => {
                let mut raw_args = Vec::with_capacity(mults.len());
                for _ in 0..mults.len() {
                    raw_args.push(results.pop().ok_or(KernelError::TypeMismatch)?);
                }
                raw_args.reverse();
                let args = mults.into_iter().zip(raw_args).collect();
                let mut params = Vec::with_capacity(n_params);
                for _ in 0..n_params {
                    params.push(results.pop().ok_or(KernelError::TypeMismatch)?);
                }
                params.reverse();
                results.push(Term::Ctor {
                    decl,
                    ctor_idx,
                    params,
                    args,
                });
            }
            ShiftWork::BuildIndElim {
                decl,
                n_params,
                n_branches,
            } => {
                let scrutinee = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let mut branches = Vec::with_capacity(n_branches);
                for _ in 0..n_branches {
                    branches.push(results.pop().ok_or(KernelError::TypeMismatch)?);
                }
                branches.reverse();
                let motive = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let mut params = Vec::with_capacity(n_params);
                for _ in 0..n_params {
                    params.push(results.pop().ok_or(KernelError::TypeMismatch)?);
                }
                params.reverse();
                results.push(Term::IndElim {
                    decl,
                    params,
                    motive,
                    branches,
                    scrutinee,
                });
            }
            ShiftWork::BuildPrimOp {
                op,
                n_type_args,
                n_args,
            } => {
                let start = results
                    .len()
                    .checked_sub(n_type_args + n_args)
                    .ok_or(KernelError::TypeMismatch)?;
                let mut type_args = results.split_off(start);
                let args = type_args.split_off(n_type_args);
                results.push(Term::PrimOp {
                    op,
                    type_args,
                    args,
                });
            }
            ShiftWork::BuildFix => {
                let body = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let ty = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                results.push(Term::Fix { ty, body });
            }
        }
    }

    results.pop().ok_or(KernelError::TypeMismatch)
}

#[cfg(test)]
pub fn shift(term: &Term, cutoff: u32, delta: u32) -> Result<Term, KernelError> {
    shift_with_cas(term, cutoff, delta, None)
}

enum SubstWork<'a> {
    Enter(&'a Term, u32),
    BuildPi(Multiplicity),
    BuildLam(Multiplicity),
    BuildApp(Multiplicity),
    BuildBoolElim,
    BuildNatSucc,
    BuildNatElim,
    BuildEqTy,
    BuildRefl,
    BuildEqElim,
    BuildSigma(Multiplicity),
    BuildPair(Multiplicity),
    BuildSigmaElim,
    BuildUnitElim,
    BuildEmptyElim(Multiplicity),
    BuildIndTy {
        decl: IndRef,
        n_params: usize,
        n_indices: usize,
    },
    BuildCtor {
        decl: IndRef,
        ctor_idx: u32,
        n_params: usize,
        mults: Vec<Multiplicity>,
    },
    BuildIndElim {
        decl: IndRef,
        n_params: usize,
        n_branches: usize,
    },
    BuildFix,
    BuildPrimOp {
        op: BuiltinOp,
        n_type_args: usize,
        n_args: usize,
    },
}

/// Heap-iterative capture-avoiding substitution of De Bruijn index `0` with `arg` in `body`.
pub fn subst_zero_with_cas(
    body: &Term,
    arg: &Term,
    cas: Option<&CasStore>,
) -> Result<Term, KernelError> {
    let mut work = vec![SubstWork::Enter(body, 0)];
    let mut results: Vec<Term> = Vec::new();

    while let Some(item) = work.pop() {
        match item {
            SubstWork::Enter(t, depth) => match t {
                Term::Var(idx) => {
                    if *idx == depth {
                        results.push(shift_with_cas(arg, 0, depth, cas)?);
                    } else if *idx > depth {
                        results.push(Term::Var(*idx - 1));
                    } else {
                        results.push(Term::Var(*idx));
                    }
                }
                Term::Universe(u) => results.push(Term::Universe(*u)),
                Term::Pi {
                    mult,
                    domain,
                    codomain,
                } => {
                    work.push(SubstWork::BuildPi(*mult));
                    work.push(SubstWork::Enter(codomain, depth + 1));
                    work.push(SubstWork::Enter(domain, depth));
                }
                Term::Lam { mult, domain, body } => {
                    work.push(SubstWork::BuildLam(*mult));
                    work.push(SubstWork::Enter(body, depth + 1));
                    work.push(SubstWork::Enter(domain, depth));
                }
                Term::App { mult, func, arg: a } => {
                    work.push(SubstWork::BuildApp(*mult));
                    work.push(SubstWork::Enter(a, depth));
                    work.push(SubstWork::Enter(func, depth));
                }
                Term::BoolTy => results.push(Term::BoolTy),
                Term::BoolFalse => results.push(Term::BoolFalse),
                Term::BoolTrue => results.push(Term::BoolTrue),
                Term::BoolElim {
                    motive,
                    on_false,
                    on_true,
                    scrutinee,
                } => {
                    work.push(SubstWork::BuildBoolElim);
                    work.push(SubstWork::Enter(scrutinee, depth));
                    work.push(SubstWork::Enter(on_true, depth));
                    work.push(SubstWork::Enter(on_false, depth));
                    work.push(SubstWork::Enter(motive, depth + 1));
                }
                Term::NatTy => results.push(Term::NatTy),
                Term::NatZero => results.push(Term::NatZero),
                Term::NatSucc(pred) => {
                    work.push(SubstWork::BuildNatSucc);
                    work.push(SubstWork::Enter(pred, depth));
                }
                Term::NatElim {
                    motive,
                    on_zero,
                    on_succ,
                    scrutinee,
                } => {
                    work.push(SubstWork::BuildNatElim);
                    work.push(SubstWork::Enter(scrutinee, depth));
                    work.push(SubstWork::Enter(on_succ, depth));
                    work.push(SubstWork::Enter(on_zero, depth));
                    work.push(SubstWork::Enter(motive, depth + 1));
                }
                Term::EqTy { ty, lhs, rhs } => {
                    work.push(SubstWork::BuildEqTy);
                    work.push(SubstWork::Enter(rhs, depth));
                    work.push(SubstWork::Enter(lhs, depth));
                    work.push(SubstWork::Enter(ty, depth));
                }
                Term::Refl { ty, term } => {
                    work.push(SubstWork::BuildRefl);
                    work.push(SubstWork::Enter(term, depth));
                    work.push(SubstWork::Enter(ty, depth));
                }
                Term::EqElim {
                    motive,
                    on_refl,
                    lhs,
                    rhs,
                    proof,
                } => {
                    work.push(SubstWork::BuildEqElim);
                    work.push(SubstWork::Enter(proof, depth));
                    work.push(SubstWork::Enter(rhs, depth));
                    work.push(SubstWork::Enter(lhs, depth));
                    work.push(SubstWork::Enter(on_refl, depth));
                    work.push(SubstWork::Enter(motive, depth + 2));
                }
                Term::WorldTy => results.push(Term::WorldTy),
                Term::External(r) => results.push(Term::External(*r)),
                Term::StringTy => results.push(Term::StringTy),
                Term::StringLit(s) => results.push(Term::StringLit(s.clone())),

                Term::Sigma {
                    mult,
                    fst_ty,
                    snd_ty,
                } => {
                    work.push(SubstWork::BuildSigma(*mult));
                    work.push(SubstWork::Enter(snd_ty, depth + 1));
                    work.push(SubstWork::Enter(fst_ty, depth));
                }
                Term::Pair { mult, ty, fst, snd } => {
                    work.push(SubstWork::BuildPair(*mult));
                    work.push(SubstWork::Enter(snd, depth));
                    work.push(SubstWork::Enter(fst, depth));
                    work.push(SubstWork::Enter(ty, depth));
                }
                Term::SigmaElim {
                    motive,
                    body,
                    scrutinee,
                } => {
                    work.push(SubstWork::BuildSigmaElim);
                    work.push(SubstWork::Enter(scrutinee, depth));
                    work.push(SubstWork::Enter(body, depth + 2));
                    work.push(SubstWork::Enter(motive, depth + 1));
                }
                Term::UnitTy => results.push(Term::UnitTy),
                Term::UnitVal => results.push(Term::UnitVal),
                Term::UnitElim {
                    motive,
                    body,
                    scrutinee,
                } => {
                    work.push(SubstWork::BuildUnitElim);
                    work.push(SubstWork::Enter(scrutinee, depth));
                    work.push(SubstWork::Enter(body, depth));
                    work.push(SubstWork::Enter(motive, depth + 1));
                }
                Term::EmptyTy => results.push(Term::EmptyTy),
                Term::EmptyElim {
                    mult,
                    motive,
                    scrutinee,
                } => {
                    work.push(SubstWork::BuildEmptyElim(*mult));
                    work.push(SubstWork::Enter(scrutinee, depth));
                    work.push(SubstWork::Enter(motive, depth + 1));
                }
                Term::IndTy {
                    decl,
                    params,
                    indices,
                } => {
                    work.push(SubstWork::BuildIndTy {
                        decl: *decl,
                        n_params: params.len(),
                        n_indices: indices.len(),
                    });
                    for idx_t in indices.iter().rev() {
                        work.push(SubstWork::Enter(idx_t, depth));
                    }
                    for p in params.iter().rev() {
                        work.push(SubstWork::Enter(p, depth));
                    }
                }
                Term::Ctor {
                    decl,
                    ctor_idx,
                    params,
                    args,
                } => {
                    let mults: Vec<Multiplicity> = args.iter().map(|(m, _)| *m).collect();
                    work.push(SubstWork::BuildCtor {
                        decl: *decl,
                        ctor_idx: *ctor_idx,
                        n_params: params.len(),
                        mults,
                    });
                    for (_, arg) in args.iter().rev() {
                        work.push(SubstWork::Enter(arg, depth));
                    }
                    for p in params.iter().rev() {
                        work.push(SubstWork::Enter(p, depth));
                    }
                }
                Term::IndElim {
                    decl,
                    params,
                    motive,
                    branches,
                    scrutinee,
                } => {
                    let num_indices = resolve_ind_num_indices(*decl, cas)?;
                    work.push(SubstWork::BuildIndElim {
                        decl: *decl,
                        n_params: params.len(),
                        n_branches: branches.len(),
                    });
                    work.push(SubstWork::Enter(scrutinee, depth));
                    for br in branches.iter().rev() {
                        work.push(SubstWork::Enter(br, depth));
                    }
                    work.push(SubstWork::Enter(motive, depth + num_indices + 1));
                    for p in params.iter().rev() {
                        work.push(SubstWork::Enter(p, depth));
                    }
                }
                Term::PrimTy(k) => results.push(Term::PrimTy(*k)),
                Term::PrimLit(v) => results.push(Term::PrimLit(v.clone())),
                Term::PrimOp {
                    op,
                    type_args,
                    args,
                } => {
                    work.push(SubstWork::BuildPrimOp {
                        op: *op,
                        n_type_args: type_args.len(),
                        n_args: args.len(),
                    });
                    for t in type_args.iter().chain(args).rev() {
                        work.push(SubstWork::Enter(t, depth));
                    }
                }
                Term::Fix { ty, body } => {
                    work.push(SubstWork::BuildFix);
                    work.push(SubstWork::Enter(body, depth + 1));
                    work.push(SubstWork::Enter(ty, depth));
                }
            },
            SubstWork::BuildPi(mult) => {
                let codomain = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let domain = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                results.push(Term::Pi {
                    mult,
                    domain,
                    codomain,
                });
            }
            SubstWork::BuildLam(mult) => {
                let body = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let domain = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                results.push(Term::Lam { mult, domain, body });
            }
            SubstWork::BuildApp(mult) => {
                let arg = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let func = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                results.push(Term::App { mult, func, arg });
            }
            SubstWork::BuildBoolElim => {
                let scrutinee = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let on_true = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let on_false = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let motive = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                results.push(Term::BoolElim {
                    motive,
                    on_false,
                    on_true,
                    scrutinee,
                });
            }
            SubstWork::BuildNatSucc => {
                let pred = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                results.push(Term::NatSucc(pred));
            }
            SubstWork::BuildNatElim => {
                let scrutinee = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let on_succ = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let on_zero = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let motive = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                results.push(Term::NatElim {
                    motive,
                    on_zero,
                    on_succ,
                    scrutinee,
                });
            }
            SubstWork::BuildEqTy => {
                let rhs = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let lhs = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let ty = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                results.push(Term::EqTy { ty, lhs, rhs });
            }
            SubstWork::BuildRefl => {
                let term = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let ty = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                results.push(Term::Refl { ty, term });
            }
            SubstWork::BuildEqElim => {
                let proof = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let rhs = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let lhs = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let on_refl = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let motive = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                results.push(Term::EqElim {
                    motive,
                    on_refl,
                    lhs,
                    rhs,
                    proof,
                });
            }
            SubstWork::BuildSigma(mult) => {
                let snd_ty = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let fst_ty = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                results.push(Term::Sigma {
                    mult,
                    fst_ty,
                    snd_ty,
                });
            }
            SubstWork::BuildPair(mult) => {
                let snd = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let fst = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let ty = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                results.push(Term::Pair { mult, ty, fst, snd });
            }
            SubstWork::BuildSigmaElim => {
                let scrutinee = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let body = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let motive = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                results.push(Term::SigmaElim {
                    motive,
                    body,
                    scrutinee,
                });
            }
            SubstWork::BuildUnitElim => {
                let scrutinee = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let body = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let motive = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                results.push(Term::UnitElim {
                    motive,
                    body,
                    scrutinee,
                });
            }
            SubstWork::BuildEmptyElim(mult) => {
                let scrutinee = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let motive = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                results.push(Term::EmptyElim {
                    mult,
                    motive,
                    scrutinee,
                });
            }
            SubstWork::BuildIndTy {
                decl,
                n_params,
                n_indices,
            } => {
                let mut indices = Vec::with_capacity(n_indices);
                for _ in 0..n_indices {
                    indices.push(results.pop().ok_or(KernelError::TypeMismatch)?);
                }
                indices.reverse();
                let mut params = Vec::with_capacity(n_params);
                for _ in 0..n_params {
                    params.push(results.pop().ok_or(KernelError::TypeMismatch)?);
                }
                params.reverse();
                results.push(Term::IndTy {
                    decl,
                    params,
                    indices,
                });
            }
            SubstWork::BuildCtor {
                decl,
                ctor_idx,
                n_params,
                mults,
            } => {
                let mut raw_args = Vec::with_capacity(mults.len());
                for _ in 0..mults.len() {
                    raw_args.push(results.pop().ok_or(KernelError::TypeMismatch)?);
                }
                raw_args.reverse();
                let args = mults.into_iter().zip(raw_args).collect();
                let mut params = Vec::with_capacity(n_params);
                for _ in 0..n_params {
                    params.push(results.pop().ok_or(KernelError::TypeMismatch)?);
                }
                params.reverse();
                results.push(Term::Ctor {
                    decl,
                    ctor_idx,
                    params,
                    args,
                });
            }
            SubstWork::BuildIndElim {
                decl,
                n_params,
                n_branches,
            } => {
                let scrutinee = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let mut branches = Vec::with_capacity(n_branches);
                for _ in 0..n_branches {
                    branches.push(results.pop().ok_or(KernelError::TypeMismatch)?);
                }
                branches.reverse();
                let motive = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let mut params = Vec::with_capacity(n_params);
                for _ in 0..n_params {
                    params.push(results.pop().ok_or(KernelError::TypeMismatch)?);
                }
                params.reverse();
                results.push(Term::IndElim {
                    decl,
                    params,
                    motive,
                    branches,
                    scrutinee,
                });
            }
            SubstWork::BuildPrimOp {
                op,
                n_type_args,
                n_args,
            } => {
                let start = results
                    .len()
                    .checked_sub(n_type_args + n_args)
                    .ok_or(KernelError::TypeMismatch)?;
                let mut type_args = results.split_off(start);
                let args = type_args.split_off(n_type_args);
                results.push(Term::PrimOp {
                    op,
                    type_args,
                    args,
                });
            }
            SubstWork::BuildFix => {
                let body = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                let ty = Box::new(results.pop().ok_or(KernelError::TypeMismatch)?);
                results.push(Term::Fix { ty, body });
            }
        }
    }

    results.pop().ok_or(KernelError::TypeMismatch)
}

#[cfg(test)]
pub fn subst_zero(body: &Term, arg: &Term) -> Result<Term, KernelError> {
    subst_zero_with_cas(body, arg, None)
}

fn build_open_env(machine: &mut NbeMachine, ctx_len: usize) -> EnvId {
    let mut env = machine.empty_env();
    for lvl in 0..(ctx_len as u32) {
        let fv = machine.intern_neutral(Neutral::FreeVar(lvl));
        env = machine.push_env(fv, env);
    }
    env
}

pub fn normalize_in_ctx_with_cas(
    ctx_len: usize,
    term: &Term,
    max_steps: usize,
    cas: Option<&CasStore>,
) -> Result<Term, KernelError> {
    let mut machine = NbeMachine::new();
    let env = build_open_env(&mut machine, ctx_len);
    machine.normalize(term, env, ctx_len as u32, max_steps, cas)
}

#[cfg(test)]
pub fn normalize_step_bounded_with_cas(
    term: &Term,
    max_steps: usize,
    cas: Option<&CasStore>,
) -> Result<Term, KernelError> {
    normalize_in_ctx_with_cas(0, term, max_steps, cas)
}

#[cfg(test)]
pub fn normalize_step_bounded(term: &Term, max_steps: usize) -> Result<Term, KernelError> {
    normalize_step_bounded_with_cas(term, max_steps, None)
}

/// Checks definitional equality (`lhs ≡ rhs`) via NbE normalization with η-contraction
/// under an open context of `ctx_len` free variables.
pub fn definitional_eq_in_ctx_with_cas(
    ctx_len: usize,
    lhs: &Term,
    rhs: &Term,
    cas: Option<&CasStore>,
) -> Result<bool, KernelError> {
    let mut machine = NbeMachine::new();
    let env = build_open_env(&mut machine, ctx_len);
    machine.definitional_eq(lhs, rhs, env, ctx_len as u32, cas)
}

#[cfg(test)]

pub fn definitional_eq(lhs: &Term, rhs: &Term) -> Result<bool, KernelError> {
    definitional_eq_with_cas(lhs, rhs, None)
}

#[cfg(test)]
pub fn definitional_eq_with_cas(
    lhs: &Term,
    rhs: &Term,
    cas: Option<&CasStore>,
) -> Result<bool, KernelError> {
    definitional_eq_in_ctx_with_cas(0, lhs, rhs, cas)
}

/// Resolves a closed `Term::External` node from the CAS, enforcing cycle detection,
/// totality in erased (`Zero`) contexts, and mode-aware `VERIFIED_NODES` cache lookups.
pub fn resolve_and_infer_external(
    _ctx: &mut Context,
    cas: &CasStore,
    term_ref: TermRef,
    req_mult: Multiplicity,
    visited: &mut HashSet<[u8; 32]>,
    ext_depth: usize,
) -> Result<Term, KernelError> {
    if ext_depth >= MAX_EXTERNAL_DEPTH {
        return Err(KernelError::ExternalCycleDetected);
    }
    if !visited.insert(term_ref.0.0) {
        return Err(KernelError::ExternalCycleDetected);
    }

    let loaded: Term = cas.get_node(term_ref.0)?;

    if matches!(req_mult, Multiplicity::Zero) {
        let mut fix_visited = HashSet::new();
        if external_term_contains_fix(&loaded, Some(cas), &mut fix_visited)? {
            visited.remove(&term_ref.0.0);
            return Err(KernelError::NonTotalInErasedContext);
        }
    }

    if let Some(cached_ty) = cas.lookup_verified_type::<Term>(term_ref.0, req_mult)? {
        visited.remove(&term_ref.0.0);
        return Ok(cached_ty);
    }

    let mut empty_ctx = Context::new();
    let inferred = infer_with_cas(
        &mut empty_ctx,
        &loaded,
        req_mult,
        Some(cas),
        visited,
        ext_depth + 1,
    )?;
    visited.remove(&term_ref.0.0);
    Ok(inferred)
}

#[cfg(test)]
pub fn infer(ctx: &mut Context, term: &Term, req_mult: Multiplicity) -> Result<Term, KernelError> {
    let mut visited = HashSet::new();
    infer_with_cas(ctx, term, req_mult, None, &mut visited, 0)
}

/// Core QTT + Dependent Type inference judgment (`ctx ⊢ term : req_mult ty`),
/// enforcing universe stratification, linearity, and totality barriers around `Term::Fix`.
pub fn infer_with_cas(
    ctx: &mut Context,
    term: &Term,
    req_mult: Multiplicity,
    cas: Option<&CasStore>,
    visited: &mut HashSet<[u8; 32]>,
    ext_depth: usize,
) -> Result<Term, KernelError> {
    match term {
        Term::Var(idx) => {
            ctx.use_var(*idx, req_mult)?;
            let ty = ctx.get(*idx)?.ty.clone();
            shift_with_cas(&ty, 0, *idx + 1, cas)
        }

        Term::Universe(u) => Ok(Term::Universe(
            u.checked_add(1).ok_or(KernelError::TypeMismatch)?,
        )),
        Term::Pi {
            mult,
            domain,
            codomain,
        } => {
            let dom_ty = normalize_in_ctx_with_cas(
                ctx.len(),
                &infer_with_cas(ctx, domain, Multiplicity::Zero, cas, visited, ext_depth)?,
                MAX_EVAL_STEPS,
                cas,
            )?;
            let dom_u = match dom_ty {
                Term::Universe(u) => u,
                _ => return Err(KernelError::ExpectedUniverse),
            };
            reject_shared_buffer(ctx.len(), *mult, domain, cas)?;

            ctx.push((**domain).clone(), *mult);
            let cod_ty = normalize_in_ctx_with_cas(
                ctx.len(),
                &infer_with_cas(ctx, codomain, Multiplicity::Zero, cas, visited, ext_depth)?,
                MAX_EVAL_STEPS,
                cas,
            )?;
            let _ = ctx.pop()?;

            let cod_u = match cod_ty {
                Term::Universe(u) => u,
                _ => return Err(KernelError::ExpectedUniverse),
            };

            Ok(Term::Universe(dom_u.max(cod_u)))
        }
        Term::Lam { mult, domain, body } => {
            let _ = infer_with_cas(ctx, domain, Multiplicity::Zero, cas, visited, ext_depth)?;
            reject_shared_buffer(ctx.len(), *mult, domain, cas)?;
            let before_used: Vec<u32> = ctx.bindings.iter().map(|b| b.used).collect();

            let saved_impossible = ctx.impossible;

            let (body_req, param_mult) = if matches!(req_mult, Multiplicity::Zero) {
                (Multiplicity::Zero, Multiplicity::Zero)
            } else {
                (Multiplicity::One, *mult)
            };
            ctx.push((**domain).clone(), param_mult);
            let body_ty = infer_with_cas(ctx, body, body_req, cas, visited, ext_depth)?;
            let binding = ctx.pop()?;
            if !matches!(req_mult, Multiplicity::Zero) {
                ctx.check_top_linearity(&binding)?;
            }
            ctx.impossible = saved_impossible;
            ctx.enforce_no_linear_capture_above(&before_used, *mult, req_mult)?;

            if !matches!(req_mult, Multiplicity::Zero) && !ctx.impossible {
                for (depth, (b, &prev)) in ctx.bindings.iter().zip(before_used.iter()).enumerate() {
                    if matches!(b.mult, Multiplicity::One)
                        && b.used > prev
                        && holds_linear_buffer(depth, &b.ty, cas)?
                    {
                        return Err(KernelError::LinearityViolation);
                    }
                }
            }

            Ok(Term::Pi {
                mult: *mult,
                domain: domain.clone(),
                codomain: Box::new(body_ty),
            })
        }

        Term::App { mult, func, arg } => infer_app(
            ctx, *mult, func, arg, req_mult, cas, visited, ext_depth, false,
        )
        .map(|(ty, _)| ty),
        Term::BoolTy => Ok(Term::Universe(0)),
        Term::BoolFalse | Term::BoolTrue => Ok(Term::BoolTy),
        Term::BoolElim {
            motive,
            on_false,
            on_true,
            scrutinee,
        } => {
            ctx.push(Term::BoolTy, Multiplicity::Zero);
            let motive_ty = normalize_in_ctx_with_cas(
                ctx.len(),
                &infer_with_cas(ctx, motive, Multiplicity::Zero, cas, visited, ext_depth)?,
                MAX_EVAL_STEPS,
                cas,
            )?;
            let m_bind = ctx.pop()?;
            ctx.check_top_linearity(&m_bind)?;
            if !matches!(motive_ty, Term::Universe(_)) {
                return Err(KernelError::ExpectedUniverse);
            }

            let scr_ty = normalize_in_ctx_with_cas(
                ctx.len(),
                &infer_with_cas(ctx, scrutinee, req_mult, cas, visited, ext_depth)?,
                MAX_EVAL_STEPS,
                cas,
            )?;
            if scr_ty != Term::BoolTy {
                return Err(KernelError::TypeMismatch);
            }
            let scr_has_fix = term_has_fix(scrutinee, cas)?;
            if scr_has_fix && occurs_var_zero(motive, cas)? {
                return Err(KernelError::NonTotalInErasedContext);
            }

            let expected_false_ty = subst_zero_with_cas(motive, &Term::BoolFalse, cas)?;
            let expected_true_ty = subst_zero_with_cas(motive, &Term::BoolTrue, cas)?;

            let mut ctx_false = ctx.clone();
            let f_ty = infer_with_cas(&mut ctx_false, on_false, req_mult, cas, visited, ext_depth)?;
            if !definitional_eq_in_ctx_with_cas(ctx.len(), &f_ty, &expected_false_ty, cas)? {
                return Err(KernelError::TypeMismatch);
            }

            let mut ctx_true = ctx.clone();
            let t_ty = infer_with_cas(&mut ctx_true, on_true, req_mult, cas, visited, ext_depth)?;
            if !definitional_eq_in_ctx_with_cas(ctx.len(), &t_ty, &expected_true_ty, cas)? {
                return Err(KernelError::TypeMismatch);
            }

            ctx.reconcile_linear_branches(&ctx_false, &ctx_true)?;
            let res_ty = subst_zero_with_cas(motive, scrutinee, cas)?;
            let res_ty = normalize_in_ctx_with_cas(ctx.len(), &res_ty, MAX_EVAL_STEPS, cas)?;
            if scr_has_fix && term_has_fix(&res_ty, cas)? {
                return Err(KernelError::NonTotalInErasedContext);
            }
            Ok(res_ty)
        }
        Term::NatTy => Ok(Term::Universe(0)),
        Term::NatZero => Ok(Term::NatTy),
        Term::NatSucc(pred) => {
            let mut base = pred.as_ref();
            while let Term::NatSucc(inner) = base {
                base = inner.as_ref();
            }
            let base_ty = normalize_in_ctx_with_cas(
                ctx.len(),
                &infer_with_cas(ctx, base, req_mult, cas, visited, ext_depth)?,
                MAX_EVAL_STEPS,
                cas,
            )?;
            if base_ty != Term::NatTy {
                return Err(KernelError::TypeMismatch);
            }
            Ok(Term::NatTy)
        }
        Term::NatElim {
            motive,
            on_zero,
            on_succ,
            scrutinee,
        } => {
            ctx.push(Term::NatTy, Multiplicity::Zero);
            let motive_ty = normalize_in_ctx_with_cas(
                ctx.len(),
                &infer_with_cas(ctx, motive, Multiplicity::Zero, cas, visited, ext_depth)?,
                MAX_EVAL_STEPS,
                cas,
            )?;
            let m_bind = ctx.pop()?;
            ctx.check_top_linearity(&m_bind)?;
            if !matches!(motive_ty, Term::Universe(_)) {
                return Err(KernelError::ExpectedUniverse);
            }

            let scr_ty = normalize_in_ctx_with_cas(
                ctx.len(),
                &infer_with_cas(ctx, scrutinee, req_mult, cas, visited, ext_depth)?,
                MAX_EVAL_STEPS,
                cas,
            )?;
            if scr_ty != Term::NatTy {
                return Err(KernelError::TypeMismatch);
            }
            let scr_has_fix = term_has_fix(scrutinee, cas)?;
            if scr_has_fix && occurs_var_zero(motive, cas)? {
                return Err(KernelError::NonTotalInErasedContext);
            }

            let expected_zero_ty = subst_zero_with_cas(motive, &Term::NatZero, cas)?;
            let mut ctx_zero = ctx.clone();
            let z_ty = infer_with_cas(&mut ctx_zero, on_zero, req_mult, cas, visited, ext_depth)?;
            if !definitional_eq_in_ctx_with_cas(ctx.len(), &z_ty, &expected_zero_ty, cas)? {
                return Err(KernelError::TypeMismatch);
            }

            let mut ctx_succ = ctx.clone();
            let before_succ_used: Vec<u32> = ctx_succ.bindings.iter().map(|b| b.used).collect();
            let succ_ty =
                infer_with_cas(&mut ctx_succ, on_succ, req_mult, cas, visited, ext_depth)?;
            ctx_succ.enforce_no_linear_capture_above(
                &before_succ_used,
                Multiplicity::Omega,
                req_mult,
            )?;

            match normalize_in_ctx_with_cas(ctx.len(), &succ_ty, MAX_EVAL_STEPS, cas)? {
                Term::Pi {
                    mult: n_mult,
                    domain: n_ty,
                    codomain: step_cod,
                } => {
                    if *n_ty != Term::NatTy {
                        return Err(KernelError::TypeMismatch);
                    }

                    if !matches!(req_mult, Multiplicity::Zero)
                        && matches!(n_mult, Multiplicity::One)
                    {
                        return Err(KernelError::LinearityViolation);
                    }

                    match normalize_in_ctx_with_cas(ctx.len() + 1, &step_cod, MAX_EVAL_STEPS, cas)?
                    {
                        Term::Pi {
                            mult: ih_mult,
                            domain: ih_ty,
                            codomain: out_ty,
                        } => {
                            let on_zero_consumed_linear =
                                ctx.bindings.iter().zip(ctx_zero.bindings.iter()).any(
                                    |(before, after)| {
                                        matches!(before.mult, Multiplicity::One)
                                            && after.used > before.used
                                    },
                                );

                            if matches!(req_mult, Multiplicity::One)
                                && on_zero_consumed_linear
                                && !matches!(ih_mult, Multiplicity::One)
                            {
                                return Err(KernelError::LinearityViolation);
                            }

                            let motive_under_n = shift_with_cas(motive, 1, 1, cas)?;
                            let expected_ih_ty =
                                subst_zero_with_cas(&motive_under_n, &Term::Var(0), cas)?;

                            if !definitional_eq_in_ctx_with_cas(
                                ctx.len() + 1,
                                &ih_ty,
                                &expected_ih_ty,
                                cas,
                            )? {
                                return Err(KernelError::TypeMismatch);
                            }

                            let motive_under_n_and_ih = shift_with_cas(motive, 1, 2, cas)?;
                            let succ_of_n = Term::NatSucc(Box::new(Term::Var(1)));
                            let expected_out_ty =
                                subst_zero_with_cas(&motive_under_n_and_ih, &succ_of_n, cas)?;

                            if !definitional_eq_in_ctx_with_cas(
                                ctx.len() + 2,
                                &out_ty,
                                &expected_out_ty,
                                cas,
                            )? {
                                return Err(KernelError::TypeMismatch);
                            }
                        }
                        _ => return Err(KernelError::ExpectedPi),
                    }
                }
                _ => return Err(KernelError::ExpectedPi),
            }

            ctx.reconcile_linear_branches(&ctx_zero, &ctx_succ)?;
            let res_ty = subst_zero_with_cas(motive, scrutinee, cas)?;
            let res_ty = normalize_in_ctx_with_cas(ctx.len(), &res_ty, MAX_EVAL_STEPS, cas)?;
            if scr_has_fix && term_has_fix(&res_ty, cas)? {
                return Err(KernelError::NonTotalInErasedContext);
            }
            Ok(res_ty)
        }
        Term::EqTy { ty, lhs, rhs } => {
            let ty_level_term = normalize_in_ctx_with_cas(
                ctx.len(),
                &infer_with_cas(ctx, ty, Multiplicity::Zero, cas, visited, ext_depth)?,
                MAX_EVAL_STEPS,
                cas,
            )?;
            let ty_u = match ty_level_term {
                Term::Universe(u) => u,
                _ => return Err(KernelError::ExpectedUniverse),
            };

            let l_ty = infer_with_cas(ctx, lhs, Multiplicity::Zero, cas, visited, ext_depth)?;
            let r_ty = infer_with_cas(ctx, rhs, Multiplicity::Zero, cas, visited, ext_depth)?;
            if !definitional_eq_in_ctx_with_cas(ctx.len(), &l_ty, ty, cas)?
                || !definitional_eq_in_ctx_with_cas(ctx.len(), &r_ty, ty, cas)?
            {
                return Err(KernelError::TypeMismatch);
            }
            Ok(Term::Universe(ty_u))
        }
        Term::Refl { ty, term } => {
            let _ = infer_with_cas(ctx, ty, Multiplicity::Zero, cas, visited, ext_depth)?;
            let t_ty = infer_with_cas(ctx, term, Multiplicity::Zero, cas, visited, ext_depth)?;
            if !definitional_eq_in_ctx_with_cas(ctx.len(), &t_ty, ty, cas)? {
                return Err(KernelError::TypeMismatch);
            }
            Ok(Term::EqTy {
                ty: ty.clone(),
                lhs: term.clone(),
                rhs: term.clone(),
            })
        }
        Term::EqElim {
            motive,
            on_refl,
            lhs,
            rhs,
            proof,
        } => {
            let _ = infer_with_cas(ctx, lhs, Multiplicity::Zero, cas, visited, ext_depth)?;
            let _ = infer_with_cas(ctx, rhs, Multiplicity::Zero, cas, visited, ext_depth)?;

            let prf_ty = normalize_in_ctx_with_cas(
                ctx.len(),
                &infer_with_cas(ctx, proof, Multiplicity::Zero, cas, visited, ext_depth)?,
                MAX_EVAL_STEPS,
                cas,
            )?;

            let (eq_ty, prf_lhs, prf_rhs) = match prf_ty {
                Term::EqTy {
                    ty,
                    lhs: pl,
                    rhs: pr,
                } => (ty, pl, pr),
                _ => return Err(KernelError::TypeMismatch),
            };

            if !definitional_eq_in_ctx_with_cas(ctx.len(), lhs, &prf_lhs, cas)?
                || !definitional_eq_in_ctx_with_cas(ctx.len(), rhs, &prf_rhs, cas)?
            {
                return Err(KernelError::TypeMismatch);
            }

            let proof_binder_ty = Term::EqTy {
                ty: Box::new(shift_with_cas(&eq_ty, 0, 1, cas)?),
                lhs: Box::new(Term::Var(0)),
                rhs: Box::new(shift_with_cas(&prf_rhs, 0, 1, cas)?),
            };
            ctx.push((*eq_ty).clone(), Multiplicity::Zero);
            ctx.push(proof_binder_ty, Multiplicity::Zero);
            let motive_ty = normalize_in_ctx_with_cas(
                ctx.len(),
                &infer_with_cas(ctx, motive, Multiplicity::Zero, cas, visited, ext_depth)?,
                MAX_EVAL_STEPS,
                cas,
            )?;
            let p_bind = ctx.pop()?;
            let x_bind = ctx.pop()?;
            ctx.check_top_linearity(&p_bind)?;
            ctx.check_top_linearity(&x_bind)?;
            if !matches!(motive_ty, Term::Universe(_)) {
                return Err(KernelError::ExpectedUniverse);
            }

            let refl_witness = Term::Refl {
                ty: eq_ty.clone(),
                term: prf_rhs.clone(),
            };

            let shifted_refl = shift_with_cas(&refl_witness, 0, 1, cas)?;
            let motive_at_refl_p = subst_zero_with_cas(motive, &shifted_refl, cas)?;
            let expected_refl_ty = subst_zero_with_cas(&motive_at_refl_p, &prf_rhs, cas)?;
            let actual_refl_ty = infer_with_cas(ctx, on_refl, req_mult, cas, visited, ext_depth)?;
            if !definitional_eq_in_ctx_with_cas(ctx.len(), &actual_refl_ty, &expected_refl_ty, cas)?
            {
                return Err(KernelError::TypeMismatch);
            }

            let shifted_proof = shift_with_cas(proof, 0, 1, cas)?;
            let out_with_proof = subst_zero_with_cas(motive, &shifted_proof, cas)?;
            let res_ty = subst_zero_with_cas(&out_with_proof, lhs, cas)?;
            normalize_in_ctx_with_cas(ctx.len(), &res_ty, MAX_EVAL_STEPS, cas)
        }
        Term::PrimTy(_) => Ok(Term::Universe(0)),
        Term::PrimLit(val) => Ok(Term::PrimTy(val.kind())),
        Term::PrimOp {
            op,
            type_args,
            args,
        } => infer_prim_op(ctx, *op, type_args, args, req_mult, cas, visited, ext_depth),
        Term::WorldTy | Term::StringTy => Ok(Term::Universe(0)),
        Term::StringLit(_) => Ok(Term::StringTy),

        Term::External(term_ref) => match cas {
            Some(store) => {
                resolve_and_infer_external(ctx, store, *term_ref, req_mult, visited, ext_depth)
            }
            None => Err(KernelError::ExternalLookupFailed(
                "CAS store not provided to resolve Term::External".to_string(),
            )),
        },
        Term::Sigma {
            mult,
            fst_ty,
            snd_ty,
        } => {
            let fst_u_ty = normalize_in_ctx_with_cas(
                ctx.len(),
                &infer_with_cas(ctx, fst_ty, Multiplicity::Zero, cas, visited, ext_depth)?,
                MAX_EVAL_STEPS,
                cas,
            )?;
            let fst_u = match fst_u_ty {
                Term::Universe(u) => u,
                _ => return Err(KernelError::ExpectedUniverse),
            };

            ctx.push((**fst_ty).clone(), *mult);
            let snd_u_ty = normalize_in_ctx_with_cas(
                ctx.len(),
                &infer_with_cas(ctx, snd_ty, Multiplicity::Zero, cas, visited, ext_depth)?,
                MAX_EVAL_STEPS,
                cas,
            )?;
            let _ = ctx.pop()?;

            let snd_u = match snd_u_ty {
                Term::Universe(u) => u,
                _ => return Err(KernelError::ExpectedUniverse),
            };

            Ok(Term::Universe(fst_u.max(snd_u)))
        }
        Term::Pair { mult, ty, fst, snd } => {
            let _ = infer_with_cas(ctx, ty, Multiplicity::Zero, cas, visited, ext_depth)?;
            let norm_ty = normalize_in_ctx_with_cas(ctx.len(), ty, MAX_EVAL_STEPS, cas)?;
            let (sig_mult, fst_ty, snd_ty) = match norm_ty {
                Term::Sigma {
                    mult: sm,
                    fst_ty,
                    snd_ty,
                } => (sm, fst_ty, snd_ty),
                _ => return Err(KernelError::TypeMismatch),
            };

            if sig_mult != *mult {
                return Err(KernelError::MultiplicityMismatch {
                    expected: sig_mult,
                    actual: *mult,
                });
            }

            let fst_req = mult_scale(req_mult, *mult);
            reject_shared_buffer(ctx.len(), fst_req, &fst_ty, cas)?;
            let inferred_fst_ty = infer_with_cas(ctx, fst, fst_req, cas, visited, ext_depth)?;
            if !definitional_eq_in_ctx_with_cas(ctx.len(), &inferred_fst_ty, &fst_ty, cas)? {
                return Err(KernelError::TypeMismatch);
            }
            if instantiates_buffer(ctx.len(), &fst_ty, fst, cas)? {
                return Err(KernelError::LinearityViolation);
            }
            if term_has_fix(fst, cas)? && occurs_var_zero(&snd_ty, cas)? {
                return Err(KernelError::NonTotalInErasedContext);
            }

            let expected_snd_ty = subst_zero_with_cas(&snd_ty, fst, cas)?;
            reject_shared_buffer(ctx.len(), req_mult, &expected_snd_ty, cas)?;
            let inferred_snd_ty = infer_with_cas(ctx, snd, req_mult, cas, visited, ext_depth)?;
            if !definitional_eq_in_ctx_with_cas(ctx.len(), &inferred_snd_ty, &expected_snd_ty, cas)?
            {
                return Err(KernelError::TypeMismatch);
            }

            Ok(Term::Sigma {
                mult: sig_mult,
                fst_ty,
                snd_ty,
            })
        }
        Term::SigmaElim {
            motive,
            body,
            scrutinee,
        } => {
            let scr_ty = normalize_in_ctx_with_cas(
                ctx.len(),
                &infer_with_cas(ctx, scrutinee, req_mult, cas, visited, ext_depth)?,
                MAX_EVAL_STEPS,
                cas,
            )?;
            let (sig_mult, fst_ty, snd_ty) = match scr_ty {
                Term::Sigma {
                    mult: sm,
                    fst_ty,
                    snd_ty,
                } => (sm, fst_ty, snd_ty),
                _ => return Err(KernelError::TypeMismatch),
            };
            let scr_has_fix = term_has_fix(scrutinee, cas)?;
            if scr_has_fix && occurs_var_zero(motive, cas)? {
                return Err(KernelError::NonTotalInErasedContext);
            }

            let sigma_ty = Term::Sigma {
                mult: sig_mult,
                fst_ty: fst_ty.clone(),
                snd_ty: snd_ty.clone(),
            };
            ctx.push(sigma_ty.clone(), Multiplicity::Zero);
            let motive_ty = normalize_in_ctx_with_cas(
                ctx.len(),
                &infer_with_cas(ctx, motive, Multiplicity::Zero, cas, visited, ext_depth)?,
                MAX_EVAL_STEPS,
                cas,
            )?;
            let m_bind = ctx.pop()?;
            ctx.check_top_linearity(&m_bind)?;
            if !matches!(motive_ty, Term::Universe(_)) {
                return Err(KernelError::ExpectedUniverse);
            }

            let x_mult = mult_scale(req_mult, sig_mult);
            reject_shared_buffer(ctx.len(), x_mult, &fst_ty, cas)?;
            reject_shared_buffer(ctx.len() + 1, req_mult, &snd_ty, cas)?;
            ctx.push((*fst_ty).clone(), x_mult);
            ctx.push((*snd_ty).clone(), req_mult);
            let body_ty = infer_with_cas(ctx, body, req_mult, cas, visited, ext_depth)?;
            let y_bind = ctx.pop()?;
            let x_bind = ctx.pop()?;
            if !matches!(req_mult, Multiplicity::Zero) {
                ctx.check_top_linearity(&y_bind)?;
                ctx.check_top_linearity(&x_bind)?;
            }

            let motive_under_xy = shift_with_cas(motive, 1, 2, cas)?;
            let shifted_sigma = shift_with_cas(&sigma_ty, 0, 2, cas)?;
            let pair_xy = Term::Pair {
                mult: sig_mult,
                ty: Box::new(shifted_sigma),
                fst: Box::new(Term::Var(1)),
                snd: Box::new(Term::Var(0)),
            };
            let expected_body_ty = subst_zero_with_cas(&motive_under_xy, &pair_xy, cas)?;
            if !definitional_eq_in_ctx_with_cas(ctx.len() + 2, &body_ty, &expected_body_ty, cas)? {
                return Err(KernelError::TypeMismatch);
            }

            let res_ty = subst_zero_with_cas(motive, scrutinee, cas)?;
            let res_ty = normalize_in_ctx_with_cas(ctx.len(), &res_ty, MAX_EVAL_STEPS, cas)?;
            if scr_has_fix && term_has_fix(&res_ty, cas)? {
                return Err(KernelError::NonTotalInErasedContext);
            }
            Ok(res_ty)
        }
        Term::UnitTy => Ok(Term::Universe(0)),
        Term::UnitVal => Ok(Term::UnitTy),
        Term::UnitElim {
            motive,
            body,
            scrutinee,
        } => {
            ctx.push(Term::UnitTy, Multiplicity::Zero);
            let motive_ty = normalize_in_ctx_with_cas(
                ctx.len(),
                &infer_with_cas(ctx, motive, Multiplicity::Zero, cas, visited, ext_depth)?,
                MAX_EVAL_STEPS,
                cas,
            )?;
            let m_bind = ctx.pop()?;
            ctx.check_top_linearity(&m_bind)?;
            if !matches!(motive_ty, Term::Universe(_)) {
                return Err(KernelError::ExpectedUniverse);
            }

            let scr_ty = normalize_in_ctx_with_cas(
                ctx.len(),
                &infer_with_cas(ctx, scrutinee, req_mult, cas, visited, ext_depth)?,
                MAX_EVAL_STEPS,
                cas,
            )?;
            if scr_ty != Term::UnitTy {
                return Err(KernelError::TypeMismatch);
            }
            let scr_has_fix = term_has_fix(scrutinee, cas)?;
            if scr_has_fix && occurs_var_zero(motive, cas)? {
                return Err(KernelError::NonTotalInErasedContext);
            }

            let expected_body_ty = subst_zero_with_cas(motive, &Term::UnitVal, cas)?;
            let body_ty = infer_with_cas(ctx, body, req_mult, cas, visited, ext_depth)?;
            if !definitional_eq_in_ctx_with_cas(ctx.len(), &body_ty, &expected_body_ty, cas)? {
                return Err(KernelError::TypeMismatch);
            }

            let res_ty = subst_zero_with_cas(motive, scrutinee, cas)?;
            let res_ty = normalize_in_ctx_with_cas(ctx.len(), &res_ty, MAX_EVAL_STEPS, cas)?;
            if scr_has_fix && term_has_fix(&res_ty, cas)? {
                return Err(KernelError::NonTotalInErasedContext);
            }
            Ok(res_ty)
        }
        Term::EmptyTy => Ok(Term::Universe(0)),
        Term::EmptyElim {
            mult,
            motive,
            scrutinee,
        } => {
            if !matches!(req_mult, Multiplicity::Zero) && matches!(*mult, Multiplicity::Zero) {
                return Err(KernelError::LinearityViolation);
            }

            ctx.push(Term::EmptyTy, Multiplicity::Zero);
            let motive_ty = normalize_in_ctx_with_cas(
                ctx.len(),
                &infer_with_cas(ctx, motive, Multiplicity::Zero, cas, visited, ext_depth)?,
                MAX_EVAL_STEPS,
                cas,
            )?;
            let m_bind = ctx.pop()?;
            ctx.check_top_linearity(&m_bind)?;

            if !matches!(motive_ty, Term::Universe(_)) {
                return Err(KernelError::ExpectedUniverse);
            }

            let scr_mult = mult_scale(req_mult, *mult);
            let scr_ty = normalize_in_ctx_with_cas(
                ctx.len(),
                &infer_with_cas(ctx, scrutinee, scr_mult, cas, visited, ext_depth)?,
                MAX_EVAL_STEPS,
                cas,
            )?;
            if scr_ty != Term::EmptyTy {
                return Err(KernelError::TypeMismatch);
            }
            let scr_has_fix = term_has_fix(scrutinee, cas)?;
            if scr_has_fix && occurs_var_zero(motive, cas)? {
                return Err(KernelError::NonTotalInErasedContext);
            }

            if !matches!(req_mult, Multiplicity::Zero) {
                ctx.impossible = true;
            }
            let res_ty = subst_zero_with_cas(motive, scrutinee, cas)?;
            let res_ty = normalize_in_ctx_with_cas(ctx.len(), &res_ty, MAX_EVAL_STEPS, cas)?;
            if scr_has_fix && term_has_fix(&res_ty, cas)? {
                return Err(KernelError::NonTotalInErasedContext);
            }
            Ok(res_ty)
        }
        Term::IndTy {
            decl,
            params,
            indices,
        } => {
            let (_term_ref, ind_decl) = load_external_inductive(*decl, cas)?;
            if params.len() != ind_decl.num_params as usize
                || indices.len() != ind_decl.index_tys.len()
            {
                return Err(KernelError::TypeMismatch);
            }

            let mut applied_params = Vec::with_capacity(params.len());
            for ((_, expected_p_ty), p_val) in ind_decl.param_tys.iter().zip(params.iter()) {
                let inst_p_ty = subst_many_outer_with_cas(expected_p_ty, &applied_params, cas)?;
                let p_ty = infer_with_cas(ctx, p_val, Multiplicity::Zero, cas, visited, ext_depth)?;
                if !definitional_eq_in_ctx_with_cas(ctx.len(), &p_ty, &inst_p_ty, cas)? {
                    return Err(KernelError::TypeMismatch);
                }
                applied_params.push(p_val.clone());
            }

            let mut applied_all = applied_params;
            for (raw_idx_ty, idx_val) in ind_decl.index_tys.iter().zip(indices.iter()) {
                let inst_idx_ty = subst_many_outer_with_cas(raw_idx_ty, &applied_all, cas)?;
                let actual_idx_ty =
                    infer_with_cas(ctx, idx_val, Multiplicity::Zero, cas, visited, ext_depth)?;
                if !definitional_eq_in_ctx_with_cas(ctx.len(), &actual_idx_ty, &inst_idx_ty, cas)? {
                    return Err(KernelError::TypeMismatch);
                }
                applied_all.push(idx_val.clone());
            }

            Ok(Term::Universe(ind_decl.universe))
        }
        Term::Ctor {
            decl,
            ctor_idx,
            params,
            args,
        } => {
            let (term_ref, ind_decl) = load_external_inductive(*decl, cas)?;
            let ctor_decl = ind_decl
                .ctors
                .get(*ctor_idx as usize)
                .ok_or(KernelError::InvalidInductiveIndex)?;

            if params.len() != ind_decl.num_params as usize || args.len() != ctor_decl.fields.len()
            {
                return Err(KernelError::TypeMismatch);
            }

            let mut subst_env = Vec::with_capacity(params.len() + args.len());
            for ((_, expected_p_ty), p_val) in ind_decl.param_tys.iter().zip(params.iter()) {
                let inst_p_ty = subst_many_outer_with_cas(expected_p_ty, &subst_env, cas)?;
                let p_ty = infer_with_cas(ctx, p_val, Multiplicity::Zero, cas, visited, ext_depth)?;
                if !definitional_eq_in_ctx_with_cas(ctx.len(), &p_ty, &inst_p_ty, cas)? {
                    return Err(KernelError::TypeMismatch);
                }
                subst_env.push(p_val.clone());
            }

            for (field, (arg_mult, arg_val)) in ctor_decl.fields.iter().zip(args.iter()) {
                if *arg_mult != field.mult {
                    return Err(KernelError::MultiplicityMismatch {
                        expected: field.mult,
                        actual: *arg_mult,
                    });
                }
                let closed_f_ty = replace_local_ind_refs(&field.ty, 0, term_ref);
                let expected_f_ty = subst_many_outer_with_cas(&closed_f_ty, &subst_env, cas)?;
                let eff_mult = mult_scale(req_mult, field.mult);
                reject_shared_buffer(ctx.len(), eff_mult, &expected_f_ty, cas)?;
                let actual_f_ty = infer_with_cas(ctx, arg_val, eff_mult, cas, visited, ext_depth)?;
                if !definitional_eq_in_ctx_with_cas(ctx.len(), &actual_f_ty, &expected_f_ty, cas)? {
                    return Err(KernelError::TypeMismatch);
                }
                subst_env.push(arg_val.clone());
            }

            let mut out_indices = Vec::with_capacity(ctor_decl.ret_indices.len());
            for raw_ret in &ctor_decl.ret_indices {
                let closed_ret = replace_local_ind_refs(raw_ret, 0, term_ref);
                let inst_ret = subst_many_outer_with_cas(&closed_ret, &subst_env, cas)?;
                out_indices.push(normalize_in_ctx_with_cas(
                    ctx.len(),
                    &inst_ret,
                    MAX_EVAL_STEPS,
                    cas,
                )?);
            }

            Ok(Term::IndTy {
                decl: IndRef::External(term_ref),
                params: params.clone(),
                indices: out_indices,
            })
        }
        Term::IndElim {
            decl,
            params,
            motive,
            branches,
            scrutinee,
        } => {
            let (term_ref, ind_decl) = load_external_inductive(*decl, cas)?;
            let num_params = ind_decl.num_params as usize;
            let num_indices = ind_decl.index_tys.len();
            if params.len() != num_params || branches.len() != ind_decl.ctors.len() {
                return Err(KernelError::TypeMismatch);
            }

            let mut applied_params = Vec::with_capacity(num_params);
            for ((_, expected_p_ty), p_val) in ind_decl.param_tys.iter().zip(params.iter()) {
                let inst_p_ty = subst_many_outer_with_cas(expected_p_ty, &applied_params, cas)?;
                let p_ty = infer_with_cas(ctx, p_val, Multiplicity::Zero, cas, visited, ext_depth)?;
                if !definitional_eq_in_ctx_with_cas(ctx.len(), &p_ty, &inst_p_ty, cas)? {
                    return Err(KernelError::TypeMismatch);
                }
                applied_params.push(p_val.clone());
            }

            let mut idx_subst = applied_params.clone();
            for j in 0..num_indices {
                let inst_idx_ty =
                    subst_many_outer_with_cas(&ind_decl.index_tys[j], &idx_subst, cas)?;
                ctx.push(inst_idx_ty, Multiplicity::Zero);
                idx_subst = idx_subst
                    .into_iter()
                    .map(|t| shift_with_cas(&t, 0, 1, cas))
                    .collect::<Result<_, _>>()?;
                idx_subst.push(Term::Var(0));
            }
            let shifted_params_for_motive: Vec<Term> = params
                .iter()
                .map(|p| shift_with_cas(p, 0, num_indices as u32, cas))
                .collect::<Result<_, _>>()?;
            let idx_vars: Vec<Term> = (0..num_indices)
                .rev()
                .map(|k| Term::Var(k as u32))
                .collect();
            ctx.push(
                Term::IndTy {
                    decl: IndRef::External(term_ref),
                    params: shifted_params_for_motive,
                    indices: idx_vars,
                },
                Multiplicity::Zero,
            );
            let motive_ty = normalize_in_ctx_with_cas(
                ctx.len(),
                &infer_with_cas(ctx, motive, Multiplicity::Zero, cas, visited, ext_depth)?,
                MAX_EVAL_STEPS,
                cas,
            )?;
            for _ in 0..=num_indices {
                let b = ctx.pop()?;
                ctx.check_top_linearity(&b)?;
            }

            if !matches!(motive_ty, Term::Universe(_)) {
                return Err(KernelError::ExpectedUniverse);
            }

            let scr_ty = normalize_in_ctx_with_cas(
                ctx.len(),
                &infer_with_cas(ctx, scrutinee, req_mult, cas, visited, ext_depth)?,
                MAX_EVAL_STEPS,
                cas,
            )?;
            let (scr_decl, scr_params, scr_indices) = match scr_ty {
                Term::IndTy {
                    decl: d,
                    params: sp,
                    indices: si,
                } => (d, sp, si),
                _ => return Err(KernelError::TypeMismatch),
            };
            if scr_decl != IndRef::External(term_ref)
                || scr_params.len() != params.len()
                || scr_indices.len() != num_indices
            {
                return Err(KernelError::TypeMismatch);
            }
            for (p_exp, p_act) in params.iter().zip(scr_params.iter()) {
                if !definitional_eq_in_ctx_with_cas(ctx.len(), p_exp, p_act, cas)? {
                    return Err(KernelError::TypeMismatch);
                }
            }
            let scr_has_fix = term_has_fix(scrutinee, cas)?;
            if scr_has_fix && occurs_any_free_below(motive, (num_indices + 1) as u32, cas)? {
                return Err(KernelError::NonTotalInErasedContext);
            }

            let mut branch_ctxs = Vec::with_capacity(ind_decl.ctors.len());
            for (k, (ctor_decl, branch_term)) in
                ind_decl.ctors.iter().zip(branches.iter()).enumerate()
            {
                let has_rec = ctor_decl.fields.iter().any(|f| f.is_recursive);

                let mut b_ctx = ctx.clone();
                let before_used: Vec<u32> = b_ctx.bindings.iter().map(|b| b.used).collect();
                let branch_ty = normalize_in_ctx_with_cas(
                    b_ctx.len(),
                    &infer_with_cas(&mut b_ctx, branch_term, req_mult, cas, visited, ext_depth)?,
                    MAX_EVAL_STEPS,
                    cas,
                )?;
                if has_rec {
                    b_ctx.enforce_no_linear_capture_above(
                        &before_used,
                        Multiplicity::Omega,
                        req_mult,
                    )?;
                }

                let num_fields = ctor_decl.fields.len();
                let num_ih = ctor_decl.fields.iter().filter(|f| f.is_recursive).count();
                let total_binders = (num_fields + num_ih) as u32;

                let mut cur_pi = branch_ty;
                let mut field_is_rec = Vec::with_capacity(num_fields);
                let mut field_orig_mult = Vec::with_capacity(num_fields);
                let mut field_subst = params.clone();

                for (f_idx, field) in ctor_decl.fields.iter().enumerate() {
                    let (dom_mult, dom_ty, cod) = match cur_pi {
                        Term::Pi {
                            mult,
                            domain,
                            codomain,
                        } => (mult, *domain, *codomain),
                        _ => return Err(KernelError::ExpectedPi),
                    };

                    let expected_field_mult =
                        if field.is_recursive && matches!(field.mult, Multiplicity::One) {
                            Multiplicity::Zero
                        } else {
                            mult_scale(req_mult, field.mult)
                        };
                    if dom_mult != expected_field_mult {
                        return Err(KernelError::MultiplicityMismatch {
                            expected: expected_field_mult,
                            actual: dom_mult,
                        });
                    }
                    let closed_dom = replace_local_ind_refs(&field.ty, 0, term_ref);
                    let expected_dom = subst_many_outer_with_cas(&closed_dom, &field_subst, cas)?;
                    if !definitional_eq_in_ctx_with_cas(
                        b_ctx.len() + f_idx,
                        &dom_ty,
                        &expected_dom,
                        cas,
                    )? {
                        return Err(KernelError::TypeMismatch);
                    }
                    field_is_rec.push(field.is_recursive);
                    field_orig_mult.push(field.mult);
                    field_subst = field_subst
                        .into_iter()
                        .map(|t| shift_with_cas(&t, 0, 1, cas))
                        .collect::<Result<_, _>>()?;
                    field_subst.push(Term::Var(0));
                    cur_pi = cod;
                }

                let mut ih_seen = 0usize;
                for (f_idx, &is_rec) in field_is_rec.iter().enumerate() {
                    if !is_rec {
                        continue;
                    }
                    let (ih_mult, ih_dom, cod) = match cur_pi {
                        Term::Pi {
                            mult,
                            domain,
                            codomain,
                        } => (mult, *domain, *codomain),
                        _ => return Err(KernelError::ExpectedPi),
                    };

                    let expected_ih_mult = mult_scale(req_mult, field_orig_mult[f_idx]);
                    if ih_mult != expected_ih_mult {
                        return Err(KernelError::MultiplicityMismatch {
                            expected: expected_ih_mult,
                            actual: ih_mult,
                        });
                    }
                    let binders_so_far = (num_fields + ih_seen) as u32;
                    let arg_var = Term::Var(binders_so_far - 1 - f_idx as u32);
                    let shifted_motive =
                        shift_with_cas(motive, (num_indices + 1) as u32, binders_so_far, cas)?;

                    let mut rec_field_subst: Vec<Term> = params
                        .iter()
                        .map(|p| shift_with_cas(p, 0, binders_so_far, cas))
                        .collect::<Result<_, _>>()?;
                    for prev_f in 0..f_idx {
                        let dist = binders_so_far - 1 - prev_f as u32;
                        rec_field_subst.push(Term::Var(dist));
                    }
                    let closed_rec_ty =
                        replace_local_ind_refs(&ctor_decl.fields[f_idx].ty, 0, term_ref);
                    let inst_rec_ty =
                        subst_many_outer_with_cas(&closed_rec_ty, &rec_field_subst, cas)?;
                    let rec_indices = match normalize_in_ctx_with_cas(
                        b_ctx.len() + binders_so_far as usize,
                        &inst_rec_ty,
                        MAX_EVAL_STEPS,
                        cas,
                    )? {
                        Term::IndTy { indices, .. } => indices,
                        _ => Vec::new(),
                    };
                    let mut ih_args = rec_indices;
                    ih_args.push(arg_var);
                    let expected_ih_ty = subst_many_outer_with_cas(&shifted_motive, &ih_args, cas)?;
                    if !definitional_eq_in_ctx_with_cas(
                        b_ctx.len() + binders_so_far as usize,
                        &ih_dom,
                        &expected_ih_ty,
                        cas,
                    )? {
                        return Err(KernelError::TypeMismatch);
                    }
                    ih_seen += 1;
                    cur_pi = cod;
                }

                let mut ret_subst = params
                    .iter()
                    .map(|p| shift_with_cas(p, 0, total_binders, cas))
                    .collect::<Result<Vec<_>, _>>()?;
                for f_idx in 0..num_fields {
                    let var_dist = total_binders - 1 - f_idx as u32;
                    ret_subst.push(Term::Var(var_dist));
                }
                let mut ret_indices_shifted = Vec::with_capacity(ctor_decl.ret_indices.len());
                for raw_ret in &ctor_decl.ret_indices {
                    let closed_ret = replace_local_ind_refs(raw_ret, 0, term_ref);
                    let inst_ret = subst_many_outer_with_cas(&closed_ret, &ret_subst, cas)?;
                    ret_indices_shifted.push(inst_ret);
                }
                let shifted_params: Vec<Term> = params
                    .iter()
                    .map(|p| shift_with_cas(p, 0, total_binders, cas))
                    .collect::<Result<_, _>>()?;

                let ctor_args: Vec<(Multiplicity, Term)> = (0..num_fields)
                    .map(|f_idx| {
                        let var_dist = total_binders - 1 - f_idx as u32;
                        (field_orig_mult[f_idx], Term::Var(var_dist))
                    })
                    .collect();
                let ctor_term = Term::Ctor {
                    decl: IndRef::External(term_ref),
                    ctor_idx: k as u32,
                    params: shifted_params,
                    args: ctor_args,
                };
                let shifted_motive_out =
                    shift_with_cas(motive, (num_indices + 1) as u32, total_binders, cas)?;
                let mut out_motive_args = ret_indices_shifted;
                out_motive_args.push(ctor_term);
                let expected_ret =
                    subst_many_outer_with_cas(&shifted_motive_out, &out_motive_args, cas)?;
                if !definitional_eq_in_ctx_with_cas(
                    b_ctx.len() + total_binders as usize,
                    &cur_pi,
                    &expected_ret,
                    cas,
                )? {
                    return Err(KernelError::TypeMismatch);
                }
                branch_ctxs.push(b_ctx);
            }

            let was_impossible = ctx.impossible;
            ctx.reconcile_linear_branches_nary(&branch_ctxs)?;
            if matches!(req_mult, Multiplicity::Zero) {
                ctx.impossible = was_impossible;
            }
            let mut final_motive_args = scr_indices;
            final_motive_args.push((**scrutinee).clone());
            let res_ty = subst_many_outer_with_cas(motive, &final_motive_args, cas)?;
            let res_ty = normalize_in_ctx_with_cas(ctx.len(), &res_ty, MAX_EVAL_STEPS, cas)?;
            if scr_has_fix && term_has_fix(&res_ty, cas)? {
                return Err(KernelError::NonTotalInErasedContext);
            }
            Ok(res_ty)
        }
        Term::Fix { ty, body } => {
            if matches!(req_mult, Multiplicity::Zero) {
                return Err(KernelError::NonTotalInErasedContext);
            }

            let ty_univ = normalize_in_ctx_with_cas(
                ctx.len(),
                &infer_with_cas(ctx, ty, Multiplicity::Zero, cas, visited, ext_depth)?,
                MAX_EVAL_STEPS,
                cas,
            )?;
            if !matches!(ty_univ, Term::Universe(_)) {
                return Err(KernelError::ExpectedUniverse);
            }

            let norm_ty = normalize_in_ctx_with_cas(ctx.len(), ty, MAX_EVAL_STEPS, cas)?;

            let linear_buf_tys = validate_fix_world_signature(ctx.len(), &norm_ty, cas)?;

            let before_used: Vec<u32> = ctx.bindings.iter().map(|b| b.used).collect();
            ctx.push((**ty).clone(), Multiplicity::Omega);

            let expected_body_ty = shift_with_cas(&norm_ty, 0, 1, cas)?;
            let types_match = if linear_buf_tys.is_empty() {
                let body_ty =
                    infer_with_cas(ctx, body, Multiplicity::Omega, cas, visited, ext_depth)?;
                definitional_eq_in_ctx_with_cas(ctx.len(), &body_ty, &expected_body_ty, cas)?
            } else {
                check_fix_buffer_body(ctx, body, &expected_body_ty, cas, visited, ext_depth)?
            };
            let _ = ctx.pop()?;
            ctx.enforce_no_linear_capture_above(
                &before_used,
                Multiplicity::Omega,
                Multiplicity::Omega,
            )?;

            if !types_match {
                return Err(KernelError::TypeMismatch);
            }

            Ok(norm_ty)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn infer_app(
    ctx: &mut Context,
    mult: Multiplicity,
    func: &Term,
    arg: &Term,
    req_mult: Multiplicity,
    cas: Option<&CasStore>,
    visited: &mut HashSet<[u8; 32]>,
    ext_depth: usize,
    is_head: bool,
) -> Result<(Term, bool), KernelError> {
    let (head_ty, pending_buffer) = match func {
        Term::App {
            mult: inner_mult,
            func: inner_func,
            arg: inner_arg,
        } => infer_app(
            ctx,
            *inner_mult,
            inner_func,
            inner_arg,
            req_mult,
            cas,
            visited,
            ext_depth,
            true,
        )?,
        _ => (
            infer_with_cas(ctx, func, req_mult, cas, visited, ext_depth)?,
            false,
        ),
    };
    let fn_ty = normalize_in_ctx_with_cas(ctx.len(), &head_ty, MAX_EVAL_STEPS, cas)?;
    match fn_ty {
        Term::Pi {
            mult: pi_mult,
            domain,
            codomain,
        } => {
            if pi_mult != mult {
                return Err(KernelError::MultiplicityMismatch {
                    expected: pi_mult,
                    actual: mult,
                });
            }
            let arg_mult = mult_scale(req_mult, mult);

            reject_shared_buffer(ctx.len(), arg_mult, &domain, cas)?;
            let arg_ty = infer_with_cas(ctx, arg, arg_mult, cas, visited, ext_depth)?;
            if !definitional_eq_in_ctx_with_cas(ctx.len(), &arg_ty, &domain, cas)? {
                return Err(KernelError::TypeMismatch);
            }
            if instantiates_buffer(ctx.len(), &domain, arg, cas)? {
                return Err(KernelError::LinearityViolation);
            }

            let arg_has_fix = term_has_fix(arg, cas)?;
            if arg_has_fix && (term_has_fix(&codomain, cas)? || occurs_var_zero(&codomain, cas)?) {
                return Err(KernelError::NonTotalInErasedContext);
            }
            let res_ty = normalize_in_ctx_with_cas(
                ctx.len(),
                &subst_zero_with_cas(&codomain, arg, cas)?,
                MAX_EVAL_STEPS,
                cas,
            )?;

            if arg_has_fix && term_has_fix(&res_ty, cas)? {
                return Err(KernelError::NonTotalInErasedContext);
            }

            let holds_buffer = !matches!(req_mult, Multiplicity::Zero)
                && (pending_buffer
                    || (!matches!(mult, Multiplicity::Zero)
                        && holds_linear_buffer(ctx.len(), &domain, cas)?));
            if holds_buffer && !is_head && matches!(res_ty, Term::Pi { .. }) {
                return Err(KernelError::LinearityViolation);
            }

            Ok((res_ty, holds_buffer))
        }
        _ => Err(KernelError::ExpectedPi),
    }
}

fn instantiates_buffer(
    ctx_len: usize,
    domain: &Term,
    arg: &Term,
    cas: Option<&CasStore>,
) -> Result<bool, KernelError> {
    let mut binders = Vec::new();
    let mut cur = domain;
    while let Term::Pi { mult, codomain, .. } = cur {
        binders.push(*mult);
        cur = codomain;
    }
    if !matches!(cur, Term::Universe(_)) {
        return Ok(false);
    }

    let n = binders.len();
    let mut applied = shift_with_cas(arg, 0, n as u32, cas)?;
    for (i, mult) in binders.into_iter().enumerate() {
        applied = Term::App {
            mult,
            func: Box::new(applied),
            arg: Box::new(Term::Var((n - 1 - i) as u32)),
        };
    }
    holds_linear_buffer(ctx_len + n, &applied, cas)
}

#[allow(clippy::too_many_arguments)]
fn infer_prim_op(
    ctx: &mut Context,
    op: BuiltinOp,
    type_args: &[Term],
    args: &[Term],
    req_mult: Multiplicity,
    cas: Option<&CasStore>,
    visited: &mut HashSet<[u8; 32]>,
    ext_depth: usize,
) -> Result<Term, KernelError> {
    if matches!(req_mult, Multiplicity::Zero) {
        for a in args {
            if term_has_fix(a, cas)? {
                return Err(KernelError::NonTotalInErasedContext);
            }
        }
    }

    let touches_buffer = matches!(
        op,
        BuiltinOp::BytesNew
            | BuiltinOp::BytesLen
            | BuiltinOp::BytesGetU8
            | BuiltinOp::BytesSetU8
            | BuiltinOp::BytesSlice
            | BuiltinOp::BytesFreeze
            | BuiltinOp::BytesDrop
            | BuiltinOp::ArrNew
            | BuiltinOp::ArrLen
            | BuiltinOp::ArrGet
            | BuiltinOp::ArrSet
            | BuiltinOp::ArrFreeze
            | BuiltinOp::ArrDrop
            | BuiltinOp::StrFromBytes
    );
    if touches_buffer && matches!(req_mult, Multiplicity::Omega) {
        return Err(KernelError::LinearityViolation);
    }

    for t_arg in type_args {
        let sort = normalize_in_ctx_with_cas(
            ctx.len(),
            &infer_with_cas(ctx, t_arg, Multiplicity::Zero, cas, visited, ext_depth)?,
            MAX_EVAL_STEPS,
            cas,
        )?;
        if !matches!(sort, Term::Universe(_)) {
            return Err(KernelError::ExpectedUniverse);
        }
    }

    let u8_ty = || Term::PrimTy(PrimKind::U8);
    let u64_ty = || Term::PrimTy(PrimKind::U64);
    let bytes = || Term::PrimTy(PrimKind::Bytes);
    let mut_arr = || Term::PrimTy(PrimKind::MutArray);
    let frozen = || Term::PrimTy(PrimKind::Array);
    let string = || Term::PrimTy(PrimKind::StringDyn);

    let pair = |mult: Multiplicity, fst: Term, snd: Term| Term::Sigma {
        mult,
        fst_ty: Box::new(fst),
        snd_ty: Box::new(snd),
    };
    let lin = mult_scale(req_mult, Multiplicity::One);

    let expected_type_args = usize::from(matches!(
        op,
        BuiltinOp::ArrNew
            | BuiltinOp::ArrLen
            | BuiltinOp::ArrGet
            | BuiltinOp::ArrSet
            | BuiltinOp::ArrFreeze
            | BuiltinOp::ArrDrop
    ));
    if type_args.len() != expected_type_args {
        return Err(KernelError::TypeMismatch);
    }
    for elem_ty in type_args {
        if !definitional_eq_in_ctx_with_cas(ctx.len(), elem_ty, &u64_ty(), cas)? {
            return Err(KernelError::TypeMismatch);
        }
    }

    let (params, result): (Vec<(Term, Multiplicity)>, Term) = match op {
        BuiltinOp::Add(k)
        | BuiltinOp::Sub(k)
        | BuiltinOp::Mul(k)
        | BuiltinOp::Div(k)
        | BuiltinOp::Rem(k)
            if k.is_numeric_scalar() =>
        {
            let t = Term::PrimTy(k);
            (vec![(t.clone(), req_mult), (t.clone(), req_mult)], t)
        }
        BuiltinOp::BitAnd(k)
        | BuiltinOp::BitOr(k)
        | BuiltinOp::BitXor(k)
        | BuiltinOp::Shl(k)
        | BuiltinOp::Shr(k)
            if k.is_integer_scalar() =>
        {
            let t = Term::PrimTy(k);
            (vec![(t.clone(), req_mult), (t.clone(), req_mult)], t)
        }
        BuiltinOp::Eq(k) | BuiltinOp::Lt(k) | BuiltinOp::Le(k) if k.is_numeric_scalar() => {
            let t = Term::PrimTy(k);
            (vec![(t.clone(), req_mult), (t, req_mult)], Term::BoolTy)
        }

        BuiltinOp::Add(_)
        | BuiltinOp::Sub(_)
        | BuiltinOp::Mul(_)
        | BuiltinOp::Div(_)
        | BuiltinOp::Rem(_)
        | BuiltinOp::BitAnd(_)
        | BuiltinOp::BitOr(_)
        | BuiltinOp::BitXor(_)
        | BuiltinOp::Shl(_)
        | BuiltinOp::Shr(_)
        | BuiltinOp::Eq(_)
        | BuiltinOp::Lt(_)
        | BuiltinOp::Le(_) => return Err(KernelError::TypeMismatch),

        BuiltinOp::BytesNew => (vec![(u64_ty(), req_mult)], bytes()),
        BuiltinOp::BytesLen => (
            vec![(bytes(), lin)],
            pair(Multiplicity::Omega, u64_ty(), bytes()),
        ),
        BuiltinOp::BytesGetU8 => (
            vec![(bytes(), lin), (u64_ty(), req_mult)],
            pair(Multiplicity::Omega, u8_ty(), bytes()),
        ),
        BuiltinOp::BytesSetU8 => (
            vec![(bytes(), lin), (u64_ty(), req_mult), (u8_ty(), req_mult)],
            bytes(),
        ),
        BuiltinOp::BytesSlice => (
            vec![(bytes(), lin), (u64_ty(), req_mult), (u64_ty(), req_mult)],
            pair(Multiplicity::One, bytes(), bytes()),
        ),
        BuiltinOp::BytesFreeze => (vec![(bytes(), lin)], frozen()),
        BuiltinOp::BytesDrop => (vec![(bytes(), lin)], Term::UnitTy),

        BuiltinOp::ArrNew => (vec![(u64_ty(), req_mult), (u64_ty(), req_mult)], mut_arr()),
        BuiltinOp::ArrLen => (
            vec![(mut_arr(), lin)],
            pair(Multiplicity::Omega, u64_ty(), mut_arr()),
        ),
        BuiltinOp::ArrGet => (
            vec![(mut_arr(), lin), (u64_ty(), req_mult)],
            pair(Multiplicity::Omega, u64_ty(), mut_arr()),
        ),
        BuiltinOp::ArrSet => (
            vec![(mut_arr(), lin), (u64_ty(), req_mult), (u64_ty(), req_mult)],
            mut_arr(),
        ),
        BuiltinOp::ArrFreeze => (vec![(mut_arr(), lin)], frozen()),
        BuiltinOp::ArrDrop => (vec![(mut_arr(), lin)], Term::UnitTy),

        BuiltinOp::StrLenBytes => (vec![(string(), req_mult)], u64_ty()),
        BuiltinOp::StrConcat => (vec![(string(), req_mult), (string(), req_mult)], string()),
        BuiltinOp::StrSlice => (
            vec![
                (string(), req_mult),
                (u64_ty(), req_mult),
                (u64_ty(), req_mult),
            ],
            string(),
        ),
        BuiltinOp::StrFromBytes => (
            vec![(bytes(), lin)],
            pair(Multiplicity::Omega, string(), bytes()),
        ),
    };

    if args.len() != params.len() {
        return Err(KernelError::TypeMismatch);
    }
    for (arg, (expected_ty, arg_mult)) in args.iter().zip(params) {
        let arg_ty = infer_with_cas(ctx, arg, arg_mult, cas, visited, ext_depth)?;
        if !definitional_eq_in_ctx_with_cas(ctx.len(), &arg_ty, &expected_ty, cas)? {
            return Err(KernelError::TypeMismatch);
        }
    }

    Ok(result)
}

fn check_fix_buffer_body(
    ctx: &mut Context,
    body: &Term,
    expected_ty: &Term,
    cas: Option<&CasStore>,
    visited: &mut HashSet<[u8; 32]>,
    ext_depth: usize,
) -> Result<bool, KernelError> {
    let saved_impossible = ctx.impossible;
    let mut cur_body = body;
    let mut cur_ty = expected_ty.clone();
    let mut pushed = 0usize;
    while let Term::Pi {
        mult,
        domain,
        codomain,
    } = cur_ty
    {
        let Term::Lam {
            mult: lam_mult,
            domain: lam_domain,
            body: lam_body,
        } = cur_body
        else {
            return Err(KernelError::ExpectedPi);
        };
        if *lam_mult != mult {
            return Err(KernelError::MultiplicityMismatch {
                expected: mult,
                actual: *lam_mult,
            });
        }
        let _ = infer_with_cas(ctx, lam_domain, Multiplicity::Zero, cas, visited, ext_depth)?;
        if !definitional_eq_in_ctx_with_cas(ctx.len(), lam_domain, &domain, cas)? {
            return Err(KernelError::TypeMismatch);
        }
        ctx.push((**lam_domain).clone(), mult);
        pushed += 1;
        cur_body = lam_body;
        cur_ty = *codomain;
    }

    let body_ty = infer_with_cas(ctx, cur_body, Multiplicity::One, cas, visited, ext_depth)?;
    let types_match = definitional_eq_in_ctx_with_cas(ctx.len(), &body_ty, &cur_ty, cas)?;
    for _ in 0..pushed {
        let binding = ctx.pop()?;
        ctx.check_top_linearity(&binding)?;
    }
    ctx.impossible = saved_impossible;
    Ok(types_match)
}

/// Enforces the `%World` effect barrier on `Term::Fix`: general recursion is only permitted
/// in signatures terminating in `(1 w : %World) -> (1 res : R) * %World`, returning the
/// ordered list of linear buffer parameters that `R` must thread back out.
fn validate_fix_world_signature(
    mut depth: usize,
    ty: &Term,
    cas: Option<&CasStore>,
) -> Result<Vec<Term>, KernelError> {
    let mut linear_buf_tys = Vec::new();
    let mut cur = ty.clone();
    loop {
        match cur {
            Term::Pi {
                mult,
                domain,
                codomain,
            } => {
                let norm_dom = normalize_in_ctx_with_cas(depth, &domain, MAX_EVAL_STEPS, cas)?;
                if norm_dom == Term::WorldTy {
                    if !matches!(mult, Multiplicity::One) {
                        return Err(KernelError::LinearityViolation);
                    }
                    let norm_cod =
                        normalize_in_ctx_with_cas(depth + 1, &codomain, MAX_EVAL_STEPS, cas)?;
                    match norm_cod {
                        Term::Sigma {
                            mult: sig_mult,
                            fst_ty,
                            snd_ty,
                        } if matches!(sig_mult, Multiplicity::One) => {
                            let norm_fst =
                                normalize_in_ctx_with_cas(depth + 1, &fst_ty, MAX_EVAL_STEPS, cas)?;
                            let norm_snd =
                                normalize_in_ctx_with_cas(depth + 2, &snd_ty, MAX_EVAL_STEPS, cas)?;

                            if occurs_world_ty(&norm_fst) || norm_snd != Term::WorldTy {
                                return Err(KernelError::LinearityViolation);
                            }
                            if !returns_buffers(&norm_fst, &linear_buf_tys) {
                                return Err(KernelError::LinearityViolation);
                            }
                            return Ok(linear_buf_tys);
                        }
                        _ => return Err(KernelError::LinearityViolation),
                    }
                } else {
                    if occurs_world_ty(&norm_dom)
                        || occurs_universe(&norm_dom)
                        || matches!(norm_dom, Term::External(_))
                    {
                        return Err(KernelError::LinearityViolation);
                    }
                    if matches!(mult, Multiplicity::One)
                        && matches!(norm_dom, Term::PrimTy(PrimKind::Bytes | PrimKind::MutArray))
                    {
                        linear_buf_tys.push(norm_dom);
                    }
                    depth += 1;
                    cur = normalize_in_ctx_with_cas(depth, &codomain, MAX_EVAL_STEPS, cas)?;
                }
            }
            _ => return Err(KernelError::LinearityViolation),
        }
    }
}

fn returns_buffers(res: &Term, bufs: &[Term]) -> bool {
    let mut cur = res;
    for (i, buf) in bufs.iter().enumerate() {
        let is_last = i + 1 == bufs.len();
        match cur {
            t if is_last && t == buf => return true,
            Term::Sigma {
                mult: Multiplicity::One,
                fst_ty,
                snd_ty,
            } if **fst_ty == *buf => cur = snd_ty,
            _ => return false,
        }
    }
    true
}

fn resolve_ind_num_indices(decl: IndRef, cas: Option<&CasStore>) -> Result<u32, KernelError> {
    match decl {
        IndRef::Local(_) => Err(KernelError::InvalidInductiveIndex),
        IndRef::External(r) => {
            let store = cas.ok_or_else(|| {
                KernelError::ExternalLookupFailed(
                    "CAS store not provided to resolve IndElim.motive arity".to_string(),
                )
            })?;

            let block = store.get_inductive_block(r.0)?;
            let ind_decl = block
                .decls
                .first()
                .ok_or(KernelError::InvalidInductiveIndex)?;
            Ok(ind_decl.index_tys.len() as u32)
        }
    }
}

fn load_external_inductive(
    decl: IndRef,
    cas: Option<&CasStore>,
) -> Result<(TermRef, crate::cas::InductiveDecl), KernelError> {
    let term_ref = match decl {
        IndRef::Local(_) => return Err(KernelError::InvalidInductiveIndex),
        IndRef::External(r) => r,
    };
    let store = cas.ok_or_else(|| {
        KernelError::ExternalLookupFailed(
            "CAS store not provided to resolve inductive family".to_string(),
        )
    })?;

    let block = store.get_inductive_block(term_ref.0)?;
    validate_inductive_block(&block, Some(store))?;
    if block.decls.len() != 1 {
        return Err(KernelError::InvalidInductiveIndex);
    }
    let ind_decl = block
        .decls
        .into_iter()
        .next()
        .ok_or(KernelError::InvalidInductiveIndex)?;
    Ok((term_ref, ind_decl))
}

fn subst_many_outer_with_cas(
    target: &Term,
    values: &[Term],
    cas: Option<&CasStore>,
) -> Result<Term, KernelError> {
    let mut cur = target.clone();
    for (i, val) in values.iter().enumerate().rev() {
        let lifted = shift_with_cas(val, 0, i as u32, cas)?;
        cur = subst_zero_with_cas(&cur, &lifted, cas)?;
    }
    Ok(cur)
}

#[allow(dead_code)]
fn subst_many_outer(target: &Term, values: &[Term]) -> Result<Term, KernelError> {
    subst_many_outer_with_cas(target, values, None)
}

fn replace_local_ind_refs(term: &Term, target_idx: u32, term_ref: TermRef) -> Term {
    match term {
        Term::Var(_)
        | Term::Universe(_)
        | Term::BoolTy
        | Term::BoolFalse
        | Term::BoolTrue
        | Term::NatTy
        | Term::NatZero
        | Term::WorldTy
        | Term::External(_)
        | Term::UnitTy
        | Term::UnitVal
        | Term::EmptyTy
        | Term::StringTy
        | Term::StringLit(_)
        | Term::PrimTy(_)
        | Term::PrimLit(_) => term.clone(),

        Term::Pi {
            mult,
            domain,
            codomain,
        } => Term::Pi {
            mult: *mult,
            domain: Box::new(replace_local_ind_refs(domain, target_idx, term_ref)),
            codomain: Box::new(replace_local_ind_refs(codomain, target_idx, term_ref)),
        },
        Term::Lam { mult, domain, body } => Term::Lam {
            mult: *mult,
            domain: Box::new(replace_local_ind_refs(domain, target_idx, term_ref)),
            body: Box::new(replace_local_ind_refs(body, target_idx, term_ref)),
        },
        Term::App { mult, func, arg } => Term::App {
            mult: *mult,
            func: Box::new(replace_local_ind_refs(func, target_idx, term_ref)),
            arg: Box::new(replace_local_ind_refs(arg, target_idx, term_ref)),
        },
        Term::BoolElim {
            motive,
            on_false,
            on_true,
            scrutinee,
        } => Term::BoolElim {
            motive: Box::new(replace_local_ind_refs(motive, target_idx, term_ref)),
            on_false: Box::new(replace_local_ind_refs(on_false, target_idx, term_ref)),
            on_true: Box::new(replace_local_ind_refs(on_true, target_idx, term_ref)),
            scrutinee: Box::new(replace_local_ind_refs(scrutinee, target_idx, term_ref)),
        },
        Term::NatSucc(pred) => {
            let mut depth = 1usize;
            let mut cur = pred.as_ref();
            while let Term::NatSucc(inner) = cur {
                depth += 1;
                cur = inner.as_ref();
            }
            let mut rebuilt = replace_local_ind_refs(cur, target_idx, term_ref);
            for _ in 0..depth {
                rebuilt = Term::NatSucc(Box::new(rebuilt));
            }
            rebuilt
        }
        Term::NatElim {
            motive,
            on_zero,
            on_succ,
            scrutinee,
        } => Term::NatElim {
            motive: Box::new(replace_local_ind_refs(motive, target_idx, term_ref)),
            on_zero: Box::new(replace_local_ind_refs(on_zero, target_idx, term_ref)),
            on_succ: Box::new(replace_local_ind_refs(on_succ, target_idx, term_ref)),
            scrutinee: Box::new(replace_local_ind_refs(scrutinee, target_idx, term_ref)),
        },
        Term::EqTy { ty, lhs, rhs } => Term::EqTy {
            ty: Box::new(replace_local_ind_refs(ty, target_idx, term_ref)),
            lhs: Box::new(replace_local_ind_refs(lhs, target_idx, term_ref)),
            rhs: Box::new(replace_local_ind_refs(rhs, target_idx, term_ref)),
        },
        Term::Refl { ty, term: inner } => Term::Refl {
            ty: Box::new(replace_local_ind_refs(ty, target_idx, term_ref)),
            term: Box::new(replace_local_ind_refs(inner, target_idx, term_ref)),
        },
        Term::EqElim {
            motive,
            on_refl,
            lhs,
            rhs,
            proof,
        } => Term::EqElim {
            motive: Box::new(replace_local_ind_refs(motive, target_idx, term_ref)),
            on_refl: Box::new(replace_local_ind_refs(on_refl, target_idx, term_ref)),
            lhs: Box::new(replace_local_ind_refs(lhs, target_idx, term_ref)),
            rhs: Box::new(replace_local_ind_refs(rhs, target_idx, term_ref)),
            proof: Box::new(replace_local_ind_refs(proof, target_idx, term_ref)),
        },
        Term::Sigma {
            mult,
            fst_ty,
            snd_ty,
        } => Term::Sigma {
            mult: *mult,
            fst_ty: Box::new(replace_local_ind_refs(fst_ty, target_idx, term_ref)),
            snd_ty: Box::new(replace_local_ind_refs(snd_ty, target_idx, term_ref)),
        },
        Term::Pair { mult, ty, fst, snd } => Term::Pair {
            mult: *mult,
            ty: Box::new(replace_local_ind_refs(ty, target_idx, term_ref)),
            fst: Box::new(replace_local_ind_refs(fst, target_idx, term_ref)),
            snd: Box::new(replace_local_ind_refs(snd, target_idx, term_ref)),
        },
        Term::SigmaElim {
            motive,
            body,
            scrutinee,
        } => Term::SigmaElim {
            motive: Box::new(replace_local_ind_refs(motive, target_idx, term_ref)),
            body: Box::new(replace_local_ind_refs(body, target_idx, term_ref)),
            scrutinee: Box::new(replace_local_ind_refs(scrutinee, target_idx, term_ref)),
        },
        Term::UnitElim {
            motive,
            body,
            scrutinee,
        } => Term::UnitElim {
            motive: Box::new(replace_local_ind_refs(motive, target_idx, term_ref)),
            body: Box::new(replace_local_ind_refs(body, target_idx, term_ref)),
            scrutinee: Box::new(replace_local_ind_refs(scrutinee, target_idx, term_ref)),
        },
        Term::EmptyElim {
            mult,
            motive,
            scrutinee,
        } => Term::EmptyElim {
            mult: *mult,
            motive: Box::new(replace_local_ind_refs(motive, target_idx, term_ref)),
            scrutinee: Box::new(replace_local_ind_refs(scrutinee, target_idx, term_ref)),
        },
        Term::IndTy {
            decl,
            params,
            indices,
        } => {
            let new_decl = match decl {
                IndRef::Local(i) if *i == target_idx => IndRef::External(term_ref),
                other => *other,
            };
            Term::IndTy {
                decl: new_decl,
                params: params
                    .iter()
                    .map(|p| replace_local_ind_refs(p, target_idx, term_ref))
                    .collect(),
                indices: indices
                    .iter()
                    .map(|idx| replace_local_ind_refs(idx, target_idx, term_ref))
                    .collect(),
            }
        }
        Term::Ctor {
            decl,
            ctor_idx,
            params,
            args,
        } => {
            let new_decl = match decl {
                IndRef::Local(i) if *i == target_idx => IndRef::External(term_ref),
                other => *other,
            };
            Term::Ctor {
                decl: new_decl,
                ctor_idx: *ctor_idx,
                params: params
                    .iter()
                    .map(|p| replace_local_ind_refs(p, target_idx, term_ref))
                    .collect(),
                args: args
                    .iter()
                    .map(|(m, a)| (*m, replace_local_ind_refs(a, target_idx, term_ref)))
                    .collect(),
            }
        }
        Term::IndElim {
            decl,
            params,
            motive,
            branches,
            scrutinee,
        } => {
            let new_decl = match decl {
                IndRef::Local(i) if *i == target_idx => IndRef::External(term_ref),
                other => *other,
            };
            Term::IndElim {
                decl: new_decl,
                params: params
                    .iter()
                    .map(|p| replace_local_ind_refs(p, target_idx, term_ref))
                    .collect(),
                motive: Box::new(replace_local_ind_refs(motive, target_idx, term_ref)),
                branches: branches
                    .iter()
                    .map(|b| replace_local_ind_refs(b, target_idx, term_ref))
                    .collect(),
                scrutinee: Box::new(replace_local_ind_refs(scrutinee, target_idx, term_ref)),
            }
        }
        Term::Fix { ty, body } => Term::Fix {
            ty: Box::new(replace_local_ind_refs(ty, target_idx, term_ref)),
            body: Box::new(replace_local_ind_refs(body, target_idx, term_ref)),
        },
        Term::PrimOp {
            op,
            type_args,
            args,
        } => Term::PrimOp {
            op: *op,
            type_args: type_args
                .iter()
                .map(|t| replace_local_ind_refs(t, target_idx, term_ref))
                .collect(),
            args: args
                .iter()
                .map(|t| replace_local_ind_refs(t, target_idx, term_ref))
                .collect(),
        },
    }
}

pub(crate) fn occurs_var_zero(term: &Term, cas: Option<&CasStore>) -> Result<bool, KernelError> {
    occurs_free_below(term, 1, cas)
}

fn occurs_free_below(term: &Term, bound: u32, cas: Option<&CasStore>) -> Result<bool, KernelError> {
    let mut stack = vec![(term, 0u32)];
    while let Some((t, depth)) = stack.pop() {
        match t {
            Term::Var(idx) => {
                if *idx >= depth && (*idx - depth) < bound {
                    return Ok(true);
                }
            }
            Term::Universe(_)
            | Term::BoolTy
            | Term::BoolFalse
            | Term::BoolTrue
            | Term::NatTy
            | Term::NatZero
            | Term::WorldTy
            | Term::External(_)
            | Term::UnitTy
            | Term::UnitVal
            | Term::EmptyTy
            | Term::StringTy
            | Term::StringLit(_)
            | Term::PrimTy(_)
            | Term::PrimLit(_) => {}
            Term::Pi {
                domain, codomain, ..
            } => {
                stack.push((domain, depth));
                stack.push((codomain, depth + 1));
            }
            Term::Lam { domain, body, .. } => {
                stack.push((domain, depth));
                stack.push((body, depth + 1));
            }
            Term::App { func, arg, .. } => {
                stack.push((func, depth));
                stack.push((arg, depth));
            }
            Term::NatSucc(p) => stack.push((p, depth)),
            Term::BoolElim {
                motive,
                on_false,
                on_true,
                scrutinee,
            } => {
                stack.push((motive, depth + 1));
                stack.push((on_false, depth));
                stack.push((on_true, depth));
                stack.push((scrutinee, depth));
            }
            Term::NatElim {
                motive,
                on_zero,
                on_succ,
                scrutinee,
            } => {
                stack.push((motive, depth + 1));
                stack.push((on_zero, depth));
                stack.push((on_succ, depth));
                stack.push((scrutinee, depth));
            }
            Term::EqTy { ty, lhs, rhs } => {
                stack.push((ty, depth));
                stack.push((lhs, depth));
                stack.push((rhs, depth));
            }
            Term::Refl { ty, term } => {
                stack.push((ty, depth));
                stack.push((term, depth));
            }
            Term::EqElim {
                motive,
                on_refl,
                lhs,
                rhs,
                proof,
            } => {
                stack.push((motive, depth + 2));
                stack.push((on_refl, depth));
                stack.push((lhs, depth));
                stack.push((rhs, depth));
                stack.push((proof, depth));
            }
            Term::Sigma { fst_ty, snd_ty, .. } => {
                stack.push((fst_ty, depth));
                stack.push((snd_ty, depth + 1));
            }
            Term::Pair { ty, fst, snd, .. } => {
                stack.push((ty, depth));
                stack.push((fst, depth));
                stack.push((snd, depth));
            }
            Term::SigmaElim {
                motive,
                body,
                scrutinee,
            } => {
                stack.push((motive, depth + 1));
                stack.push((body, depth + 2));
                stack.push((scrutinee, depth));
            }
            Term::UnitElim {
                motive,
                body,
                scrutinee,
            } => {
                stack.push((motive, depth + 1));
                stack.push((body, depth));
                stack.push((scrutinee, depth));
            }
            Term::EmptyElim {
                motive, scrutinee, ..
            } => {
                stack.push((motive, depth + 1));
                stack.push((scrutinee, depth));
            }
            Term::IndTy {
                params, indices, ..
            } => {
                for p in params {
                    stack.push((p, depth));
                }
                for idx in indices {
                    stack.push((idx, depth));
                }
            }
            Term::Ctor { params, args, .. } => {
                for p in params {
                    stack.push((p, depth));
                }
                for (_, a) in args {
                    stack.push((a, depth));
                }
            }
            Term::IndElim {
                decl,
                params,
                motive,
                branches,
                scrutinee,
            } => {
                for p in params {
                    stack.push((p, depth));
                }

                let num_indices = resolve_ind_num_indices(*decl, cas)?;
                stack.push((motive, depth + num_indices + 1));
                for b in branches {
                    stack.push((b, depth));
                }
                stack.push((scrutinee, depth));
            }
            Term::Fix { ty, body } => {
                stack.push((ty, depth));
                stack.push((body, depth + 1));
            }
            Term::PrimOp {
                type_args, args, ..
            } => {
                for t in type_args.iter().chain(args) {
                    stack.push((t, depth));
                }
            }
        }
    }
    Ok(false)
}

fn occurs_any_free_below(
    term: &Term,
    bound: u32,
    cas: Option<&CasStore>,
) -> Result<bool, KernelError> {
    occurs_free_below(term, bound, cas)
}

fn occurs_local_ind(term: &Term, target_idx: u32) -> bool {
    let mut stack = vec![term];
    while let Some(t) = stack.pop() {
        match t {
            Term::Var(_)
            | Term::Universe(_)
            | Term::BoolTy
            | Term::BoolFalse
            | Term::BoolTrue
            | Term::NatTy
            | Term::NatZero
            | Term::WorldTy
            | Term::External(_)
            | Term::UnitTy
            | Term::UnitVal
            | Term::EmptyTy
            | Term::StringTy
            | Term::StringLit(_)
            | Term::PrimTy(_)
            | Term::PrimLit(_) => {}

            Term::Pi {
                domain, codomain, ..
            } => {
                stack.push(domain);
                stack.push(codomain);
            }
            Term::Lam { domain, body, .. } => {
                stack.push(domain);
                stack.push(body);
            }
            Term::App { func, arg, .. } => {
                stack.push(func);
                stack.push(arg);
            }
            Term::NatSucc(p) => stack.push(p),
            Term::BoolElim {
                motive,
                on_false,
                on_true,
                scrutinee,
            } => {
                stack.push(motive);
                stack.push(on_false);
                stack.push(on_true);
                stack.push(scrutinee);
            }
            Term::NatElim {
                motive,
                on_zero,
                on_succ,
                scrutinee,
            } => {
                stack.push(motive);
                stack.push(on_zero);
                stack.push(on_succ);
                stack.push(scrutinee);
            }
            Term::EqTy { ty, lhs, rhs } => {
                stack.push(ty);
                stack.push(lhs);
                stack.push(rhs);
            }
            Term::Refl { ty, term } => {
                stack.push(ty);
                stack.push(term);
            }
            Term::EqElim {
                motive,
                on_refl,
                lhs,
                rhs,
                proof,
            } => {
                stack.push(motive);
                stack.push(on_refl);
                stack.push(lhs);
                stack.push(rhs);
                stack.push(proof);
            }
            Term::Sigma { fst_ty, snd_ty, .. } => {
                stack.push(fst_ty);
                stack.push(snd_ty);
            }
            Term::Pair { ty, fst, snd, .. } => {
                stack.push(ty);
                stack.push(fst);
                stack.push(snd);
            }
            Term::SigmaElim {
                motive,
                body,
                scrutinee,
            }
            | Term::UnitElim {
                motive,
                body,
                scrutinee,
            } => {
                stack.push(motive);
                stack.push(body);
                stack.push(scrutinee);
            }
            Term::EmptyElim {
                motive, scrutinee, ..
            } => {
                stack.push(motive);
                stack.push(scrutinee);
            }
            Term::IndTy {
                decl,
                params,
                indices,
            } => {
                if matches!(decl, IndRef::Local(i) if *i == target_idx) {
                    return true;
                }
                stack.extend(params);
                stack.extend(indices);
            }
            Term::Ctor {
                decl, params, args, ..
            } => {
                if matches!(decl, IndRef::Local(i) if *i == target_idx) {
                    return true;
                }
                stack.extend(params);
                for (_, a) in args {
                    stack.push(a);
                }
            }
            Term::IndElim {
                decl,
                params,
                motive,
                branches,
                scrutinee,
            } => {
                if matches!(decl, IndRef::Local(i) if *i == target_idx) {
                    return true;
                }
                stack.extend(params);
                stack.push(motive);
                stack.extend(branches);
                stack.push(scrutinee);
            }
            Term::Fix { ty, body } => {
                stack.push(ty);
                stack.push(body);
            }
            Term::PrimOp {
                type_args, args, ..
            } => {
                stack.extend(type_args);
                stack.extend(args);
            }
        }
    }
    false
}

/// Verifies strict positivity of constructor field `field_ty` with respect to `IndRef::Local(m)`.
/// Rejects negative occurrences and higher-order recursive fields (`(A -> Ind) -> Ind`).
pub fn check_strict_pos(field_ty: &Term, m: u32) -> Result<bool, KernelError> {
    if !occurs_local_ind(field_ty, m) {
        return Ok(false);
    }
    match field_ty {
        Term::IndTy {
            decl,
            params,
            indices,
        } if matches!(decl, IndRef::Local(i) if *i == m) => {
            if params.iter().any(|p| occurs_local_ind(p, m))
                || indices.iter().any(|idx| occurs_local_ind(idx, m))
            {
                return Err(KernelError::NonStrictlyPositiveInductive);
            }
            Ok(true)
        }

        Term::Pi { .. } => Err(KernelError::NonStrictlyPositiveInductive),
        _ => Err(KernelError::NonStrictlyPositiveInductive),
    }
}

fn validate_recursive_ind_occurrences(
    ctx: &mut Context,
    field_ty: &Term,
    m: u32,
    decl: &crate::cas::InductiveDecl,
    cas: Option<&CasStore>,
    visited: &mut HashSet<[u8; 32]>,
) -> Result<(), KernelError> {
    match field_ty {
        Term::IndTy {
            decl: ind_ref,
            params,
            indices,
        } if matches!(ind_ref, IndRef::Local(i) if *i == m) => {
            if params.len() != decl.num_params as usize || indices.len() != decl.index_tys.len() {
                return Err(KernelError::TypeMismatch);
            }
            let mut applied_params = Vec::with_capacity(params.len());
            for ((_, expected_p_ty), p_val) in decl.param_tys.iter().zip(params.iter()) {
                let lifted_p_ty = shift_with_cas(
                    expected_p_ty,
                    applied_params.len() as u32,
                    (ctx.len() - decl.num_params as usize) as u32,
                    cas,
                )?;
                let inst_p_ty = subst_many_outer_with_cas(&lifted_p_ty, &applied_params, cas)?;
                let p_ty = infer_with_cas(ctx, p_val, Multiplicity::Zero, cas, visited, 0)?;
                if !definitional_eq_in_ctx_with_cas(ctx.len(), &p_ty, &inst_p_ty, cas)? {
                    return Err(KernelError::TypeMismatch);
                }
                applied_params.push(p_val.clone());
            }

            let mut applied_all = applied_params;
            for (raw_idx_ty, idx_val) in decl.index_tys.iter().zip(indices.iter()) {
                let lifted_idx_ty = shift_with_cas(
                    raw_idx_ty,
                    applied_all.len() as u32,
                    (ctx.len() - decl.num_params as usize) as u32,
                    cas,
                )?;
                let inst_idx_ty = subst_many_outer_with_cas(&lifted_idx_ty, &applied_all, cas)?;
                let actual_idx_ty =
                    infer_with_cas(ctx, idx_val, Multiplicity::Zero, cas, visited, 0)?;
                if !definitional_eq_in_ctx_with_cas(ctx.len(), &actual_idx_ty, &inst_idx_ty, cas)? {
                    return Err(KernelError::TypeMismatch);
                }
                applied_all.push(idx_val.clone());
            }
            Ok(())
        }
        Term::Pi {
            mult,
            domain,
            codomain,
        } => {
            let _ = infer_with_cas(ctx, domain, Multiplicity::Zero, cas, visited, 0)?;
            ctx.push((**domain).clone(), *mult);
            let res = validate_recursive_ind_occurrences(ctx, codomain, m, decl, cas, visited);
            let _ = ctx.pop()?;
            res
        }
        _ => Ok(()),
    }
}

/// Validates well-formedness, predicative universe stratification (`u_j <= u_ind`),
/// parameter/index alignment, and strict positivity of an `InductiveBlock` before CAS storage.
pub fn validate_inductive_block(
    block: &InductiveBlock,
    cas: Option<&CasStore>,
) -> Result<(), KernelError> {
    if block.decls.len() != 1 {
        return Err(KernelError::InvalidInductiveIndex);
    }
    for (m, decl) in block.decls.iter().enumerate() {
        if decl.param_tys.len() != decl.num_params as usize {
            return Err(KernelError::TypeMismatch);
        }
        let mut ctx = Context::new();
        let mut visited = HashSet::new();

        for (mult, p_ty) in &decl.param_tys {
            let u_ty = normalize_in_ctx_with_cas(
                ctx.len(),
                &infer_with_cas(&mut ctx, p_ty, Multiplicity::Zero, cas, &mut visited, 0)?,
                MAX_EVAL_STEPS,
                cas,
            )?;
            let u_p = match u_ty {
                Term::Universe(u) => u,
                _ => return Err(KernelError::ExpectedUniverse),
            };

            if u_p > decl.universe.saturating_add(1) {
                return Err(KernelError::UniverseInconsistency);
            }
            ctx.push(p_ty.clone(), *mult);
        }

        for idx_ty in &decl.index_tys {
            let u_ty = normalize_in_ctx_with_cas(
                ctx.len(),
                &infer_with_cas(&mut ctx, idx_ty, Multiplicity::Zero, cas, &mut visited, 0)?,
                MAX_EVAL_STEPS,
                cas,
            )?;
            let u_i = match u_ty {
                Term::Universe(u) => u,
                _ => return Err(KernelError::ExpectedUniverse),
            };

            if u_i > decl.universe {
                return Err(KernelError::UniverseInconsistency);
            }
            ctx.push(idx_ty.clone(), Multiplicity::Zero);
        }

        for _ in 0..decl.index_tys.len() {
            let _ = ctx.pop()?;
        }

        for ctor in &decl.ctors {
            if ctor.ret_indices.len() != decl.index_tys.len() {
                return Err(KernelError::TypeMismatch);
            }
            let mut ctor_ctx = ctx.clone();
            for field in &ctor.fields {
                let norm_f_ty =
                    normalize_in_ctx_with_cas(ctor_ctx.len(), &field.ty, MAX_EVAL_STEPS, cas)?;
                let detected_rec = check_strict_pos(&norm_f_ty, m as u32)?;
                if detected_rec != field.is_recursive {
                    return Err(KernelError::NonStrictlyPositiveInductive);
                }

                if detected_rec {
                    validate_recursive_ind_occurrences(
                        &mut ctor_ctx,
                        &norm_f_ty,
                        m as u32,
                        decl,
                        cas,
                        &mut visited,
                    )?;
                }

                let ty_for_univ = replace_local_with_universe(&norm_f_ty, m as u32, decl.universe);
                let f_u_ty = normalize_in_ctx_with_cas(
                    ctor_ctx.len(),
                    &infer_with_cas(
                        &mut ctor_ctx,
                        &ty_for_univ,
                        Multiplicity::Zero,
                        cas,
                        &mut visited,
                        0,
                    )?,
                    MAX_EVAL_STEPS,
                    cas,
                )?;
                let u_j = match f_u_ty {
                    Term::Universe(u) => u,
                    _ => return Err(KernelError::ExpectedUniverse),
                };
                if u_j > decl.universe {
                    return Err(KernelError::UniverseInconsistency);
                }

                ctor_ctx.push(norm_f_ty, field.mult);
            }

            for (j, ret_idx) in ctor.ret_indices.iter().enumerate() {
                let lifted_idx_ty =
                    shift_with_cas(&decl.index_tys[j], j as u32, ctor.fields.len() as u32, cas)?;
                let expected_idx_ty =
                    subst_many_outer_with_cas(&lifted_idx_ty, &ctor.ret_indices[..j], cas)?;
                let actual_ret_ty = infer_with_cas(
                    &mut ctor_ctx,
                    ret_idx,
                    Multiplicity::Zero,
                    cas,
                    &mut visited,
                    0,
                )?;
                if !definitional_eq_in_ctx_with_cas(
                    ctor_ctx.len(),
                    &actual_ret_ty,
                    &expected_idx_ty,
                    cas,
                )? {
                    return Err(KernelError::TypeMismatch);
                }
            }
        }
    }
    Ok(())
}

fn replace_local_with_universe(term: &Term, target_idx: u32, univ: u32) -> Term {
    match term {
        Term::IndTy { decl, .. } if matches!(decl, IndRef::Local(i) if *i == target_idx) => {
            if univ == 0 {
                Term::NatTy
            } else {
                Term::Universe(univ - 1)
            }
        }

        Term::Pi {
            mult,
            domain,
            codomain,
        } => Term::Pi {
            mult: *mult,
            domain: Box::new(replace_local_with_universe(domain, target_idx, univ)),
            codomain: Box::new(replace_local_ind_refs_or_univ(codomain, target_idx, univ)),
        },
        other => other.clone(),
    }
}

fn replace_local_ind_refs_or_univ(term: &Term, target_idx: u32, univ: u32) -> Term {
    replace_local_with_universe(term, target_idx, univ)
}
