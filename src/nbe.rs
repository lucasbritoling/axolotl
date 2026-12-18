use std::collections::{HashMap, HashSet};
use std::hash::Hash;

use crate::cas::{CasStore, Cid32};
use crate::kernel::{
    KernelError, MAX_EVAL_STEPS, MAX_EXTERNAL_DEPTH, occurs_var_zero, subst_zero_with_cas,
};
use crate::term::{BuiltinOp, IndRef, Multiplicity, PrimKind, PrimVal, Term, TermRef};

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct TermId(pub u32);

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct ValId(pub u32);

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct EnvId(pub u32);

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct NeutralId(pub u32);

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct ValListId(pub u32);

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct MultListId(pub u32);

/// Structural hash-consing arena indexed by `u32`: identical AST/semantic nodes
/// are deduplicated and share the same handle.
pub struct HashConsArena<T> {
    items: Vec<T>,
    index: HashMap<T, u32>,
}

impl<T: Eq + Hash + Clone> Default for HashConsArena<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Eq + Hash + Clone> HashConsArena<T> {
    pub fn new() -> Self {
        Self {
            items: Vec::new(),
            index: HashMap::new(),
        }
    }

    pub fn intern(&mut self, item: T) -> u32 {
        if let Some(&id) = self.index.get(&item) {
            return id;
        }
        let id = self.items.len() as u32;
        self.items.push(item.clone());
        self.index.insert(item, id);
        id
    }

    #[inline]
    pub fn get(&self, id: u32) -> &T {
        &self.items[id as usize]
    }
    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.items.len()
    }
    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
}

/// Arena-allocated syntactic term representation using `TermId` handles instead of `Box<Term>`.
#[derive(Debug, Clone, Eq, PartialEq, Hash)]
pub enum SynNode {
    Var(u32),
    Universe(u32),
    Pi {
        mult: Multiplicity,
        domain: TermId,
        codomain: TermId,
    },
    Lam {
        mult: Multiplicity,
        domain: TermId,
        body: TermId,
    },
    App {
        mult: Multiplicity,
        func: TermId,
        arg: TermId,
    },
    BoolTy,
    BoolFalse,
    BoolTrue,
    BoolElim {
        motive: TermId,
        on_false: TermId,
        on_true: TermId,
        scrutinee: TermId,
    },
    NatTy,
    NatZero,
    NatSucc(TermId),
    NatElim {
        motive: TermId,
        on_zero: TermId,
        on_succ: TermId,
        scrutinee: TermId,
    },
    EqTy {
        ty: TermId,
        lhs: TermId,
        rhs: TermId,
    },
    Refl {
        ty: TermId,
        term: TermId,
    },
    EqElim {
        motive: TermId,
        on_refl: TermId,
        lhs: TermId,
        rhs: TermId,
        proof: TermId,
    },
    WorldTy,
    External(TermRef),
    Sigma {
        mult: Multiplicity,
        fst_ty: TermId,
        snd_ty: TermId,
    },
    Pair {
        mult: Multiplicity,
        ty: TermId,
        fst: TermId,
        snd: TermId,
    },
    SigmaElim {
        motive: TermId,
        body: TermId,
        scrutinee: TermId,
    },
    UnitTy,
    UnitVal,
    UnitElim {
        motive: TermId,
        body: TermId,
        scrutinee: TermId,
    },
    EmptyTy,
    EmptyElim {
        mult: Multiplicity,
        motive: TermId,
        scrutinee: TermId,
    },
    IndTy {
        decl: IndRef,
        params: Vec<TermId>,
        indices: Vec<TermId>,
    },
    Ctor {
        decl: IndRef,
        ctor_idx: u32,
        params: Vec<TermId>,
        args: Vec<(Multiplicity, TermId)>,
    },
    IndElim {
        decl: IndRef,
        params: Vec<TermId>,
        motive: TermId,
        branches: Vec<TermId>,
        scrutinee: TermId,
    },
    Fix {
        ty: TermId,
        body: TermId,
    },
    StringTy,
    StringLit(String),
    PrimTy(PrimKind),
    PrimLit(PrimVal),
    PrimOp {
        op: BuiltinOp,
        type_args: Vec<TermId>,
        args: Vec<TermId>,
    },
}

/// Persistent linked environment in the arena (head = De Bruijn index `0`).
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub enum EnvNode {
    Empty,
    Cons { head: ValId, tail: EnvId },
}

/// Semantic closure pairing an unevaluated body with its captured environment.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct Closure {
    pub body: TermId,
    pub env: EnvId,
}

/// Semantic domain of Normalization by Evaluation (weak head normal forms and neutrals).
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub enum Val {
    Universe(u32),
    Pi {
        mult: Multiplicity,
        domain: ValId,
        codomain: Closure,
    },
    Lam {
        mult: Multiplicity,
        domain: ValId,
        body: Closure,
    },
    BoolTy,
    BoolFalse,
    BoolTrue,
    NatTy,
    NatZero,
    NatSucc(ValId),
    EqTy {
        ty: ValId,
        lhs: ValId,
        rhs: ValId,
    },
    Refl {
        ty: ValId,
        term: ValId,
    },
    WorldTy,
    Sigma {
        mult: Multiplicity,
        fst_ty: ValId,
        snd_ty: Closure,
    },
    Pair {
        mult: Multiplicity,
        ty: ValId,
        fst: ValId,
        snd: ValId,
    },
    UnitTy,
    UnitVal,
    EmptyTy,
    IndTy {
        decl: IndRef,
        params: ValListId,
        indices: ValListId,
    },
    Ctor {
        decl: IndRef,
        ctor_idx: u32,
        params: ValListId,
        mults: MultListId,
        args: ValListId,
    },
    StringTy,
    StringLit(TermId),
    PrimTy(PrimKind),
    PrimLit(TermId),
    Neutral(NeutralId),
}

/// Expressions stuck on free variables (indexed by De Bruijn level, converted to indices at readback).
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub enum Neutral {
    /// Free variable bound at De Bruijn `level`.
    FreeVar(u32),
    /// External CAS reference kept symbolic when no `CasStore` is provided.
    External(TermRef),

    App {
        mult: Multiplicity,
        func: NeutralId,
        arg: ValId,
    },
    BoolElim {
        motive: Closure,
        on_false: ValId,
        on_true: ValId,
        scrutinee: NeutralId,
    },
    NatElim {
        motive: Closure,
        on_zero: ValId,
        on_succ: ValId,
        scrutinee: NeutralId,
    },
    EqElim {
        motive: Closure,
        on_refl: ValId,
        lhs: ValId,
        rhs: ValId,
        proof: NeutralId,
    },
    SigmaElim {
        motive: Closure,
        body: Closure,
        scrutinee: NeutralId,
    },
    UnitElim {
        motive: Closure,
        body: ValId,
        scrutinee: NeutralId,
    },
    EmptyElim {
        mult: Multiplicity,
        motive: Closure,
        scrutinee: NeutralId,
    },
    IndElim {
        decl: IndRef,
        params: ValListId,
        motive: Closure,
        motive_arity: u32,
        branches: ValListId,
        scrutinee: NeutralId,
    },
    Fix {
        ty: ValId,
        body: Closure,
    },
    PrimOp {
        op: BuiltinOp,
        type_args: ValListId,
        args: ValListId,
    },
}

/// Returns the binder arity (`num_indices + 1`) of `IndElim.motive`, failing if no CAS is present.
fn motive_arity_for(decl: IndRef, cas: Option<&CasStore>) -> Result<u32, KernelError> {
    match (decl, cas) {
        (IndRef::External(r), Some(store)) => {
            let block = store.get_inductive_block(r.0)?;
            let d = block
                .decls
                .first()
                .ok_or(KernelError::InvalidInductiveIndex)?;
            Ok(d.index_tys.len() as u32 + 1)
        }
        (IndRef::Local(_), _) => Err(KernelError::InvalidInductiveIndex),
        (_, None) => Err(KernelError::ExternalLookupFailed(
            "CAS store not provided to resolve IndElim.motive arity".to_string(),
        )),
    }
}

/// Heap-allocated state machine for reducing `IndElim` over constructor arguments without native recursion.
struct IndCollect {
    decl: IndRef,
    params_terms: Vec<TermId>,
    motive: TermId,
    branches: Vec<TermId>,
    env: EnvId,
    selected_branch: TermId,
    fields: Vec<ValId>,

    pending: Vec<ValId>,

    ihs: Vec<ValId>,
}

enum EvalListCont {
    IndTyParams {
        decl: IndRef,
        indices: Vec<TermId>,
        env: EnvId,
    },
    IndTyIndices {
        decl: IndRef,
        params_val: ValListId,
    },
    CtorParams {
        decl: IndRef,
        ctor_idx: u32,
        mults: MultListId,
        arg_terms: Vec<TermId>,
        env: EnvId,
    },
    CtorArgs {
        decl: IndRef,
        ctor_idx: u32,
        params_val: ValListId,
        mults: MultListId,
    },
    IndElimNeutralParams {
        decl: IndRef,
        motive: TermId,
        branches: Vec<TermId>,
        scrutinee: NeutralId,
        env: EnvId,
    },
    IndElimNeutralBranches {
        decl: IndRef,
        params_val: ValListId,
        motive: TermId,
        scrutinee: NeutralId,
        env: EnvId,
    },
    PrimOpTypeArgs {
        op: BuiltinOp,
        args: Vec<TermId>,
        env: EnvId,
    },
    PrimOpArgs {
        op: BuiltinOp,
        type_args_val: ValListId,
    },
}

enum EvalFrame {
    PiDomain {
        mult: Multiplicity,
        codomain: TermId,
        env: EnvId,
    },
    LamDomain {
        mult: Multiplicity,
        body: TermId,
        env: EnvId,
    },
    AppFunc {
        mult: Multiplicity,
        arg: TermId,
        env: EnvId,
    },
    ApplyArg {
        mult: Multiplicity,
        func_val: ValId,
    },
    BoolElimScrut {
        motive: TermId,
        on_false: TermId,
        on_true: TermId,
        env: EnvId,
    },
    BoolElimNeutral {
        motive: Closure,
        scrutinee: NeutralId,
        on_true_term: TermId,
        env: EnvId,
    },
    BoolElimNeutralFinish {
        motive: Closure,
        scrutinee: NeutralId,
        on_false_val: ValId,
    },
    NatSucc,
    NatElimScrut {
        motive: TermId,
        on_zero: TermId,
        on_succ: TermId,
        env: EnvId,
    },
    NatElimSuccStep {
        motive: TermId,
        on_zero: TermId,
        on_succ: TermId,
        inner: ValId,
        env: EnvId,
    },
    NatElimSuccReady {
        motive: TermId,
        on_zero: TermId,
        on_succ: TermId,
        inner: ValId,
        env: EnvId,
    },
    NatElimNeutral {
        motive: Closure,
        scrutinee: NeutralId,
        on_succ_term: TermId,
        env: EnvId,
    },
    NatElimNeutralFinish {
        motive: Closure,
        scrutinee: NeutralId,
        on_zero_val: ValId,
    },
    EqTyTy {
        lhs: TermId,
        rhs: TermId,
        env: EnvId,
    },
    EqTyLhs {
        ty_val: ValId,
        rhs: TermId,
        env: EnvId,
    },
    EqTyRhs {
        ty_val: ValId,
        lhs_val: ValId,
    },
    ReflTy {
        term: TermId,
        env: EnvId,
    },
    ReflTerm {
        ty_val: ValId,
    },
    EqElimProof {
        motive: TermId,
        on_refl: TermId,
        lhs: TermId,
        rhs: TermId,
        env: EnvId,
    },
    EqElimNeutralOnRefl {
        motive: Closure,
        lhs: TermId,
        rhs: TermId,
        proof: NeutralId,
        env: EnvId,
    },
    EqElimNeutralLhs {
        motive: Closure,
        on_refl_val: ValId,
        rhs: TermId,
        proof: NeutralId,
        env: EnvId,
    },
    EqElimNeutralRhs {
        motive: Closure,
        on_refl_val: ValId,
        lhs_val: ValId,
        proof: NeutralId,
    },
    PopExternal {
        cid: [u8; 32],
    },
    SigmaFstTy {
        mult: Multiplicity,
        snd_ty: TermId,
        env: EnvId,
    },
    PairTy {
        mult: Multiplicity,
        fst: TermId,
        snd: TermId,
        env: EnvId,
    },
    PairFst {
        mult: Multiplicity,
        ty_val: ValId,
        snd: TermId,
        env: EnvId,
    },
    PairSnd {
        mult: Multiplicity,
        ty_val: ValId,
        fst_val: ValId,
    },
    SigmaElimScrut {
        motive: TermId,
        body: TermId,
        env: EnvId,
    },
    UnitElimScrut {
        motive: TermId,
        body: TermId,
        env: EnvId,
    },
    UnitElimNeutral {
        motive: Closure,
        scrutinee: NeutralId,
    },
    EmptyElimScrut {
        mult: Multiplicity,
        motive: TermId,
        env: EnvId,
    },
    EvalList {
        remaining: Vec<TermId>,
        done: Vec<ValId>,
        env: EnvId,
        cont: EvalListCont,
    },
    IndElimScrut {
        decl: IndRef,
        params_terms: Vec<TermId>,
        motive: TermId,
        branches: Vec<TermId>,
        env: EnvId,
    },
    IndElimReduceIter {
        branch_fn: ValId,
        remaining_args: std::vec::IntoIter<ValId>,
    },

    IndElimCollect(Box<IndCollect>),
    FixTy {
        body: TermId,
        env: EnvId,
    },
}

enum ReifyFrame {
    PiDom {
        mult: Multiplicity,
        codomain: Closure,
        level: u32,
    },
    PiCod {
        mult: Multiplicity,
        dom_term: Term,
    },
    LamDom {
        mult: Multiplicity,
        body: Closure,
        level: u32,
    },
    LamBody {
        mult: Multiplicity,
        dom_term: Term,
    },
    NatSucc,
    EqTyTy {
        lhs: ValId,
        rhs: ValId,
        level: u32,
    },
    EqTyLhs {
        ty_term: Term,
        rhs: ValId,
        level: u32,
    },
    EqTyRhs {
        ty_term: Term,
        lhs_term: Term,
    },
    ReflTy {
        term: ValId,
        level: u32,
    },
    ReflTerm {
        ty_term: Term,
    },
    NeuAppFunc {
        mult: Multiplicity,
        arg: ValId,
        level: u32,
    },
    NeuAppArg {
        mult: Multiplicity,
        func_term: Term,
    },
    NeuBoolMotive {
        on_false: ValId,
        on_true: ValId,
        scrutinee: NeutralId,
        level: u32,
    },
    NeuBoolFalse {
        motive_term: Term,
        on_true: ValId,
        scrutinee: NeutralId,
        level: u32,
    },
    NeuBoolTrue {
        motive_term: Term,
        on_false_term: Term,
        scrutinee: NeutralId,
        level: u32,
    },
    NeuBoolScrut {
        motive_term: Term,
        on_false_term: Term,
        on_true_term: Term,
    },
    NeuNatMotive {
        on_zero: ValId,
        on_succ: ValId,
        scrutinee: NeutralId,
        level: u32,
    },
    NeuNatZero {
        motive_term: Term,
        on_succ: ValId,
        scrutinee: NeutralId,
        level: u32,
    },
    NeuNatSucc {
        motive_term: Term,
        on_zero_term: Term,
        scrutinee: NeutralId,
        level: u32,
    },
    NeuNatScrut {
        motive_term: Term,
        on_zero_term: Term,
        on_succ_term: Term,
    },
    NeuEqMotive {
        on_refl: ValId,
        lhs: ValId,
        rhs: ValId,
        proof: NeutralId,
        level: u32,
    },
    NeuEqOnRefl {
        motive_term: Term,
        lhs: ValId,
        rhs: ValId,
        proof: NeutralId,
        level: u32,
    },
    NeuEqLhs {
        motive_term: Term,
        on_refl_term: Term,
        rhs: ValId,
        proof: NeutralId,
        level: u32,
    },
    NeuEqRhs {
        motive_term: Term,
        on_refl_term: Term,
        lhs_term: Term,
        proof: NeutralId,
        level: u32,
    },
    NeuEqProof {
        motive_term: Term,
        on_refl_term: Term,
        lhs_term: Term,
        rhs_term: Term,
    },
    SigmaFst {
        mult: Multiplicity,
        snd_ty: Closure,
        level: u32,
    },
    SigmaSnd {
        mult: Multiplicity,
        fst_term: Term,
    },
    PairTy {
        mult: Multiplicity,
        fst: ValId,
        snd: ValId,
        level: u32,
    },
    PairFst {
        mult: Multiplicity,
        ty_term: Term,
        snd: ValId,
        level: u32,
    },
    PairSnd {
        mult: Multiplicity,
        ty_term: Term,
        fst_term: Term,
    },
    NeuSigmaMotive {
        body: Closure,
        scrutinee: NeutralId,
        level: u32,
    },
    NeuSigmaBody {
        motive_term: Term,
        scrutinee: NeutralId,
        level: u32,
    },
    NeuSigmaScrut {
        motive_term: Term,
        body_term: Term,
    },
    NeuUnitMotive {
        body: ValId,
        scrutinee: NeutralId,
        level: u32,
    },
    NeuUnitBody {
        motive_term: Term,
        scrutinee: NeutralId,
        level: u32,
    },
    NeuUnitScrut {
        motive_term: Term,
        body_term: Term,
    },
    NeuEmptyMotive {
        mult: Multiplicity,
        scrutinee: NeutralId,
        level: u32,
    },
    NeuEmptyScrut {
        mult: Multiplicity,
        motive_term: Term,
    },
    ReifyValList {
        remaining: Vec<ValId>,
        done: Vec<Term>,
        level: u32,
        cont: ReifyListCont,
    },
    NeuFixTy {
        body: Closure,
        level: u32,
    },
    NeuFixBody {
        ty_term: Term,
    },

    NeuIndElimFinish {
        decl: IndRef,
        params_terms: Vec<Term>,
        motive_term: Term,
        branches: Vec<Term>,
    },
}

enum ReifyListCont {
    IndTyParams {
        decl: IndRef,
        indices: ValListId,
        level: u32,
    },
    IndTyIndices {
        decl: IndRef,
        params_terms: Vec<Term>,
    },
    CtorParams {
        decl: IndRef,
        ctor_idx: u32,
        mults: MultListId,
        args: ValListId,
        level: u32,
    },
    CtorArgs {
        decl: IndRef,
        ctor_idx: u32,
        params_terms: Vec<Term>,
        mults: MultListId,
    },
    NeuIndElimParams {
        decl: IndRef,
        motive: Closure,
        motive_arity: u32,
        branches: ValListId,
        scrutinee: NeutralId,
        level: u32,
    },
    NeuIndElimMotive {
        decl: IndRef,
        params_terms: Vec<Term>,
        branches: ValListId,
        scrutinee: NeutralId,
        level: u32,
    },
    NeuIndElimBranches {
        decl: IndRef,
        params_terms: Vec<Term>,
        motive_term: Term,
        scrutinee: NeutralId,
        level: u32,
    },
    PrimOpTypeArgs {
        op: BuiltinOp,
        args_list: ValListId,
        level: u32,
    },
    PrimOpArgs {
        op: BuiltinOp,
        params_terms: Vec<Term>,
    },
}

/// Heap-iterative Normalization by Evaluation (NbE) machine backed by hash-consed arenas.
pub struct NbeMachine {
    pub terms: HashConsArena<SynNode>,
    pub vals: HashConsArena<Val>,
    pub neutrals: HashConsArena<Neutral>,
    pub envs: HashConsArena<EnvNode>,
    pub val_lists: HashConsArena<Vec<ValId>>,
    pub mult_lists: HashConsArena<Vec<Multiplicity>>,
    pub external_cache: HashMap<Cid32, TermId>,
    empty_env: EnvId,
    /// When enabled during `definitional_eq`, `readback` contracts `λx. f x` to `f` (`x ∉ fv(f)`).
    eta_contract: bool,
}

impl Default for NbeMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl NbeMachine {
    pub fn new() -> Self {
        let mut envs = HashConsArena::new();
        let empty_env = EnvId(envs.intern(EnvNode::Empty));
        Self {
            terms: HashConsArena::new(),
            vals: HashConsArena::new(),
            neutrals: HashConsArena::new(),
            envs,
            val_lists: HashConsArena::new(),
            mult_lists: HashConsArena::new(),
            external_cache: HashMap::new(),
            empty_env,
            eta_contract: false,
        }
    }

    #[inline]
    pub fn intern_val_list(&mut self, list: Vec<ValId>) -> ValListId {
        ValListId(self.val_lists.intern(list))
    }

    #[inline]
    pub fn intern_mult_list(&mut self, list: Vec<Multiplicity>) -> MultListId {
        MultListId(self.mult_lists.intern(list))
    }

    pub fn empty_env(&self) -> EnvId {
        self.empty_env
    }
    pub fn push_env(&mut self, head: ValId, tail: EnvId) -> EnvId {
        EnvId(self.envs.intern(EnvNode::Cons { head, tail }))
    }
    pub fn env_lookup(&self, mut env: EnvId, mut idx: u32) -> Result<ValId, KernelError> {
        loop {
            match *self.envs.get(env.0) {
                EnvNode::Empty => return Err(KernelError::UnboundVariable(idx)),
                EnvNode::Cons { head, tail } => {
                    if idx == 0 {
                        return Ok(head);
                    }
                    idx -= 1;
                    env = tail;
                }
            }
        }
    }
    #[inline]
    pub fn intern_val(&mut self, val: Val) -> ValId {
        ValId(self.vals.intern(val))
    }
    #[inline]
    pub fn intern_neutral(&mut self, neu: Neutral) -> ValId {
        let nid = NeutralId(self.neutrals.intern(neu));
        self.intern_val(Val::Neutral(nid))
    }

    fn extract_prim_val(&self, vid: ValId) -> Option<PrimVal> {
        match *self.vals.get(vid.0) {
            Val::PrimLit(tid) => match self.terms.get(tid.0) {
                SynNode::PrimLit(pv) => Some(pv.clone()),
                _ => None,
            },
            Val::StringLit(tid) => match self.terms.get(tid.0) {
                SynNode::StringLit(s) => Some(PrimVal::StringDyn(s.clone())),
                _ => None,
            },
            _ => None,
        }
    }

    fn canon_f64_bits(bits: u64) -> u64 {
        let f = f64::from_bits(bits);
        if f.is_nan() {
            0x7ff8_0000_0000_0000
        } else {
            f.to_bits()
        }
    }

    fn try_reduce_prim_op(&self, op: BuiltinOp, args: &[ValId]) -> Option<Result<PrimVal, bool>> {
        match op {
            BuiltinOp::Add(kind) => self.eval_prim_bin(args, kind, |a, b| match (a, b) {
                (PrimVal::U8(x), PrimVal::U8(y)) => Some(Ok(PrimVal::U8(x.wrapping_add(y)))),
                (PrimVal::I32(x), PrimVal::I32(y)) => Some(Ok(PrimVal::I32(x.wrapping_add(y)))),
                (PrimVal::I64(x), PrimVal::I64(y)) => Some(Ok(PrimVal::I64(x.wrapping_add(y)))),
                (PrimVal::U64(x), PrimVal::U64(y)) => Some(Ok(PrimVal::U64(x.wrapping_add(y)))),
                (PrimVal::F64Bits(x), PrimVal::F64Bits(y)) => Some(Ok(PrimVal::F64Bits(
                    Self::canon_f64_bits((f64::from_bits(x) + f64::from_bits(y)).to_bits()),
                ))),
                _ => None,
            }),
            BuiltinOp::Sub(kind) => self.eval_prim_bin(args, kind, |a, b| match (a, b) {
                (PrimVal::U8(x), PrimVal::U8(y)) => Some(Ok(PrimVal::U8(x.wrapping_sub(y)))),
                (PrimVal::I32(x), PrimVal::I32(y)) => Some(Ok(PrimVal::I32(x.wrapping_sub(y)))),
                (PrimVal::I64(x), PrimVal::I64(y)) => Some(Ok(PrimVal::I64(x.wrapping_sub(y)))),
                (PrimVal::U64(x), PrimVal::U64(y)) => Some(Ok(PrimVal::U64(x.wrapping_sub(y)))),
                (PrimVal::F64Bits(x), PrimVal::F64Bits(y)) => Some(Ok(PrimVal::F64Bits(
                    Self::canon_f64_bits((f64::from_bits(x) - f64::from_bits(y)).to_bits()),
                ))),
                _ => None,
            }),
            BuiltinOp::Mul(kind) => self.eval_prim_bin(args, kind, |a, b| match (a, b) {
                (PrimVal::U8(x), PrimVal::U8(y)) => Some(Ok(PrimVal::U8(x.wrapping_mul(y)))),
                (PrimVal::I32(x), PrimVal::I32(y)) => Some(Ok(PrimVal::I32(x.wrapping_mul(y)))),
                (PrimVal::I64(x), PrimVal::I64(y)) => Some(Ok(PrimVal::I64(x.wrapping_mul(y)))),
                (PrimVal::U64(x), PrimVal::U64(y)) => Some(Ok(PrimVal::U64(x.wrapping_mul(y)))),
                (PrimVal::F64Bits(x), PrimVal::F64Bits(y)) => Some(Ok(PrimVal::F64Bits(
                    Self::canon_f64_bits((f64::from_bits(x) * f64::from_bits(y)).to_bits()),
                ))),
                _ => None,
            }),
            BuiltinOp::Div(kind) => self.eval_prim_bin(args, kind, |a, b| match (a, b) {
                (PrimVal::U8(x), PrimVal::U8(y)) => {
                    (y != 0).then(|| Ok(PrimVal::U8(x.wrapping_div(y))))
                }
                (PrimVal::I32(x), PrimVal::I32(y)) => {
                    (y != 0).then(|| Ok(PrimVal::I32(x.wrapping_div(y))))
                }
                (PrimVal::I64(x), PrimVal::I64(y)) => {
                    (y != 0).then(|| Ok(PrimVal::I64(x.wrapping_div(y))))
                }
                (PrimVal::U64(x), PrimVal::U64(y)) => {
                    (y != 0).then(|| Ok(PrimVal::U64(x.wrapping_div(y))))
                }
                (PrimVal::F64Bits(x), PrimVal::F64Bits(y)) => Some(Ok(PrimVal::F64Bits(
                    Self::canon_f64_bits((f64::from_bits(x) / f64::from_bits(y)).to_bits()),
                ))),
                _ => None,
            }),
            BuiltinOp::Rem(kind) => self.eval_prim_bin(args, kind, |a, b| match (a, b) {
                (PrimVal::U8(x), PrimVal::U8(y)) => {
                    (y != 0).then(|| Ok(PrimVal::U8(x.wrapping_rem(y))))
                }
                (PrimVal::I32(x), PrimVal::I32(y)) => {
                    (y != 0).then(|| Ok(PrimVal::I32(x.wrapping_rem(y))))
                }
                (PrimVal::I64(x), PrimVal::I64(y)) => {
                    (y != 0).then(|| Ok(PrimVal::I64(x.wrapping_rem(y))))
                }
                (PrimVal::U64(x), PrimVal::U64(y)) => {
                    (y != 0).then(|| Ok(PrimVal::U64(x.wrapping_rem(y))))
                }
                (PrimVal::F64Bits(x), PrimVal::F64Bits(y)) => Some(Ok(PrimVal::F64Bits(
                    Self::canon_f64_bits((f64::from_bits(x) % f64::from_bits(y)).to_bits()),
                ))),
                _ => None,
            }),
            BuiltinOp::BitAnd(kind) => self.eval_prim_bin(args, kind, |a, b| match (a, b) {
                (PrimVal::U8(x), PrimVal::U8(y)) => Some(Ok(PrimVal::U8(x & y))),
                (PrimVal::I32(x), PrimVal::I32(y)) => Some(Ok(PrimVal::I32(x & y))),
                (PrimVal::I64(x), PrimVal::I64(y)) => Some(Ok(PrimVal::I64(x & y))),
                (PrimVal::U64(x), PrimVal::U64(y)) => Some(Ok(PrimVal::U64(x & y))),
                _ => None,
            }),
            BuiltinOp::BitOr(kind) => self.eval_prim_bin(args, kind, |a, b| match (a, b) {
                (PrimVal::U8(x), PrimVal::U8(y)) => Some(Ok(PrimVal::U8(x | y))),
                (PrimVal::I32(x), PrimVal::I32(y)) => Some(Ok(PrimVal::I32(x | y))),
                (PrimVal::I64(x), PrimVal::I64(y)) => Some(Ok(PrimVal::I64(x | y))),
                (PrimVal::U64(x), PrimVal::U64(y)) => Some(Ok(PrimVal::U64(x | y))),
                _ => None,
            }),
            BuiltinOp::BitXor(kind) => self.eval_prim_bin(args, kind, |a, b| match (a, b) {
                (PrimVal::U8(x), PrimVal::U8(y)) => Some(Ok(PrimVal::U8(x ^ y))),
                (PrimVal::I32(x), PrimVal::I32(y)) => Some(Ok(PrimVal::I32(x ^ y))),
                (PrimVal::I64(x), PrimVal::I64(y)) => Some(Ok(PrimVal::I64(x ^ y))),
                (PrimVal::U64(x), PrimVal::U64(y)) => Some(Ok(PrimVal::U64(x ^ y))),
                _ => None,
            }),
            BuiltinOp::Shl(kind) => self.eval_prim_bin(args, kind, |a, b| match (a, b) {
                (PrimVal::U8(x), PrimVal::U8(y)) => {
                    Some(Ok(PrimVal::U8(x.wrapping_shl((y & 7) as u32))))
                }
                (PrimVal::I32(x), PrimVal::I32(y)) => {
                    Some(Ok(PrimVal::I32(x.wrapping_shl((y & 31) as u32))))
                }
                (PrimVal::I64(x), PrimVal::I64(y)) => {
                    Some(Ok(PrimVal::I64(x.wrapping_shl((y & 63) as u32))))
                }
                (PrimVal::U64(x), PrimVal::U64(y)) => {
                    Some(Ok(PrimVal::U64(x.wrapping_shl((y & 63) as u32))))
                }
                _ => None,
            }),
            BuiltinOp::Shr(kind) => self.eval_prim_bin(args, kind, |a, b| match (a, b) {
                (PrimVal::U8(x), PrimVal::U8(y)) => {
                    Some(Ok(PrimVal::U8(x.wrapping_shr((y & 7) as u32))))
                }
                (PrimVal::I32(x), PrimVal::I32(y)) => {
                    Some(Ok(PrimVal::I32(x.wrapping_shr((y & 31) as u32))))
                }
                (PrimVal::I64(x), PrimVal::I64(y)) => {
                    Some(Ok(PrimVal::I64(x.wrapping_shr((y & 63) as u32))))
                }
                (PrimVal::U64(x), PrimVal::U64(y)) => {
                    Some(Ok(PrimVal::U64(x.wrapping_shr((y & 63) as u32))))
                }
                _ => None,
            }),
            BuiltinOp::Eq(kind) => self.eval_prim_cmp(args, kind, 0),
            BuiltinOp::Lt(kind) => self.eval_prim_cmp(args, kind, 1),
            BuiltinOp::Le(kind) => self.eval_prim_cmp(args, kind, 2),
            BuiltinOp::StrLenBytes => {
                if args.len() != 1 {
                    return None;
                }
                match self.extract_prim_val(args[0])? {
                    PrimVal::StringDyn(s) => Some(Ok(PrimVal::U64(s.len() as u64))),
                    _ => None,
                }
            }
            BuiltinOp::StrConcat => {
                if args.len() != 2 {
                    return None;
                }
                match (
                    self.extract_prim_val(args[0])?,
                    self.extract_prim_val(args[1])?,
                ) {
                    (PrimVal::StringDyn(a), PrimVal::StringDyn(b)) => {
                        Some(Ok(PrimVal::StringDyn(format!("{a}{b}"))))
                    }
                    _ => None,
                }
            }
            BuiltinOp::StrSlice => {
                if args.len() != 3 {
                    return None;
                }
                match (
                    self.extract_prim_val(args[0])?,
                    self.extract_prim_val(args[1])?,
                    self.extract_prim_val(args[2])?,
                ) {
                    (PrimVal::StringDyn(s), PrimVal::U64(start_u64), PrimVal::U64(len_u64)) => {
                        let start = usize::try_from(start_u64).ok()?;
                        let len = usize::try_from(len_u64).ok()?;
                        let end = start.checked_add(len)?;
                        if end <= s.len() && s.is_char_boundary(start) && s.is_char_boundary(end) {
                            Some(Ok(PrimVal::StringDyn(s[start..end].to_string())))
                        } else {
                            None
                        }
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn eval_prim_bin<F>(
        &self,
        args: &[ValId],
        expected_kind: PrimKind,
        f: F,
    ) -> Option<Result<PrimVal, bool>>
    where
        F: FnOnce(PrimVal, PrimVal) -> Option<Result<PrimVal, bool>>,
    {
        if args.len() != 2 {
            return None;
        }
        let a = self.extract_prim_val(args[0])?;
        let b = self.extract_prim_val(args[1])?;
        if a.kind() != expected_kind || b.kind() != expected_kind {
            return None;
        }
        f(a, b)
    }

    fn eval_prim_cmp(
        &self,
        args: &[ValId],
        expected_kind: PrimKind,
        cmp_kind: u8,
    ) -> Option<Result<PrimVal, bool>> {
        if args.len() != 2 {
            return None;
        }
        let a = self.extract_prim_val(args[0])?;
        let b = self.extract_prim_val(args[1])?;
        if a.kind() != expected_kind || b.kind() != expected_kind {
            return None;
        }
        let res = match (a, b) {
            (PrimVal::U8(x), PrimVal::U8(y)) => match cmp_kind {
                0 => x == y,
                1 => x < y,
                _ => x <= y,
            },
            (PrimVal::I32(x), PrimVal::I32(y)) => match cmp_kind {
                0 => x == y,
                1 => x < y,
                _ => x <= y,
            },
            (PrimVal::I64(x), PrimVal::I64(y)) => match cmp_kind {
                0 => x == y,
                1 => x < y,
                _ => x <= y,
            },
            (PrimVal::U64(x), PrimVal::U64(y)) => match cmp_kind {
                0 => x == y,
                1 => x < y,
                _ => x <= y,
            },
            (PrimVal::F64Bits(x), PrimVal::F64Bits(y)) => {
                let fx = f64::from_bits(x);
                let fy = f64::from_bits(y);
                match cmp_kind {
                    0 => fx == fy,
                    1 => fx < fy,
                    _ => fx <= fy,
                }
            }
            _ => return None,
        };
        Some(Err(res))
    }

    fn eval_prim_op(
        &mut self,
        op: BuiltinOp,
        type_args_val: ValListId,
        args_val: ValListId,
        steps: &mut usize,
        limit: usize,
    ) -> Result<ValId, KernelError> {
        let args_vec = self.val_lists.get(args_val.0).clone();
        match self.try_reduce_prim_op(op, &args_vec) {
            Some(Ok(pv)) => {
                if *steps >= limit {
                    return Err(KernelError::StepLimitExceeded);
                }
                *steps += 1;
                let tid = TermId(self.terms.intern(SynNode::PrimLit(pv)));
                Ok(self.intern_val(Val::PrimLit(tid)))
            }
            Some(Err(b)) => {
                if *steps >= limit {
                    return Err(KernelError::StepLimitExceeded);
                }
                *steps += 1;
                Ok(self.intern_val(if b { Val::BoolTrue } else { Val::BoolFalse }))
            }
            None => Ok(self.intern_neutral(Neutral::PrimOp {
                op,
                type_args: type_args_val,
                args: args_val,
            })),
        }
    }

    /// Converts a heap-allocated `Term` tree into deduplicated `TermId` nodes iteratively.
    pub fn internalize(&mut self, root: &Term) -> TermId {
        enum Task<'a> {
            Enter(&'a Term),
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

        let mut tasks = vec![Task::Enter(root)];
        let mut results: Vec<TermId> = Vec::new();
        while let Some(task) = tasks.pop() {
            match task {
                Task::Enter(t) => match t {
                    Term::Var(i) => results.push(TermId(self.terms.intern(SynNode::Var(*i)))),
                    Term::Universe(u) => {
                        results.push(TermId(self.terms.intern(SynNode::Universe(*u))))
                    }
                    Term::Pi {
                        mult,
                        domain,
                        codomain,
                    } => {
                        tasks.push(Task::BuildPi(*mult));
                        tasks.push(Task::Enter(codomain));
                        tasks.push(Task::Enter(domain));
                    }
                    Term::Lam { mult, domain, body } => {
                        tasks.push(Task::BuildLam(*mult));
                        tasks.push(Task::Enter(body));
                        tasks.push(Task::Enter(domain));
                    }
                    Term::App { mult, func, arg } => {
                        tasks.push(Task::BuildApp(*mult));
                        tasks.push(Task::Enter(arg));
                        tasks.push(Task::Enter(func));
                    }
                    Term::BoolTy => results.push(TermId(self.terms.intern(SynNode::BoolTy))),
                    Term::BoolFalse => results.push(TermId(self.terms.intern(SynNode::BoolFalse))),
                    Term::BoolTrue => results.push(TermId(self.terms.intern(SynNode::BoolTrue))),
                    Term::BoolElim {
                        motive,
                        on_false,
                        on_true,
                        scrutinee,
                    } => {
                        tasks.push(Task::BuildBoolElim);
                        tasks.push(Task::Enter(scrutinee));
                        tasks.push(Task::Enter(on_true));
                        tasks.push(Task::Enter(on_false));
                        tasks.push(Task::Enter(motive));
                    }
                    Term::NatTy => results.push(TermId(self.terms.intern(SynNode::NatTy))),
                    Term::NatZero => results.push(TermId(self.terms.intern(SynNode::NatZero))),
                    Term::NatSucc(pred) => {
                        tasks.push(Task::BuildNatSucc);
                        tasks.push(Task::Enter(pred));
                    }
                    Term::NatElim {
                        motive,
                        on_zero,
                        on_succ,
                        scrutinee,
                    } => {
                        tasks.push(Task::BuildNatElim);
                        tasks.push(Task::Enter(scrutinee));
                        tasks.push(Task::Enter(on_succ));
                        tasks.push(Task::Enter(on_zero));
                        tasks.push(Task::Enter(motive));
                    }
                    Term::EqTy { ty, lhs, rhs } => {
                        tasks.push(Task::BuildEqTy);
                        tasks.push(Task::Enter(rhs));
                        tasks.push(Task::Enter(lhs));
                        tasks.push(Task::Enter(ty));
                    }
                    Term::Refl { ty, term } => {
                        tasks.push(Task::BuildRefl);
                        tasks.push(Task::Enter(term));
                        tasks.push(Task::Enter(ty));
                    }
                    Term::EqElim {
                        motive,
                        on_refl,
                        lhs,
                        rhs,
                        proof,
                    } => {
                        tasks.push(Task::BuildEqElim);
                        tasks.push(Task::Enter(proof));
                        tasks.push(Task::Enter(rhs));
                        tasks.push(Task::Enter(lhs));
                        tasks.push(Task::Enter(on_refl));
                        tasks.push(Task::Enter(motive));
                    }
                    Term::WorldTy => results.push(TermId(self.terms.intern(SynNode::WorldTy))),
                    Term::External(r) => {
                        results.push(TermId(self.terms.intern(SynNode::External(*r))))
                    }
                    Term::Sigma {
                        mult,
                        fst_ty,
                        snd_ty,
                    } => {
                        tasks.push(Task::BuildSigma(*mult));
                        tasks.push(Task::Enter(snd_ty));
                        tasks.push(Task::Enter(fst_ty));
                    }
                    Term::Pair { mult, ty, fst, snd } => {
                        tasks.push(Task::BuildPair(*mult));
                        tasks.push(Task::Enter(snd));
                        tasks.push(Task::Enter(fst));
                        tasks.push(Task::Enter(ty));
                    }
                    Term::SigmaElim {
                        motive,
                        body,
                        scrutinee,
                    } => {
                        tasks.push(Task::BuildSigmaElim);
                        tasks.push(Task::Enter(scrutinee));
                        tasks.push(Task::Enter(body));
                        tasks.push(Task::Enter(motive));
                    }
                    Term::UnitTy => results.push(TermId(self.terms.intern(SynNode::UnitTy))),
                    Term::UnitVal => results.push(TermId(self.terms.intern(SynNode::UnitVal))),
                    Term::UnitElim {
                        motive,
                        body,
                        scrutinee,
                    } => {
                        tasks.push(Task::BuildUnitElim);
                        tasks.push(Task::Enter(scrutinee));
                        tasks.push(Task::Enter(body));
                        tasks.push(Task::Enter(motive));
                    }
                    Term::EmptyTy => results.push(TermId(self.terms.intern(SynNode::EmptyTy))),
                    Term::EmptyElim {
                        mult,
                        motive,
                        scrutinee,
                    } => {
                        tasks.push(Task::BuildEmptyElim(*mult));
                        tasks.push(Task::Enter(scrutinee));
                        tasks.push(Task::Enter(motive));
                    }
                    Term::IndTy {
                        decl,
                        params,
                        indices,
                    } => {
                        tasks.push(Task::BuildIndTy {
                            decl: *decl,
                            n_params: params.len(),
                            n_indices: indices.len(),
                        });
                        for idx_t in indices.iter().rev() {
                            tasks.push(Task::Enter(idx_t));
                        }
                        for p in params.iter().rev() {
                            tasks.push(Task::Enter(p));
                        }
                    }
                    Term::Ctor {
                        decl,
                        ctor_idx,
                        params,
                        args,
                    } => {
                        let mults: Vec<Multiplicity> = args.iter().map(|(m, _)| *m).collect();
                        tasks.push(Task::BuildCtor {
                            decl: *decl,
                            ctor_idx: *ctor_idx,
                            n_params: params.len(),
                            mults,
                        });
                        for (_, arg) in args.iter().rev() {
                            tasks.push(Task::Enter(arg));
                        }
                        for p in params.iter().rev() {
                            tasks.push(Task::Enter(p));
                        }
                    }
                    Term::IndElim {
                        decl,
                        params,
                        motive,
                        branches,
                        scrutinee,
                    } => {
                        tasks.push(Task::BuildIndElim {
                            decl: *decl,
                            n_params: params.len(),
                            n_branches: branches.len(),
                        });
                        tasks.push(Task::Enter(scrutinee));
                        for br in branches.iter().rev() {
                            tasks.push(Task::Enter(br));
                        }
                        tasks.push(Task::Enter(motive));
                        for p in params.iter().rev() {
                            tasks.push(Task::Enter(p));
                        }
                    }
                    Term::Fix { ty, body } => {
                        tasks.push(Task::BuildFix);
                        tasks.push(Task::Enter(body));
                        tasks.push(Task::Enter(ty));
                    }
                    Term::StringTy => results.push(TermId(self.terms.intern(SynNode::StringTy))),
                    Term::StringLit(s) => {
                        results.push(TermId(self.terms.intern(SynNode::StringLit(s.clone()))))
                    }
                    Term::PrimTy(k) => results.push(TermId(self.terms.intern(SynNode::PrimTy(*k)))),
                    Term::PrimLit(v) => {
                        results.push(TermId(self.terms.intern(SynNode::PrimLit(v.clone()))))
                    }
                    Term::PrimOp {
                        op,
                        type_args,
                        args,
                    } => {
                        tasks.push(Task::BuildPrimOp {
                            op: *op,
                            n_type_args: type_args.len(),
                            n_args: args.len(),
                        });
                        for a in args.iter().rev() {
                            tasks.push(Task::Enter(a));
                        }
                        for t in type_args.iter().rev() {
                            tasks.push(Task::Enter(t));
                        }
                    }
                },

                Task::BuildPi(mult) => {
                    let codomain = results.pop().unwrap();
                    let domain = results.pop().unwrap();
                    results.push(TermId(self.terms.intern(SynNode::Pi {
                        mult,
                        domain,
                        codomain,
                    })));
                }
                Task::BuildLam(mult) => {
                    let body = results.pop().unwrap();
                    let domain = results.pop().unwrap();
                    results.push(TermId(self.terms.intern(SynNode::Lam {
                        mult,
                        domain,
                        body,
                    })));
                }
                Task::BuildApp(mult) => {
                    let arg = results.pop().unwrap();
                    let func = results.pop().unwrap();
                    results.push(TermId(self.terms.intern(SynNode::App { mult, func, arg })));
                }
                Task::BuildBoolElim => {
                    let scrutinee = results.pop().unwrap();
                    let on_true = results.pop().unwrap();
                    let on_false = results.pop().unwrap();
                    let motive = results.pop().unwrap();
                    results.push(TermId(self.terms.intern(SynNode::BoolElim {
                        motive,
                        on_false,
                        on_true,
                        scrutinee,
                    })));
                }
                Task::BuildNatSucc => {
                    let pred = results.pop().unwrap();
                    results.push(TermId(self.terms.intern(SynNode::NatSucc(pred))));
                }
                Task::BuildNatElim => {
                    let scrutinee = results.pop().unwrap();
                    let on_succ = results.pop().unwrap();
                    let on_zero = results.pop().unwrap();
                    let motive = results.pop().unwrap();
                    results.push(TermId(self.terms.intern(SynNode::NatElim {
                        motive,
                        on_zero,
                        on_succ,
                        scrutinee,
                    })));
                }
                Task::BuildEqTy => {
                    let rhs = results.pop().unwrap();
                    let lhs = results.pop().unwrap();
                    let ty = results.pop().unwrap();
                    results.push(TermId(self.terms.intern(SynNode::EqTy { ty, lhs, rhs })));
                }
                Task::BuildRefl => {
                    let term = results.pop().unwrap();
                    let ty = results.pop().unwrap();
                    results.push(TermId(self.terms.intern(SynNode::Refl { ty, term })));
                }
                Task::BuildEqElim => {
                    let proof = results.pop().unwrap();
                    let rhs = results.pop().unwrap();
                    let lhs = results.pop().unwrap();
                    let on_refl = results.pop().unwrap();
                    let motive = results.pop().unwrap();
                    results.push(TermId(self.terms.intern(SynNode::EqElim {
                        motive,
                        on_refl,
                        lhs,
                        rhs,
                        proof,
                    })));
                }
                Task::BuildSigma(mult) => {
                    let snd_ty = results.pop().unwrap();
                    let fst_ty = results.pop().unwrap();
                    results.push(TermId(self.terms.intern(SynNode::Sigma {
                        mult,
                        fst_ty,
                        snd_ty,
                    })));
                }
                Task::BuildPair(mult) => {
                    let snd = results.pop().unwrap();
                    let fst = results.pop().unwrap();
                    let ty = results.pop().unwrap();
                    results.push(TermId(self.terms.intern(SynNode::Pair {
                        mult,
                        ty,
                        fst,
                        snd,
                    })));
                }
                Task::BuildSigmaElim => {
                    let scrutinee = results.pop().unwrap();
                    let body = results.pop().unwrap();
                    let motive = results.pop().unwrap();
                    results.push(TermId(self.terms.intern(SynNode::SigmaElim {
                        motive,
                        body,
                        scrutinee,
                    })));
                }
                Task::BuildUnitElim => {
                    let scrutinee = results.pop().unwrap();
                    let body = results.pop().unwrap();
                    let motive = results.pop().unwrap();
                    results.push(TermId(self.terms.intern(SynNode::UnitElim {
                        motive,
                        body,
                        scrutinee,
                    })));
                }
                Task::BuildEmptyElim(mult) => {
                    let scrutinee = results.pop().unwrap();
                    let motive = results.pop().unwrap();
                    results.push(TermId(self.terms.intern(SynNode::EmptyElim {
                        mult,
                        motive,
                        scrutinee,
                    })));
                }
                Task::BuildIndTy {
                    decl,
                    n_params,
                    n_indices,
                } => {
                    let mut indices = Vec::with_capacity(n_indices);
                    for _ in 0..n_indices {
                        indices.push(results.pop().unwrap());
                    }
                    indices.reverse();
                    let mut params = Vec::with_capacity(n_params);
                    for _ in 0..n_params {
                        params.push(results.pop().unwrap());
                    }
                    params.reverse();
                    results.push(TermId(self.terms.intern(SynNode::IndTy {
                        decl,
                        params,
                        indices,
                    })));
                }
                Task::BuildCtor {
                    decl,
                    ctor_idx,
                    n_params,
                    mults,
                } => {
                    let mut raw_args = Vec::with_capacity(mults.len());
                    for _ in 0..mults.len() {
                        raw_args.push(results.pop().unwrap());
                    }
                    raw_args.reverse();
                    let args = mults.into_iter().zip(raw_args).collect();
                    let mut params = Vec::with_capacity(n_params);
                    for _ in 0..n_params {
                        params.push(results.pop().unwrap());
                    }
                    params.reverse();
                    results.push(TermId(self.terms.intern(SynNode::Ctor {
                        decl,
                        ctor_idx,
                        params,
                        args,
                    })));
                }
                Task::BuildIndElim {
                    decl,
                    n_params,
                    n_branches,
                } => {
                    let scrutinee = results.pop().unwrap();
                    let mut branches = Vec::with_capacity(n_branches);
                    for _ in 0..n_branches {
                        branches.push(results.pop().unwrap());
                    }
                    branches.reverse();
                    let motive = results.pop().unwrap();
                    let mut params = Vec::with_capacity(n_params);
                    for _ in 0..n_params {
                        params.push(results.pop().unwrap());
                    }
                    params.reverse();
                    results.push(TermId(self.terms.intern(SynNode::IndElim {
                        decl,
                        params,
                        motive,
                        branches,
                        scrutinee,
                    })));
                }
                Task::BuildFix => {
                    let body = results.pop().unwrap();
                    let ty = results.pop().unwrap();
                    results.push(TermId(self.terms.intern(SynNode::Fix { ty, body })));
                }
                Task::BuildPrimOp {
                    op,
                    n_type_args,
                    n_args,
                } => {
                    let mut args = Vec::with_capacity(n_args);
                    for _ in 0..n_args {
                        args.push(results.pop().unwrap());
                    }
                    args.reverse();
                    let mut type_args = Vec::with_capacity(n_type_args);
                    for _ in 0..n_type_args {
                        type_args.push(results.pop().unwrap());
                    }
                    type_args.reverse();
                    results.push(TermId(self.terms.intern(SynNode::PrimOp {
                        op,
                        type_args,
                        args,
                    })));
                }
            }
        }
        results.pop().unwrap()
    }

    /// Evaluates `root` to a weak head normal form (`ValId`) using an explicit heap work-stack.
    pub fn eval(
        &mut self,
        root: TermId,
        init_env: EnvId,
        steps: &mut usize,
        limit: usize,
        cas: Option<&CasStore>,
    ) -> Result<ValId, KernelError> {
        enum Mode {
            Eval(TermId, EnvId),
            Apply(Multiplicity, ValId, ValId),
            Done(ValId),
            CollectNext(Box<IndCollect>),
        }
        let mut mode = Mode::Eval(root, init_env);
        let mut stack: Vec<EvalFrame> = Vec::new();
        let mut visited: HashSet<[u8; 32]> = HashSet::new();
        loop {
            match mode {
                Mode::CollectNext(mut st) => {
                    if let Some(rec_arg) = st.pending.pop() {
                        let scrut_frame = EvalFrame::IndElimScrut {
                            decl: st.decl,
                            params_terms: st.params_terms.clone(),
                            motive: st.motive,
                            branches: st.branches.clone(),
                            env: st.env,
                        };
                        stack.push(EvalFrame::IndElimCollect(st));
                        stack.push(scrut_frame);
                        mode = Mode::Done(rec_arg);
                    } else {
                        let IndCollect {
                            selected_branch,
                            env,
                            fields,
                            ihs,
                            ..
                        } = *st;
                        let mut all_call_args = fields;
                        all_call_args.extend(ihs);
                        let mut iter = all_call_args.into_iter();
                        if let Some(first_arg) = iter.next() {
                            stack.push(EvalFrame::IndElimReduceIter {
                                branch_fn: first_arg,
                                remaining_args: iter,
                            });
                        }
                        mode = Mode::Eval(selected_branch, env);
                    }
                }
                Mode::Eval(tid, env) => {
                    let node = self.terms.get(tid.0).clone();
                    match node {
                        SynNode::Var(idx) => {
                            let val = self.env_lookup(env, idx)?;
                            mode = Mode::Done(val);
                        }
                        SynNode::Universe(u) => {
                            mode = Mode::Done(self.intern_val(Val::Universe(u)));
                        }
                        SynNode::Pi {
                            mult,
                            domain,
                            codomain,
                        } => {
                            stack.push(EvalFrame::PiDomain {
                                mult,
                                codomain,
                                env,
                            });
                            mode = Mode::Eval(domain, env);
                        }
                        SynNode::Lam { mult, domain, body } => {
                            stack.push(EvalFrame::LamDomain { mult, body, env });
                            mode = Mode::Eval(domain, env);
                        }
                        SynNode::App { mult, func, arg } => {
                            stack.push(EvalFrame::AppFunc { mult, arg, env });
                            mode = Mode::Eval(func, env);
                        }
                        SynNode::BoolTy => mode = Mode::Done(self.intern_val(Val::BoolTy)),
                        SynNode::BoolFalse => mode = Mode::Done(self.intern_val(Val::BoolFalse)),
                        SynNode::BoolTrue => mode = Mode::Done(self.intern_val(Val::BoolTrue)),
                        SynNode::BoolElim {
                            motive,
                            on_false,
                            on_true,
                            scrutinee,
                        } => {
                            stack.push(EvalFrame::BoolElimScrut {
                                motive,
                                on_false,
                                on_true,
                                env,
                            });
                            mode = Mode::Eval(scrutinee, env);
                        }
                        SynNode::NatTy => mode = Mode::Done(self.intern_val(Val::NatTy)),
                        SynNode::NatZero => mode = Mode::Done(self.intern_val(Val::NatZero)),
                        SynNode::NatSucc(pred) => {
                            stack.push(EvalFrame::NatSucc);
                            mode = Mode::Eval(pred, env);
                        }
                        SynNode::NatElim {
                            motive,
                            on_zero,
                            on_succ,
                            scrutinee,
                        } => {
                            stack.push(EvalFrame::NatElimScrut {
                                motive,
                                on_zero,
                                on_succ,
                                env,
                            });
                            mode = Mode::Eval(scrutinee, env);
                        }
                        SynNode::EqTy { ty, lhs, rhs } => {
                            stack.push(EvalFrame::EqTyTy { lhs, rhs, env });
                            mode = Mode::Eval(ty, env);
                        }
                        SynNode::Refl { ty, term } => {
                            stack.push(EvalFrame::ReflTy { term, env });
                            mode = Mode::Eval(ty, env);
                        }
                        SynNode::EqElim {
                            motive,
                            on_refl,
                            lhs,
                            rhs,
                            proof,
                        } => {
                            stack.push(EvalFrame::EqElimProof {
                                motive,
                                on_refl,
                                lhs,
                                rhs,
                                env,
                            });
                            mode = Mode::Eval(proof, env);
                        }
                        SynNode::WorldTy => mode = Mode::Done(self.intern_val(Val::WorldTy)),
                        SynNode::External(r) => match cas {
                            Some(store) => {
                                if *steps >= limit {
                                    return Err(KernelError::StepLimitExceeded);
                                }
                                *steps += 1;
                                if visited.len() >= MAX_EXTERNAL_DEPTH || !visited.insert(r.0.0) {
                                    return Err(KernelError::ExternalCycleDetected);
                                }
                                let ext_tid = if let Some(&cached) = self.external_cache.get(&r.0) {
                                    cached
                                } else {
                                    let loaded: Term = store.get_node(r.0)?;
                                    let id = self.internalize(&loaded);
                                    self.external_cache.insert(r.0, id);
                                    id
                                };
                                if matches!(
                                    self.terms.get(ext_tid.0),
                                    SynNode::StringLit(s) if s.starts_with("extern:")
                                ) {
                                    visited.remove(&r.0.0);
                                    mode = Mode::Done(self.intern_neutral(Neutral::External(r)));
                                } else {
                                    stack.push(EvalFrame::PopExternal { cid: r.0.0 });
                                    mode = Mode::Eval(ext_tid, self.empty_env);
                                }
                            }
                            None => {
                                mode = Mode::Done(self.intern_neutral(Neutral::External(r)));
                            }
                        },
                        SynNode::Sigma {
                            mult,
                            fst_ty,
                            snd_ty,
                        } => {
                            stack.push(EvalFrame::SigmaFstTy { mult, snd_ty, env });
                            mode = Mode::Eval(fst_ty, env);
                        }
                        SynNode::Pair { mult, ty, fst, snd } => {
                            stack.push(EvalFrame::PairTy {
                                mult,
                                fst,
                                snd,
                                env,
                            });
                            mode = Mode::Eval(ty, env);
                        }
                        SynNode::SigmaElim {
                            motive,
                            body,
                            scrutinee,
                        } => {
                            stack.push(EvalFrame::SigmaElimScrut { motive, body, env });
                            mode = Mode::Eval(scrutinee, env);
                        }
                        SynNode::UnitTy => mode = Mode::Done(self.intern_val(Val::UnitTy)),
                        SynNode::UnitVal => mode = Mode::Done(self.intern_val(Val::UnitVal)),
                        SynNode::UnitElim {
                            motive,
                            body,
                            scrutinee,
                        } => {
                            stack.push(EvalFrame::UnitElimScrut { motive, body, env });
                            mode = Mode::Eval(scrutinee, env);
                        }
                        SynNode::EmptyTy => mode = Mode::Done(self.intern_val(Val::EmptyTy)),
                        SynNode::EmptyElim {
                            mult,
                            motive,
                            scrutinee,
                        } => {
                            stack.push(EvalFrame::EmptyElimScrut { mult, motive, env });
                            mode = Mode::Eval(scrutinee, env);
                        }
                        SynNode::IndTy {
                            decl,
                            params,
                            indices,
                        } => {
                            let mut rem = params;
                            rem.reverse();
                            let cont = EvalListCont::IndTyParams {
                                decl,
                                indices: indices.clone(),
                                env,
                            };
                            if let Some(first) = rem.pop() {
                                stack.push(EvalFrame::EvalList {
                                    remaining: rem,
                                    done: Vec::new(),
                                    env,
                                    cont,
                                });
                                mode = Mode::Eval(first, env);
                            } else {
                                let empty_p = self.intern_val_list(Vec::new());
                                let mut rem_i = indices;
                                rem_i.reverse();
                                let cont_i = EvalListCont::IndTyIndices {
                                    decl,
                                    params_val: empty_p,
                                };
                                if let Some(first_i) = rem_i.pop() {
                                    stack.push(EvalFrame::EvalList {
                                        remaining: rem_i,
                                        done: Vec::new(),
                                        env,
                                        cont: cont_i,
                                    });
                                    mode = Mode::Eval(first_i, env);
                                } else {
                                    let empty_i = self.intern_val_list(Vec::new());
                                    mode = Mode::Done(self.intern_val(Val::IndTy {
                                        decl,
                                        params: empty_p,
                                        indices: empty_i,
                                    }));
                                }
                            }
                        }
                        SynNode::Ctor {
                            decl,
                            ctor_idx,
                            params,
                            args,
                        } => {
                            let mults =
                                self.intern_mult_list(args.iter().map(|(m, _)| *m).collect());
                            let mut arg_terms: Vec<TermId> =
                                args.into_iter().map(|(_, t)| t).collect();
                            let mut rem = params;
                            rem.reverse();
                            if let Some(first) = rem.pop() {
                                stack.push(EvalFrame::EvalList {
                                    remaining: rem,
                                    done: Vec::new(),
                                    env,
                                    cont: EvalListCont::CtorParams {
                                        decl,
                                        ctor_idx,
                                        mults,
                                        arg_terms,
                                        env,
                                    },
                                });
                                mode = Mode::Eval(first, env);
                            } else {
                                let empty_p = self.intern_val_list(Vec::new());
                                arg_terms.reverse();
                                if let Some(first_a) = arg_terms.pop() {
                                    stack.push(EvalFrame::EvalList {
                                        remaining: arg_terms,
                                        done: Vec::new(),
                                        env,
                                        cont: EvalListCont::CtorArgs {
                                            decl,
                                            ctor_idx,
                                            params_val: empty_p,
                                            mults,
                                        },
                                    });
                                    mode = Mode::Eval(first_a, env);
                                } else {
                                    let empty_a = self.intern_val_list(Vec::new());
                                    mode = Mode::Done(self.intern_val(Val::Ctor {
                                        decl,
                                        ctor_idx,
                                        params: empty_p,
                                        mults,
                                        args: empty_a,
                                    }));
                                }
                            }
                        }
                        SynNode::IndElim {
                            decl,
                            params,
                            motive,
                            branches,
                            scrutinee,
                        } => {
                            stack.push(EvalFrame::IndElimScrut {
                                decl,
                                params_terms: params,
                                motive,
                                branches,
                                env,
                            });
                            mode = Mode::Eval(scrutinee, env);
                        }
                        SynNode::Fix { ty, body } => {
                            stack.push(EvalFrame::FixTy { body, env });
                            mode = Mode::Eval(ty, env);
                        }
                        SynNode::StringTy => mode = Mode::Done(self.intern_val(Val::StringTy)),
                        SynNode::StringLit(_) => {
                            mode = Mode::Done(self.intern_val(Val::StringLit(tid)))
                        }
                        SynNode::PrimTy(k) => mode = Mode::Done(self.intern_val(Val::PrimTy(k))),
                        SynNode::PrimLit(_) => {
                            mode = Mode::Done(self.intern_val(Val::PrimLit(tid)))
                        }
                        SynNode::PrimOp {
                            op,
                            mut type_args,
                            mut args,
                        } => {
                            type_args.reverse();
                            if let Some(first_t) = type_args.pop() {
                                stack.push(EvalFrame::EvalList {
                                    remaining: type_args,
                                    done: Vec::new(),
                                    env,
                                    cont: EvalListCont::PrimOpTypeArgs { op, args, env },
                                });
                                mode = Mode::Eval(first_t, env);
                            } else {
                                let empty_t = self.intern_val_list(Vec::new());
                                args.reverse();
                                if let Some(first_a) = args.pop() {
                                    stack.push(EvalFrame::EvalList {
                                        remaining: args,
                                        done: Vec::new(),
                                        env,
                                        cont: EvalListCont::PrimOpArgs {
                                            op,
                                            type_args_val: empty_t,
                                        },
                                    });
                                    mode = Mode::Eval(first_a, env);
                                } else {
                                    let empty_a = self.intern_val_list(Vec::new());
                                    let res =
                                        self.eval_prim_op(op, empty_t, empty_a, steps, limit)?;
                                    mode = Mode::Done(res);
                                }
                            }
                        }
                    }
                }

                Mode::Apply(mult, fn_val, arg_val) => match *self.vals.get(fn_val.0) {
                    Val::Lam { body, .. } => {
                        if *steps >= limit {
                            return Err(KernelError::StepLimitExceeded);
                        }
                        *steps += 1;
                        let next_env = self.push_env(arg_val, body.env);
                        mode = Mode::Eval(body.body, next_env);
                    }
                    Val::Neutral(nid) => {
                        let stuck = self.intern_neutral(Neutral::App {
                            mult,
                            func: nid,
                            arg: arg_val,
                        });
                        mode = Mode::Done(stuck);
                    }
                    _ => return Err(KernelError::ExpectedPi),
                },
                Mode::Done(val) => {
                    let Some(frame) = stack.pop() else {
                        return Ok(val);
                    };
                    match frame {
                        EvalFrame::PiDomain {
                            mult,
                            codomain,
                            env,
                        } => {
                            let pi = self.intern_val(Val::Pi {
                                mult,
                                domain: val,
                                codomain: Closure {
                                    body: codomain,
                                    env,
                                },
                            });
                            mode = Mode::Done(pi);
                        }
                        EvalFrame::LamDomain { mult, body, env } => {
                            let lam = self.intern_val(Val::Lam {
                                mult,
                                domain: val,
                                body: Closure { body, env },
                            });
                            mode = Mode::Done(lam);
                        }
                        EvalFrame::AppFunc { mult, arg, env } => {
                            stack.push(EvalFrame::ApplyArg {
                                mult,
                                func_val: val,
                            });
                            mode = Mode::Eval(arg, env);
                        }
                        EvalFrame::ApplyArg { mult, func_val } => {
                            mode = Mode::Apply(mult, func_val, val);
                        }
                        EvalFrame::BoolElimScrut {
                            motive,
                            on_false,
                            on_true,
                            env,
                        } => match *self.vals.get(val.0) {
                            Val::BoolFalse => {
                                if *steps >= limit {
                                    return Err(KernelError::StepLimitExceeded);
                                }
                                *steps += 1;
                                mode = Mode::Eval(on_false, env);
                            }
                            Val::BoolTrue => {
                                if *steps >= limit {
                                    return Err(KernelError::StepLimitExceeded);
                                }
                                *steps += 1;
                                mode = Mode::Eval(on_true, env);
                            }
                            Val::Neutral(nid) => {
                                stack.push(EvalFrame::BoolElimNeutral {
                                    motive: Closure { body: motive, env },
                                    scrutinee: nid,
                                    on_true_term: on_true,
                                    env,
                                });
                                mode = Mode::Eval(on_false, env);
                            }
                            _ => return Err(KernelError::TypeMismatch),
                        },
                        EvalFrame::BoolElimNeutral {
                            motive,
                            scrutinee,
                            on_true_term,
                            env,
                        } => {
                            stack.push(EvalFrame::BoolElimNeutralFinish {
                                motive,
                                scrutinee,
                                on_false_val: val,
                            });
                            mode = Mode::Eval(on_true_term, env);
                        }
                        EvalFrame::BoolElimNeutralFinish {
                            motive,
                            scrutinee,
                            on_false_val,
                        } => {
                            let neu = self.intern_neutral(Neutral::BoolElim {
                                motive,
                                on_false: on_false_val,
                                on_true: val,
                                scrutinee,
                            });
                            mode = Mode::Done(neu);
                        }
                        EvalFrame::NatSucc => {
                            let succ = self.intern_val(Val::NatSucc(val));
                            mode = Mode::Done(succ);
                        }
                        EvalFrame::NatElimScrut {
                            motive,
                            on_zero,
                            on_succ,
                            env,
                        } => match *self.vals.get(val.0) {
                            Val::NatZero => {
                                if *steps >= limit {
                                    return Err(KernelError::StepLimitExceeded);
                                }
                                *steps += 1;
                                mode = Mode::Eval(on_zero, env);
                            }
                            Val::NatSucc(inner) => {
                                if *steps >= limit {
                                    return Err(KernelError::StepLimitExceeded);
                                }
                                *steps += 1;
                                stack.push(EvalFrame::NatElimSuccStep {
                                    motive,
                                    on_zero,
                                    on_succ,
                                    inner,
                                    env,
                                });
                                mode = Mode::Eval(on_succ, env);
                            }
                            Val::Neutral(nid) => {
                                stack.push(EvalFrame::NatElimNeutral {
                                    motive: Closure { body: motive, env },
                                    scrutinee: nid,
                                    on_succ_term: on_succ,
                                    env,
                                });
                                mode = Mode::Eval(on_zero, env);
                            }
                            _ => return Err(KernelError::TypeMismatch),
                        },
                        EvalFrame::NatElimSuccStep {
                            motive,
                            on_zero,
                            on_succ,
                            inner,
                            env,
                        } => {
                            stack.push(EvalFrame::NatElimSuccReady {
                                motive,
                                on_zero,
                                on_succ,
                                inner,
                                env,
                            });
                            mode = Mode::Apply(Multiplicity::Omega, val, inner);
                        }
                        EvalFrame::NatElimSuccReady {
                            motive,
                            on_zero,
                            on_succ,
                            inner,
                            env,
                        } => {
                            stack.push(EvalFrame::ApplyArg {
                                mult: Multiplicity::Omega,
                                func_val: val,
                            });
                            stack.push(EvalFrame::NatElimScrut {
                                motive,
                                on_zero,
                                on_succ,
                                env,
                            });
                            mode = Mode::Done(inner);
                        }
                        EvalFrame::NatElimNeutral {
                            motive,
                            scrutinee,
                            on_succ_term,
                            env,
                        } => {
                            stack.push(EvalFrame::NatElimNeutralFinish {
                                motive,
                                scrutinee,
                                on_zero_val: val,
                            });
                            mode = Mode::Eval(on_succ_term, env);
                        }
                        EvalFrame::NatElimNeutralFinish {
                            motive,
                            scrutinee,
                            on_zero_val,
                        } => {
                            let neu = self.intern_neutral(Neutral::NatElim {
                                motive,
                                on_zero: on_zero_val,
                                on_succ: val,
                                scrutinee,
                            });
                            mode = Mode::Done(neu);
                        }
                        EvalFrame::EqTyTy { lhs, rhs, env } => {
                            stack.push(EvalFrame::EqTyLhs {
                                ty_val: val,
                                rhs,
                                env,
                            });
                            mode = Mode::Eval(lhs, env);
                        }
                        EvalFrame::EqTyLhs { ty_val, rhs, env } => {
                            stack.push(EvalFrame::EqTyRhs {
                                ty_val,
                                lhs_val: val,
                            });
                            mode = Mode::Eval(rhs, env);
                        }
                        EvalFrame::EqTyRhs { ty_val, lhs_val } => {
                            let eq = self.intern_val(Val::EqTy {
                                ty: ty_val,
                                lhs: lhs_val,
                                rhs: val,
                            });
                            mode = Mode::Done(eq);
                        }
                        EvalFrame::ReflTy { term, env } => {
                            stack.push(EvalFrame::ReflTerm { ty_val: val });
                            mode = Mode::Eval(term, env);
                        }
                        EvalFrame::ReflTerm { ty_val } => {
                            let refl = self.intern_val(Val::Refl {
                                ty: ty_val,
                                term: val,
                            });
                            mode = Mode::Done(refl);
                        }
                        EvalFrame::EqElimProof {
                            motive,
                            on_refl,
                            lhs,
                            rhs,
                            env,
                        } => match *self.vals.get(val.0) {
                            Val::Refl { .. } => {
                                if *steps >= limit {
                                    return Err(KernelError::StepLimitExceeded);
                                }
                                *steps += 1;
                                mode = Mode::Eval(on_refl, env);
                            }
                            Val::Neutral(nid) => {
                                stack.push(EvalFrame::EqElimNeutralOnRefl {
                                    motive: Closure { body: motive, env },
                                    lhs,
                                    rhs,
                                    proof: nid,
                                    env,
                                });
                                mode = Mode::Eval(on_refl, env);
                            }
                            _ => return Err(KernelError::TypeMismatch),
                        },
                        EvalFrame::EqElimNeutralOnRefl {
                            motive,
                            lhs,
                            rhs,
                            proof,
                            env,
                        } => {
                            stack.push(EvalFrame::EqElimNeutralLhs {
                                motive,
                                on_refl_val: val,
                                rhs,
                                proof,
                                env,
                            });
                            mode = Mode::Eval(lhs, env);
                        }
                        EvalFrame::EqElimNeutralLhs {
                            motive,
                            on_refl_val,
                            rhs,
                            proof,
                            env,
                        } => {
                            stack.push(EvalFrame::EqElimNeutralRhs {
                                motive,
                                on_refl_val,
                                lhs_val: val,
                                proof,
                            });
                            mode = Mode::Eval(rhs, env);
                        }
                        EvalFrame::EqElimNeutralRhs {
                            motive,
                            on_refl_val,
                            lhs_val,
                            proof,
                        } => {
                            let neu = self.intern_neutral(Neutral::EqElim {
                                motive,
                                on_refl: on_refl_val,
                                lhs: lhs_val,
                                rhs: val,
                                proof,
                            });
                            mode = Mode::Done(neu);
                        }
                        EvalFrame::PopExternal { cid } => {
                            visited.remove(&cid);
                            mode = Mode::Done(val);
                        }
                        EvalFrame::SigmaFstTy { mult, snd_ty, env } => {
                            let sigma = self.intern_val(Val::Sigma {
                                mult,
                                fst_ty: val,
                                snd_ty: Closure { body: snd_ty, env },
                            });
                            mode = Mode::Done(sigma);
                        }
                        EvalFrame::PairTy {
                            mult,
                            fst,
                            snd,
                            env,
                        } => {
                            stack.push(EvalFrame::PairFst {
                                mult,
                                ty_val: val,
                                snd,
                                env,
                            });
                            mode = Mode::Eval(fst, env);
                        }
                        EvalFrame::PairFst {
                            mult,
                            ty_val,
                            snd,
                            env,
                        } => {
                            stack.push(EvalFrame::PairSnd {
                                mult,
                                ty_val,
                                fst_val: val,
                            });
                            mode = Mode::Eval(snd, env);
                        }
                        EvalFrame::PairSnd {
                            mult,
                            ty_val,
                            fst_val,
                        } => {
                            let pair = self.intern_val(Val::Pair {
                                mult,
                                ty: ty_val,
                                fst: fst_val,
                                snd: val,
                            });
                            mode = Mode::Done(pair);
                        }
                        EvalFrame::SigmaElimScrut { motive, body, env } => {
                            match *self.vals.get(val.0) {
                                Val::Pair { fst, snd, .. } => {
                                    if *steps >= limit {
                                        return Err(KernelError::StepLimitExceeded);
                                    }
                                    *steps += 1;
                                    let env1 = self.push_env(fst, env);
                                    let env2 = self.push_env(snd, env1);
                                    mode = Mode::Eval(body, env2);
                                }
                                Val::Neutral(nid) => {
                                    let neu = self.intern_neutral(Neutral::SigmaElim {
                                        motive: Closure { body: motive, env },
                                        body: Closure { body, env },
                                        scrutinee: nid,
                                    });
                                    mode = Mode::Done(neu);
                                }
                                _ => return Err(KernelError::TypeMismatch),
                            }
                        }
                        EvalFrame::UnitElimScrut { motive, body, env } => {
                            match *self.vals.get(val.0) {
                                Val::UnitVal => {
                                    if *steps >= limit {
                                        return Err(KernelError::StepLimitExceeded);
                                    }
                                    *steps += 1;
                                    mode = Mode::Eval(body, env);
                                }
                                Val::Neutral(nid) => {
                                    stack.push(EvalFrame::UnitElimNeutral {
                                        motive: Closure { body: motive, env },
                                        scrutinee: nid,
                                    });
                                    mode = Mode::Eval(body, env);
                                }
                                _ => return Err(KernelError::TypeMismatch),
                            }
                        }
                        EvalFrame::UnitElimNeutral { motive, scrutinee } => {
                            let neu = self.intern_neutral(Neutral::UnitElim {
                                motive,
                                body: val,
                                scrutinee,
                            });
                            mode = Mode::Done(neu);
                        }
                        EvalFrame::EmptyElimScrut { mult, motive, env } => {
                            match *self.vals.get(val.0) {
                                Val::Neutral(nid) => {
                                    let neu = self.intern_neutral(Neutral::EmptyElim {
                                        mult,
                                        motive: Closure { body: motive, env },
                                        scrutinee: nid,
                                    });
                                    mode = Mode::Done(neu);
                                }
                                _ => return Err(KernelError::TypeMismatch),
                            }
                        }
                        EvalFrame::EvalList {
                            mut remaining,
                            mut done,
                            env,
                            cont,
                        } => {
                            done.push(val);
                            if let Some(next_t) = remaining.pop() {
                                stack.push(EvalFrame::EvalList {
                                    remaining,
                                    done,
                                    env,
                                    cont,
                                });
                                mode = Mode::Eval(next_t, env);
                            } else {
                                let list_id = self.intern_val_list(done);
                                match cont {
                                    EvalListCont::IndTyParams { decl, indices, env } => {
                                        let mut rem_i = indices;
                                        rem_i.reverse();
                                        if let Some(first_i) = rem_i.pop() {
                                            stack.push(EvalFrame::EvalList {
                                                remaining: rem_i,
                                                done: Vec::new(),
                                                env,
                                                cont: EvalListCont::IndTyIndices {
                                                    decl,
                                                    params_val: list_id,
                                                },
                                            });
                                            mode = Mode::Eval(first_i, env);
                                        } else {
                                            let empty_i = self.intern_val_list(Vec::new());
                                            mode = Mode::Done(self.intern_val(Val::IndTy {
                                                decl,
                                                params: list_id,
                                                indices: empty_i,
                                            }));
                                        }
                                    }
                                    EvalListCont::IndTyIndices { decl, params_val } => {
                                        mode = Mode::Done(self.intern_val(Val::IndTy {
                                            decl,
                                            params: params_val,
                                            indices: list_id,
                                        }));
                                    }
                                    EvalListCont::CtorParams {
                                        decl,
                                        ctor_idx,
                                        mults,
                                        mut arg_terms,
                                        env,
                                    } => {
                                        arg_terms.reverse();
                                        if let Some(first_a) = arg_terms.pop() {
                                            stack.push(EvalFrame::EvalList {
                                                remaining: arg_terms,
                                                done: Vec::new(),
                                                env,
                                                cont: EvalListCont::CtorArgs {
                                                    decl,
                                                    ctor_idx,
                                                    params_val: list_id,
                                                    mults,
                                                },
                                            });
                                            mode = Mode::Eval(first_a, env);
                                        } else {
                                            let empty_a = self.intern_val_list(Vec::new());
                                            mode = Mode::Done(self.intern_val(Val::Ctor {
                                                decl,
                                                ctor_idx,
                                                params: list_id,
                                                mults,
                                                args: empty_a,
                                            }));
                                        }
                                    }
                                    EvalListCont::CtorArgs {
                                        decl,
                                        ctor_idx,
                                        params_val,
                                        mults,
                                    } => {
                                        mode = Mode::Done(self.intern_val(Val::Ctor {
                                            decl,
                                            ctor_idx,
                                            params: params_val,
                                            mults,
                                            args: list_id,
                                        }));
                                    }
                                    EvalListCont::IndElimNeutralParams {
                                        decl,
                                        motive,
                                        branches,
                                        scrutinee,
                                        env,
                                    } => {
                                        let mut rem_b = branches;
                                        rem_b.reverse();
                                        if let Some(first_b) = rem_b.pop() {
                                            stack.push(EvalFrame::EvalList {
                                                remaining: rem_b,
                                                done: Vec::new(),
                                                env,
                                                cont: EvalListCont::IndElimNeutralBranches {
                                                    decl,
                                                    params_val: list_id,
                                                    motive,
                                                    scrutinee,
                                                    env,
                                                },
                                            });
                                            mode = Mode::Eval(first_b, env);
                                        } else {
                                            let motive_arity = motive_arity_for(decl, cas)?;
                                            let empty_b = self.intern_val_list(Vec::new());
                                            let neu = self.intern_neutral(Neutral::IndElim {
                                                decl,
                                                params: list_id,
                                                motive: Closure { body: motive, env },
                                                motive_arity,
                                                branches: empty_b,
                                                scrutinee,
                                            });
                                            mode = Mode::Done(neu);
                                        }
                                    }
                                    EvalListCont::IndElimNeutralBranches {
                                        decl,
                                        params_val,
                                        motive,
                                        scrutinee,
                                        env,
                                    } => {
                                        let motive_arity = motive_arity_for(decl, cas)?;
                                        let neu = self.intern_neutral(Neutral::IndElim {
                                            decl,
                                            params: params_val,
                                            motive: Closure { body: motive, env },
                                            motive_arity,
                                            branches: list_id,
                                            scrutinee,
                                        });
                                        mode = Mode::Done(neu);
                                    }
                                    EvalListCont::PrimOpTypeArgs { op, mut args, env } => {
                                        args.reverse();
                                        if let Some(first_a) = args.pop() {
                                            stack.push(EvalFrame::EvalList {
                                                remaining: args,
                                                done: Vec::new(),
                                                env,
                                                cont: EvalListCont::PrimOpArgs {
                                                    op,
                                                    type_args_val: list_id,
                                                },
                                            });
                                            mode = Mode::Eval(first_a, env);
                                        } else {
                                            let empty_a = self.intern_val_list(Vec::new());
                                            let res = self
                                                .eval_prim_op(op, list_id, empty_a, steps, limit)?;
                                            mode = Mode::Done(res);
                                        }
                                    }
                                    EvalListCont::PrimOpArgs { op, type_args_val } => {
                                        let res = self.eval_prim_op(
                                            op,
                                            type_args_val,
                                            list_id,
                                            steps,
                                            limit,
                                        )?;
                                        mode = Mode::Done(res);
                                    }
                                }
                            }
                        }
                        EvalFrame::IndElimScrut {
                            decl,
                            params_terms,
                            motive,
                            branches,
                            env,
                        } => match *self.vals.get(val.0) {
                            Val::Ctor {
                                decl: ctor_decl,
                                ctor_idx,
                                args,
                                ..
                            } => {
                                if ctor_decl != decl {
                                    return Err(KernelError::TypeMismatch);
                                }
                                if *steps >= limit {
                                    return Err(KernelError::StepLimitExceeded);
                                }
                                *steps += 1;
                                let selected_branch = *branches
                                    .get(ctor_idx as usize)
                                    .ok_or(KernelError::InvalidInductiveIndex)?;
                                let arg_vals = self.val_lists.get(args.0).clone();
                                let rec_flags: Vec<bool> =
                                    if let (IndRef::External(r), Some(store)) = (decl, cas) {
                                        let block = store.get_inductive_block(r.0)?;
                                        let ind_decl = block
                                            .decls
                                            .first()
                                            .ok_or(KernelError::InvalidInductiveIndex)?;
                                        let ctor_decl = ind_decl
                                            .ctors
                                            .get(ctor_idx as usize)
                                            .ok_or(KernelError::InvalidInductiveIndex)?;
                                        ctor_decl.fields.iter().map(|f| f.is_recursive).collect()
                                    } else {
                                        return Err(KernelError::ExternalLookupFailed(
                                            "CAS store not provided to reduce IndElim".to_string(),
                                        ));
                                    };
                                if rec_flags.len() != arg_vals.len() {
                                    return Err(KernelError::TypeMismatch);
                                }
                                let mut pending: Vec<ValId> = arg_vals
                                    .iter()
                                    .zip(rec_flags.iter())
                                    .filter(|&(_, &is_rec)| is_rec)
                                    .map(|(v, _)| *v)
                                    .collect();
                                pending.reverse();
                                mode = Mode::CollectNext(Box::new(IndCollect {
                                    decl,
                                    params_terms,
                                    motive,
                                    branches,
                                    env,
                                    selected_branch,
                                    fields: arg_vals,
                                    pending,
                                    ihs: Vec::new(),
                                }));
                            }
                            Val::Neutral(nid) => {
                                let mut rem_p = params_terms;
                                rem_p.reverse();
                                if let Some(first_p) = rem_p.pop() {
                                    stack.push(EvalFrame::EvalList {
                                        remaining: rem_p,
                                        done: Vec::new(),
                                        env,
                                        cont: EvalListCont::IndElimNeutralParams {
                                            decl,
                                            motive,
                                            branches,
                                            scrutinee: nid,
                                            env,
                                        },
                                    });
                                    mode = Mode::Eval(first_p, env);
                                } else {
                                    let empty_p = self.intern_val_list(Vec::new());
                                    let mut rem_b = branches;
                                    rem_b.reverse();
                                    if let Some(first_b) = rem_b.pop() {
                                        stack.push(EvalFrame::EvalList {
                                            remaining: rem_b,
                                            done: Vec::new(),
                                            env,
                                            cont: EvalListCont::IndElimNeutralBranches {
                                                decl,
                                                params_val: empty_p,
                                                motive,
                                                scrutinee: nid,
                                                env,
                                            },
                                        });
                                        mode = Mode::Eval(first_b, env);
                                    } else {
                                        let motive_arity = motive_arity_for(decl, cas)?;
                                        let empty_b = self.intern_val_list(Vec::new());
                                        let neu = self.intern_neutral(Neutral::IndElim {
                                            decl,
                                            params: empty_p,
                                            motive: Closure { body: motive, env },
                                            motive_arity,
                                            branches: empty_b,
                                            scrutinee: nid,
                                        });
                                        mode = Mode::Done(neu);
                                    }
                                }
                            }
                            _ => return Err(KernelError::TypeMismatch),
                        },
                        EvalFrame::IndElimCollect(mut st) => {
                            st.ihs.push(val);
                            mode = Mode::CollectNext(st);
                        }
                        EvalFrame::IndElimReduceIter {
                            branch_fn: first_arg,
                            mut remaining_args,
                        } => {
                            if let Some(next_arg) = remaining_args.next() {
                                stack.push(EvalFrame::IndElimReduceIter {
                                    branch_fn: next_arg,
                                    remaining_args,
                                });
                            }
                            mode = Mode::Apply(Multiplicity::Omega, val, first_arg);
                        }
                        EvalFrame::FixTy { body, env } => {
                            let neu = self.intern_neutral(Neutral::Fix {
                                ty: val,
                                body: Closure { body, env },
                            });
                            mode = Mode::Done(neu);
                        }
                    }
                }
            }
        }
    }

    /// Reifies a semantic value (`ValId`) back into a syntactic `Term` under `init_level` binders.
    pub fn readback(
        &mut self,
        root: ValId,
        init_level: u32,
        steps: &mut usize,
        limit: usize,
        cas: Option<&CasStore>,
    ) -> Result<Term, KernelError> {
        enum RMode {
            Val(ValId, u32),
            Neu(NeutralId, u32),
            Done(Term),
        }
        let mut mode = RMode::Val(root, init_level);
        let mut stack: Vec<ReifyFrame> = Vec::new();
        loop {
            if *steps >= limit {
                return Err(KernelError::StepLimitExceeded);
            }
            *steps += 1;

            match mode {
                RMode::Val(vid, level) => match *self.vals.get(vid.0) {
                    Val::Universe(u) => mode = RMode::Done(Term::Universe(u)),
                    Val::BoolTy => mode = RMode::Done(Term::BoolTy),
                    Val::BoolFalse => mode = RMode::Done(Term::BoolFalse),
                    Val::BoolTrue => mode = RMode::Done(Term::BoolTrue),
                    Val::NatTy => mode = RMode::Done(Term::NatTy),
                    Val::NatZero => mode = RMode::Done(Term::NatZero),
                    Val::WorldTy => mode = RMode::Done(Term::WorldTy),
                    Val::UnitTy => mode = RMode::Done(Term::UnitTy),
                    Val::UnitVal => mode = RMode::Done(Term::UnitVal),
                    Val::EmptyTy => mode = RMode::Done(Term::EmptyTy),
                    Val::StringTy => mode = RMode::Done(Term::StringTy),
                    Val::StringLit(tid) => {
                        if let SynNode::StringLit(s) = self.terms.get(tid.0) {
                            mode = RMode::Done(Term::StringLit(s.clone()));
                        } else {
                            return Err(KernelError::TypeMismatch);
                        }
                    }
                    Val::PrimTy(k) => mode = RMode::Done(Term::PrimTy(k)),
                    Val::PrimLit(tid) => {
                        if let SynNode::PrimLit(pv) = self.terms.get(tid.0) {
                            mode = RMode::Done(Term::PrimLit(pv.clone()));
                        } else {
                            return Err(KernelError::TypeMismatch);
                        }
                    }
                    Val::Sigma {
                        mult,
                        fst_ty,
                        snd_ty,
                    } => {
                        stack.push(ReifyFrame::SigmaFst {
                            mult,
                            snd_ty,
                            level,
                        });
                        mode = RMode::Val(fst_ty, level);
                    }
                    Val::Pair { mult, ty, fst, snd } => {
                        stack.push(ReifyFrame::PairTy {
                            mult,
                            fst,
                            snd,
                            level,
                        });
                        mode = RMode::Val(ty, level);
                    }
                    Val::NatSucc(pred) => {
                        stack.push(ReifyFrame::NatSucc);
                        mode = RMode::Val(pred, level);
                    }
                    Val::Pi {
                        mult,
                        domain,
                        codomain,
                    } => {
                        stack.push(ReifyFrame::PiDom {
                            mult,
                            codomain,
                            level,
                        });
                        mode = RMode::Val(domain, level);
                    }
                    Val::Lam { mult, domain, body } => {
                        stack.push(ReifyFrame::LamDom { mult, body, level });
                        mode = RMode::Val(domain, level);
                    }
                    Val::EqTy { ty, lhs, rhs } => {
                        stack.push(ReifyFrame::EqTyTy { lhs, rhs, level });
                        mode = RMode::Val(ty, level);
                    }
                    Val::Refl { ty, term } => {
                        stack.push(ReifyFrame::ReflTy { term, level });
                        mode = RMode::Val(ty, level);
                    }
                    Val::IndTy {
                        decl,
                        params,
                        indices,
                    } => {
                        let mut p_vals = self.val_lists.get(params.0).clone();
                        p_vals.reverse();
                        if let Some(first_p) = p_vals.pop() {
                            stack.push(ReifyFrame::ReifyValList {
                                remaining: p_vals,
                                done: Vec::new(),
                                level,
                                cont: ReifyListCont::IndTyParams {
                                    decl,
                                    indices,
                                    level,
                                },
                            });
                            mode = RMode::Val(first_p, level);
                        } else {
                            let mut i_vals = self.val_lists.get(indices.0).clone();
                            i_vals.reverse();
                            if let Some(first_i) = i_vals.pop() {
                                stack.push(ReifyFrame::ReifyValList {
                                    remaining: i_vals,
                                    done: Vec::new(),
                                    level,
                                    cont: ReifyListCont::IndTyIndices {
                                        decl,
                                        params_terms: Vec::new(),
                                    },
                                });
                                mode = RMode::Val(first_i, level);
                            } else {
                                mode = RMode::Done(Term::IndTy {
                                    decl,
                                    params: Vec::new(),
                                    indices: Vec::new(),
                                });
                            }
                        }
                    }
                    Val::Ctor {
                        decl,
                        ctor_idx,
                        params,
                        mults,
                        args,
                    } => {
                        let mut p_vals = self.val_lists.get(params.0).clone();
                        p_vals.reverse();
                        if let Some(first_p) = p_vals.pop() {
                            stack.push(ReifyFrame::ReifyValList {
                                remaining: p_vals,
                                done: Vec::new(),
                                level,
                                cont: ReifyListCont::CtorParams {
                                    decl,
                                    ctor_idx,
                                    mults,
                                    args,
                                    level,
                                },
                            });
                            mode = RMode::Val(first_p, level);
                        } else {
                            let mut a_vals = self.val_lists.get(args.0).clone();
                            a_vals.reverse();
                            if let Some(first_a) = a_vals.pop() {
                                stack.push(ReifyFrame::ReifyValList {
                                    remaining: a_vals,
                                    done: Vec::new(),
                                    level,
                                    cont: ReifyListCont::CtorArgs {
                                        decl,
                                        ctor_idx,
                                        params_terms: Vec::new(),
                                        mults,
                                    },
                                });
                                mode = RMode::Val(first_a, level);
                            } else {
                                mode = RMode::Done(Term::Ctor {
                                    decl,
                                    ctor_idx,
                                    params: Vec::new(),
                                    args: Vec::new(),
                                });
                            }
                        }
                    }
                    Val::Neutral(nid) => {
                        mode = RMode::Neu(nid, level);
                    }
                },
                RMode::Neu(nid, level) => match *self.neutrals.get(nid.0) {
                    Neutral::FreeVar(var_level) => {
                        let idx = level
                            .checked_sub(var_level + 1)
                            .ok_or(KernelError::UnboundVariable(var_level))?;
                        mode = RMode::Done(Term::Var(idx));
                    }
                    Neutral::External(r) => {
                        mode = RMode::Done(Term::External(r));
                    }
                    Neutral::App { mult, func, arg } => {
                        stack.push(ReifyFrame::NeuAppFunc { mult, arg, level });
                        mode = RMode::Neu(func, level);
                    }
                    Neutral::BoolElim {
                        motive,
                        on_false,
                        on_true,
                        scrutinee,
                    } => {
                        stack.push(ReifyFrame::NeuBoolMotive {
                            on_false,
                            on_true,
                            scrutinee,
                            level,
                        });
                        let fresh_var = self.intern_neutral(Neutral::FreeVar(level));
                        let env = self.push_env(fresh_var, motive.env);
                        let m_val = self.eval(motive.body, env, steps, limit, cas)?;
                        mode = RMode::Val(m_val, level + 1);
                    }
                    Neutral::NatElim {
                        motive,
                        on_zero,
                        on_succ,
                        scrutinee,
                    } => {
                        stack.push(ReifyFrame::NeuNatMotive {
                            on_zero,
                            on_succ,
                            scrutinee,
                            level,
                        });
                        let fresh_var = self.intern_neutral(Neutral::FreeVar(level));
                        let env = self.push_env(fresh_var, motive.env);
                        let m_val = self.eval(motive.body, env, steps, limit, cas)?;
                        mode = RMode::Val(m_val, level + 1);
                    }
                    Neutral::EqElim {
                        motive,
                        on_refl,
                        lhs,
                        rhs,
                        proof,
                    } => {
                        stack.push(ReifyFrame::NeuEqMotive {
                            on_refl,
                            lhs,
                            rhs,
                            proof,
                            level,
                        });
                        let x_var = self.intern_neutral(Neutral::FreeVar(level));
                        let p_var = self.intern_neutral(Neutral::FreeVar(level + 1));
                        let env1 = self.push_env(x_var, motive.env);
                        let env2 = self.push_env(p_var, env1);
                        let m_val = self.eval(motive.body, env2, steps, limit, cas)?;
                        mode = RMode::Val(m_val, level + 2);
                    }
                    Neutral::SigmaElim {
                        motive,
                        body,
                        scrutinee,
                    } => {
                        stack.push(ReifyFrame::NeuSigmaMotive {
                            body,
                            scrutinee,
                            level,
                        });
                        let z_var = self.intern_neutral(Neutral::FreeVar(level));
                        let env = self.push_env(z_var, motive.env);
                        let m_val = self.eval(motive.body, env, steps, limit, cas)?;
                        mode = RMode::Val(m_val, level + 1);
                    }
                    Neutral::UnitElim {
                        motive,
                        body,
                        scrutinee,
                    } => {
                        stack.push(ReifyFrame::NeuUnitMotive {
                            body,
                            scrutinee,
                            level,
                        });
                        let z_var = self.intern_neutral(Neutral::FreeVar(level));
                        let env = self.push_env(z_var, motive.env);
                        let m_val = self.eval(motive.body, env, steps, limit, cas)?;
                        mode = RMode::Val(m_val, level + 1);
                    }
                    Neutral::EmptyElim {
                        mult,
                        motive,
                        scrutinee,
                    } => {
                        stack.push(ReifyFrame::NeuEmptyMotive {
                            mult,
                            scrutinee,
                            level,
                        });
                        let z_var = self.intern_neutral(Neutral::FreeVar(level));
                        let env = self.push_env(z_var, motive.env);
                        let m_val = self.eval(motive.body, env, steps, limit, cas)?;
                        mode = RMode::Val(m_val, level + 1);
                    }
                    Neutral::IndElim {
                        decl,
                        params,
                        motive,
                        motive_arity,
                        branches,
                        scrutinee,
                    } => {
                        let mut p_vals = self.val_lists.get(params.0).clone();
                        p_vals.reverse();
                        if let Some(first_p) = p_vals.pop() {
                            stack.push(ReifyFrame::ReifyValList {
                                remaining: p_vals,
                                done: Vec::new(),
                                level,
                                cont: ReifyListCont::NeuIndElimParams {
                                    decl,
                                    motive,
                                    motive_arity,
                                    branches,
                                    scrutinee,
                                    level,
                                },
                            });
                            mode = RMode::Val(first_p, level);
                        } else {
                            stack.push(ReifyFrame::ReifyValList {
                                remaining: Vec::new(),
                                done: Vec::new(),
                                level,
                                cont: ReifyListCont::NeuIndElimMotive {
                                    decl,
                                    params_terms: Vec::new(),
                                    branches,
                                    scrutinee,
                                    level,
                                },
                            });
                            let mut m_env = motive.env;
                            for k in 0..motive_arity {
                                let fv = self.intern_neutral(Neutral::FreeVar(level + k));
                                m_env = self.push_env(fv, m_env);
                            }
                            let m_val = self.eval(motive.body, m_env, steps, limit, cas)?;
                            mode = RMode::Val(m_val, level + motive_arity);
                        }
                    }
                    Neutral::Fix { ty, body } => {
                        stack.push(ReifyFrame::NeuFixTy { body, level });
                        mode = RMode::Val(ty, level);
                    }
                    Neutral::PrimOp {
                        op,
                        type_args,
                        args,
                    } => {
                        let mut t_vals = self.val_lists.get(type_args.0).clone();
                        t_vals.reverse();
                        if let Some(first_t) = t_vals.pop() {
                            stack.push(ReifyFrame::ReifyValList {
                                remaining: t_vals,
                                done: Vec::new(),
                                level,
                                cont: ReifyListCont::PrimOpTypeArgs {
                                    op,
                                    args_list: args,
                                    level,
                                },
                            });
                            mode = RMode::Val(first_t, level);
                        } else {
                            let mut a_vals = self.val_lists.get(args.0).clone();
                            a_vals.reverse();
                            if let Some(first_a) = a_vals.pop() {
                                stack.push(ReifyFrame::ReifyValList {
                                    remaining: a_vals,
                                    done: Vec::new(),
                                    level,
                                    cont: ReifyListCont::PrimOpArgs {
                                        op,
                                        params_terms: Vec::new(),
                                    },
                                });
                                mode = RMode::Val(first_a, level);
                            } else {
                                mode = RMode::Done(Term::PrimOp {
                                    op,
                                    type_args: Vec::new(),
                                    args: Vec::new(),
                                });
                            }
                        }
                    }
                },

                RMode::Done(term) => {
                    let Some(frame) = stack.pop() else {
                        return Ok(term);
                    };
                    match frame {
                        ReifyFrame::PiDom {
                            mult,
                            codomain,
                            level,
                        } => {
                            stack.push(ReifyFrame::PiCod {
                                mult,
                                dom_term: term,
                            });
                            let fresh_var = self.intern_neutral(Neutral::FreeVar(level));
                            let env = self.push_env(fresh_var, codomain.env);
                            let cod_val = self.eval(codomain.body, env, steps, limit, cas)?;
                            mode = RMode::Val(cod_val, level + 1);
                        }
                        ReifyFrame::PiCod { mult, dom_term } => {
                            mode = RMode::Done(Term::Pi {
                                mult,
                                domain: Box::new(dom_term),
                                codomain: Box::new(term),
                            });
                        }
                        ReifyFrame::LamDom { mult, body, level } => {
                            stack.push(ReifyFrame::LamBody {
                                mult,
                                dom_term: term,
                            });
                            let fresh_var = self.intern_neutral(Neutral::FreeVar(level));
                            let env = self.push_env(fresh_var, body.env);
                            let body_val = self.eval(body.body, env, steps, limit, cas)?;
                            mode = RMode::Val(body_val, level + 1);
                        }
                        ReifyFrame::LamBody { mult, dom_term } => {
                            if self.eta_contract {
                                if let Term::App {
                                    mult: app_mult,
                                    func,
                                    arg,
                                } = &term
                                {
                                    if *app_mult == mult
                                        && matches!(**arg, Term::Var(0))
                                        && !occurs_var_zero(func, cas)?
                                    {
                                        let contracted =
                                            subst_zero_with_cas(func, &Term::NatZero, cas)?;
                                        mode = RMode::Done(contracted);
                                        continue;
                                    }
                                }
                            }
                            mode = RMode::Done(Term::Lam {
                                mult,
                                domain: Box::new(dom_term),
                                body: Box::new(term),
                            });
                        }
                        ReifyFrame::NatSucc => {
                            mode = RMode::Done(Term::NatSucc(Box::new(term)));
                        }
                        ReifyFrame::EqTyTy { lhs, rhs, level } => {
                            stack.push(ReifyFrame::EqTyLhs {
                                ty_term: term,
                                rhs,
                                level,
                            });
                            mode = RMode::Val(lhs, level);
                        }
                        ReifyFrame::EqTyLhs {
                            ty_term,
                            rhs,
                            level,
                        } => {
                            stack.push(ReifyFrame::EqTyRhs {
                                ty_term,
                                lhs_term: term,
                            });
                            mode = RMode::Val(rhs, level);
                        }
                        ReifyFrame::EqTyRhs { ty_term, lhs_term } => {
                            mode = RMode::Done(Term::EqTy {
                                ty: Box::new(ty_term),
                                lhs: Box::new(lhs_term),
                                rhs: Box::new(term),
                            });
                        }
                        ReifyFrame::ReflTy { term: val_t, level } => {
                            stack.push(ReifyFrame::ReflTerm { ty_term: term });
                            mode = RMode::Val(val_t, level);
                        }
                        ReifyFrame::ReflTerm { ty_term } => {
                            mode = RMode::Done(Term::Refl {
                                ty: Box::new(ty_term),
                                term: Box::new(term),
                            });
                        }
                        ReifyFrame::NeuAppFunc { mult, arg, level } => {
                            stack.push(ReifyFrame::NeuAppArg {
                                mult,
                                func_term: term,
                            });
                            mode = RMode::Val(arg, level);
                        }
                        ReifyFrame::NeuAppArg { mult, func_term } => {
                            mode = RMode::Done(Term::App {
                                mult,
                                func: Box::new(func_term),
                                arg: Box::new(term),
                            });
                        }
                        ReifyFrame::NeuBoolMotive {
                            on_false,
                            on_true,
                            scrutinee,
                            level,
                        } => {
                            stack.push(ReifyFrame::NeuBoolFalse {
                                motive_term: term,
                                on_true,
                                scrutinee,
                                level,
                            });
                            mode = RMode::Val(on_false, level);
                        }
                        ReifyFrame::NeuBoolFalse {
                            motive_term,
                            on_true,
                            scrutinee,
                            level,
                        } => {
                            stack.push(ReifyFrame::NeuBoolTrue {
                                motive_term,
                                on_false_term: term,
                                scrutinee,
                                level,
                            });
                            mode = RMode::Val(on_true, level);
                        }
                        ReifyFrame::NeuBoolTrue {
                            motive_term,
                            on_false_term,
                            scrutinee,
                            level,
                        } => {
                            stack.push(ReifyFrame::NeuBoolScrut {
                                motive_term,
                                on_false_term,
                                on_true_term: term,
                            });
                            mode = RMode::Neu(scrutinee, level);
                        }
                        ReifyFrame::NeuBoolScrut {
                            motive_term,
                            on_false_term,
                            on_true_term,
                        } => {
                            mode = RMode::Done(Term::BoolElim {
                                motive: Box::new(motive_term),
                                on_false: Box::new(on_false_term),
                                on_true: Box::new(on_true_term),
                                scrutinee: Box::new(term),
                            });
                        }
                        ReifyFrame::NeuNatMotive {
                            on_zero,
                            on_succ,
                            scrutinee,
                            level,
                        } => {
                            stack.push(ReifyFrame::NeuNatZero {
                                motive_term: term,
                                on_succ,
                                scrutinee,
                                level,
                            });
                            mode = RMode::Val(on_zero, level);
                        }
                        ReifyFrame::NeuNatZero {
                            motive_term,
                            on_succ,
                            scrutinee,
                            level,
                        } => {
                            stack.push(ReifyFrame::NeuNatSucc {
                                motive_term,
                                on_zero_term: term,
                                scrutinee,
                                level,
                            });
                            mode = RMode::Val(on_succ, level);
                        }
                        ReifyFrame::NeuNatSucc {
                            motive_term,
                            on_zero_term,
                            scrutinee,
                            level,
                        } => {
                            stack.push(ReifyFrame::NeuNatScrut {
                                motive_term,
                                on_zero_term,
                                on_succ_term: term,
                            });
                            mode = RMode::Neu(scrutinee, level);
                        }
                        ReifyFrame::NeuNatScrut {
                            motive_term,
                            on_zero_term,
                            on_succ_term,
                        } => {
                            mode = RMode::Done(Term::NatElim {
                                motive: Box::new(motive_term),
                                on_zero: Box::new(on_zero_term),
                                on_succ: Box::new(on_succ_term),
                                scrutinee: Box::new(term),
                            });
                        }
                        ReifyFrame::NeuEqMotive {
                            on_refl,
                            lhs,
                            rhs,
                            proof,
                            level,
                        } => {
                            stack.push(ReifyFrame::NeuEqOnRefl {
                                motive_term: term,
                                lhs,
                                rhs,
                                proof,
                                level,
                            });
                            mode = RMode::Val(on_refl, level);
                        }
                        ReifyFrame::NeuEqOnRefl {
                            motive_term,
                            lhs,
                            rhs,
                            proof,
                            level,
                        } => {
                            stack.push(ReifyFrame::NeuEqLhs {
                                motive_term,
                                on_refl_term: term,
                                rhs,
                                proof,
                                level,
                            });
                            mode = RMode::Val(lhs, level);
                        }
                        ReifyFrame::NeuEqLhs {
                            motive_term,
                            on_refl_term,
                            rhs,
                            proof,
                            level,
                        } => {
                            stack.push(ReifyFrame::NeuEqRhs {
                                motive_term,
                                on_refl_term,
                                lhs_term: term,
                                proof,
                                level,
                            });
                            mode = RMode::Val(rhs, level);
                        }
                        ReifyFrame::NeuEqRhs {
                            motive_term,
                            on_refl_term,
                            lhs_term,
                            proof,
                            level,
                        } => {
                            stack.push(ReifyFrame::NeuEqProof {
                                motive_term,
                                on_refl_term,
                                lhs_term,
                                rhs_term: term,
                            });
                            mode = RMode::Neu(proof, level);
                        }
                        ReifyFrame::NeuEqProof {
                            motive_term,
                            on_refl_term,
                            lhs_term,
                            rhs_term,
                        } => {
                            mode = RMode::Done(Term::EqElim {
                                motive: Box::new(motive_term),
                                on_refl: Box::new(on_refl_term),
                                lhs: Box::new(lhs_term),
                                rhs: Box::new(rhs_term),
                                proof: Box::new(term),
                            });
                        }
                        ReifyFrame::SigmaFst {
                            mult,
                            snd_ty,
                            level,
                        } => {
                            stack.push(ReifyFrame::SigmaSnd {
                                mult,
                                fst_term: term,
                            });
                            let fresh_var = self.intern_neutral(Neutral::FreeVar(level));
                            let env = self.push_env(fresh_var, snd_ty.env);
                            let snd_val = self.eval(snd_ty.body, env, steps, limit, cas)?;
                            mode = RMode::Val(snd_val, level + 1);
                        }
                        ReifyFrame::SigmaSnd { mult, fst_term } => {
                            mode = RMode::Done(Term::Sigma {
                                mult,
                                fst_ty: Box::new(fst_term),
                                snd_ty: Box::new(term),
                            });
                        }
                        ReifyFrame::PairTy {
                            mult,
                            fst,
                            snd,
                            level,
                        } => {
                            stack.push(ReifyFrame::PairFst {
                                mult,
                                ty_term: term,
                                snd,
                                level,
                            });
                            mode = RMode::Val(fst, level);
                        }
                        ReifyFrame::PairFst {
                            mult,
                            ty_term,
                            snd,
                            level,
                        } => {
                            stack.push(ReifyFrame::PairSnd {
                                mult,
                                ty_term,
                                fst_term: term,
                            });
                            mode = RMode::Val(snd, level);
                        }
                        ReifyFrame::PairSnd {
                            mult,
                            ty_term,
                            fst_term,
                        } => {
                            mode = RMode::Done(Term::Pair {
                                mult,
                                ty: Box::new(ty_term),
                                fst: Box::new(fst_term),
                                snd: Box::new(term),
                            });
                        }
                        ReifyFrame::NeuSigmaMotive {
                            body,
                            scrutinee,
                            level,
                        } => {
                            stack.push(ReifyFrame::NeuSigmaBody {
                                motive_term: term,
                                scrutinee,
                                level,
                            });
                            let x_var = self.intern_neutral(Neutral::FreeVar(level));
                            let y_var = self.intern_neutral(Neutral::FreeVar(level + 1));
                            let env1 = self.push_env(x_var, body.env);
                            let env2 = self.push_env(y_var, env1);
                            let body_val = self.eval(body.body, env2, steps, limit, cas)?;
                            mode = RMode::Val(body_val, level + 2);
                        }
                        ReifyFrame::NeuSigmaBody {
                            motive_term,
                            scrutinee,
                            level,
                        } => {
                            stack.push(ReifyFrame::NeuSigmaScrut {
                                motive_term,
                                body_term: term,
                            });
                            mode = RMode::Neu(scrutinee, level);
                        }
                        ReifyFrame::NeuSigmaScrut {
                            motive_term,
                            body_term,
                        } => {
                            mode = RMode::Done(Term::SigmaElim {
                                motive: Box::new(motive_term),
                                body: Box::new(body_term),
                                scrutinee: Box::new(term),
                            });
                        }
                        ReifyFrame::NeuUnitMotive {
                            body,
                            scrutinee,
                            level,
                        } => {
                            stack.push(ReifyFrame::NeuUnitBody {
                                motive_term: term,
                                scrutinee,
                                level,
                            });
                            mode = RMode::Val(body, level);
                        }
                        ReifyFrame::NeuUnitBody {
                            motive_term,
                            scrutinee,
                            level,
                        } => {
                            stack.push(ReifyFrame::NeuUnitScrut {
                                motive_term,
                                body_term: term,
                            });
                            mode = RMode::Neu(scrutinee, level);
                        }
                        ReifyFrame::NeuUnitScrut {
                            motive_term,
                            body_term,
                        } => {
                            mode = RMode::Done(Term::UnitElim {
                                motive: Box::new(motive_term),
                                body: Box::new(body_term),
                                scrutinee: Box::new(term),
                            });
                        }
                        ReifyFrame::NeuEmptyMotive {
                            mult,
                            scrutinee,
                            level,
                        } => {
                            stack.push(ReifyFrame::NeuEmptyScrut {
                                mult,
                                motive_term: term,
                            });
                            mode = RMode::Neu(scrutinee, level);
                        }
                        ReifyFrame::NeuEmptyScrut { mult, motive_term } => {
                            mode = RMode::Done(Term::EmptyElim {
                                mult,
                                motive: Box::new(motive_term),
                                scrutinee: Box::new(term),
                            });
                        }
                        ReifyFrame::ReifyValList {
                            mut remaining,
                            mut done,
                            level,
                            cont,
                        } => {
                            done.push(term);
                            if let Some(next_v) = remaining.pop() {
                                stack.push(ReifyFrame::ReifyValList {
                                    remaining,
                                    done,
                                    level,
                                    cont,
                                });
                                mode = RMode::Val(next_v, level);
                            } else {
                                match cont {
                                    ReifyListCont::IndTyParams {
                                        decl,
                                        indices,
                                        level,
                                    } => {
                                        let mut i_vals = self.val_lists.get(indices.0).clone();
                                        i_vals.reverse();
                                        if let Some(first_i) = i_vals.pop() {
                                            stack.push(ReifyFrame::ReifyValList {
                                                remaining: i_vals,
                                                done: Vec::new(),
                                                level,
                                                cont: ReifyListCont::IndTyIndices {
                                                    decl,
                                                    params_terms: done,
                                                },
                                            });
                                            mode = RMode::Val(first_i, level);
                                        } else {
                                            mode = RMode::Done(Term::IndTy {
                                                decl,
                                                params: done,
                                                indices: Vec::new(),
                                            });
                                        }
                                    }
                                    ReifyListCont::IndTyIndices { decl, params_terms } => {
                                        mode = RMode::Done(Term::IndTy {
                                            decl,
                                            params: params_terms,
                                            indices: done,
                                        });
                                    }
                                    ReifyListCont::CtorParams {
                                        decl,
                                        ctor_idx,
                                        mults,
                                        args,
                                        level,
                                    } => {
                                        let mut a_vals = self.val_lists.get(args.0).clone();
                                        a_vals.reverse();
                                        if let Some(first_a) = a_vals.pop() {
                                            stack.push(ReifyFrame::ReifyValList {
                                                remaining: a_vals,
                                                done: Vec::new(),
                                                level,
                                                cont: ReifyListCont::CtorArgs {
                                                    decl,
                                                    ctor_idx,
                                                    params_terms: done,
                                                    mults,
                                                },
                                            });
                                            mode = RMode::Val(first_a, level);
                                        } else {
                                            mode = RMode::Done(Term::Ctor {
                                                decl,
                                                ctor_idx,
                                                params: done,
                                                args: Vec::new(),
                                            });
                                        }
                                    }
                                    ReifyListCont::CtorArgs {
                                        decl,
                                        ctor_idx,
                                        params_terms,
                                        mults,
                                    } => {
                                        let mult_vec = self.mult_lists.get(mults.0).clone();
                                        let zipped = mult_vec.into_iter().zip(done).collect();
                                        mode = RMode::Done(Term::Ctor {
                                            decl,
                                            ctor_idx,
                                            params: params_terms,
                                            args: zipped,
                                        });
                                    }
                                    ReifyListCont::NeuIndElimParams {
                                        decl,
                                        motive,
                                        motive_arity,
                                        branches,
                                        scrutinee,
                                        level,
                                    } => {
                                        stack.push(ReifyFrame::ReifyValList {
                                            remaining: Vec::new(),
                                            done: Vec::new(),
                                            level,
                                            cont: ReifyListCont::NeuIndElimMotive {
                                                decl,
                                                params_terms: done,
                                                branches,
                                                scrutinee,
                                                level,
                                            },
                                        });
                                        let mut m_env = motive.env;
                                        for k in 0..motive_arity {
                                            let fv =
                                                self.intern_neutral(Neutral::FreeVar(level + k));
                                            m_env = self.push_env(fv, m_env);
                                        }
                                        let m_val =
                                            self.eval(motive.body, m_env, steps, limit, cas)?;
                                        mode = RMode::Val(m_val, level + motive_arity);
                                    }
                                    ReifyListCont::NeuIndElimMotive {
                                        decl,
                                        params_terms,
                                        branches,
                                        scrutinee,
                                        level,
                                    } => {
                                        let motive_term = done.pop().unwrap();
                                        let mut b_vals = self.val_lists.get(branches.0).clone();
                                        b_vals.reverse();
                                        if let Some(first_b) = b_vals.pop() {
                                            stack.push(ReifyFrame::ReifyValList {
                                                remaining: b_vals,
                                                done: Vec::new(),
                                                level,
                                                cont: ReifyListCont::NeuIndElimBranches {
                                                    decl,
                                                    params_terms,
                                                    motive_term,
                                                    scrutinee,
                                                    level,
                                                },
                                            });
                                            mode = RMode::Val(first_b, level);
                                        } else {
                                            let neu_val = self.intern_val(Val::Neutral(scrutinee));
                                            stack.push(ReifyFrame::NeuIndElimFinish {
                                                decl,
                                                params_terms,
                                                motive_term,
                                                branches: Vec::new(),
                                            });
                                            mode = RMode::Val(neu_val, level);
                                        }
                                    }
                                    ReifyListCont::NeuIndElimBranches {
                                        decl,
                                        params_terms,
                                        motive_term,
                                        scrutinee,
                                        level,
                                    } => {
                                        let neu_val = self.intern_val(Val::Neutral(scrutinee));
                                        stack.push(ReifyFrame::NeuIndElimFinish {
                                            decl,
                                            params_terms,
                                            motive_term,
                                            branches: done,
                                        });
                                        mode = RMode::Val(neu_val, level);
                                    }
                                    ReifyListCont::PrimOpTypeArgs {
                                        op,
                                        args_list,
                                        level,
                                    } => {
                                        let mut a_vals = self.val_lists.get(args_list.0).clone();
                                        a_vals.reverse();
                                        if let Some(first_a) = a_vals.pop() {
                                            stack.push(ReifyFrame::ReifyValList {
                                                remaining: a_vals,
                                                done: Vec::new(),
                                                level,
                                                cont: ReifyListCont::PrimOpArgs {
                                                    op,
                                                    params_terms: done,
                                                },
                                            });
                                            mode = RMode::Val(first_a, level);
                                        } else {
                                            mode = RMode::Done(Term::PrimOp {
                                                op,
                                                type_args: done,
                                                args: Vec::new(),
                                            });
                                        }
                                    }
                                    ReifyListCont::PrimOpArgs { op, params_terms } => {
                                        mode = RMode::Done(Term::PrimOp {
                                            op,
                                            type_args: params_terms,
                                            args: done,
                                        });
                                    }
                                }
                            }
                        }
                        ReifyFrame::NeuFixTy { body, level } => {
                            stack.push(ReifyFrame::NeuFixBody { ty_term: term });
                            let rec_var = self.intern_neutral(Neutral::FreeVar(level));
                            let b_env = self.push_env(rec_var, body.env);
                            let b_val = self.eval(body.body, b_env, steps, limit, cas)?;
                            mode = RMode::Val(b_val, level + 1);
                        }
                        ReifyFrame::NeuIndElimFinish {
                            decl,
                            params_terms,
                            motive_term,
                            branches,
                        } => {
                            mode = RMode::Done(Term::IndElim {
                                decl,
                                params: params_terms,
                                motive: Box::new(motive_term),
                                branches,
                                scrutinee: Box::new(term),
                            });
                        }
                        ReifyFrame::NeuFixBody { ty_term } => {
                            mode = RMode::Done(Term::Fix {
                                ty: Box::new(ty_term),
                                body: Box::new(term),
                            });
                        }
                    }
                }
            }
        }
    }

    /// Normalizes an open or closed `term` under `env` at De Bruijn `level` within `max_steps`.
    pub fn normalize(
        &mut self,
        term: &Term,
        env: EnvId,
        level: u32,
        max_steps: usize,
        cas: Option<&CasStore>,
    ) -> Result<Term, KernelError> {
        let mut steps = 0usize;
        let tid = self.internalize(term);
        let val = self.eval(tid, env, &mut steps, max_steps, cas)?;
        self.readback(val, level, &mut steps, max_steps, cas)
    }

    /// Checks definitional equality using independent step budgets for `lhs` and `rhs`
    /// with η-contraction enabled during readback.
    pub fn definitional_eq(
        &mut self,
        lhs: &Term,
        rhs: &Term,
        env: EnvId,
        level: u32,
        cas: Option<&CasStore>,
    ) -> Result<bool, KernelError> {
        let l_tid = self.internalize(lhs);
        let r_tid = self.internalize(rhs);

        let mut steps_l = 0usize;
        let l_val = self.eval(l_tid, env, &mut steps_l, MAX_EVAL_STEPS, cas)?;

        let mut steps_r = 0usize;
        let r_val = self.eval(r_tid, env, &mut steps_r, MAX_EVAL_STEPS, cas)?;

        let prev_eta = self.eta_contract;
        self.eta_contract = true;
        let l_norm = self.readback(l_val, level, &mut steps_l, MAX_EVAL_STEPS, cas);
        let r_norm = self.readback(r_val, level, &mut steps_r, MAX_EVAL_STEPS, cas);
        self.eta_contract = prev_eta;
        Ok(l_norm? == r_norm?)
    }
}

pub fn normalize_nbe_with_cas(
    term: &Term,
    max_steps: usize,
    cas: Option<&CasStore>,
) -> Result<Term, KernelError> {
    let mut machine = NbeMachine::new();
    let empty = machine.empty_env();
    machine.normalize(term, empty, 0, max_steps, cas)
}
