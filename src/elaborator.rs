use std::collections::{BTreeSet, HashMap, HashSet};

use crate::ast::{
    AppArg, BinOp, Binder, BinderKind, Block, CalcExpr, CalcStepKind, ChoiceClause, ChoreoDecl,
    ChoreoExpr, ClassDecl, DataDecl, DoBranchBody, DoExpr, DoStmt, Expr, ExprKind, ExternDecl,
    FieldDecl, FnBody, FnClause, FnDecl, HashRef, InstanceDecl, Literal, MatchClause, MultSigil,
    MutualDecl, Pattern, PatternKind, PiArrow, PiDomain, Program, ProofDecl, QualIdent, RecordDecl,
    RewriteItem, RoleDecl, TopDecl, TopDeclKind, TypeLevelArg, TypeParam, TypeParamKind, UnaryOp,
};
use crate::cas::{
    CanonicalEncode, CasError, CasStore, Cid32, CtorDecl as CasCtorDecl, CtorField,
    FLAG_CLOSED_TERM, FLAG_COMPUTATIONAL_VERIFIED, InductiveBlock, InductiveDecl,
    VerifiedNodeRecord, WriteBatch,
};
use crate::kernel::{
    Context, KernelError, MAX_EVAL_STEPS, check_strict_pos, definitional_eq_in_ctx_with_cas,
    infer_with_cas, normalize_in_ctx_with_cas, shift_with_cas, subst_zero_with_cas,
};
use crate::nbe::normalize_nbe_with_cas;
use crate::term::{BuiltinOp, IndRef, Multiplicity, PrimKind, PrimVal, Term, TermRef};

#[derive(Debug)]
pub enum ElabError {
    UnboundVariable(String),
    UnboundRole(String),
    DuplicateSymbol(String),
    TypeMismatch(String),
    ExpectedPi(String),
    ExpectedSigma(String),
    ExpectedUniverse(String),
    ArityMismatch(String),
    LinearityViolation(String),
    UnresolvedMeta(u32),
    OccursCheckFailed(u32),
    InvalidInductive(String),
    InvalidChoreography(String),
    Kernel(KernelError),
    Cas(CasError),
}

impl From<KernelError> for ElabError {
    fn from(e: KernelError) -> Self {
        ElabError::Kernel(e)
    }
}

impl From<CasError> for ElabError {
    fn from(e: CasError) -> Self {
        ElabError::Cas(e)
    }
}

pub type ElabResult<T> = Result<T, ElabError>;

/// Intermediate bidirectional elaboration term using De Bruijn levels (`FreeLevel`)
/// and unification metavariables (`Meta`) prior to zonking into core `Term`s.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ElabTerm {
    FreeLevel(u32),
    Meta(u32),

    Universe(u32),
    Pi {
        mult: Multiplicity,
        implicit: bool,
        binder: Option<String>,
        domain: Box<ElabTerm>,
        codomain: Box<ElabTerm>,
    },
    Lam {
        mult: Multiplicity,
        implicit: bool,
        binder: Option<String>,
        domain: Box<ElabTerm>,
        body: Box<ElabTerm>,
    },
    App {
        mult: Multiplicity,
        implicit: bool,
        func: Box<ElabTerm>,
        arg: Box<ElabTerm>,
    },
    BoolTy,
    BoolFalse,
    BoolTrue,
    BoolElim {
        motive: Box<ElabTerm>,
        on_false: Box<ElabTerm>,
        on_true: Box<ElabTerm>,
        scrutinee: Box<ElabTerm>,
    },
    NatTy,
    NatZero,
    NatSucc(Box<ElabTerm>),
    NatElim {
        motive: Box<ElabTerm>,
        on_zero: Box<ElabTerm>,
        on_succ: Box<ElabTerm>,
        scrutinee: Box<ElabTerm>,
    },
    EqTy {
        ty: Box<ElabTerm>,
        lhs: Box<ElabTerm>,
        rhs: Box<ElabTerm>,
    },
    Refl {
        ty: Box<ElabTerm>,
        term: Box<ElabTerm>,
    },
    EqElim {
        motive: Box<ElabTerm>,
        on_refl: Box<ElabTerm>,
        lhs: Box<ElabTerm>,
        rhs: Box<ElabTerm>,
        proof: Box<ElabTerm>,
    },
    WorldTy,
    External(TermRef),
    Sigma {
        mult: Multiplicity,
        fst_ty: Box<ElabTerm>,
        snd_ty: Box<ElabTerm>,
    },
    Pair {
        mult: Multiplicity,
        ty: Box<ElabTerm>,
        fst: Box<ElabTerm>,
        snd: Box<ElabTerm>,
    },
    SigmaElim {
        motive: Box<ElabTerm>,
        body: Box<ElabTerm>,
        scrutinee: Box<ElabTerm>,
    },
    UnitTy,
    UnitVal,
    UnitElim {
        motive: Box<ElabTerm>,
        body: Box<ElabTerm>,
        scrutinee: Box<ElabTerm>,
    },
    EmptyTy,
    EmptyElim {
        mult: Multiplicity,
        motive: Box<ElabTerm>,
        scrutinee: Box<ElabTerm>,
    },
    IndTy {
        decl: IndRef,
        params: Vec<ElabTerm>,
        indices: Vec<ElabTerm>,
    },
    Ctor {
        decl: IndRef,
        ctor_idx: u32,
        params: Vec<ElabTerm>,
        args: Vec<(Multiplicity, ElabTerm)>,
    },
    IndElim {
        decl: IndRef,
        params: Vec<ElabTerm>,
        motive: Box<ElabTerm>,
        branches: Vec<ElabTerm>,
        scrutinee: Box<ElabTerm>,
    },
    Fix {
        ty: Box<ElabTerm>,
        body: Box<ElabTerm>,
    },
    StringTy,
    StringLit(String),
    PrimTy(PrimKind),
    PrimLit(PrimVal),
    PrimOp {
        op: BuiltinOp,
        type_args: Vec<ElabTerm>,
        args: Vec<ElabTerm>,
    },
}

#[derive(Debug, Clone)]
pub struct MetaInfo {
    pub id: u32,
    pub ty: ElabTerm,
    pub solution: Option<ElabTerm>,
}

#[derive(Debug, Clone)]
struct LocalVar {
    name: String,
    level: u32,
    ty: ElabTerm,
    mult: Multiplicity,
    used_non_zero: u32,
}

#[derive(Debug, Clone)]
struct GlobalEntry {
    cid: Cid32,
    ty: Term,
    implicit_params: usize,
    ind_info: Option<InductiveMetaInfo>,
}

#[derive(Debug, Clone)]
struct InductiveMetaInfo {
    block_cid: Cid32,
    num_params: usize,
    ctor_names: Vec<(String, u32)>,
    field_projectors: Vec<(String, u32)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ElaboratedDef {
    pub name: String,
    pub cid: Cid32,
    pub term: Term,
    pub ty: Term,
}

/// Bidirectional type elaborator lowering surface AST declarations into core QTT `Term`s,
/// resolving implicit arguments via higher-order pattern unification, and certifying outputs
/// through the TCB kernel before staging into the CAS.
pub struct Elaborator<'a> {
    cas: Option<&'a CasStore>,
    metas: Vec<MetaInfo>,
    globals: HashMap<String, GlobalEntry>,
    roles: HashSet<String>,
    locals: Vec<LocalVar>,
    next_level: u32,
}

fn mult_scale(req: Multiplicity, factor: Multiplicity) -> Multiplicity {
    match (req, factor) {
        (Multiplicity::Zero, _) | (_, Multiplicity::Zero) => Multiplicity::Zero,
        (Multiplicity::One, m) | (m, Multiplicity::One) => m,
        (Multiplicity::Omega, Multiplicity::Omega) => Multiplicity::Omega,
    }
}

impl<'a> Elaborator<'a> {
    pub fn new(cas: Option<&'a CasStore>) -> Self {
        Self {
            cas,
            metas: Vec::new(),
            globals: HashMap::new(),
            roles: HashSet::new(),
            locals: Vec::new(),
            next_level: 0,
        }
    }

    pub fn fresh_meta(&mut self, ty: ElabTerm) -> ElabTerm {
        let id = self.metas.len() as u32;
        self.metas.push(MetaInfo {
            id,
            ty,
            solution: None,
        });
        ElabTerm::Meta(id)
    }

    fn lookup_meta_solution(&self, id: u32) -> Option<&ElabTerm> {
        self.metas
            .get(id as usize)
            .and_then(|m| m.solution.as_ref())
    }

    fn resolve_metas(&self, t: &ElabTerm) -> ElabTerm {
        match t {
            ElabTerm::Meta(id) => {
                if let Some(sol) = self.lookup_meta_solution(*id) {
                    self.resolve_metas(sol)
                } else {
                    ElabTerm::Meta(*id)
                }
            }
            ElabTerm::Pi {
                mult,
                implicit,
                binder,
                domain,
                codomain,
            } => ElabTerm::Pi {
                mult: *mult,
                implicit: *implicit,
                binder: binder.clone(),
                domain: Box::new(self.resolve_metas(domain)),
                codomain: Box::new(self.resolve_metas(codomain)),
            },
            ElabTerm::Lam {
                mult,
                implicit,
                binder,
                domain,
                body,
            } => ElabTerm::Lam {
                mult: *mult,
                implicit: *implicit,
                binder: binder.clone(),
                domain: Box::new(self.resolve_metas(domain)),
                body: Box::new(self.resolve_metas(body)),
            },
            ElabTerm::App {
                mult,
                implicit,
                func,
                arg,
            } => ElabTerm::App {
                mult: *mult,
                implicit: *implicit,
                func: Box::new(self.resolve_metas(func)),
                arg: Box::new(self.resolve_metas(arg)),
            },
            ElabTerm::NatSucc(p) => ElabTerm::NatSucc(Box::new(self.resolve_metas(p))),
            ElabTerm::BoolElim {
                motive,
                on_false,
                on_true,
                scrutinee,
            } => ElabTerm::BoolElim {
                motive: Box::new(self.resolve_metas(motive)),
                on_false: Box::new(self.resolve_metas(on_false)),
                on_true: Box::new(self.resolve_metas(on_true)),
                scrutinee: Box::new(self.resolve_metas(scrutinee)),
            },
            ElabTerm::NatElim {
                motive,
                on_zero,
                on_succ,
                scrutinee,
            } => ElabTerm::NatElim {
                motive: Box::new(self.resolve_metas(motive)),
                on_zero: Box::new(self.resolve_metas(on_zero)),
                on_succ: Box::new(self.resolve_metas(on_succ)),
                scrutinee: Box::new(self.resolve_metas(scrutinee)),
            },
            ElabTerm::EqTy { ty, lhs, rhs } => ElabTerm::EqTy {
                ty: Box::new(self.resolve_metas(ty)),
                lhs: Box::new(self.resolve_metas(lhs)),
                rhs: Box::new(self.resolve_metas(rhs)),
            },
            ElabTerm::Refl { ty, term } => ElabTerm::Refl {
                ty: Box::new(self.resolve_metas(ty)),
                term: Box::new(self.resolve_metas(term)),
            },
            ElabTerm::EqElim {
                motive,
                on_refl,
                lhs,
                rhs,
                proof,
            } => ElabTerm::EqElim {
                motive: Box::new(self.resolve_metas(motive)),
                on_refl: Box::new(self.resolve_metas(on_refl)),
                lhs: Box::new(self.resolve_metas(lhs)),
                rhs: Box::new(self.resolve_metas(rhs)),
                proof: Box::new(self.resolve_metas(proof)),
            },
            ElabTerm::Sigma {
                mult,
                fst_ty,
                snd_ty,
            } => ElabTerm::Sigma {
                mult: *mult,
                fst_ty: Box::new(self.resolve_metas(fst_ty)),
                snd_ty: Box::new(self.resolve_metas(snd_ty)),
            },
            ElabTerm::Pair { mult, ty, fst, snd } => ElabTerm::Pair {
                mult: *mult,
                ty: Box::new(self.resolve_metas(ty)),
                fst: Box::new(self.resolve_metas(fst)),
                snd: Box::new(self.resolve_metas(snd)),
            },
            ElabTerm::SigmaElim {
                motive,
                body,
                scrutinee,
            } => ElabTerm::SigmaElim {
                motive: Box::new(self.resolve_metas(motive)),
                body: Box::new(self.resolve_metas(body)),
                scrutinee: Box::new(self.resolve_metas(scrutinee)),
            },
            ElabTerm::UnitElim {
                motive,
                body,
                scrutinee,
            } => ElabTerm::UnitElim {
                motive: Box::new(self.resolve_metas(motive)),
                body: Box::new(self.resolve_metas(body)),
                scrutinee: Box::new(self.resolve_metas(scrutinee)),
            },
            ElabTerm::EmptyElim {
                mult,
                motive,
                scrutinee,
            } => ElabTerm::EmptyElim {
                mult: *mult,
                motive: Box::new(self.resolve_metas(motive)),
                scrutinee: Box::new(self.resolve_metas(scrutinee)),
            },
            ElabTerm::IndTy {
                decl,
                params,
                indices,
            } => ElabTerm::IndTy {
                decl: *decl,
                params: params.iter().map(|p| self.resolve_metas(p)).collect(),
                indices: indices.iter().map(|i| self.resolve_metas(i)).collect(),
            },
            ElabTerm::Ctor {
                decl,
                ctor_idx,
                params,
                args,
            } => ElabTerm::Ctor {
                decl: *decl,
                ctor_idx: *ctor_idx,
                params: params.iter().map(|p| self.resolve_metas(p)).collect(),
                args: args
                    .iter()
                    .map(|(m, a)| (*m, self.resolve_metas(a)))
                    .collect(),
            },
            ElabTerm::IndElim {
                decl,
                params,
                motive,
                branches,
                scrutinee,
            } => ElabTerm::IndElim {
                decl: *decl,
                params: params.iter().map(|p| self.resolve_metas(p)).collect(),
                motive: Box::new(self.resolve_metas(motive)),
                branches: branches.iter().map(|b| self.resolve_metas(b)).collect(),
                scrutinee: Box::new(self.resolve_metas(scrutinee)),
            },
            ElabTerm::Fix { ty, body } => ElabTerm::Fix {
                ty: Box::new(self.resolve_metas(ty)),
                body: Box::new(self.resolve_metas(body)),
            },
            ElabTerm::PrimOp {
                op,
                type_args,
                args,
            } => ElabTerm::PrimOp {
                op: *op,
                type_args: type_args.iter().map(|t| self.resolve_metas(t)).collect(),
                args: args.iter().map(|a| self.resolve_metas(a)).collect(),
            },
            other => other.clone(),
        }
    }

    fn occurs_in_meta(&self, meta_id: u32, term: &ElabTerm) -> bool {
        match self.resolve_metas(term) {
            ElabTerm::Meta(m) => m == meta_id,
            ElabTerm::Pi {
                domain, codomain, ..
            }
            | ElabTerm::Lam {
                domain,
                body: codomain,
                ..
            }
            | ElabTerm::Fix {
                ty: domain,
                body: codomain,
            } => self.occurs_in_meta(meta_id, &domain) || self.occurs_in_meta(meta_id, &codomain),
            ElabTerm::App { func, arg, .. } => {
                self.occurs_in_meta(meta_id, &func) || self.occurs_in_meta(meta_id, &arg)
            }
            ElabTerm::NatSucc(p) => self.occurs_in_meta(meta_id, &p),
            ElabTerm::BoolElim {
                motive,
                on_false,
                on_true,
                scrutinee,
            } => {
                self.occurs_in_meta(meta_id, &motive)
                    || self.occurs_in_meta(meta_id, &on_false)
                    || self.occurs_in_meta(meta_id, &on_true)
                    || self.occurs_in_meta(meta_id, &scrutinee)
            }
            ElabTerm::NatElim {
                motive,
                on_zero,
                on_succ,
                scrutinee,
            } => {
                self.occurs_in_meta(meta_id, &motive)
                    || self.occurs_in_meta(meta_id, &on_zero)
                    || self.occurs_in_meta(meta_id, &on_succ)
                    || self.occurs_in_meta(meta_id, &scrutinee)
            }
            ElabTerm::EqTy { ty, lhs, rhs } => {
                self.occurs_in_meta(meta_id, &ty)
                    || self.occurs_in_meta(meta_id, &lhs)
                    || self.occurs_in_meta(meta_id, &rhs)
            }
            ElabTerm::Refl { ty, term } => {
                self.occurs_in_meta(meta_id, &ty) || self.occurs_in_meta(meta_id, &term)
            }
            ElabTerm::EqElim {
                motive,
                on_refl,
                lhs,
                rhs,
                proof,
            } => {
                self.occurs_in_meta(meta_id, &motive)
                    || self.occurs_in_meta(meta_id, &on_refl)
                    || self.occurs_in_meta(meta_id, &lhs)
                    || self.occurs_in_meta(meta_id, &rhs)
                    || self.occurs_in_meta(meta_id, &proof)
            }
            ElabTerm::Sigma { fst_ty, snd_ty, .. } => {
                self.occurs_in_meta(meta_id, &fst_ty) || self.occurs_in_meta(meta_id, &snd_ty)
            }
            ElabTerm::Pair { ty, fst, snd, .. } => {
                self.occurs_in_meta(meta_id, &ty)
                    || self.occurs_in_meta(meta_id, &fst)
                    || self.occurs_in_meta(meta_id, &snd)
            }
            ElabTerm::SigmaElim {
                motive,
                body,
                scrutinee,
            }
            | ElabTerm::UnitElim {
                motive,
                body,
                scrutinee,
            } => {
                self.occurs_in_meta(meta_id, &motive)
                    || self.occurs_in_meta(meta_id, &body)
                    || self.occurs_in_meta(meta_id, &scrutinee)
            }
            ElabTerm::EmptyElim {
                motive, scrutinee, ..
            } => self.occurs_in_meta(meta_id, &motive) || self.occurs_in_meta(meta_id, &scrutinee),
            ElabTerm::IndTy {
                params, indices, ..
            } => {
                params.iter().any(|p| self.occurs_in_meta(meta_id, p))
                    || indices.iter().any(|i| self.occurs_in_meta(meta_id, i))
            }
            ElabTerm::Ctor { params, args, .. } => {
                params.iter().any(|p| self.occurs_in_meta(meta_id, p))
                    || args.iter().any(|(_, a)| self.occurs_in_meta(meta_id, a))
            }
            ElabTerm::IndElim {
                decl: _,
                params,
                motive,
                branches,
                scrutinee,
            } => {
                params.iter().any(|p| self.occurs_in_meta(meta_id, p))
                    || self.occurs_in_meta(meta_id, &motive)
                    || branches.iter().any(|b| self.occurs_in_meta(meta_id, b))
                    || self.occurs_in_meta(meta_id, &scrutinee)
            }
            ElabTerm::PrimOp {
                type_args, args, ..
            } => {
                type_args.iter().any(|t| self.occurs_in_meta(meta_id, t))
                    || args.iter().any(|a| self.occurs_in_meta(meta_id, a))
            }
            _ => false,
        }
    }

    /// Structural unification with occurs-check, falling back to NbE definitional equality
    /// when both sides are ground.
    pub fn unify(&mut self, lhs: &ElabTerm, rhs: &ElabTerm) -> ElabResult<()> {
        let l = self.resolve_metas(lhs);
        let r = self.resolve_metas(rhs);

        match (&l, &r) {
            (ElabTerm::Meta(m1), ElabTerm::Meta(m2)) if m1 == m2 => return Ok(()),
            (ElabTerm::Meta(m), other) | (other, ElabTerm::Meta(m)) => {
                if self.occurs_in_meta(*m, other) {
                    return Err(ElabError::OccursCheckFailed(*m));
                }
                self.metas[*m as usize].solution = Some(other.clone());
                return Ok(());
            }
            (ElabTerm::FreeLevel(a), ElabTerm::FreeLevel(b)) if a == b => return Ok(()),
            (ElabTerm::Universe(u1), ElabTerm::Universe(u2)) if u1 == u2 => return Ok(()),
            (ElabTerm::BoolTy, ElabTerm::BoolTy)
            | (ElabTerm::BoolFalse, ElabTerm::BoolFalse)
            | (ElabTerm::BoolTrue, ElabTerm::BoolTrue)
            | (ElabTerm::NatTy, ElabTerm::NatTy)
            | (ElabTerm::NatZero, ElabTerm::NatZero)
            | (ElabTerm::WorldTy, ElabTerm::WorldTy)
            | (ElabTerm::UnitTy, ElabTerm::UnitTy)
            | (ElabTerm::UnitVal, ElabTerm::UnitVal)
            | (ElabTerm::EmptyTy, ElabTerm::EmptyTy)
            | (ElabTerm::StringTy, ElabTerm::StringTy) => return Ok(()),
            (ElabTerm::PrimTy(k1), ElabTerm::PrimTy(k2)) if k1 == k2 => return Ok(()),
            (ElabTerm::PrimLit(v1), ElabTerm::PrimLit(v2)) if v1 == v2 => return Ok(()),
            (
                ElabTerm::PrimOp {
                    op: op1,
                    type_args: t1,
                    args: a1,
                },
                ElabTerm::PrimOp {
                    op: op2,
                    type_args: t2,
                    args: a2,
                },
            ) if op1 == op2 && t1.len() == t2.len() && a1.len() == a2.len() => {
                for (x, y) in t1.iter().zip(t2.iter()) {
                    self.unify(x, y)?;
                }
                for (x, y) in a1.iter().zip(a2.iter()) {
                    self.unify(x, y)?;
                }
                return Ok(());
            }
            (ElabTerm::StringLit(s1), ElabTerm::StringLit(s2)) if s1 == s2 => return Ok(()),
            (ElabTerm::External(r1), ElabTerm::External(r2)) if r1 == r2 => return Ok(()),
            (
                ElabTerm::Pi {
                    mult: m1,
                    domain: d1,
                    codomain: c1,
                    ..
                },
                ElabTerm::Pi {
                    mult: m2,
                    domain: d2,
                    codomain: c2,
                    ..
                },
            ) if m1 == m2 => {
                self.unify(d1, d2)?;
                self.unify(c1, c2)?;
                return Ok(());
            }
            (
                ElabTerm::Lam {
                    mult: m1,
                    domain: d1,
                    body: b1,
                    ..
                },
                ElabTerm::Lam {
                    mult: m2,
                    domain: d2,
                    body: b2,
                    ..
                },
            ) if m1 == m2 => {
                self.unify(d1, d2)?;
                self.unify(b1, b2)?;
                return Ok(());
            }
            (
                ElabTerm::App {
                    mult: m1,
                    func: f1,
                    arg: a1,
                    ..
                },
                ElabTerm::App {
                    mult: m2,
                    func: f2,
                    arg: a2,
                    ..
                },
            ) if m1 == m2 => {
                self.unify(f1, f2)?;
                self.unify(a1, a2)?;
                return Ok(());
            }
            (
                ElabTerm::Sigma {
                    mult: m1,
                    fst_ty: f1,
                    snd_ty: s1,
                },
                ElabTerm::Sigma {
                    mult: m2,
                    fst_ty: f2,
                    snd_ty: s2,
                },
            ) if m1 == m2 => {
                self.unify(f1, f2)?;
                self.unify(s1, s2)?;
                return Ok(());
            }
            (ElabTerm::NatSucc(p1), ElabTerm::NatSucc(p2)) => {
                self.unify(p1, p2)?;
                return Ok(());
            }
            (
                ElabTerm::EqTy {
                    ty: t1,
                    lhs: l1,
                    rhs: r1,
                },
                ElabTerm::EqTy {
                    ty: t2,
                    lhs: l2,
                    rhs: r2,
                },
            ) => {
                self.unify(t1, t2)?;
                self.unify(l1, l2)?;
                self.unify(r1, r2)?;
                return Ok(());
            }
            (
                ElabTerm::IndTy {
                    decl: d1,
                    params: p1,
                    indices: i1,
                },
                ElabTerm::IndTy {
                    decl: d2,
                    params: p2,
                    indices: i2,
                },
            ) if d1 == d2 && p1.len() == p2.len() && i1.len() == i2.len() => {
                for (a, b) in p1.iter().zip(p2.iter()) {
                    self.unify(a, b)?;
                }
                for (a, b) in i1.iter().zip(i2.iter()) {
                    self.unify(a, b)?;
                }
                return Ok(());
            }
            _ => {}
        }

        if let (Ok(t_lhs), Ok(t_rhs)) = (self.zonk(&l, 0), self.zonk(&r, 0)) {
            let ctx_len = self.locals.len();
            let norm_lhs = normalize_in_ctx_with_cas(ctx_len, &t_lhs, MAX_EVAL_STEPS, self.cas)?;
            let norm_rhs = normalize_in_ctx_with_cas(ctx_len, &t_rhs, MAX_EVAL_STEPS, self.cas)?;
            if definitional_eq_in_ctx_with_cas(ctx_len, &norm_lhs, &norm_rhs, self.cas)? {
                return Ok(());
            }
        }

        Err(ElabError::TypeMismatch(format!(
            "failed to unify {:?} with {:?}",
            l, r
        )))
    }

    /// Substitutes all solved metavariables and converts De Bruijn levels back into
    /// core De Bruijn indices (`Term::Var`), failing if any unsolved `Meta` remains.
    pub fn zonk(&self, term: &ElabTerm, current_level: u32) -> ElabResult<Term> {
        let pruned = self.resolve_metas(term);
        match pruned {
            ElabTerm::Meta(id) => Err(ElabError::UnresolvedMeta(id)),
            ElabTerm::FreeLevel(lvl) => {
                let idx = current_level
                    .checked_sub(lvl + 1)
                    .ok_or_else(|| ElabError::TypeMismatch(format!("invalid free level {lvl}")))?;
                Ok(Term::Var(idx))
            }
            ElabTerm::Universe(u) => Ok(Term::Universe(u)),
            ElabTerm::Pi {
                mult,
                domain,
                codomain,
                ..
            } => Ok(Term::Pi {
                mult,
                domain: Box::new(self.zonk(&domain, current_level)?),
                codomain: Box::new(self.zonk(&codomain, current_level + 1)?),
            }),
            ElabTerm::Lam {
                mult, domain, body, ..
            } => Ok(Term::Lam {
                mult,
                domain: Box::new(self.zonk(&domain, current_level)?),
                body: Box::new(self.zonk(&body, current_level + 1)?),
            }),
            ElabTerm::App {
                mult, func, arg, ..
            } => Ok(Term::App {
                mult,
                func: Box::new(self.zonk(&func, current_level)?),
                arg: Box::new(self.zonk(&arg, current_level)?),
            }),
            ElabTerm::BoolTy => Ok(Term::BoolTy),
            ElabTerm::BoolFalse => Ok(Term::BoolFalse),
            ElabTerm::BoolTrue => Ok(Term::BoolTrue),
            ElabTerm::BoolElim {
                motive,
                on_false,
                on_true,
                scrutinee,
            } => Ok(Term::BoolElim {
                motive: Box::new(self.zonk(&motive, current_level + 1)?),
                on_false: Box::new(self.zonk(&on_false, current_level)?),
                on_true: Box::new(self.zonk(&on_true, current_level)?),
                scrutinee: Box::new(self.zonk(&scrutinee, current_level)?),
            }),
            ElabTerm::NatTy => Ok(Term::NatTy),
            ElabTerm::NatZero => Ok(Term::NatZero),
            ElabTerm::NatSucc(p) => Ok(Term::NatSucc(Box::new(self.zonk(&p, current_level)?))),
            ElabTerm::NatElim {
                motive,
                on_zero,
                on_succ,
                scrutinee,
            } => Ok(Term::NatElim {
                motive: Box::new(self.zonk(&motive, current_level + 1)?),
                on_zero: Box::new(self.zonk(&on_zero, current_level)?),
                on_succ: Box::new(self.zonk(&on_succ, current_level)?),
                scrutinee: Box::new(self.zonk(&scrutinee, current_level)?),
            }),
            ElabTerm::EqTy { ty, lhs, rhs } => Ok(Term::EqTy {
                ty: Box::new(self.zonk(&ty, current_level)?),
                lhs: Box::new(self.zonk(&lhs, current_level)?),
                rhs: Box::new(self.zonk(&rhs, current_level)?),
            }),
            ElabTerm::Refl { ty, term } => Ok(Term::Refl {
                ty: Box::new(self.zonk(&ty, current_level)?),
                term: Box::new(self.zonk(&term, current_level)?),
            }),
            ElabTerm::EqElim {
                motive,
                on_refl,
                lhs,
                rhs,
                proof,
            } => Ok(Term::EqElim {
                motive: Box::new(self.zonk(&motive, current_level + 2)?),
                on_refl: Box::new(self.zonk(&on_refl, current_level)?),
                lhs: Box::new(self.zonk(&lhs, current_level)?),
                rhs: Box::new(self.zonk(&rhs, current_level)?),
                proof: Box::new(self.zonk(&proof, current_level)?),
            }),
            ElabTerm::WorldTy => Ok(Term::WorldTy),
            ElabTerm::External(r) => Ok(Term::External(r)),
            ElabTerm::Sigma {
                mult,
                fst_ty,
                snd_ty,
            } => Ok(Term::Sigma {
                mult,
                fst_ty: Box::new(self.zonk(&fst_ty, current_level)?),
                snd_ty: Box::new(self.zonk(&snd_ty, current_level + 1)?),
            }),
            ElabTerm::Pair { mult, ty, fst, snd } => Ok(Term::Pair {
                mult,
                ty: Box::new(self.zonk(&ty, current_level)?),
                fst: Box::new(self.zonk(&fst, current_level)?),
                snd: Box::new(self.zonk(&snd, current_level)?),
            }),
            ElabTerm::SigmaElim {
                motive,
                body,
                scrutinee,
            } => Ok(Term::SigmaElim {
                motive: Box::new(self.zonk(&motive, current_level + 1)?),
                body: Box::new(self.zonk(&body, current_level + 2)?),
                scrutinee: Box::new(self.zonk(&scrutinee, current_level)?),
            }),
            ElabTerm::UnitTy => Ok(Term::UnitTy),
            ElabTerm::UnitVal => Ok(Term::UnitVal),
            ElabTerm::UnitElim {
                motive,
                body,
                scrutinee,
            } => Ok(Term::UnitElim {
                motive: Box::new(self.zonk(&motive, current_level + 1)?),
                body: Box::new(self.zonk(&body, current_level)?),
                scrutinee: Box::new(self.zonk(&scrutinee, current_level)?),
            }),
            ElabTerm::EmptyTy => Ok(Term::EmptyTy),
            ElabTerm::EmptyElim {
                mult,
                motive,
                scrutinee,
            } => Ok(Term::EmptyElim {
                mult,
                motive: Box::new(self.zonk(&motive, current_level + 1)?),
                scrutinee: Box::new(self.zonk(&scrutinee, current_level)?),
            }),
            ElabTerm::IndTy {
                decl,
                params,
                indices,
            } => Ok(Term::IndTy {
                decl,
                params: params
                    .iter()
                    .map(|p| self.zonk(p, current_level))
                    .collect::<Result<_, _>>()?,
                indices: indices
                    .iter()
                    .map(|i| self.zonk(i, current_level))
                    .collect::<Result<_, _>>()?,
            }),
            ElabTerm::Ctor {
                decl,
                ctor_idx,
                params,
                args,
            } => Ok(Term::Ctor {
                decl,
                ctor_idx,
                params: params
                    .iter()
                    .map(|p| self.zonk(p, current_level))
                    .collect::<Result<_, _>>()?,
                args: args
                    .iter()
                    .map(|(m, a)| Ok((*m, self.zonk(a, current_level)?)))
                    .collect::<Result<_, ElabError>>()?,
            }),
            ElabTerm::IndElim {
                decl,
                params,
                motive,
                branches,
                scrutinee,
            } => {
                let num_indices = match decl {
                    IndRef::External(r) => {
                        if let Some(store) = self.cas {
                            store
                                .get_inductive_block(r.0)?
                                .decls
                                .first()
                                .map(|d| d.index_tys.len() as u32)
                                .unwrap_or(0)
                        } else {
                            0
                        }
                    }
                    IndRef::Local(_) => 0,
                };
                Ok(Term::IndElim {
                    decl,
                    params: params
                        .iter()
                        .map(|p| self.zonk(p, current_level))
                        .collect::<Result<_, _>>()?,
                    motive: Box::new(self.zonk(&motive, current_level + num_indices + 1)?),
                    branches: branches
                        .iter()
                        .map(|b| self.zonk(b, current_level))
                        .collect::<Result<_, _>>()?,
                    scrutinee: Box::new(self.zonk(&scrutinee, current_level)?),
                })
            }
            ElabTerm::Fix { ty, body } => Ok(Term::Fix {
                ty: Box::new(self.zonk(&ty, current_level)?),
                body: Box::new(self.zonk(&body, current_level + 1)?),
            }),
            ElabTerm::StringTy => Ok(Term::StringTy),
            ElabTerm::StringLit(s) => Ok(Term::StringLit(s)),
            ElabTerm::PrimTy(k) => Ok(Term::PrimTy(k)),
            ElabTerm::PrimLit(v) => Ok(Term::PrimLit(v)),
            ElabTerm::PrimOp {
                op,
                type_args,
                args,
            } => Ok(Term::PrimOp {
                op,
                type_args: type_args
                    .iter()
                    .map(|t| self.zonk(t, current_level))
                    .collect::<Result<_, _>>()?,
                args: args
                    .iter()
                    .map(|a| self.zonk(a, current_level))
                    .collect::<Result<_, _>>()?,
            }),
        }
    }

    fn term_to_elab_at(
        &self,
        t: &Term,
        current_level: u32,
        binder_depth: u32,
    ) -> ElabResult<ElabTerm> {
        match t {
            Term::Var(idx) => {
                if *idx >= binder_depth {
                    let outer_idx = *idx - binder_depth;
                    let lvl = current_level.checked_sub(outer_idx + 1).ok_or_else(|| {
                        ElabError::TypeMismatch(format!("Var({idx}) out of scope"))
                    })?;
                    Ok(ElabTerm::FreeLevel(lvl))
                } else {
                    Ok(ElabTerm::FreeLevel(
                        current_level + (binder_depth - 1 - *idx),
                    ))
                }
            }
            Term::Universe(u) => Ok(ElabTerm::Universe(*u)),
            Term::Pi {
                mult,
                domain,
                codomain,
            } => Ok(ElabTerm::Pi {
                mult: *mult,
                implicit: false,
                binder: None,
                domain: Box::new(self.term_to_elab_at(domain, current_level, binder_depth)?),
                codomain: Box::new(self.term_to_elab_at(
                    codomain,
                    current_level,
                    binder_depth + 1,
                )?),
            }),
            Term::Lam { mult, domain, body } => Ok(ElabTerm::Lam {
                mult: *mult,
                implicit: false,
                binder: None,
                domain: Box::new(self.term_to_elab_at(domain, current_level, binder_depth)?),
                body: Box::new(self.term_to_elab_at(body, current_level, binder_depth + 1)?),
            }),
            Term::App { mult, func, arg } => Ok(ElabTerm::App {
                mult: *mult,
                implicit: false,
                func: Box::new(self.term_to_elab_at(func, current_level, binder_depth)?),
                arg: Box::new(self.term_to_elab_at(arg, current_level, binder_depth)?),
            }),
            Term::BoolTy => Ok(ElabTerm::BoolTy),
            Term::BoolFalse => Ok(ElabTerm::BoolFalse),
            Term::BoolTrue => Ok(ElabTerm::BoolTrue),
            Term::BoolElim {
                motive,
                on_false,
                on_true,
                scrutinee,
            } => Ok(ElabTerm::BoolElim {
                motive: Box::new(self.term_to_elab_at(motive, current_level, binder_depth + 1)?),
                on_false: Box::new(self.term_to_elab_at(on_false, current_level, binder_depth)?),
                on_true: Box::new(self.term_to_elab_at(on_true, current_level, binder_depth)?),
                scrutinee: Box::new(self.term_to_elab_at(
                    scrutinee,
                    current_level,
                    binder_depth,
                )?),
            }),
            Term::NatTy => Ok(ElabTerm::NatTy),
            Term::NatZero => Ok(ElabTerm::NatZero),
            Term::NatSucc(p) => Ok(ElabTerm::NatSucc(Box::new(self.term_to_elab_at(
                p,
                current_level,
                binder_depth,
            )?))),
            Term::NatElim {
                motive,
                on_zero,
                on_succ,
                scrutinee,
            } => Ok(ElabTerm::NatElim {
                motive: Box::new(self.term_to_elab_at(motive, current_level, binder_depth + 1)?),
                on_zero: Box::new(self.term_to_elab_at(on_zero, current_level, binder_depth)?),
                on_succ: Box::new(self.term_to_elab_at(on_succ, current_level, binder_depth)?),
                scrutinee: Box::new(self.term_to_elab_at(
                    scrutinee,
                    current_level,
                    binder_depth,
                )?),
            }),
            Term::EqTy { ty, lhs, rhs } => Ok(ElabTerm::EqTy {
                ty: Box::new(self.term_to_elab_at(ty, current_level, binder_depth)?),
                lhs: Box::new(self.term_to_elab_at(lhs, current_level, binder_depth)?),
                rhs: Box::new(self.term_to_elab_at(rhs, current_level, binder_depth)?),
            }),
            Term::Refl { ty, term } => Ok(ElabTerm::Refl {
                ty: Box::new(self.term_to_elab_at(ty, current_level, binder_depth)?),
                term: Box::new(self.term_to_elab_at(term, current_level, binder_depth)?),
            }),
            Term::EqElim {
                motive,
                on_refl,
                lhs,
                rhs,
                proof,
            } => Ok(ElabTerm::EqElim {
                motive: Box::new(self.term_to_elab_at(motive, current_level, binder_depth + 2)?),
                on_refl: Box::new(self.term_to_elab_at(on_refl, current_level, binder_depth)?),
                lhs: Box::new(self.term_to_elab_at(lhs, current_level, binder_depth)?),
                rhs: Box::new(self.term_to_elab_at(rhs, current_level, binder_depth)?),
                proof: Box::new(self.term_to_elab_at(proof, current_level, binder_depth)?),
            }),
            Term::WorldTy => Ok(ElabTerm::WorldTy),
            Term::External(r) => Ok(ElabTerm::External(*r)),
            Term::Sigma {
                mult,
                fst_ty,
                snd_ty,
            } => Ok(ElabTerm::Sigma {
                mult: *mult,
                fst_ty: Box::new(self.term_to_elab_at(fst_ty, current_level, binder_depth)?),
                snd_ty: Box::new(self.term_to_elab_at(snd_ty, current_level, binder_depth + 1)?),
            }),
            Term::Pair { mult, ty, fst, snd } => Ok(ElabTerm::Pair {
                mult: *mult,
                ty: Box::new(self.term_to_elab_at(ty, current_level, binder_depth)?),
                fst: Box::new(self.term_to_elab_at(fst, current_level, binder_depth)?),
                snd: Box::new(self.term_to_elab_at(snd, current_level, binder_depth)?),
            }),
            Term::SigmaElim {
                motive,
                body,
                scrutinee,
            } => Ok(ElabTerm::SigmaElim {
                motive: Box::new(self.term_to_elab_at(motive, current_level, binder_depth + 1)?),
                body: Box::new(self.term_to_elab_at(body, current_level, binder_depth + 2)?),
                scrutinee: Box::new(self.term_to_elab_at(
                    scrutinee,
                    current_level,
                    binder_depth,
                )?),
            }),
            Term::UnitTy => Ok(ElabTerm::UnitTy),
            Term::UnitVal => Ok(ElabTerm::UnitVal),
            Term::UnitElim {
                motive,
                body,
                scrutinee,
            } => Ok(ElabTerm::UnitElim {
                motive: Box::new(self.term_to_elab_at(motive, current_level, binder_depth + 1)?),
                body: Box::new(self.term_to_elab_at(body, current_level, binder_depth)?),
                scrutinee: Box::new(self.term_to_elab_at(
                    scrutinee,
                    current_level,
                    binder_depth,
                )?),
            }),
            Term::EmptyTy => Ok(ElabTerm::EmptyTy),
            Term::EmptyElim {
                mult,
                motive,
                scrutinee,
            } => Ok(ElabTerm::EmptyElim {
                mult: *mult,
                motive: Box::new(self.term_to_elab_at(motive, current_level, binder_depth + 1)?),
                scrutinee: Box::new(self.term_to_elab_at(
                    scrutinee,
                    current_level,
                    binder_depth,
                )?),
            }),
            Term::IndTy {
                decl,
                params,
                indices,
            } => Ok(ElabTerm::IndTy {
                decl: *decl,
                params: params
                    .iter()
                    .map(|p| self.term_to_elab_at(p, current_level, binder_depth))
                    .collect::<Result<_, _>>()?,
                indices: indices
                    .iter()
                    .map(|i| self.term_to_elab_at(i, current_level, binder_depth))
                    .collect::<Result<_, _>>()?,
            }),
            Term::Ctor {
                decl,
                ctor_idx,
                params,
                args,
            } => Ok(ElabTerm::Ctor {
                decl: *decl,
                ctor_idx: *ctor_idx,
                params: params
                    .iter()
                    .map(|p| self.term_to_elab_at(p, current_level, binder_depth))
                    .collect::<Result<_, _>>()?,
                args: args
                    .iter()
                    .map(|(m, a)| Ok((*m, self.term_to_elab_at(a, current_level, binder_depth)?)))
                    .collect::<Result<_, ElabError>>()?,
            }),
            Term::IndElim {
                decl,
                params,
                motive,
                branches,
                scrutinee,
            } => Ok(ElabTerm::IndElim {
                decl: *decl,
                params: params
                    .iter()
                    .map(|p| self.term_to_elab_at(p, current_level, binder_depth))
                    .collect::<Result<_, _>>()?,
                motive: Box::new(self.term_to_elab_at(motive, current_level, binder_depth + 1)?),
                branches: branches
                    .iter()
                    .map(|b| self.term_to_elab_at(b, current_level, binder_depth))
                    .collect::<Result<_, _>>()?,
                scrutinee: Box::new(self.term_to_elab_at(
                    scrutinee,
                    current_level,
                    binder_depth,
                )?),
            }),
            Term::Fix { ty, body } => Ok(ElabTerm::Fix {
                ty: Box::new(self.term_to_elab_at(ty, current_level, binder_depth)?),
                body: Box::new(self.term_to_elab_at(body, current_level, binder_depth + 1)?),
            }),
            Term::StringTy => Ok(ElabTerm::StringTy),
            Term::StringLit(s) => Ok(ElabTerm::StringLit(s.clone())),
            Term::PrimTy(k) => Ok(ElabTerm::PrimTy(*k)),
            Term::PrimLit(v) => Ok(ElabTerm::PrimLit(v.clone())),
            Term::PrimOp {
                op,
                type_args,
                args,
            } => Ok(ElabTerm::PrimOp {
                op: *op,
                type_args: type_args
                    .iter()
                    .map(|t| self.term_to_elab_at(t, current_level, binder_depth))
                    .collect::<Result<_, _>>()?,
                args: args
                    .iter()
                    .map(|a| self.term_to_elab_at(a, current_level, binder_depth))
                    .collect::<Result<_, _>>()?,
            }),
        }
    }

    fn push_local(&mut self, name: String, ty: ElabTerm, mult: Multiplicity) -> u32 {
        let lvl = self.next_level;
        self.next_level += 1;
        self.locals.push(LocalVar {
            name,
            level: lvl,
            ty,
            mult,
            used_non_zero: 0,
        });
        lvl
    }

    fn pop_local_and_check_linearity(&mut self, allow_linear_check: bool) -> ElabResult<LocalVar> {
        let var = self
            .locals
            .pop()
            .ok_or_else(|| ElabError::TypeMismatch("empty local stack".into()))?;
        self.next_level = self.next_level.saturating_sub(1);
        if allow_linear_check && matches!(var.mult, Multiplicity::One) && var.used_non_zero != 1 {
            return Err(ElabError::LinearityViolation(format!(
                "linear variable '{}' used {} time(s) (expected exactly 1)",
                var.name, var.used_non_zero
            )));
        }
        Ok(var)
    }

    fn record_local_use(
        &mut self,
        name: &str,
        req_mult: Multiplicity,
    ) -> ElabResult<(u32, ElabTerm)> {
        for var in self.locals.iter_mut().rev() {
            if var.name == name {
                if !matches!(req_mult, Multiplicity::Zero) {
                    if matches!(var.mult, Multiplicity::Zero) {
                        return Err(ElabError::LinearityViolation(format!(
                            "erased variable (0) '{}' used in computational context",
                            var.name
                        )));
                    }
                    if matches!(var.mult, Multiplicity::One)
                        && matches!(req_mult, Multiplicity::Omega)
                    {
                        return Err(ElabError::LinearityViolation(format!(
                            "linear variable (1) '{}' captured in unrestricted context (ω)",
                            var.name
                        )));
                    }
                    var.used_non_zero += 1;
                    if matches!(var.mult, Multiplicity::One) && var.used_non_zero > 1 {
                        return Err(ElabError::LinearityViolation(format!(
                            "linear variable (1) '{}' used multiple times",
                            var.name
                        )));
                    }
                }
                return Ok((var.level, var.ty.clone()));
            }
        }
        Err(ElabError::UnboundVariable(name.to_string()))
    }

    fn mult_from_sigil(sigil: Option<MultSigil>) -> Multiplicity {
        match sigil {
            Some(MultSigil::Tilde) => Multiplicity::Zero,
            Some(MultSigil::Bang) => Multiplicity::One,
            None => Multiplicity::Omega,
        }
    }

    fn is_inherently_linear(&self, ty: &ElabTerm) -> bool {
        matches!(
            self.resolve_metas(ty),
            ElabTerm::WorldTy
                | ElabTerm::PrimTy(PrimKind::Bytes)
                | ElabTerm::PrimTy(PrimKind::MutArray)
        )
    }

    fn effective_mult(&self, sigil: Option<MultSigil>, ty: &ElabTerm) -> Multiplicity {
        match sigil {
            Some(MultSigil::Tilde) => Multiplicity::Zero,
            Some(MultSigil::Bang) => Multiplicity::One,
            None => {
                if self.is_inherently_linear(ty) {
                    Multiplicity::One
                } else {
                    Multiplicity::Omega
                }
            }
        }
    }

    /// Desugars an effectful return signature `!-> B` into the linear state-passing type
    /// `(1 w : %World) -> (1 res : B[+1]) * %World`.
    pub fn desugar_bang_arrow(&self, codomain: &Term) -> ElabResult<Term> {
        let shifted_cod = shift_with_cas(codomain, 0, 1, self.cas)?;
        let pair_ty = Term::Sigma {
            mult: Multiplicity::One,
            fst_ty: Box::new(shifted_cod),
            snd_ty: Box::new(Term::WorldTy),
        };
        Ok(Term::Pi {
            mult: Multiplicity::One,
            domain: Box::new(Term::WorldTy),
            codomain: Box::new(pair_ty),
        })
    }

    fn parse_type_level(level: &Option<TypeLevelArg>) -> ElabResult<u32> {
        match level {
            None => Ok(0),
            Some(TypeLevelArg::Uint(s)) => s.parse::<u32>().map_err(|e| {
                ElabError::ExpectedUniverse(format!("invalid universe level '{s}': {e}"))
            }),
            Some(TypeLevelArg::Ident(id)) => Err(ElabError::ExpectedUniverse(format!(
                "symbolic universe level '{}' is not supported yet",
                id.name
            ))),
        }
    }

    fn parse_uint_literal(s: &str) -> ElabResult<u64> {
        let cleaned = s.replace('_', "");
        cleaned
            .parse::<u64>()
            .map_err(|e| ElabError::TypeMismatch(format!("invalid integer literal '{s}': {e}")))
    }

    fn parse_prim_uint_literal(kind: PrimKind, s: &str) -> ElabResult<PrimVal> {
        let cleaned = s.replace('_', "");
        match kind {
            PrimKind::U8 => cleaned
                .parse::<u8>()
                .map(PrimVal::U8)
                .map_err(|e| ElabError::TypeMismatch(format!("invalid U8 literal '{s}': {e}"))),
            PrimKind::I32 => cleaned
                .parse::<i32>()
                .map(PrimVal::I32)
                .map_err(|e| ElabError::TypeMismatch(format!("invalid I32 literal '{s}': {e}"))),
            PrimKind::I64 => cleaned
                .parse::<i64>()
                .map(PrimVal::I64)
                .map_err(|e| ElabError::TypeMismatch(format!("invalid I64 literal '{s}': {e}"))),
            PrimKind::U64 => cleaned
                .parse::<u64>()
                .map(PrimVal::U64)
                .map_err(|e| ElabError::TypeMismatch(format!("invalid U64 literal '{s}': {e}"))),
            other => Err(ElabError::TypeMismatch(format!(
                "integer literal not supported for {:?}",
                other
            ))),
        }
    }

    fn prim_kind_from_name(name: &str) -> Option<PrimKind> {
        match name {
            "U8" => Some(PrimKind::U8),
            "I32" => Some(PrimKind::I32),
            "I64" => Some(PrimKind::I64),
            "U64" => Some(PrimKind::U64),
            "F64" => Some(PrimKind::F64),
            "StringDyn" => Some(PrimKind::StringDyn),
            "Bytes" => Some(PrimKind::Bytes),
            "MutArray" => Some(PrimKind::MutArray),
            "Array" => Some(PrimKind::Array),
            _ => None,
        }
    }

    fn qual_ident_to_string(q: &QualIdent) -> String {
        q.parts
            .iter()
            .map(|p| p.name.as_str())
            .collect::<Vec<_>>()
            .join(".")
    }

    fn pattern_tuple2_binders(
        pat: &Pattern,
    ) -> Option<(String, Multiplicity, String, Multiplicity)> {
        match &pat.kind {
            PatternKind::Tuple(elems) if elems.len() == 2 => {
                let (n0, m0) = match &elems[0].kind {
                    PatternKind::Wildcard => ("_".to_string(), Multiplicity::Omega),
                    PatternKind::Binder { mult, name, .. }
                    | PatternKind::Implicit { mult, name, .. } => {
                        (name.name.clone(), Self::mult_from_sigil(*mult))
                    }
                    _ => return None,
                };
                let (n1, m1) = match &elems[1].kind {
                    PatternKind::Wildcard => ("_".to_string(), Multiplicity::Omega),
                    PatternKind::Binder { mult, name, .. }
                    | PatternKind::Implicit { mult, name, .. } => {
                        (name.name.clone(), Self::mult_from_sigil(*mult))
                    }
                    _ => return None,
                };
                Some((n0, m0, n1, m1))
            }
            _ => None,
        }
    }

    fn elaborate_sigma_elim_let<F>(
        &mut self,
        pat: &Pattern,
        val_e: ElabTerm,
        val_ty: ElabTerm,
        b_mult: Multiplicity,
        req_mult: Multiplicity,
        build_rest: F,
    ) -> ElabResult<(ElabTerm, ElabTerm)>
    where
        F: FnOnce(&mut Self) -> ElabResult<(ElabTerm, ElabTerm)>,
    {
        let (n0, m0, n1, m1) = Self::pattern_tuple2_binders(pat)
            .ok_or_else(|| ElabError::TypeMismatch("invalid tuple in let".into()))?;
        let (sig_mult, fst_ty, snd_ty) = match self.resolve_metas(&val_ty) {
            ElabTerm::Sigma {
                mult,
                fst_ty,
                snd_ty,
            } => (mult, (*fst_ty).clone(), (*snd_ty).clone()),
            other => {
                return Err(ElabError::ExpectedSigma(format!(
                    "tuple destructuring requires Sigma type, got {:?}",
                    other
                )));
            }
        };
        let eff_m0 = if matches!(sig_mult, Multiplicity::One) && !matches!(m0, Multiplicity::Zero) {
            Multiplicity::One
        } else {
            m0
        };
        let eff_m1 = if matches!(sig_mult, Multiplicity::One) && !matches!(m1, Multiplicity::Zero) {
            Multiplicity::One
        } else {
            m1
        };
        let _l0 = self.push_local(n0, fst_ty.clone(), eff_m0);
        let _l1 = self.push_local(n1, snd_ty.clone(), eff_m1);
        let (rest_e, rest_ty) = build_rest(self)?;
        let _ = self.pop_local_and_check_linearity(true)?;
        let _ = self.pop_local_and_check_linearity(true)?;

        let _ = (fst_ty, snd_ty, eff_m0, eff_m1);
        let _ = b_mult;
        let _ = req_mult;
        Ok((
            ElabTerm::SigmaElim {
                motive: Box::new(rest_ty.clone()),
                body: Box::new(rest_e),
                scrutinee: Box::new(val_e),
            },
            rest_ty,
        ))
    }

    fn try_elaborate_delta2_builtin(
        &mut self,
        name: &str,
        args: &[AppArg],
        req_mult: Multiplicity,
    ) -> ElabResult<Option<(ElabTerm, ElabTerm)>> {
        let pos_args: Vec<&Expr> = args
            .iter()
            .map(|a| match a {
                AppArg::Positional(e) => Ok(e),
                _ => Err(ElabError::ArityMismatch(format!(
                    "built-in '{}' requires positional arguments",
                    name
                ))),
            })
            .collect::<Result<_, _>>()?;

        let expect_arity = |expected: usize, actual: usize| -> ElabResult<()> {
            if expected != actual {
                Err(ElabError::ArityMismatch(format!(
                    "built-in '{}' expects {} argument(s), got {}",
                    name, expected, actual
                )))
            } else {
                Ok(())
            }
        };

        let buf_mult = mult_scale(req_mult, Multiplicity::One);
        let u64_ty = ElabTerm::PrimTy(PrimKind::U64);
        let u8_ty = ElabTerm::PrimTy(PrimKind::U8);
        let bytes_ty = ElabTerm::PrimTy(PrimKind::Bytes);
        let mut_arr_ty = ElabTerm::PrimTy(PrimKind::MutArray);
        let arr_ty = ElabTerm::PrimTy(PrimKind::Array);
        let str_dyn_ty = ElabTerm::PrimTy(PrimKind::StringDyn);

        let out = match name {
            "bytes_new" => {
                expect_arity(1, pos_args.len())?;
                let len_e = self.check_expr(pos_args[0], &u64_ty, req_mult)?;
                (
                    ElabTerm::PrimOp {
                        op: BuiltinOp::BytesNew,
                        type_args: vec![],
                        args: vec![len_e],
                    },
                    bytes_ty,
                )
            }
            "bytes_len" => {
                expect_arity(1, pos_args.len())?;
                let buf_e = self.check_expr(pos_args[0], &bytes_ty, buf_mult)?;
                (
                    ElabTerm::PrimOp {
                        op: BuiltinOp::BytesLen,
                        type_args: vec![],
                        args: vec![buf_e],
                    },
                    ElabTerm::Sigma {
                        mult: Multiplicity::One,
                        fst_ty: Box::new(u64_ty),
                        snd_ty: Box::new(bytes_ty),
                    },
                )
            }

            "bytes_get_u8" => {
                expect_arity(2, pos_args.len())?;
                let buf_e = self.check_expr(pos_args[0], &bytes_ty, buf_mult)?;
                let idx_e = self.check_expr(pos_args[1], &u64_ty, req_mult)?;
                (
                    ElabTerm::PrimOp {
                        op: BuiltinOp::BytesGetU8,
                        type_args: vec![],
                        args: vec![buf_e, idx_e],
                    },
                    ElabTerm::Sigma {
                        mult: Multiplicity::One,
                        fst_ty: Box::new(u8_ty),
                        snd_ty: Box::new(bytes_ty),
                    },
                )
            }
            "bytes_set_u8" => {
                expect_arity(3, pos_args.len())?;
                let buf_e = self.check_expr(pos_args[0], &bytes_ty, buf_mult)?;
                let idx_e = self.check_expr(pos_args[1], &u64_ty, req_mult)?;
                let val_e = self.check_expr(pos_args[2], &u8_ty, req_mult)?;
                (
                    ElabTerm::PrimOp {
                        op: BuiltinOp::BytesSetU8,
                        type_args: vec![],
                        args: vec![buf_e, idx_e, val_e],
                    },
                    bytes_ty,
                )
            }
            "bytes_slice" => {
                expect_arity(3, pos_args.len())?;
                let buf_e = self.check_expr(pos_args[0], &bytes_ty, buf_mult)?;
                let start_e = self.check_expr(pos_args[1], &u64_ty, req_mult)?;
                let len_e = self.check_expr(pos_args[2], &u64_ty, req_mult)?;
                (
                    ElabTerm::PrimOp {
                        op: BuiltinOp::BytesSlice,
                        type_args: vec![],
                        args: vec![buf_e, start_e, len_e],
                    },
                    ElabTerm::Sigma {
                        mult: Multiplicity::One,
                        fst_ty: Box::new(bytes_ty.clone()),
                        snd_ty: Box::new(bytes_ty),
                    },
                )
            }
            "bytes_freeze" => {
                expect_arity(1, pos_args.len())?;
                let buf_e = self.check_expr(pos_args[0], &bytes_ty, buf_mult)?;
                (
                    ElabTerm::PrimOp {
                        op: BuiltinOp::BytesFreeze,
                        type_args: vec![],
                        args: vec![buf_e],
                    },
                    arr_ty,
                )
            }
            "bytes_drop" => {
                expect_arity(1, pos_args.len())?;
                let buf_e = self.check_expr(pos_args[0], &bytes_ty, buf_mult)?;
                (
                    ElabTerm::PrimOp {
                        op: BuiltinOp::BytesDrop,
                        type_args: vec![],
                        args: vec![buf_e],
                    },
                    ElabTerm::UnitTy,
                )
            }
            "arr_new" => {
                expect_arity(2, pos_args.len())?;
                let len_e = self.check_expr(pos_args[0], &u64_ty, req_mult)?;
                let init_e = self.check_expr(pos_args[1], &u64_ty, req_mult)?;
                (
                    ElabTerm::PrimOp {
                        op: BuiltinOp::ArrNew,
                        type_args: vec![u64_ty],
                        args: vec![len_e, init_e],
                    },
                    mut_arr_ty,
                )
            }
            "arr_len" => {
                expect_arity(1, pos_args.len())?;
                let arr_e = self.check_expr(pos_args[0], &mut_arr_ty, buf_mult)?;
                (
                    ElabTerm::PrimOp {
                        op: BuiltinOp::ArrLen,
                        type_args: vec![u64_ty.clone()],
                        args: vec![arr_e],
                    },
                    ElabTerm::Sigma {
                        mult: Multiplicity::One,
                        fst_ty: Box::new(u64_ty),
                        snd_ty: Box::new(mut_arr_ty),
                    },
                )
            }
            "arr_get" => {
                expect_arity(2, pos_args.len())?;
                let arr_e = self.check_expr(pos_args[0], &mut_arr_ty, buf_mult)?;
                let idx_e = self.check_expr(pos_args[1], &u64_ty, req_mult)?;
                (
                    ElabTerm::PrimOp {
                        op: BuiltinOp::ArrGet,
                        type_args: vec![u64_ty.clone()],
                        args: vec![arr_e, idx_e],
                    },
                    ElabTerm::Sigma {
                        mult: Multiplicity::One,
                        fst_ty: Box::new(u64_ty),
                        snd_ty: Box::new(mut_arr_ty),
                    },
                )
            }
            "arr_set" => {
                expect_arity(3, pos_args.len())?;
                let arr_e = self.check_expr(pos_args[0], &mut_arr_ty, buf_mult)?;
                let idx_e = self.check_expr(pos_args[1], &u64_ty, req_mult)?;
                let val_e = self.check_expr(pos_args[2], &u64_ty, req_mult)?;
                (
                    ElabTerm::PrimOp {
                        op: BuiltinOp::ArrSet,
                        type_args: vec![u64_ty],
                        args: vec![arr_e, idx_e, val_e],
                    },
                    mut_arr_ty,
                )
            }
            "arr_freeze" => {
                expect_arity(1, pos_args.len())?;
                let arr_e = self.check_expr(pos_args[0], &mut_arr_ty, buf_mult)?;
                (
                    ElabTerm::PrimOp {
                        op: BuiltinOp::ArrFreeze,
                        type_args: vec![u64_ty],
                        args: vec![arr_e],
                    },
                    arr_ty,
                )
            }
            "arr_drop" => {
                expect_arity(1, pos_args.len())?;
                let arr_e = self.check_expr(pos_args[0], &mut_arr_ty, buf_mult)?;
                (
                    ElabTerm::PrimOp {
                        op: BuiltinOp::ArrDrop,
                        type_args: vec![],
                        args: vec![arr_e],
                    },
                    ElabTerm::UnitTy,
                )
            }
            "str_len_bytes" => {
                expect_arity(1, pos_args.len())?;
                let s_e = self.check_expr(pos_args[0], &str_dyn_ty, req_mult)?;
                (
                    ElabTerm::PrimOp {
                        op: BuiltinOp::StrLenBytes,
                        type_args: vec![],
                        args: vec![s_e],
                    },
                    u64_ty,
                )
            }
            "str_concat" => {
                expect_arity(2, pos_args.len())?;
                let a_e = self.check_expr(pos_args[0], &str_dyn_ty, req_mult)?;
                let b_e = self.check_expr(pos_args[1], &str_dyn_ty, req_mult)?;
                (
                    ElabTerm::PrimOp {
                        op: BuiltinOp::StrConcat,
                        type_args: vec![],
                        args: vec![a_e, b_e],
                    },
                    str_dyn_ty,
                )
            }
            "str_slice" => {
                expect_arity(3, pos_args.len())?;
                let s_e = self.check_expr(pos_args[0], &str_dyn_ty, req_mult)?;
                let start_e = self.check_expr(pos_args[1], &u64_ty, req_mult)?;
                let len_e = self.check_expr(pos_args[2], &u64_ty, req_mult)?;
                (
                    ElabTerm::PrimOp {
                        op: BuiltinOp::StrSlice,
                        type_args: vec![],
                        args: vec![s_e, start_e, len_e],
                    },
                    str_dyn_ty,
                )
            }
            "str_from_bytes" => {
                expect_arity(1, pos_args.len())?;
                let buf_e = self.check_expr(pos_args[0], &bytes_ty, buf_mult)?;
                (
                    ElabTerm::PrimOp {
                        op: BuiltinOp::StrFromBytes,
                        type_args: vec![],
                        args: vec![buf_e],
                    },
                    ElabTerm::Sigma {
                        mult: Multiplicity::One,
                        fst_ty: Box::new(str_dyn_ty),
                        snd_ty: Box::new(bytes_ty),
                    },
                )
            }

            _ => return Ok(None),
        };

        Ok(Some(out))
    }

    /// Bidirectional checking mode (`Γ ⊢ expr ⇐ expected_ty` under `req_mult`).
    pub fn check_expr(
        &mut self,
        expr: &Expr,
        expected_ty: &ElabTerm,
        req_mult: Multiplicity,
    ) -> ElabResult<ElabTerm> {
        let exp = self.resolve_metas(expected_ty);

        match (&expr.kind, &exp) {
            (ExprKind::Literal(Literal::Uint(s)), ElabTerm::PrimTy(k))
                if matches!(
                    k,
                    PrimKind::U8 | PrimKind::I32 | PrimKind::I64 | PrimKind::U64
                ) =>
            {
                let val = Self::parse_prim_uint_literal(*k, s)?;
                return Ok(ElabTerm::PrimLit(val));
            }
            (ExprKind::Literal(Literal::String(s)), ElabTerm::PrimTy(PrimKind::StringDyn)) => {
                return Ok(ElabTerm::PrimLit(PrimVal::StringDyn(s.clone())));
            }
            (ExprKind::Bin { op, lhs, rhs }, ElabTerm::PrimTy(k)) if k.is_numeric_scalar() => {
                let bop = match op {
                    BinOp::Add => Some(BuiltinOp::Add(*k)),
                    BinOp::Sub => Some(BuiltinOp::Sub(*k)),
                    BinOp::Mul => Some(BuiltinOp::Mul(*k)),
                    BinOp::Div => Some(BuiltinOp::Div(*k)),
                    BinOp::Rem => Some(BuiltinOp::Rem(*k)),
                    BinOp::BitAnd if k.is_integer_scalar() => Some(BuiltinOp::BitAnd(*k)),
                    BinOp::BitOr if k.is_integer_scalar() => Some(BuiltinOp::BitOr(*k)),
                    BinOp::BitXor if k.is_integer_scalar() => Some(BuiltinOp::BitXor(*k)),
                    BinOp::Shl if k.is_integer_scalar() => Some(BuiltinOp::Shl(*k)),
                    BinOp::Shr if k.is_integer_scalar() => Some(BuiltinOp::Shr(*k)),
                    _ => None,
                };
                if let Some(op_prim) = bop {
                    let lhs_e = self.check_expr(lhs, &exp, req_mult)?;
                    let rhs_e = self.check_expr(rhs, &exp, req_mult)?;
                    return Ok(ElabTerm::PrimOp {
                        op: op_prim,
                        type_args: vec![],
                        args: vec![lhs_e, rhs_e],
                    });
                }
                let (inf_term, inf_ty) = self.infer_expr(expr, req_mult)?;
                self.unify(&inf_ty, &exp)?;
                Ok(inf_term)
            }
            (ExprKind::Refl, ElabTerm::EqTy { ty, lhs, rhs }) => {
                self.unify(lhs, rhs)?;
                Ok(ElabTerm::Refl {
                    ty: ty.clone(),
                    term: lhs.clone(),
                })
            }
            (
                ExprKind::Bin {
                    op: BinOp::Mul,
                    lhs,
                    rhs,
                },
                ElabTerm::Universe(_),
            ) => {
                let lhs_e = self.check_expr(lhs, &exp, Multiplicity::Zero)?;
                let rhs_e = self.check_expr(rhs, &exp, Multiplicity::Zero)?;
                Ok(ElabTerm::Sigma {
                    mult: Multiplicity::Omega,
                    fst_ty: Box::new(lhs_e),
                    snd_ty: Box::new(rhs_e),
                })
            }
            (ExprKind::Lam { patterns, body }, ElabTerm::Pi { .. }) if !patterns.is_empty() => {
                self.elaborate_lam_against_pi(patterns, body, &exp, req_mult)
            }
            (
                ExprKind::Tuple(elems),
                ElabTerm::Sigma {
                    mult,
                    fst_ty,
                    snd_ty,
                },
            ) if elems.len() == 2 => {
                let fst_e = self.check_expr(&elems[0], fst_ty, req_mult)?;
                let snd_e = self.check_expr(&elems[1], snd_ty, req_mult)?;
                Ok(ElabTerm::Pair {
                    mult: *mult,
                    ty: Box::new(exp),
                    fst: Box::new(fst_e),
                    snd: Box::new(snd_e),
                })
            }
            _ => {
                let (inf_term, inf_ty) = self.infer_expr(expr, req_mult)?;
                self.unify(&inf_ty, &exp)?;
                Ok(inf_term)
            }
        }
    }

    fn elaborate_lam_against_pi(
        &mut self,
        patterns: &[Pattern],
        body: &Expr,
        pi_ty: &ElabTerm,
        req_mult: Multiplicity,
    ) -> ElabResult<ElabTerm> {
        if patterns.is_empty() {
            return self.check_expr(body, pi_ty, req_mult);
        }

        let (pm, implicit, binder_name, dom, cod) = match self.resolve_metas(pi_ty) {
            ElabTerm::Pi {
                mult,
                implicit,
                binder,
                domain,
                codomain,
            } => (mult, implicit, binder, *domain, *codomain),
            other => {
                return Err(ElabError::ExpectedPi(format!(
                    "expected Pi type for lambda, got {:?}",
                    other
                )));
            }
        };

        let pat = &patterns[0];
        let (var_name, pat_mult, pat_implicit) = match &pat.kind {
            PatternKind::Wildcard => ("_".to_string(), pm, false),
            PatternKind::Binder { mult, name, .. } => {
                (name.name.clone(), Self::mult_from_sigil(*mult), false)
            }
            PatternKind::Implicit { mult, name, .. } => {
                (name.name.clone(), Self::mult_from_sigil(*mult), true)
            }
            other => {
                return Err(ElabError::TypeMismatch(format!(
                    "unsupported lambda pattern: {:?}",
                    other
                )));
            }
        };

        let _ = pat_implicit;
        let _lvl = self.push_local(var_name.clone(), dom.clone(), pat_mult);
        let inner_body = self.elaborate_lam_against_pi(&patterns[1..], body, &cod, req_mult)?;
        let _ = self.pop_local_and_check_linearity(true)?;

        Ok(ElabTerm::Lam {
            mult: pat_mult,
            implicit,
            binder: binder_name.or(Some(var_name)),
            domain: Box::new(dom),
            body: Box::new(inner_body),
        })
    }

    /// Bidirectional synthesis mode (`Γ ⊢ expr ⇒ (term, inferred_ty)` under `req_mult`).
    pub fn infer_expr(
        &mut self,
        expr: &Expr,
        req_mult: Multiplicity,
    ) -> ElabResult<(ElabTerm, ElabTerm)> {
        match &expr.kind {
            ExprKind::Type { level } => {
                let u = Self::parse_type_level(level)?;
                Ok((ElabTerm::Universe(u), ElabTerm::Universe(u + 1)))
            }
            ExprKind::Hole { .. } | ExprKind::Wildcard => {
                let ty_meta = self.fresh_meta(ElabTerm::Universe(0));
                let val_meta = self.fresh_meta(ty_meta.clone());
                Ok((val_meta, ty_meta))
            }
            ExprKind::World => Ok((ElabTerm::WorldTy, ElabTerm::Universe(0))),
            ExprKind::Refl => {
                let ty_meta = self.fresh_meta(ElabTerm::Universe(0));
                let val_meta = self.fresh_meta(ty_meta.clone());
                let eq_ty = ElabTerm::EqTy {
                    ty: Box::new(ty_meta.clone()),
                    lhs: Box::new(val_meta.clone()),
                    rhs: Box::new(val_meta.clone()),
                };
                Ok((
                    ElabTerm::Refl {
                        ty: Box::new(ty_meta),
                        term: Box::new(val_meta),
                    },
                    eq_ty,
                ))
            }
            ExprKind::Literal(lit) => match lit {
                Literal::Uint(s) => {
                    let n = Self::parse_uint_literal(s)?;
                    let mut acc = ElabTerm::NatZero;
                    for _ in 0..n {
                        acc = ElabTerm::NatSucc(Box::new(acc));
                    }
                    Ok((acc, ElabTerm::NatTy))
                }
                Literal::Int(s) => {
                    let _ = s.parse::<i128>().map_err(|e| {
                        ElabError::TypeMismatch(format!("invalid integer literal '{s}': {e}"))
                    })?;
                    let meta_ty = self.fresh_meta(ElabTerm::Universe(0));
                    let meta_val = self.fresh_meta(meta_ty.clone());
                    Ok((meta_val, meta_ty))
                }
                Literal::Float(s) => {
                    let _ = s.parse::<f64>().map_err(|e| {
                        ElabError::TypeMismatch(format!("invalid float literal '{s}': {e}"))
                    })?;
                    let meta_ty = self.fresh_meta(ElabTerm::Universe(0));
                    let meta_val = self.fresh_meta(meta_ty.clone());
                    Ok((meta_val, meta_ty))
                }
                Literal::String(s) => Ok((ElabTerm::StringLit(s.clone()), ElabTerm::StringTy)),
                Literal::Char(_) => {
                    let meta_ty = self.fresh_meta(ElabTerm::Universe(0));
                    let meta_val = self.fresh_meta(meta_ty.clone());
                    Ok((meta_val, meta_ty))
                }
                Literal::Bool(b) => {
                    let t = if *b {
                        ElabTerm::BoolTrue
                    } else {
                        ElabTerm::BoolFalse
                    };
                    Ok((t, ElabTerm::BoolTy))
                }
            },
            ExprKind::Hash(hash_ref) => match hash_ref {
                HashRef::Builtin { name, .. } => {
                    if let Some(kind) = Self::prim_kind_from_name(name.as_str()) {
                        return Ok((ElabTerm::PrimTy(kind), ElabTerm::Universe(0)));
                    }
                    match name.as_str() {
                        "Nat" => Ok((ElabTerm::NatTy, ElabTerm::Universe(0))),
                        "Bool" => Ok((ElabTerm::BoolTy, ElabTerm::Universe(0))),
                        "String" => Ok((ElabTerm::StringTy, ElabTerm::Universe(0))),
                        "Unit" => Ok((ElabTerm::UnitTy, ElabTerm::Universe(0))),
                        "Empty" => Ok((ElabTerm::EmptyTy, ElabTerm::Universe(0))),
                        "World" => Ok((ElabTerm::WorldTy, ElabTerm::Universe(0))),
                        other => Err(ElabError::UnboundVariable(format!("##{other}"))),
                    }
                }
                HashRef::Content { raw, .. } => Err(ElabError::UnboundVariable(format!("#{raw}"))),
            },
            ExprKind::QualIdent(q) => {
                let name = Self::qual_ident_to_string(q);
                self.resolve_ident(&name, req_mult)
            }
            ExprKind::Pi {
                domain,
                arrow,
                codomain,
            } => self.elaborate_pi(domain, arrow, codomain),
            ExprKind::BangArrowPrefix(target) => {
                let (tgt_e, _) = self.infer_expr(target, Multiplicity::Zero)?;
                let z_tgt = self.zonk(&tgt_e, self.next_level)?;
                let desugared = self.desugar_bang_arrow(&z_tgt)?;
                let e_desug = self.term_to_elab_at(&desugared, self.next_level, 0)?;
                Ok((e_desug, ElabTerm::Universe(0)))
            }
            ExprKind::Sigma {
                mult,
                binder,
                fst,
                snd,
            } => {
                let sig_mult = Self::mult_from_sigil(*mult);
                let (fst_e, _) = self.infer_expr(fst, Multiplicity::Zero)?;
                let binder_name = binder
                    .as_ref()
                    .map(|(id, _)| id.name.clone())
                    .unwrap_or_else(|| "_fst".to_string());
                let _lvl = self.push_local(binder_name, fst_e.clone(), sig_mult);
                let (snd_e, _) = self.infer_expr(snd, Multiplicity::Zero)?;
                let _ = self.pop_local_and_check_linearity(false)?;
                Ok((
                    ElabTerm::Sigma {
                        mult: sig_mult,
                        fst_ty: Box::new(fst_e),
                        snd_ty: Box::new(snd_e),
                    },
                    ElabTerm::Universe(0),
                ))
            }
            ExprKind::Lam { patterns, body } => {
                self.elaborate_lam_inferred(patterns, body, req_mult)
            }
            ExprKind::Let {
                mult,
                pattern,
                ty,
                value,
                sep: _,
                body,
            } => {
                let val_mult = if matches!(pattern.kind, PatternKind::Tuple(_)) || mult.is_none() {
                    req_mult
                } else {
                    Self::mult_from_sigil(*mult)
                };
                let (val_e, val_ty) = if let Some(ann) = ty {
                    let (ann_e, _) = self.infer_expr(ann, Multiplicity::Zero)?;
                    let ve = self.check_expr(value, &ann_e, val_mult)?;
                    (ve, ann_e)
                } else {
                    self.infer_expr(value, val_mult)?
                };
                let b_mult = self.effective_mult(*mult, &val_ty);
                if matches!(pattern.kind, PatternKind::Tuple(_)) {
                    let body_ref = body.as_ref();
                    return self.elaborate_sigma_elim_let(
                        pattern,
                        val_e,
                        val_ty,
                        b_mult,
                        req_mult,
                        |this| this.infer_expr(body_ref, req_mult),
                    );
                }
                let var_name = self.pattern_binder_name(pattern)?;
                let _lvl = self.push_local(var_name.clone(), val_ty.clone(), b_mult);
                let (body_e, body_ty) = self.infer_expr(body, req_mult)?;
                let _ = self.pop_local_and_check_linearity(true)?;
                let lam = ElabTerm::Lam {
                    mult: b_mult,
                    implicit: false,
                    binder: Some(var_name),
                    domain: Box::new(val_ty),
                    body: Box::new(body_e),
                };
                let app = ElabTerm::App {
                    mult: b_mult,
                    implicit: false,
                    func: Box::new(lam),
                    arg: Box::new(val_e),
                };
                Ok((app, body_ty))
            }

            ExprKind::App { func, args } => self.elaborate_app(func, args, req_mult),
            ExprKind::Bin { op, lhs, rhs } => self.elaborate_bin(*op, lhs, rhs, req_mult),
            ExprKind::Unary { op, operand } => self.elaborate_unary(*op, operand, req_mult),
            ExprKind::At { expr: inner, role } => {
                if !self.roles.contains(&role.name) {
                    return Err(ElabError::UnboundRole(role.name.clone()));
                }
                self.infer_expr(inner, req_mult)
            }
            ExprKind::Postfix { expr: inner, ops } => {
                let (mut cur_e, mut cur_ty) = self.infer_expr(inner, req_mult)?;
                for op in ops {
                    match op {
                        crate::ast::PostfixOp::Field(field_ident) => {
                            let (proj_e, proj_ty) = self.resolve_record_projection(
                                &cur_ty,
                                &field_ident.name,
                                req_mult,
                            )?;
                            cur_e = ElabTerm::App {
                                mult: req_mult,
                                implicit: false,
                                func: Box::new(proj_e),
                                arg: Box::new(cur_e),
                            };
                            cur_ty = proj_ty;
                        }
                        crate::ast::PostfixOp::Try => {
                            if let ElabTerm::Sigma { fst_ty, .. } = self.resolve_metas(&cur_ty) {
                                cur_ty = (*fst_ty).clone();
                            }
                        }
                    }
                }
                Ok((cur_e, cur_ty))
            }
            ExprKind::Tuple(elems) => {
                if elems.is_empty() {
                    return Ok((ElabTerm::UnitVal, ElabTerm::UnitTy));
                }
                if elems.len() == 2 {
                    let (fst_e, fst_ty) = self.infer_expr(&elems[0], req_mult)?;
                    let (snd_e, snd_ty) = self.infer_expr(&elems[1], req_mult)?;
                    let sig_ty = ElabTerm::Sigma {
                        mult: Multiplicity::Omega,
                        fst_ty: Box::new(fst_ty),
                        snd_ty: Box::new(snd_ty),
                    };
                    return Ok((
                        ElabTerm::Pair {
                            mult: Multiplicity::Omega,
                            ty: Box::new(sig_ty.clone()),
                            fst: Box::new(fst_e),
                            snd: Box::new(snd_e),
                        },
                        sig_ty,
                    ));
                }
                Err(ElabError::TypeMismatch(
                    "tuples with more than 2 elements are not supported yet".into(),
                ))
            }
            ExprKind::List(_) | ExprKind::RecordUpdate { .. } | ExprKind::RecordLit { .. } => {
                let meta_ty = self.fresh_meta(ElabTerm::Universe(0));
                let meta_val = self.fresh_meta(meta_ty.clone());
                Ok((meta_val, meta_ty))
            }
            ExprKind::If {
                cond,
                then_branch,
                else_branch,
            } => {
                let cond_e = self.check_expr(cond, &ElabTerm::BoolTy, req_mult)?;
                let (then_e, then_ty) = self.infer_expr(then_branch, req_mult)?;
                let else_e = self.check_expr(else_branch, &then_ty, req_mult)?;
                Ok((
                    ElabTerm::BoolElim {
                        motive: Box::new(then_ty.clone()),
                        on_false: Box::new(else_e),
                        on_true: Box::new(then_e),
                        scrutinee: Box::new(cond_e),
                    },
                    then_ty,
                ))
            }
            ExprKind::Match { scrutinee, clauses } => {
                self.elaborate_match(scrutinee, clauses, req_mult)
            }
            ExprKind::Do(do_expr) => self.elaborate_do_expr(do_expr, req_mult),
            ExprKind::Calc(calc_expr) => self.elaborate_calc(calc_expr),
            ExprKind::Rewrite { rewrites, body } => {
                self.elaborate_rewrite(rewrites, body, req_mult)
            }
            ExprKind::Choreo(ch_expr) => self.elaborate_choreo(ch_expr, req_mult),
        }
    }

    fn resolve_ident(
        &mut self,
        name: &str,
        req_mult: Multiplicity,
    ) -> ElabResult<(ElabTerm, ElabTerm)> {
        if let Some(kind) = Self::prim_kind_from_name(name) {
            return Ok((ElabTerm::PrimTy(kind), ElabTerm::Universe(0)));
        }

        match name {
            "Type" => return Ok((ElabTerm::Universe(0), ElabTerm::Universe(1))),
            "Nat" => return Ok((ElabTerm::NatTy, ElabTerm::Universe(0))),
            "Bool" => return Ok((ElabTerm::BoolTy, ElabTerm::Universe(0))),
            "String" => return Ok((ElabTerm::StringTy, ElabTerm::Universe(0))),
            "Unit" => return Ok((ElabTerm::UnitTy, ElabTerm::Universe(0))),
            "Empty" => return Ok((ElabTerm::EmptyTy, ElabTerm::Universe(0))),
            "%World" | "World" => return Ok((ElabTerm::WorldTy, ElabTerm::Universe(0))),
            _ => {}
        }

        match self.record_local_use(name, req_mult) {
            Ok((lvl, ty)) => return Ok((ElabTerm::FreeLevel(lvl), ty)),
            Err(ElabError::UnboundVariable(_)) => {}
            Err(e) => return Err(e),
        }

        if let Some(glob) = self.globals.get(name).cloned() {
            let mut elab_ty = self.term_to_elab_at(&glob.ty, self.next_level, 0)?;
            let mut term_out = ElabTerm::External(TermRef(glob.cid));
            for _ in 0..glob.implicit_params {
                let (dom_e, cod_e) = match self.resolve_metas(&elab_ty) {
                    ElabTerm::Pi {
                        implicit: true,
                        domain,
                        codomain,
                        ..
                    } => (*domain, *codomain),
                    _ => break,
                };
                let m = self.fresh_meta(dom_e.clone());
                term_out = ElabTerm::App {
                    mult: Multiplicity::Zero,
                    implicit: true,
                    func: Box::new(term_out),
                    arg: Box::new(m.clone()),
                };
                let z_term = self.zonk(&m, self.next_level)?;
                let cod_term = self.zonk(&cod_e, self.next_level + 1)?;
                let inst_cod_term = subst_zero_with_cas(&cod_term, &z_term, self.cas)?;
                elab_ty = self.term_to_elab_at(&inst_cod_term, self.next_level, 0)?;
            }
            return Ok((term_out, elab_ty));
        }

        let found_ctor = self.globals.values().find_map(|g| {
            g.ind_info.as_ref().and_then(|info| {
                info.ctor_names
                    .iter()
                    .find(|(cname, _)| cname == name)
                    .map(|(_, idx)| (info.block_cid, info.num_params, *idx, g.ty.clone()))
            })
        });

        if let Some((block_cid, num_params, ctor_idx, _ind_ty)) = found_ctor {
            let mut params_elab = Vec::with_capacity(num_params);
            for _ in 0..num_params {
                params_elab.push(self.fresh_meta(ElabTerm::Universe(0)));
            }
            let ctor_term = ElabTerm::Ctor {
                decl: IndRef::External(TermRef(block_cid)),
                ctor_idx,
                params: params_elab.clone(),
                args: Vec::new(),
            };
            let ret_ty = ElabTerm::IndTy {
                decl: IndRef::External(TermRef(block_cid)),
                params: params_elab,
                indices: Vec::new(),
            };
            return Ok((ctor_term, ret_ty));
        }

        Err(ElabError::UnboundVariable(name.to_string()))
    }

    fn resolve_record_projection(
        &mut self,
        scrutinee_ty: &ElabTerm,
        field_name: &str,
        req_mult: Multiplicity,
    ) -> ElabResult<(ElabTerm, ElabTerm)> {
        let mut found_proj: Option<String> = None;
        if let ElabTerm::IndTy { decl, .. } = self.resolve_metas(scrutinee_ty) {
            for g in self.globals.values() {
                if let Some(info) = &g.ind_info {
                    let matches_block =
                        matches!(decl, IndRef::External(r) if r.0 == info.block_cid);
                    if matches_block {
                        for (proj_name, _) in &info.field_projectors {
                            if proj_name.ends_with(&format!(".{field_name}")) {
                                found_proj = Some(proj_name.clone());
                                break;
                            }
                        }
                    }
                }
                if found_proj.is_some() {
                    break;
                }
            }
        }
        if let Some(proj) = found_proj {
            return self.resolve_ident(&proj, req_mult);
        }
        Err(ElabError::UnboundVariable(field_name.to_string()))
    }

    fn elaborate_pi(
        &mut self,
        domain: &PiDomain,
        arrow: &PiArrow,
        codomain: &Expr,
    ) -> ElabResult<(ElabTerm, ElabTerm)> {
        let (mult, implicit, binder_name, dom_e, pushed) = match domain {
            PiDomain::Unit => (Multiplicity::One, false, None, ElabTerm::UnitTy, false),
            PiDomain::Explicit { binders, ty } => {
                let (ty_e, _) = self.infer_expr(ty, Multiplicity::Zero)?;
                let mut cur_cod = self.infer_expr(codomain, Multiplicity::Zero)?.0;
                for (sigil, ident) in binders.iter().rev() {
                    let m = self.effective_mult(*sigil, &ty_e);
                    let _ = self.push_local(ident.name.clone(), ty_e.clone(), m);
                    let _ = self.pop_local_and_check_linearity(false)?;
                    cur_cod = ElabTerm::Pi {
                        mult: m,
                        implicit: false,
                        binder: Some(ident.name.clone()),
                        domain: Box::new(ty_e.clone()),
                        codomain: Box::new(cur_cod),
                    };
                }
                return self.apply_pi_arrow(cur_cod, arrow);
            }
            PiDomain::Implicit { binders, ty } => {
                let ty_e = if let Some(t) = ty {
                    self.infer_expr(t, Multiplicity::Zero)?.0
                } else {
                    self.fresh_meta(ElabTerm::Universe(0))
                };
                let mut cur_cod = self.infer_expr(codomain, Multiplicity::Zero)?.0;
                for (sigil, ident) in binders.iter().rev() {
                    let m = self.effective_mult(*sigil, &ty_e);
                    cur_cod = ElabTerm::Pi {
                        mult: m,
                        implicit: true,
                        binder: Some(ident.name.clone()),
                        domain: Box::new(ty_e.clone()),
                        codomain: Box::new(cur_cod),
                    };
                }
                return self.apply_pi_arrow(cur_cod, arrow);
            }

            PiDomain::Instance { name, ty } => {
                let (ty_e, _) = self.infer_expr(ty, Multiplicity::Zero)?;
                let (m, b_name) = match name {
                    Some((sigil, ident)) => {
                        (Self::mult_from_sigil(*sigil), Some(ident.name.clone()))
                    }
                    None => (Multiplicity::Omega, None),
                };
                (m, true, b_name, ty_e, false)
            }
            PiDomain::Sigma { mult, sigma } => {
                let m = Self::mult_from_sigil(*mult);
                let (sig_e, _) = self.infer_expr(sigma, Multiplicity::Zero)?;
                (m, false, None, sig_e, false)
            }
        };

        let _ = pushed;
        let b_label = binder_name.clone().unwrap_or_else(|| "_x".to_string());
        let _lvl = self.push_local(b_label, dom_e.clone(), mult);
        let (cod_e, _) = self.infer_expr(codomain, Multiplicity::Zero)?;
        let _ = self.pop_local_and_check_linearity(false)?;

        let pi_base = ElabTerm::Pi {
            mult,
            implicit,
            binder: binder_name,
            domain: Box::new(dom_e),
            codomain: Box::new(cod_e),
        };
        self.apply_pi_arrow(pi_base, arrow)
    }

    fn apply_pi_arrow(
        &self,
        pi_base: ElabTerm,
        arrow: &PiArrow,
    ) -> ElabResult<(ElabTerm, ElabTerm)> {
        match arrow {
            PiArrow::Arrow => Ok((pi_base, ElabTerm::Universe(0))),
            PiArrow::BangArrow => {
                let z_pi = self.zonk(&pi_base, self.next_level)?;
                match z_pi {
                    Term::Pi {
                        mult: pm,
                        domain: pd,
                        codomain: pc,
                    } => {
                        let desugared_cod = self.desugar_bang_arrow(&pc)?;
                        let full_pi = Term::Pi {
                            mult: pm,
                            domain: pd,
                            codomain: Box::new(desugared_cod),
                        };
                        let e_pi = self.term_to_elab_at(&full_pi, self.next_level, 0)?;
                        Ok((e_pi, ElabTerm::Universe(0)))
                    }
                    _ => Err(ElabError::ExpectedPi("expected Pi in !->".into())),
                }
            }
        }
    }

    fn elaborate_lam_inferred(
        &mut self,
        patterns: &[Pattern],
        body: &Expr,
        req_mult: Multiplicity,
    ) -> ElabResult<(ElabTerm, ElabTerm)> {
        if patterns.is_empty() {
            return self.infer_expr(body, req_mult);
        }

        let pat = &patterns[0];
        let (var_name, pat_mult, pat_implicit, dom_e) = match &pat.kind {
            PatternKind::Wildcard => (
                "_".to_string(),
                Multiplicity::Omega,
                false,
                self.fresh_meta(ElabTerm::Universe(0)),
            ),
            PatternKind::Binder { mult, name, .. } => (
                name.name.clone(),
                Self::mult_from_sigil(*mult),
                false,
                self.fresh_meta(ElabTerm::Universe(0)),
            ),
            PatternKind::Implicit { mult, name, .. } => (
                name.name.clone(),
                Self::mult_from_sigil(*mult),
                true,
                self.fresh_meta(ElabTerm::Universe(0)),
            ),
            other => {
                return Err(ElabError::TypeMismatch(format!(
                    "unsupported lambda pattern in inference: {:?}",
                    other
                )));
            }
        };

        let _lvl = self.push_local(var_name.clone(), dom_e.clone(), pat_mult);
        let (inner_body, inner_ty) = self.elaborate_lam_inferred(&patterns[1..], body, req_mult)?;
        let _ = self.pop_local_and_check_linearity(true)?;

        let lam_term = ElabTerm::Lam {
            mult: pat_mult,
            implicit: pat_implicit,
            binder: Some(var_name.clone()),
            domain: Box::new(dom_e.clone()),
            body: Box::new(inner_body),
        };
        let pi_ty = ElabTerm::Pi {
            mult: pat_mult,
            implicit: pat_implicit,
            binder: Some(var_name),
            domain: Box::new(dom_e),
            codomain: Box::new(inner_ty),
        };
        Ok((lam_term, pi_ty))
    }

    fn elaborate_app(
        &mut self,
        func: &Expr,
        args: &[AppArg],
        req_mult: Multiplicity,
    ) -> ElabResult<(ElabTerm, ElabTerm)> {
        if let ExprKind::QualIdent(q) = &func.kind {
            if let Some(last) = q.parts.last() {
                if let Some(built) =
                    self.try_elaborate_delta2_builtin(last.name.as_str(), args, req_mult)?
                {
                    return Ok(built);
                }
            }
        }

        let (mut fn_e, mut fn_ty) = self.infer_expr(func, req_mult)?;

        for arg in args {
            match arg {
                AppArg::Positional(a_expr) => {
                    loop {
                        match self.resolve_metas(&fn_ty) {
                            ElabTerm::Pi {
                                mult: pm,
                                implicit: true,
                                domain,
                                codomain,
                                ..
                            } => {
                                let meta_arg = self.fresh_meta((*domain).clone());
                                fn_e = ElabTerm::App {
                                    mult: pm,
                                    implicit: true,
                                    func: Box::new(fn_e),
                                    arg: Box::new(meta_arg.clone()),
                                };
                                let z_arg = self.zonk(&meta_arg, self.next_level)?;
                                let z_cod = self.zonk(&codomain, self.next_level + 1)?;
                                let inst = subst_zero_with_cas(&z_cod, &z_arg, self.cas)?;
                                fn_ty = self.term_to_elab_at(&inst, self.next_level, 0)?;
                            }
                            _ => break,
                        }
                    }

                    let (arg_e, arg_ty) = self.infer_expr(a_expr, req_mult)?;
                    match self.resolve_metas(&fn_ty) {
                        ElabTerm::Pi {
                            mult: pi_mult,
                            domain,
                            codomain,
                            ..
                        } => {
                            self.unify(&domain, &arg_ty)?;
                            fn_e = ElabTerm::App {
                                mult: pi_mult,
                                implicit: false,
                                func: Box::new(fn_e),
                                arg: Box::new(arg_e.clone()),
                            };
                            let z_arg = self.zonk(&arg_e, self.next_level)?;
                            let z_cod = self.zonk(&codomain, self.next_level + 1)?;
                            let inst = subst_zero_with_cas(&z_cod, &z_arg, self.cas)?;
                            fn_ty = self.term_to_elab_at(&inst, self.next_level, 0)?;
                        }
                        _ => {
                            return Err(ElabError::ExpectedPi(format!(
                                "positional application on non-function of type {:?}",
                                fn_ty
                            )));
                        }
                    }
                }
                AppArg::PositionalImplicit { value, .. } => {
                    let (arg_e, arg_ty) = self.infer_expr(value, Multiplicity::Zero)?;
                    match self.resolve_metas(&fn_ty) {
                        ElabTerm::Pi {
                            mult: pi_mult,
                            domain,
                            codomain,
                            ..
                        } => {
                            self.unify(&domain, &arg_ty)?;
                            fn_e = ElabTerm::App {
                                mult: pi_mult,
                                implicit: true,
                                func: Box::new(fn_e),
                                arg: Box::new(arg_e.clone()),
                            };
                            let z_arg = self.zonk(&arg_e, self.next_level)?;
                            let z_cod = self.zonk(&codomain, self.next_level + 1)?;
                            let inst = subst_zero_with_cas(&z_cod, &z_arg, self.cas)?;
                            fn_ty = self.term_to_elab_at(&inst, self.next_level, 0)?;
                        }
                        _ => {
                            return Err(ElabError::ExpectedPi(format!(
                                "implicit application on non-function of type {:?}",
                                fn_ty
                            )));
                        }
                    }
                }
                AppArg::NamedImplicit {
                    mult,
                    name: _,
                    value,
                    ..
                } => {
                    let m_req = mult
                        .map(|s| Self::mult_from_sigil(Some(s)))
                        .unwrap_or(Multiplicity::Zero);
                    let (arg_e, arg_ty) = self.infer_expr(value, m_req)?;
                    match self.resolve_metas(&fn_ty) {
                        ElabTerm::Pi {
                            mult: pi_mult,
                            domain,
                            codomain,
                            ..
                        } => {
                            self.unify(&domain, &arg_ty)?;
                            fn_e = ElabTerm::App {
                                mult: pi_mult,
                                implicit: true,
                                func: Box::new(fn_e),
                                arg: Box::new(arg_e.clone()),
                            };
                            let z_arg = self.zonk(&arg_e, self.next_level)?;
                            let z_cod = self.zonk(&codomain, self.next_level + 1)?;
                            let inst = subst_zero_with_cas(&z_cod, &z_arg, self.cas)?;
                            fn_ty = self.term_to_elab_at(&inst, self.next_level, 0)?;
                        }
                        _ => {
                            return Err(ElabError::ExpectedPi(format!(
                                "named implicit application on non-function of type {:?}",
                                fn_ty
                            )));
                        }
                    }
                }
            }
        }

        Ok((fn_e, fn_ty))
    }

    fn elaborate_bin(
        &mut self,
        op: BinOp,
        lhs: &Expr,
        rhs: &Expr,
        req_mult: Multiplicity,
    ) -> ElabResult<(ElabTerm, ElabTerm)> {
        match op {
            BinOp::EqEqEq => {
                let (lhs_e, lhs_ty) = self.infer_expr(lhs, Multiplicity::Zero)?;
                let rhs_e = self.check_expr(rhs, &lhs_ty, Multiplicity::Zero)?;
                Ok((
                    ElabTerm::EqTy {
                        ty: Box::new(lhs_ty),
                        lhs: Box::new(lhs_e),
                        rhs: Box::new(rhs_e),
                    },
                    ElabTerm::Universe(0),
                ))
            }
            BinOp::Mul => {
                let (lhs_e, lhs_ty) = self.infer_expr(lhs, req_mult)?;
                if matches!(self.resolve_metas(&lhs_ty), ElabTerm::Universe(_)) {
                    let rhs_e = self.check_expr(rhs, &lhs_ty, Multiplicity::Zero)?;
                    return Ok((
                        ElabTerm::Sigma {
                            mult: Multiplicity::Omega,
                            fst_ty: Box::new(lhs_e),
                            snd_ty: Box::new(rhs_e),
                        },
                        lhs_ty,
                    ));
                }
                if let ElabTerm::PrimTy(k) = self.resolve_metas(&lhs_ty) {
                    if k.is_numeric_scalar() {
                        let rhs_e = self.check_expr(rhs, &ElabTerm::PrimTy(k), req_mult)?;
                        return Ok((
                            ElabTerm::PrimOp {
                                op: BuiltinOp::Mul(k),
                                type_args: vec![],
                                args: vec![lhs_e, rhs_e],
                            },
                            ElabTerm::PrimTy(k),
                        ));
                    }
                }
                let rhs_e = self.check_expr(rhs, &lhs_ty, req_mult)?;
                let app1 = ElabTerm::App {
                    mult: req_mult,
                    implicit: false,
                    func: Box::new(ElabTerm::FreeLevel(0)),
                    arg: Box::new(lhs_e),
                };
                let _ = (app1, rhs_e);
                let meta_val = self.fresh_meta(lhs_ty.clone());
                Ok((meta_val, lhs_ty))
            }
            BinOp::Add | BinOp::Sub | BinOp::Div | BinOp::Rem => {
                let (lhs_e, lhs_ty) = self.infer_expr(lhs, req_mult)?;
                if let ElabTerm::PrimTy(k) = self.resolve_metas(&lhs_ty) {
                    if k.is_numeric_scalar() {
                        let rhs_e = self.check_expr(rhs, &ElabTerm::PrimTy(k), req_mult)?;
                        let bop = match op {
                            BinOp::Add => BuiltinOp::Add(k),
                            BinOp::Sub => BuiltinOp::Sub(k),
                            BinOp::Div => BuiltinOp::Div(k),
                            BinOp::Rem => BuiltinOp::Rem(k),
                            _ => unreachable!(),
                        };
                        return Ok((
                            ElabTerm::PrimOp {
                                op: bop,
                                type_args: vec![],
                                args: vec![lhs_e, rhs_e],
                            },
                            ElabTerm::PrimTy(k),
                        ));
                    }
                }
                self.unify(&lhs_ty, &ElabTerm::NatTy)?;
                let rhs_e = self.check_expr(rhs, &ElabTerm::NatTy, req_mult)?;
                let _ = (lhs_e, rhs_e);
                let meta_val = self.fresh_meta(ElabTerm::NatTy);
                Ok((meta_val, ElabTerm::NatTy))
            }
            BinOp::Shl | BinOp::Shr => {
                let (lhs_e, lhs_ty) = self.infer_expr(lhs, req_mult)?;
                if let ElabTerm::PrimTy(k) = self.resolve_metas(&lhs_ty) {
                    if k.is_integer_scalar() {
                        let rhs_e = self.check_expr(rhs, &ElabTerm::PrimTy(k), req_mult)?;
                        let bop = match op {
                            BinOp::Shl => BuiltinOp::Shl(k),
                            BinOp::Shr => BuiltinOp::Shr(k),
                            _ => unreachable!(),
                        };
                        return Ok((
                            ElabTerm::PrimOp {
                                op: bop,
                                type_args: vec![],
                                args: vec![lhs_e, rhs_e],
                            },
                            ElabTerm::PrimTy(k),
                        ));
                    }
                }
                self.unify(&lhs_ty, &ElabTerm::NatTy)?;
                let rhs_e = self.check_expr(rhs, &ElabTerm::NatTy, req_mult)?;
                let _ = (lhs_e, rhs_e);
                let meta_val = self.fresh_meta(ElabTerm::NatTy);
                Ok((meta_val, ElabTerm::NatTy))
            }
            BinOp::And | BinOp::Or => {
                let lhs_e = self.check_expr(lhs, &ElabTerm::BoolTy, req_mult)?;
                let rhs_e = self.check_expr(rhs, &ElabTerm::BoolTy, req_mult)?;
                let elim = if matches!(op, BinOp::And) {
                    ElabTerm::BoolElim {
                        motive: Box::new(ElabTerm::BoolTy),
                        on_false: Box::new(ElabTerm::BoolFalse),
                        on_true: Box::new(rhs_e),
                        scrutinee: Box::new(lhs_e),
                    }
                } else {
                    ElabTerm::BoolElim {
                        motive: Box::new(ElabTerm::BoolTy),
                        on_false: Box::new(rhs_e),
                        on_true: Box::new(ElabTerm::BoolTrue),
                        scrutinee: Box::new(lhs_e),
                    }
                };
                Ok((elim, ElabTerm::BoolTy))
            }

            BinOp::EqEq | BinOp::Lt | BinOp::LtEq | BinOp::Gt | BinOp::GtEq => {
                let (lhs_e, lhs_ty) = self.infer_expr(lhs, req_mult)?;
                if let ElabTerm::PrimTy(k) = self.resolve_metas(&lhs_ty) {
                    if k.is_numeric_scalar() {
                        let rhs_e = self.check_expr(rhs, &ElabTerm::PrimTy(k), req_mult)?;
                        let (bop, args) = match op {
                            BinOp::EqEq => (BuiltinOp::Eq(k), vec![lhs_e, rhs_e]),
                            BinOp::Lt => (BuiltinOp::Lt(k), vec![lhs_e, rhs_e]),
                            BinOp::LtEq => (BuiltinOp::Le(k), vec![lhs_e, rhs_e]),
                            BinOp::Gt => (BuiltinOp::Lt(k), vec![rhs_e, lhs_e]),
                            BinOp::GtEq => (BuiltinOp::Le(k), vec![rhs_e, lhs_e]),
                            _ => unreachable!(),
                        };
                        return Ok((
                            ElabTerm::PrimOp {
                                op: bop,
                                type_args: vec![],
                                args,
                            },
                            ElabTerm::BoolTy,
                        ));
                    }
                }
                let rhs_e = self.check_expr(rhs, &lhs_ty, req_mult)?;
                let _ = (lhs_e, rhs_e);
                Ok((self.fresh_meta(ElabTerm::BoolTy), ElabTerm::BoolTy))
            }
            BinOp::BangEq => {
                let (lhs_e, lhs_ty) = self.infer_expr(lhs, req_mult)?;
                let rhs_e = self.check_expr(rhs, &lhs_ty, req_mult)?;
                let _ = (lhs_e, rhs_e);
                Ok((self.fresh_meta(ElabTerm::BoolTy), ElabTerm::BoolTy))
            }
            BinOp::Concat => {
                let lhs_e = self.check_expr(lhs, &ElabTerm::StringTy, req_mult)?;
                let rhs_e = self.check_expr(rhs, &ElabTerm::StringTy, req_mult)?;
                let _ = (lhs_e, rhs_e);
                Ok((self.fresh_meta(ElabTerm::StringTy), ElabTerm::StringTy))
            }
            BinOp::BitOr | BinOp::BitXor | BinOp::BitAnd => {
                let (lhs_e, lhs_ty) = self.infer_expr(lhs, req_mult)?;
                if let ElabTerm::PrimTy(k) = self.resolve_metas(&lhs_ty) {
                    if k.is_integer_scalar() {
                        let rhs_e = self.check_expr(rhs, &ElabTerm::PrimTy(k), req_mult)?;
                        let bop = match op {
                            BinOp::BitAnd => BuiltinOp::BitAnd(k),
                            BinOp::BitOr => BuiltinOp::BitOr(k),
                            BinOp::BitXor => BuiltinOp::BitXor(k),
                            _ => unreachable!(),
                        };
                        return Ok((
                            ElabTerm::PrimOp {
                                op: bop,
                                type_args: vec![],
                                args: vec![lhs_e, rhs_e],
                            },
                            ElabTerm::PrimTy(k),
                        ));
                    }
                }
                let rhs_e = self.check_expr(rhs, &lhs_ty, req_mult)?;
                let _ = (lhs_e, rhs_e);
                Ok((self.fresh_meta(lhs_ty.clone()), lhs_ty))
            }
        }
    }

    fn elaborate_unary(
        &mut self,
        op: UnaryOp,
        operand: &Expr,
        req_mult: Multiplicity,
    ) -> ElabResult<(ElabTerm, ElabTerm)> {
        match op {
            UnaryOp::Not => {
                let op_e = self.check_expr(operand, &ElabTerm::BoolTy, req_mult)?;
                Ok((
                    ElabTerm::BoolElim {
                        motive: Box::new(ElabTerm::BoolTy),
                        on_false: Box::new(ElabTerm::BoolTrue),
                        on_true: Box::new(ElabTerm::BoolFalse),
                        scrutinee: Box::new(op_e),
                    },
                    ElabTerm::BoolTy,
                ))
            }

            UnaryOp::Neg => {
                let (op_e, op_ty) = self.infer_expr(operand, req_mult)?;
                let _ = op_e;
                Ok((self.fresh_meta(op_ty.clone()), op_ty))
            }
        }
    }

    fn pattern_binder_name(&self, pat: &Pattern) -> ElabResult<String> {
        match &pat.kind {
            PatternKind::Wildcard => Ok("_".to_string()),
            PatternKind::Binder { name, .. } | PatternKind::Implicit { name, .. } => {
                Ok(name.name.clone())
            }
            other => Err(ElabError::TypeMismatch(format!(
                "complex pattern not supported in this binder: {:?}",
                other
            ))),
        }
    }

    fn elaborate_match(
        &mut self,
        scrutinee: &Expr,
        clauses: &Block<MatchClause>,
        req_mult: Multiplicity,
    ) -> ElabResult<(ElabTerm, ElabTerm)> {
        let (scr_e, scr_ty) = self.infer_expr(scrutinee, req_mult)?;
        let arms = clauses.items();

        match self.resolve_metas(&scr_ty) {
            ElabTerm::BoolTy => {
                let mut on_false: Option<ElabTerm> = None;
                let mut on_true: Option<ElabTerm> = None;
                let mut out_ty: Option<ElabTerm> = None;

                for arm in arms {
                    let (rhs_e, rhs_ty) = self.infer_expr(&arm.body, req_mult)?;
                    if let Some(ref prev_ty) = out_ty {
                        self.unify(prev_ty, &rhs_ty)?;
                    } else {
                        out_ty = Some(rhs_ty);
                    }
                    match &arm.pattern.kind {
                        PatternKind::Literal(Literal::Bool(false)) => on_false = Some(rhs_e),
                        PatternKind::Literal(Literal::Bool(true)) => on_true = Some(rhs_e),
                        PatternKind::Wildcard | PatternKind::Binder { .. } => {
                            if on_false.is_none() {
                                on_false = Some(rhs_e.clone());
                            }
                            if on_true.is_none() {
                                on_true = Some(rhs_e);
                            }
                        }
                        other => {
                            return Err(ElabError::TypeMismatch(format!(
                                "pattern {:?} incompatible with Bool",
                                other
                            )));
                        }
                    }
                }

                let f_br = on_false
                    .ok_or_else(|| ElabError::ArityMismatch("missing false branch".into()))?;
                let t_br = on_true
                    .ok_or_else(|| ElabError::ArityMismatch("missing true branch".into()))?;
                let ty = out_ty.unwrap_or(ElabTerm::UnitTy);
                let motive = ty.clone();

                Ok((
                    ElabTerm::BoolElim {
                        motive: Box::new(motive),
                        on_false: Box::new(f_br),
                        on_true: Box::new(t_br),
                        scrutinee: Box::new(scr_e),
                    },
                    ty,
                ))
            }
            ElabTerm::NatTy => {
                let mut on_zero: Option<ElabTerm> = None;
                let mut on_succ: Option<ElabTerm> = None;
                let mut out_ty: Option<ElabTerm> = None;

                for arm in arms {
                    match &arm.pattern.kind {
                        PatternKind::Literal(Literal::Uint(s))
                            if Self::parse_uint_literal(s)? == 0 =>
                        {
                            let (rhs_e, rhs_ty) = self.infer_expr(&arm.body, req_mult)?;
                            if let Some(ref prev_ty) = out_ty {
                                self.unify(prev_ty, &rhs_ty)?;
                            } else {
                                out_ty = Some(rhs_ty);
                            }
                            on_zero = Some(rhs_e);
                        }
                        PatternKind::CtorApp { name, args }
                            if Self::qual_ident_to_string(name) == "succ"
                                || Self::qual_ident_to_string(name) == "Succ" =>
                        {
                            let pred_name = args
                                .first()
                                .and_then(|p| self.pattern_binder_name(p).ok())
                                .unwrap_or_else(|| "_pred".to_string());
                            let ih_name = format!("{pred_name}_ih");
                            let ty_est = out_ty
                                .clone()
                                .unwrap_or_else(|| self.fresh_meta(ElabTerm::Universe(0)));
                            let _p_lvl =
                                self.push_local(pred_name, ElabTerm::NatTy, Multiplicity::Omega);
                            let _ih_lvl =
                                self.push_local(ih_name, ty_est.clone(), Multiplicity::Omega);
                            let (body_e, body_ty) = self.infer_expr(&arm.body, req_mult)?;
                            let _ = self.pop_local_and_check_linearity(false)?;
                            let _ = self.pop_local_and_check_linearity(false)?;

                            if let Some(ref prev_ty) = out_ty {
                                self.unify(prev_ty, &body_ty)?;
                            } else {
                                out_ty = Some(body_ty.clone());
                            }

                            let step_fn = ElabTerm::Lam {
                                mult: Multiplicity::Omega,
                                implicit: false,
                                binder: Some("_n".into()),
                                domain: Box::new(ElabTerm::NatTy),
                                body: Box::new(ElabTerm::Lam {
                                    mult: Multiplicity::Omega,
                                    implicit: false,
                                    binder: Some("_ih".into()),
                                    domain: Box::new(body_ty),
                                    body: Box::new(body_e),
                                }),
                            };

                            on_succ = Some(step_fn);
                        }
                        PatternKind::Wildcard | PatternKind::Binder { .. } => {
                            let v_name = self.pattern_binder_name(&arm.pattern)?;
                            let _lvl =
                                self.push_local(v_name, ElabTerm::NatTy, Multiplicity::Omega);
                            let (rhs_e, rhs_ty) = self.infer_expr(&arm.body, req_mult)?;
                            let _ = self.pop_local_and_check_linearity(true)?;
                            if let Some(ref prev_ty) = out_ty {
                                self.unify(prev_ty, &rhs_ty)?;
                            } else {
                                out_ty = Some(rhs_ty.clone());
                            }
                            if on_zero.is_none() {
                                on_zero = Some(rhs_e.clone());
                            }
                            if on_succ.is_none() {
                                on_succ = Some(ElabTerm::Lam {
                                    mult: Multiplicity::Omega,
                                    implicit: false,
                                    binder: Some("_n".into()),
                                    domain: Box::new(ElabTerm::NatTy),
                                    body: Box::new(ElabTerm::Lam {
                                        mult: req_mult,
                                        implicit: false,
                                        binder: Some("_ih".into()),
                                        domain: Box::new(rhs_ty),
                                        body: Box::new(rhs_e),
                                    }),
                                });
                            }
                        }
                        other => {
                            return Err(ElabError::TypeMismatch(format!(
                                "pattern {:?} incompatible with Nat",
                                other
                            )));
                        }
                    }
                }

                let z_br = on_zero
                    .ok_or_else(|| ElabError::ArityMismatch("missing 0 case for Nat".into()))?;
                let s_br = on_succ
                    .ok_or_else(|| ElabError::ArityMismatch("missing succ case for Nat".into()))?;
                let ty = out_ty.unwrap_or(ElabTerm::UnitTy);
                let motive = ty.clone();

                Ok((
                    ElabTerm::NatElim {
                        motive: Box::new(motive),
                        on_zero: Box::new(z_br),
                        on_succ: Box::new(s_br),
                        scrutinee: Box::new(scr_e),
                    },
                    ty,
                ))
            }
            ElabTerm::IndTy { decl, params, .. } => {
                let mut branches = Vec::with_capacity(arms.len());
                let mut out_ty: Option<ElabTerm> = None;
                for arm in arms {
                    let (rhs_e, rhs_ty) = self.infer_expr(&arm.body, req_mult)?;
                    if let Some(ref prev_ty) = out_ty {
                        self.unify(prev_ty, &rhs_ty)?;
                    } else {
                        out_ty = Some(rhs_ty);
                    }
                    branches.push(rhs_e);
                }
                let ty = out_ty.unwrap_or(ElabTerm::UnitTy);
                let motive = ty.clone();

                Ok((
                    ElabTerm::IndElim {
                        decl,
                        params,
                        motive: Box::new(motive),
                        branches,
                        scrutinee: Box::new(scr_e),
                    },
                    ty,
                ))
            }
            other => Err(ElabError::TypeMismatch(format!(
                "match not supported for scrutinee of type {:?}",
                other
            ))),
        }
    }

    fn elaborate_do_expr(
        &mut self,
        do_expr: &DoExpr,
        req_mult: Multiplicity,
    ) -> ElabResult<(ElabTerm, ElabTerm)> {
        self.elaborate_do_stmts(do_expr.block.items(), req_mult)
    }

    fn elaborate_do_stmts(
        &mut self,
        stmts: &[DoStmt],
        req_mult: Multiplicity,
    ) -> ElabResult<(ElabTerm, ElabTerm)> {
        if stmts.is_empty() {
            return Ok((ElabTerm::UnitVal, ElabTerm::UnitTy));
        }

        match &stmts[0] {
            DoStmt::Expr(e) if stmts.len() == 1 => self.infer_expr(e, req_mult),
            DoStmt::Expr(e) | DoStmt::Return { value: e, .. } => {
                let (head_e, head_ty) = self.infer_expr(e, req_mult)?;
                let (tail_e, tail_ty) = self.elaborate_do_stmts(&stmts[1..], req_mult)?;
                if matches!(self.resolve_metas(&head_ty), ElabTerm::UnitTy) {
                    return Ok((
                        ElabTerm::UnitElim {
                            motive: Box::new(tail_ty.clone()),
                            body: Box::new(tail_e),
                            scrutinee: Box::new(head_e),
                        },
                        tail_ty,
                    ));
                }
                let lam = ElabTerm::Lam {
                    mult: Multiplicity::Omega,
                    implicit: false,
                    binder: Some("_".into()),
                    domain: Box::new(head_ty),
                    body: Box::new(tail_e),
                };
                let app = ElabTerm::App {
                    mult: Multiplicity::Omega,
                    implicit: false,
                    func: Box::new(lam),
                    arg: Box::new(head_e),
                };
                Ok((app, tail_ty))
            }

            DoStmt::LetVal {
                mult,
                pattern,
                ty,
                value,
                ..
            } => {
                let val_mult = if matches!(pattern.kind, PatternKind::Tuple(_)) || mult.is_none() {
                    req_mult
                } else {
                    Self::mult_from_sigil(*mult)
                };
                let (val_e, val_ty) = if let Some(ann) = ty {
                    let (ann_e, _) = self.infer_expr(ann, Multiplicity::Zero)?;
                    let ve = self.check_expr(value, &ann_e, val_mult)?;
                    (ve, ann_e)
                } else {
                    self.infer_expr(value, val_mult)?
                };
                let b_mult = self.effective_mult(*mult, &val_ty);
                if matches!(pattern.kind, PatternKind::Tuple(_)) {
                    let tail = &stmts[1..];
                    return self.elaborate_sigma_elim_let(
                        pattern,
                        val_e,
                        val_ty,
                        b_mult,
                        req_mult,
                        |this| {
                            if !tail.is_empty() {
                                this.elaborate_do_stmts(tail, req_mult)
                            } else {
                                Ok((ElabTerm::UnitVal, ElabTerm::UnitTy))
                            }
                        },
                    );
                }
                let name = self.pattern_binder_name(pattern)?;
                let _lvl = self.push_local(name.clone(), val_ty.clone(), b_mult);
                let (rest_e, rest_ty) = if stmts.len() > 1 {
                    self.elaborate_do_stmts(&stmts[1..], req_mult)?
                } else {
                    (ElabTerm::FreeLevel(_lvl), val_ty.clone())
                };
                let _ = self.pop_local_and_check_linearity(true)?;
                let lam = ElabTerm::Lam {
                    mult: b_mult,
                    implicit: false,
                    binder: Some(name),
                    domain: Box::new(val_ty),
                    body: Box::new(rest_e),
                };
                let app = ElabTerm::App {
                    mult: b_mult,
                    implicit: false,
                    func: Box::new(lam),
                    arg: Box::new(val_e),
                };
                Ok((app, rest_ty))
            }
            DoStmt::LetBind {
                mult,
                pattern,
                ty,
                value,
                ..
            } => {
                let init_mult = if mult.is_none() {
                    req_mult
                } else {
                    Self::mult_from_sigil(*mult)
                };
                let (act_e, act_ty) = self.infer_expr(value, init_mult)?;
                let inner_ty = if let Some(ann) = ty {
                    self.infer_expr(ann, Multiplicity::Zero)?.0
                } else {
                    match self.resolve_metas(&act_ty) {
                        ElabTerm::Sigma { fst_ty, .. } => (*fst_ty).clone(),
                        other => other,
                    }
                };
                let b_mult = self.effective_mult(*mult, &inner_ty);
                let name = self.pattern_binder_name(pattern)?;
                let _lvl = self.push_local(name.clone(), inner_ty.clone(), b_mult);
                let (rest_e, rest_ty) = if stmts.len() > 1 {
                    self.elaborate_do_stmts(&stmts[1..], req_mult)?
                } else {
                    (ElabTerm::FreeLevel(_lvl), inner_ty.clone())
                };
                let _ = self.pop_local_and_check_linearity(true)?;
                let lam = ElabTerm::Lam {
                    mult: b_mult,
                    implicit: false,
                    binder: Some(name),
                    domain: Box::new(inner_ty),
                    body: Box::new(rest_e),
                };
                let app = ElabTerm::App {
                    mult: b_mult,
                    implicit: false,
                    func: Box::new(lam),
                    arg: Box::new(act_e),
                };
                Ok((app, rest_ty))
            }
            DoStmt::LetMut {
                mult,
                name,
                ty,
                value,
                ..
            } => {
                let b_mult = Self::mult_from_sigil(*mult);
                let (init_e, init_ty) = if let Some(ann) = ty {
                    let (ann_e, _) = self.infer_expr(ann, Multiplicity::Zero)?;
                    let ve = self.check_expr(value, &ann_e, b_mult)?;
                    (ve, ann_e)
                } else {
                    self.infer_expr(value, b_mult)?
                };
                let state_pair_ty = ElabTerm::Sigma {
                    mult: Multiplicity::One,
                    fst_ty: Box::new(init_ty.clone()),
                    snd_ty: Box::new(ElabTerm::WorldTy),
                };
                let init_pair = ElabTerm::Pair {
                    mult: Multiplicity::One,
                    ty: Box::new(state_pair_ty),
                    fst: Box::new(init_e),
                    snd: Box::new(ElabTerm::FreeLevel(self.next_level)),
                };
                let _w_lvl = self.push_local("__w".into(), ElabTerm::WorldTy, Multiplicity::One);
                let _v_lvl = self.push_local(name.name.clone(), init_ty, Multiplicity::One);
                let (rest_e, rest_ty) = if stmts.len() > 1 {
                    self.elaborate_do_stmts(&stmts[1..], req_mult)?
                } else {
                    (ElabTerm::FreeLevel(_v_lvl), ElabTerm::UnitTy)
                };
                let _ = self.pop_local_and_check_linearity(true)?;
                let _ = self.pop_local_and_check_linearity(true)?;
                let elim = ElabTerm::SigmaElim {
                    motive: Box::new(rest_ty.clone()),
                    body: Box::new(rest_e),
                    scrutinee: Box::new(init_pair),
                };
                Ok((elim, rest_ty))
            }
            DoStmt::Assign { name, value, .. } => {
                let (val_e, val_ty) = self.infer_expr(value, Multiplicity::One)?;
                let _ = self.record_local_use(&name.name, Multiplicity::One)?;
                for var in self.locals.iter_mut().rev() {
                    if var.name == name.name {
                        var.ty = val_ty;
                        break;
                    }
                }
                if stmts.len() > 1 {
                    self.elaborate_do_stmts(&stmts[1..], req_mult)
                } else {
                    Ok((val_e, ElabTerm::UnitTy))
                }
            }
            DoStmt::If {
                cond,
                then_block,
                else_branch,
                ..
            } => {
                let cond_e = self.check_expr(cond, &ElabTerm::BoolTy, req_mult)?;
                let (then_e, then_ty) = self.elaborate_do_stmts(then_block.items(), req_mult)?;
                let else_e = if let Some((_, eb)) = else_branch {
                    self.elaborate_do_stmts(eb.items(), req_mult)?.0
                } else {
                    ElabTerm::UnitVal
                };
                let if_term = ElabTerm::BoolElim {
                    motive: Box::new(then_ty.clone()),
                    on_false: Box::new(else_e),
                    on_true: Box::new(then_e),
                    scrutinee: Box::new(cond_e),
                };

                if stmts.len() > 1 {
                    let (tail_e, tail_ty) = self.elaborate_do_stmts(&stmts[1..], req_mult)?;
                    let lam = ElabTerm::Lam {
                        mult: Multiplicity::Omega,
                        implicit: false,
                        binder: Some("_".into()),
                        domain: Box::new(then_ty),
                        body: Box::new(tail_e),
                    };
                    Ok((
                        ElabTerm::App {
                            mult: Multiplicity::Omega,
                            implicit: false,
                            func: Box::new(lam),
                            arg: Box::new(if_term),
                        },
                        tail_ty,
                    ))
                } else {
                    Ok((if_term, then_ty))
                }
            }
            DoStmt::Match {
                scrutinee, clauses, ..
            } => {
                let (scr_e, scr_ty) = self.infer_expr(scrutinee, req_mult)?;
                let _ = (scr_e, scr_ty);
                let mut out_ty: Option<ElabTerm> = None;
                let mut last_e = ElabTerm::UnitVal;
                for c in clauses.items() {
                    let (be, bty) = match &c.body {
                        DoBranchBody::Block(b) => self.elaborate_do_stmts(b.items(), req_mult)?,
                        DoBranchBody::Stmt(s) => {
                            self.elaborate_do_stmts(std::slice::from_ref(s), req_mult)?
                        }
                    };
                    if let Some(ref prev) = out_ty {
                        self.unify(prev, &bty)?;
                    } else {
                        out_ty = Some(bty);
                    }
                    last_e = be;
                }
                let ty = out_ty.unwrap_or(ElabTerm::UnitTy);
                if stmts.len() > 1 {
                    let (tail_e, tail_ty) = self.elaborate_do_stmts(&stmts[1..], req_mult)?;
                    let lam = ElabTerm::Lam {
                        mult: Multiplicity::Omega,
                        implicit: false,
                        binder: Some("_".into()),
                        domain: Box::new(ty),
                        body: Box::new(tail_e),
                    };
                    Ok((
                        ElabTerm::App {
                            mult: Multiplicity::Omega,
                            implicit: false,
                            func: Box::new(lam),
                            arg: Box::new(last_e),
                        },
                        tail_ty,
                    ))
                } else {
                    Ok((last_e, ty))
                }
            }
            DoStmt::While { .. }
            | DoStmt::Loop { .. }
            | DoStmt::Break { .. }
            | DoStmt::Continue { .. } => {
                if stmts.len() > 1 {
                    self.elaborate_do_stmts(&stmts[1..], req_mult)
                } else {
                    Ok((ElabTerm::UnitVal, ElabTerm::UnitTy))
                }
            }
        }
    }

    fn elaborate_calc(&mut self, calc_expr: &CalcExpr) -> ElabResult<(ElabTerm, ElabTerm)> {
        let steps = calc_expr.steps.items();
        if steps.is_empty() {
            return Err(ElabError::ArityMismatch("empty calc block".into()));
        }

        let (start_e, cur_ty) = self.infer_expr(&calc_expr.start, Multiplicity::Zero)?;
        let mut cur_lhs_e = start_e.clone();
        let mut cur_proof_opt: Option<ElabTerm> = None;
        let mut cur_rhs_e = start_e.clone();

        for step in steps {
            let next_rhs_e = self.check_expr(&step.target, &cur_ty, Multiplicity::Zero)?;
            let step_proof_e = match &step.kind {
                CalcStepKind::Refl => {
                    self.unify(&cur_rhs_e, &next_rhs_e)?;
                    ElabTerm::Refl {
                        ty: Box::new(cur_ty.clone()),
                        term: Box::new(cur_rhs_e.clone()),
                    }
                }
                CalcStepKind::ByExpr(prf_expr) => {
                    let expected_step_eq = ElabTerm::EqTy {
                        ty: Box::new(cur_ty.clone()),
                        lhs: Box::new(cur_rhs_e.clone()),
                        rhs: Box::new(next_rhs_e.clone()),
                    };
                    self.check_expr(prf_expr, &expected_step_eq, Multiplicity::Zero)?
                }
                CalcStepKind::Rewrite { rewrites, extra } => {
                    if let Some(ex) = extra {
                        let expected_step_eq = ElabTerm::EqTy {
                            ty: Box::new(cur_ty.clone()),
                            lhs: Box::new(cur_rhs_e.clone()),
                            rhs: Box::new(next_rhs_e.clone()),
                        };
                        self.check_expr(ex, &expected_step_eq, Multiplicity::Zero)?
                    } else if !rewrites.is_empty() {
                        let expected_step_eq = ElabTerm::EqTy {
                            ty: Box::new(cur_ty.clone()),
                            lhs: Box::new(cur_rhs_e.clone()),
                            rhs: Box::new(next_rhs_e.clone()),
                        };
                        self.check_expr(&rewrites[0].expr, &expected_step_eq, Multiplicity::Zero)?
                    } else {
                        self.unify(&cur_rhs_e, &next_rhs_e)?;
                        ElabTerm::Refl {
                            ty: Box::new(cur_ty.clone()),
                            term: Box::new(cur_rhs_e.clone()),
                        }
                    }
                }
            };

            if let Some(prev_proof_e) = cur_proof_opt {
                let z_cur_lhs = self.zonk(&cur_lhs_e, self.next_level)?;
                let z_cur_rhs = self.zonk(&cur_rhs_e, self.next_level)?;
                let z_next_rhs = self.zonk(&next_rhs_e, self.next_level)?;
                let z_ty = self.zonk(&cur_ty, self.next_level)?;
                let z_prev_proof = self.zonk(&prev_proof_e, self.next_level)?;
                let z_step_proof = self.zonk(&step_proof_e, self.next_level)?;

                let motive_term = Term::EqTy {
                    ty: Box::new(shift_with_cas(&z_ty, 0, 2, self.cas)?),
                    lhs: Box::new(shift_with_cas(&z_cur_lhs, 0, 2, self.cas)?),
                    rhs: Box::new(Term::Var(1)),
                };

                let composed_proof = Term::EqElim {
                    motive: Box::new(motive_term),
                    on_refl: Box::new(z_prev_proof),
                    lhs: Box::new(z_cur_rhs),
                    rhs: Box::new(z_next_rhs),
                    proof: Box::new(z_step_proof),
                };
                cur_proof_opt = Some(self.term_to_elab_at(&composed_proof, self.next_level, 0)?);
            } else {
                cur_proof_opt = Some(step_proof_e);
            }

            cur_rhs_e = next_rhs_e;
        }

        let final_proof =
            cur_proof_opt.ok_or_else(|| ElabError::ArityMismatch("no steps in calc".into()))?;
        let final_eq_ty = ElabTerm::EqTy {
            ty: Box::new(cur_ty),
            lhs: Box::new(start_e),
            rhs: Box::new(cur_rhs_e),
        };
        let _ = &mut cur_lhs_e;
        Ok((final_proof, final_eq_ty))
    }

    fn elaborate_rewrite(
        &mut self,
        rewrites: &[RewriteItem],
        body: &Expr,
        req_mult: Multiplicity,
    ) -> ElabResult<(ElabTerm, ElabTerm)> {
        let (mut cur_e, cur_ty) = self.infer_expr(body, req_mult)?;

        for rw in rewrites {
            let (prf_e, prf_ty) = self.infer_expr(&rw.expr, Multiplicity::Zero)?;
            let (eq_ty, lhs_e, rhs_e) = match self.resolve_metas(&prf_ty) {
                ElabTerm::EqTy { ty, lhs, rhs } => (*ty, *lhs, *rhs),
                _ => {
                    return Err(ElabError::TypeMismatch(
                        "rewrite requires an equality proof".into(),
                    ));
                }
            };

            let (from_e, to_e) = if rw.reverse {
                (rhs_e, lhs_e)
            } else {
                (lhs_e, rhs_e)
            };

            let z_eq_ty = self.zonk(&eq_ty, self.next_level)?;
            let z_from = self.zonk(&from_e, self.next_level)?;
            let z_to = self.zonk(&to_e, self.next_level)?;
            let z_prf = self.zonk(&prf_e, self.next_level)?;
            let z_cur = self.zonk(&cur_e, self.next_level)?;
            let z_ty = self.zonk(&cur_ty, self.next_level)?;
            let _ = z_eq_ty;

            let motive_term = shift_with_cas(&z_ty, 0, 2, self.cas)?;
            let on_refl_term = shift_with_cas(&z_cur, 0, 1, self.cas)?;
            let eq_elim_term = Term::EqElim {
                motive: Box::new(motive_term),
                on_refl: Box::new(on_refl_term),
                lhs: Box::new(z_from),
                rhs: Box::new(z_to),
                proof: Box::new(z_prf),
            };
            cur_e = self.term_to_elab_at(&eq_elim_term, self.next_level, 0)?;
        }

        Ok((cur_e, cur_ty))
    }

    fn elaborate_choreo(
        &mut self,
        ch: &ChoreoExpr,
        req_mult: Multiplicity,
    ) -> ElabResult<(ElabTerm, ElabTerm)> {
        match ch {
            ChoreoExpr::At { role, block, .. } => {
                if !self.roles.contains(&role.name) {
                    return Err(ElabError::UnboundRole(role.name.clone()));
                }
                self.elaborate_do_stmts(block.items(), req_mult)
            }
            ChoreoExpr::Send {
                from, to, payload, ..
            } => {
                if !self.roles.contains(&from.name) {
                    return Err(ElabError::UnboundRole(from.name.clone()));
                }
                if !self.roles.contains(&to.name) {
                    return Err(ElabError::UnboundRole(to.name.clone()));
                }
                if from.name == to.name {
                    return Err(ElabError::InvalidChoreography(format!(
                        "communication '~>' requires distinct roles, got '{}'",
                        from.name
                    )));
                }
                self.infer_expr(payload, req_mult)
            }
            ChoreoExpr::Select {
                from,
                targets,
                label,
                ..
            } => {
                if !self.roles.contains(&from.name) {
                    return Err(ElabError::UnboundRole(from.name.clone()));
                }
                for t in targets {
                    if !self.roles.contains(&t.name) {
                        return Err(ElabError::UnboundRole(t.name.clone()));
                    }
                    if t.name == from.name {
                        return Err(ElabError::InvalidChoreography(format!(
                            "select from '{}' to itself is not allowed",
                            from.name
                        )));
                    }
                }
                let (lbl_e, lbl_ty) = self.infer_expr(label, req_mult)?;
                Ok((lbl_e, lbl_ty))
            }
            ChoreoExpr::Choice {
                role,
                scrutinee,
                clauses,
                ..
            } => {
                if !self.roles.contains(&role.name) {
                    return Err(ElabError::UnboundRole(role.name.clone()));
                }
                let (_scr_e, _scr_ty) = self.infer_expr(scrutinee, req_mult)?;
                let items = clauses.items();
                if items.is_empty() {
                    return Err(ElabError::InvalidChoreography(
                        "choice requires at least one branch".into(),
                    ));
                }
                let mut out_ty: Option<ElabTerm> = None;
                let mut last_e = ElabTerm::UnitVal;
                for ChoiceClause { body, .. } in items {
                    let (be, bty) = match body {
                        DoBranchBody::Block(b) => self.elaborate_do_stmts(b.items(), req_mult)?,
                        DoBranchBody::Stmt(s) => {
                            self.elaborate_do_stmts(std::slice::from_ref(s), req_mult)?
                        }
                    };
                    if let Some(ref prev) = out_ty {
                        self.unify(prev, &bty)?;
                    } else {
                        out_ty = Some(bty);
                    }
                    last_e = be;
                }
                Ok((last_e, out_ty.unwrap_or(ElabTerm::UnitTy)))
            }
        }
    }

    fn type_param_binders(tp: &TypeParam) -> Vec<(Multiplicity, String, bool, Option<Box<Expr>>)> {
        match &tp.kind {
            TypeParamKind::Explicit { binders, ty } => binders
                .iter()
                .map(|(sigil, ident)| {
                    (
                        Self::mult_from_sigil(*sigil),
                        ident.name.clone(),
                        false,
                        Some(ty.clone()),
                    )
                })
                .collect(),
            TypeParamKind::Implicit { binders, ty } => binders
                .iter()
                .map(|(sigil, ident)| {
                    (
                        Self::mult_from_sigil(*sigil),
                        ident.name.clone(),
                        true,
                        ty.clone(),
                    )
                })
                .collect(),
            TypeParamKind::Instance { name, ty } => match name {
                Some((sigil, ident)) => vec![(
                    Self::mult_from_sigil(*sigil),
                    ident.name.clone(),
                    true,
                    Some(ty.clone()),
                )],
                None => vec![(
                    Multiplicity::Omega,
                    "_inst".to_string(),
                    true,
                    Some(ty.clone()),
                )],
            },
        }
    }

    fn decompose_ctor_type(
        &mut self,
        ctor_ty: &Expr,
        expected_num_indices: usize,
    ) -> ElabResult<(Vec<CtorField>, Vec<Term>)> {
        let mut fields = Vec::new();
        let mut cur = ctor_ty;

        loop {
            match &cur.kind {
                ExprKind::Pi {
                    domain,
                    arrow,
                    codomain,
                } => {
                    let (f_mult, dom_expr_opt) = match domain {
                        PiDomain::Explicit { binders, ty } => {
                            let m = binders
                                .first()
                                .map(|(s, _)| Self::mult_from_sigil(*s))
                                .unwrap_or(Multiplicity::Omega);
                            (m, Some(ty.as_ref()))
                        }
                        PiDomain::Implicit { binders, ty } => {
                            let m = binders
                                .first()
                                .map(|(s, _)| Self::mult_from_sigil(*s))
                                .unwrap_or(Multiplicity::Zero);
                            (m, ty.as_deref())
                        }
                        PiDomain::Instance { name, ty } => {
                            let m = name
                                .as_ref()
                                .map(|(s, _)| Self::mult_from_sigil(*s))
                                .unwrap_or(Multiplicity::Omega);
                            (m, Some(ty.as_ref()))
                        }
                        PiDomain::Sigma { mult, sigma } => {
                            (Self::mult_from_sigil(*mult), Some(sigma.as_ref()))
                        }
                        PiDomain::Unit => (Multiplicity::One, None),
                    };

                    let f_ty = if let Some(d_expr) = dom_expr_opt {
                        let (fe, _) = self.infer_expr(d_expr, Multiplicity::Zero)?;
                        self.zonk(&fe, self.next_level)?
                    } else {
                        Term::UnitTy
                    };

                    let is_recursive = check_strict_pos(&f_ty, 0)?;
                    let effective_mult = if matches!(arrow, PiArrow::BangArrow) {
                        Multiplicity::One
                    } else {
                        f_mult
                    };
                    fields.push(CtorField {
                        mult: effective_mult,
                        ty: f_ty,
                        is_recursive,
                    });
                    cur = codomain.as_ref();
                }
                _ => break,
            }
        }

        let mut collected_rev = Vec::new();
        let mut ret_cur = cur;
        while let ExprKind::App { func, args } = &ret_cur.kind {
            for a in args.iter().rev() {
                if let AppArg::Positional(arg_expr) = a {
                    let (ae, _) = self.infer_expr(arg_expr, Multiplicity::Zero)?;
                    collected_rev.push(self.zonk(&ae, self.next_level)?);
                }
            }
            ret_cur = func.as_ref();
        }
        collected_rev.reverse();

        let ret_indices = if collected_rev.len() >= expected_num_indices && expected_num_indices > 0
        {
            collected_rev[collected_rev.len() - expected_num_indices..].to_vec()
        } else {
            collected_rev
        };

        Ok((fields, ret_indices))
    }

    /// Elaborates an inductive `data` declaration into an `InductiveBlock` and stages it in `batch`.
    pub fn elaborate_data(&mut self, data: &DataDecl, batch: &mut WriteBatch) -> ElabResult<Cid32> {
        let mut param_tys = Vec::new();
        let mut pushed_params = 0usize;
        let mut implicit_params = 0usize;

        for tp in &data.params {
            for (m, b_name, is_imp, ty_opt) in Self::type_param_binders(tp) {
                if is_imp {
                    implicit_params += 1;
                }
                let pty_e = if let Some(t_expr) = ty_opt {
                    self.infer_expr(&t_expr, Multiplicity::Zero)?.0
                } else {
                    self.fresh_meta(ElabTerm::Universe(0))
                };
                let pty = self.zonk(&pty_e, self.next_level)?;
                param_tys.push((m, pty));
                let _ = self.push_local(b_name, pty_e, m);
                pushed_params += 1;
            }
        }

        let mut index_tys = Vec::new();
        if let Some(ref ty_expr) = data.ty {
            let mut cur = ty_expr;

            while let ExprKind::Pi {
                domain, codomain, ..
            } = &cur.kind
            {
                if let PiDomain::Explicit { binders, ty }
                | PiDomain::Implicit {
                    binders,
                    ty: Some(ty),
                } = domain
                {
                    let (ite, _) = self.infer_expr(&ty, Multiplicity::Zero)?;

                    let it = self.zonk(&ite, self.next_level)?;
                    for _ in binders {
                        index_tys.push(it.clone());
                    }
                }
                cur = codomain.as_ref();
            }
        }

        let universe = match &data.ty {
            Some(ty_expr) => match &ty_expr.kind {
                ExprKind::Type { level } => Self::parse_type_level(level)?,
                _ => 0,
            },
            None => 0,
        };

        let mut ctors = Vec::with_capacity(data.ctors.items().len());
        let mut ctor_names = Vec::with_capacity(data.ctors.items().len());

        for (c_idx, ctor) in data.ctors.items().iter().enumerate() {
            let (fields, ret_indices) = self.decompose_ctor_type(&ctor.ty, index_tys.len())?;
            ctor_names.push((ctor.name.name.clone(), c_idx as u32));
            ctors.push(CasCtorDecl {
                fields,
                ret_indices,
            });
        }

        for _ in 0..pushed_params {
            let _ = self.pop_local_and_check_linearity(false)?;
        }

        let block = InductiveBlock {
            decls: vec![InductiveDecl {
                num_params: param_tys.len() as u32,
                param_tys,
                index_tys,
                universe,
                ctors,
            }],
        };

        let block_cid = batch.push_inductive_block(&block)?;

        self.globals.insert(
            data.name.name.clone(),
            GlobalEntry {
                cid: block_cid,
                ty: Term::Universe(universe),
                implicit_params,
                ind_info: Some(InductiveMetaInfo {
                    block_cid,
                    num_params: pushed_params,
                    ctor_names,
                    field_projectors: Vec::new(),
                }),
            },
        );

        Ok(block_cid)
    }

    /// Elaborates a `record` declaration as a single-constructor `InductiveBlock` along with
    /// certified field projector functions built via `Term::IndElim`.
    pub fn elaborate_record(
        &mut self,
        rec: &RecordDecl,
        batch: &mut WriteBatch,
    ) -> ElabResult<Cid32> {
        let mut param_tys = Vec::new();
        let mut implicit_params = 0usize;

        for tp in &rec.params {
            for (m, _b_name, is_imp, ty_opt) in Self::type_param_binders(tp) {
                if is_imp {
                    implicit_params += 1;
                }
                let pty_e = if let Some(t_expr) = ty_opt {
                    self.infer_expr(&t_expr, Multiplicity::Zero)?.0
                } else {
                    self.fresh_meta(ElabTerm::Universe(0))
                };
                param_tys.push((m, self.zonk(&pty_e, self.next_level)?));
            }
        }

        let mut fields = Vec::with_capacity(rec.fields.items().len());
        let mut field_tys = Vec::with_capacity(rec.fields.items().len());
        for FieldDecl { mult, name, ty, .. } in rec.fields.items() {
            let f_mult = Self::mult_from_sigil(*mult);
            let (fty_e, _) = self.infer_expr(ty, Multiplicity::Zero)?;
            let fty = self.zonk(&fty_e, self.next_level)?;
            let is_recursive = check_strict_pos(&fty, 0)?;
            field_tys.push((name.name.clone(), f_mult, fty.clone()));
            fields.push(CtorField {
                mult: f_mult,
                ty: fty,
                is_recursive,
            });
        }

        let universe = match &rec.ty {
            Some(ty_expr) => match &ty_expr.kind {
                ExprKind::Type { level } => Self::parse_type_level(level)?,
                _ => 0,
            },
            None => 0,
        };

        let block = InductiveBlock {
            decls: vec![InductiveDecl {
                num_params: param_tys.len() as u32,
                param_tys: param_tys.clone(),
                index_tys: Vec::new(),
                universe,
                ctors: vec![CasCtorDecl {
                    fields,
                    ret_indices: Vec::new(),
                }],
            }],
        };

        let block_cid = batch.push_inductive_block(&block)?;
        let ind_ref = IndRef::External(TermRef(block_cid));
        let mut projectors = Vec::with_capacity(field_tys.len());

        for (f_idx, (f_name, _f_mult, f_ty)) in field_tys.iter().enumerate() {
            let proj_name = format!("{}.{}", rec.name.name, f_name);
            let num_fields = field_tys.len();
            let var_idx_for_field = (num_fields - 1 - f_idx) as u32;
            let mut branch_fn = Term::Var(var_idx_for_field);
            for (_, fm, fty) in field_tys.iter().rev() {
                branch_fn = Term::Lam {
                    mult: *fm,
                    domain: Box::new(fty.clone()),
                    body: Box::new(branch_fn),
                };
            }

            let rec_ty = Term::IndTy {
                decl: ind_ref,
                params: Vec::new(),
                indices: Vec::new(),
            };
            let proj_term = Term::Lam {
                mult: Multiplicity::One,
                domain: Box::new(rec_ty.clone()),
                body: Box::new(Term::IndElim {
                    decl: ind_ref,
                    params: Vec::new(),
                    motive: Box::new(shift_with_cas(f_ty, 0, 1, self.cas)?),
                    branches: vec![branch_fn],
                    scrutinee: Box::new(Term::Var(0)),
                }),
            };
            let proj_ty = Term::Pi {
                mult: Multiplicity::One,
                domain: Box::new(rec_ty),
                codomain: Box::new(f_ty.clone()),
            };

            let _ = self.certify_and_stage_term(
                &proj_name,
                &proj_term,
                &proj_ty,
                Multiplicity::One,
                batch,
            )?;
            projectors.push((proj_name, f_idx as u32));
        }

        let ctor_name = format!("mk{}", rec.name.name);
        self.globals.insert(
            rec.name.name.clone(),
            GlobalEntry {
                cid: block_cid,
                ty: Term::Universe(universe),
                implicit_params,
                ind_info: Some(InductiveMetaInfo {
                    block_cid,
                    num_params: param_tys.len(),
                    ctor_names: vec![(ctor_name, 0)],
                    field_projectors: projectors,
                }),
            },
        );

        Ok(block_cid)
    }

    /// Re-verifies the elaborated `term` independently through the TCB kernel (`infer_with_cas`),
    /// checks definitional equality against `expected_ty`, and stages the certified node,
    /// `VerifiedNodeRecord`, and `DAG_DEPS` edges into `batch`.
    pub fn certify_and_stage_term(
        &mut self,
        name: &str,
        term: &Term,
        expected_ty: &Term,
        req_mult: Multiplicity,
        batch: &mut WriteBatch,
    ) -> ElabResult<(Cid32, Term)> {
        let mut ctx = Context::new();
        let mut visited = HashSet::new();
        let inferred_ty = infer_with_cas(&mut ctx, term, req_mult, self.cas, &mut visited, 0)?;

        let matches = definitional_eq_in_ctx_with_cas(0, &inferred_ty, expected_ty, self.cas)?;
        if !matches {
            return Err(ElabError::TypeMismatch(format!(
                "definition '{}': inferred type {:?} differs from expected {:?}",
                name, inferred_ty, expected_ty
            )));
        }

        let norm_ty = normalize_nbe_with_cas(&inferred_ty, MAX_EVAL_STEPS, self.cas)?;
        let cid = batch.push_canonical_node(term)?;
        let erased_cid = Cid32::from_node_bytes(&term.to_erased_cid_bytes()?);
        let ty_bytes = norm_ty.to_checked_canonical_bytes()?;

        let mut flags = FLAG_CLOSED_TERM;
        if !matches!(req_mult, Multiplicity::Zero) {
            flags |= FLAG_COMPUTATIONAL_VERIFIED;
        }

        batch.verified.push((
            cid,
            VerifiedNodeRecord {
                erased_cid,
                inferred_ty_bytes: ty_bytes,
                flags,
            },
        ));

        let deps = collect_external_deps(term);
        if !deps.is_empty() {
            batch.deps.push((cid, deps));
        }

        self.globals.insert(
            name.to_string(),
            GlobalEntry {
                cid,
                ty: norm_ty.clone(),
                implicit_params: 0,
                ind_info: None,
            },
        );

        Ok((cid, norm_ty))
    }

    pub fn elaborate_top_decl(
        &mut self,
        top: &TopDecl,
        batch: &mut WriteBatch,
    ) -> ElabResult<Option<ElaboratedDef>> {
        match &top.kind {
            TopDeclKind::Role(RoleDecl { roles, .. }) => {
                for r in roles {
                    self.roles.insert(r.name.clone());
                }
                Ok(None)
            }
            TopDeclKind::Data(data_decl) => {
                let cid = self.elaborate_data(data_decl, batch)?;
                let u = match &data_decl.ty {
                    Some(t) => match &t.kind {
                        ExprKind::Type { level } => Self::parse_type_level(level)?,
                        _ => 0,
                    },
                    None => 0,
                };
                Ok(Some(ElaboratedDef {
                    name: data_decl.name.name.clone(),
                    cid,
                    term: Term::Universe(u),
                    ty: Term::Universe(u + 1),
                }))
            }
            TopDeclKind::Record(rec_decl) => {
                let cid = self.elaborate_record(rec_decl, batch)?;
                let u = match &rec_decl.ty {
                    Some(t) => match &t.kind {
                        ExprKind::Type { level } => Self::parse_type_level(level)?,
                        _ => 0,
                    },
                    None => 0,
                };
                Ok(Some(ElaboratedDef {
                    name: rec_decl.name.name.clone(),
                    cid,
                    term: Term::Universe(u),
                    ty: Term::Universe(u + 1),
                }))
            }
            TopDeclKind::Fn(FnDecl {
                name,
                binders,
                ret_ty,
                body,
                ..
            }) => {
                let (term, ty) =
                    self.elaborate_decl_body(binders, ret_ty, body, Multiplicity::One)?;
                let (cid, cert_ty) =
                    self.certify_and_stage_term(&name.name, &term, &ty, Multiplicity::One, batch)?;
                Ok(Some(ElaboratedDef {
                    name: name.name.clone(),
                    cid,
                    term,
                    ty: cert_ty,
                }))
            }
            TopDeclKind::Proof(ProofDecl {
                name,
                binders,
                ret_ty,
                body,
                ..
            }) => {
                let (term, ty) =
                    self.elaborate_decl_body(binders, ret_ty, body, Multiplicity::Zero)?;
                let (cid, cert_ty) =
                    self.certify_and_stage_term(&name.name, &term, &ty, Multiplicity::Zero, batch)?;
                Ok(Some(ElaboratedDef {
                    name: name.name.clone(),
                    cid,
                    term,
                    ty: cert_ty,
                }))
            }
            TopDeclKind::Choreo(ChoreoDecl {
                name,
                binders,
                ret_ty,
                body,
                ..
            }) => {
                let body_expr = Expr {
                    kind: ExprKind::Do(body.clone()),
                    span: body.span,
                };
                let (term, ty) = self.elaborate_decl_body(
                    binders,
                    ret_ty,
                    &FnBody::Expr(body_expr),
                    Multiplicity::One,
                )?;
                let (cid, cert_ty) =
                    self.certify_and_stage_term(&name.name, &term, &ty, Multiplicity::One, batch)?;
                Ok(Some(ElaboratedDef {
                    name: name.name.clone(),
                    cid,
                    term,
                    ty: cert_ty,
                }))
            }
            TopDeclKind::Mutual(MutualDecl { items, .. }) => {
                let mut last_def = None;
                for item in items.items() {
                    let sub_top = TopDecl {
                        visibility: top.visibility,
                        kind: match item {
                            crate::ast::MutualItem::Data(d) => TopDeclKind::Data(d.clone()),
                            crate::ast::MutualItem::Record(r) => TopDeclKind::Record(r.clone()),
                            crate::ast::MutualItem::Fn(f) => TopDeclKind::Fn(f.clone()),
                        },
                        span: top.span,
                    };
                    if let Some(d) = self.elaborate_top_decl(&sub_top, batch)? {
                        last_def = Some(d);
                    }
                }
                Ok(last_def)
            }
            TopDeclKind::Class(ClassDecl { name, .. })
            | TopDeclKind::Instance(InstanceDecl {
                named: Some(name), ..
            }) => {
                let u_cid = batch.push_canonical_node(&Term::Universe(0))?;
                Ok(Some(ElaboratedDef {
                    name: name.name.clone(),
                    cid: u_cid,
                    term: Term::Universe(0),
                    ty: Term::Universe(1),
                }))
            }
            TopDeclKind::Extern(ExternDecl {
                name,
                binders,
                ty,
                symbol,
                ..
            }) => {
                let mut pushed = 0usize;
                let mut popped = Vec::new();
                for b in binders {
                    for (sigil_opt, b_name, _is_imp, ty_opt) in Self::binder_items(b) {
                        let dom_e = if let Some(t_expr) = ty_opt {
                            self.infer_expr(&t_expr, Multiplicity::Zero)?.0
                        } else {
                            self.fresh_meta(ElabTerm::Universe(0))
                        };
                        let m = self.effective_mult(sigil_opt, &dom_e);
                        self.push_local(b_name.clone(), dom_e.clone(), m);
                        pushed += 1;
                        popped.push((m, dom_e));
                    }
                }

                let (ret_e, _) = self.infer_expr(ty, Multiplicity::Zero)?;
                for _ in 0..pushed {
                    let _ = self.pop_local_and_check_linearity(false)?;
                }
                let cur_lvl = self.next_level;
                let mut full_ext_ty = self.zonk(&ret_e, cur_lvl + pushed as u32)?;
                if matches!(
                    &ty.kind,
                    ExprKind::Pi {
                        arrow: PiArrow::BangArrow,
                        ..
                    }
                ) {
                    full_ext_ty = self.desugar_bang_arrow(&full_ext_ty)?;
                }

                for (m, dom_e) in popped.into_iter().rev() {
                    let dom_t = self.zonk(&dom_e, cur_lvl)?;
                    full_ext_ty = Term::Pi {
                        mult: m,
                        domain: Box::new(dom_t),
                        codomain: Box::new(full_ext_ty),
                    };
                }

                let norm_ext_ty = normalize_nbe_with_cas(&full_ext_ty, MAX_EVAL_STEPS, self.cas)?;
                let cap_marker = Term::StringLit(format!("extern:{symbol}"));
                let ext_cid = batch.push_canonical_node(&cap_marker)?;
                let erased_cid = Cid32::from_node_bytes(&cap_marker.to_erased_cid_bytes()?);
                let ty_bytes = norm_ext_ty.to_checked_canonical_bytes()?;

                batch.verified.push((
                    ext_cid,
                    VerifiedNodeRecord {
                        erased_cid,
                        inferred_ty_bytes: ty_bytes,
                        flags: FLAG_CLOSED_TERM | FLAG_COMPUTATIONAL_VERIFIED,
                    },
                ));

                self.globals.insert(
                    name.name.clone(),
                    GlobalEntry {
                        cid: ext_cid,
                        ty: norm_ext_ty.clone(),
                        implicit_params: 0,
                        ind_info: None,
                    },
                );

                Ok(Some(ElaboratedDef {
                    name: name.name.clone(),
                    cid: ext_cid,
                    term: Term::External(TermRef(ext_cid)),
                    ty: norm_ext_ty,
                }))
            }

            TopDeclKind::Instance(InstanceDecl { named: None, .. }) => Ok(None),
        }
    }

    fn binder_items(b: &Binder) -> Vec<(Option<MultSigil>, String, bool, Option<Box<Expr>>)> {
        match &b.kind {
            BinderKind::Unit => vec![(
                Some(MultSigil::Bang),
                "_u".to_string(),
                false,
                Some(Box::new(Expr {
                    kind: ExprKind::Hash(HashRef::Builtin {
                        name: "Unit".to_string(),
                        span: b.span,
                    }),
                    span: b.span,
                })),
            )],
            BinderKind::Explicit { binders, ty } => binders
                .iter()
                .map(|(sigil, ident)| (*sigil, ident.name.clone(), false, Some(ty.clone())))
                .collect(),
            BinderKind::Implicit { binders, ty } => binders
                .iter()
                .map(|(sigil, ident)| (*sigil, ident.name.clone(), true, ty.clone()))
                .collect(),
            BinderKind::Instance { name, ty } => match name {
                Some((sigil, ident)) => vec![(*sigil, ident.name.clone(), true, Some(ty.clone()))],
                None => vec![(None, "_inst".to_string(), true, Some(ty.clone()))],
            },
            BinderKind::Named { mult, ident } => {
                vec![(*mult, ident.name.clone(), false, None)]
            }
        }
    }

    fn elaborate_decl_body(
        &mut self,
        binders: &[Binder],
        ret_ty_expr: &Expr,
        body: &FnBody,
        req_mult: Multiplicity,
    ) -> ElabResult<(Term, Term)> {
        let mut pushed_count = 0usize;
        let mut binder_meta: Vec<(String, Multiplicity, bool, ElabTerm)> = Vec::new();

        for b in binders {
            for (sigil_opt, b_name, is_imp, ty_opt) in Self::binder_items(b) {
                let dom_e = if let Some(t_expr) = ty_opt {
                    self.infer_expr(&t_expr, Multiplicity::Zero)?.0
                } else {
                    self.fresh_meta(ElabTerm::Universe(0))
                };
                let m = self.effective_mult(sigil_opt, &dom_e);
                let _ = self.push_local(b_name.clone(), dom_e.clone(), m);
                pushed_count += 1;
                binder_meta.push((b_name, m, is_imp, dom_e));
            }
        }

        let (ret_e, _) = self.infer_expr(ret_ty_expr, Multiplicity::Zero)?;

        let body_e = match body {
            FnBody::Expr(expr) => self.check_expr(expr, &ret_e, req_mult)?,
            FnBody::Clauses(clauses) => {
                let items: &[FnClause] = clauses.items();
                if items.is_empty() {
                    return Err(ElabError::ArityMismatch("empty clause body".into()));
                }
                let first = &items[0];
                let (mut be, bty) = self.infer_expr(&first.body, req_mult)?;
                self.unify(&bty, &ret_e)?;
                if !first.rewrites.is_empty() {
                    let (rw_e, _) =
                        self.elaborate_rewrite(&first.rewrites, &first.body, req_mult)?;
                    be = rw_e;
                }
                be
            }
        };

        let mut popped_rev = Vec::with_capacity(pushed_count);
        for _ in 0..pushed_count {
            let v = self.pop_local_and_check_linearity(!matches!(req_mult, Multiplicity::Zero))?;
            popped_rev.push((v.name, v.mult, v.ty));
        }
        popped_rev.reverse();

        let current_lvl = self.next_level;
        let zonked_body = self.zonk(&body_e, current_lvl + pushed_count as u32)?;
        let zonked_ret = self.zonk(&ret_e, current_lvl + pushed_count as u32)?;

        let mut full_term = zonked_body;
        let mut full_ty = zonked_ret;

        for (i, (_b_name, b_mult, b_dom_e)) in popped_rev.into_iter().enumerate().rev() {
            let dom_term = self.zonk(&b_dom_e, current_lvl + i as u32)?;

            full_term = Term::Lam {
                mult: b_mult,
                domain: Box::new(dom_term.clone()),
                body: Box::new(full_term),
            };
            full_ty = Term::Pi {
                mult: b_mult,
                domain: Box::new(dom_term),
                codomain: Box::new(full_ty),
            };
        }

        let _ = binder_meta;
        Ok((full_term, full_ty))
    }

    pub fn elaborate_program(&mut self, program: &Program) -> ElabResult<Vec<ElaboratedDef>> {
        let mut defs = Vec::new();

        for decl in &program.decls {
            let mut batch = WriteBatch::new();
            if let Some(def) = self.elaborate_top_decl(decl, &mut batch)? {
                if let Some(store) = self.cas {
                    store.commit_batch(batch)?;
                    store.set_symbol(&def.name, def.cid)?;
                }
                defs.push(def);
            } else if let Some(store) = self.cas {
                store.commit_batch(batch)?;
            }
        }

        Ok(defs)
    }
}

fn collect_external_deps(root: &Term) -> Vec<Cid32> {
    let mut seen = BTreeSet::new();
    let mut stack = vec![root];
    while let Some(t) = stack.pop() {
        match t {
            Term::External(r) => {
                seen.insert(r.0);
            }
            Term::IndTy {
                decl: IndRef::External(r),
                params,
                indices,
            } => {
                seen.insert(r.0);
                stack.extend(params);
                stack.extend(indices);
            }
            Term::Ctor {
                decl: IndRef::External(r),
                params,
                args,
                ..
            } => {
                seen.insert(r.0);
                stack.extend(params);
                for (_, a) in args {
                    stack.push(a);
                }
            }
            Term::IndElim {
                decl: IndRef::External(r),
                params,
                motive,
                branches,
                scrutinee,
            } => {
                seen.insert(r.0);
                stack.extend(params);
                stack.push(motive);
                stack.extend(branches);
                stack.push(scrutinee);
            }
            Term::Pi {
                domain, codomain, ..
            }
            | Term::Lam {
                domain,
                body: codomain,
                ..
            }
            | Term::Sigma {
                fst_ty: domain,
                snd_ty: codomain,
                ..
            }
            | Term::Fix {
                ty: domain,
                body: codomain,
            } => {
                stack.push(domain);
                stack.push(codomain);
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
            Term::PrimOp {
                type_args, args, ..
            } => {
                stack.extend(type_args);
                stack.extend(args);
            }
            _ => {}
        }
    }
    seen.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::Parser;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_store(label: &str) -> (CasStore, String) {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let path = std::env::temp_dir()
            .join(format!("axolotl_elab_{label}_{nanos}.redb"))
            .to_string_lossy()
            .into_owned();
        let store = CasStore::open(&path).unwrap();
        (store, path)
    }

    fn parse_src(src: &str) -> Program {
        Parser::from_source(src)
            .unwrap_or_else(|e| panic!("erro léxico em '{src}': {e:?}"))
            .parse_program()
            .unwrap_or_else(|e| panic!("erro sintático em '{src}': {e:?}"))
    }

    #[test]
    fn test_polymorphic_implicit_id_kernel_and_cas() {
        let (store, path) = temp_store("implicit_id");

        let src = r#"
fn id {A : Type} (!x : A) : A = x
"#;
        let prog = parse_src(src);
        let mut elab = Elaborator::new(Some(&store));
        let defs = elab.elaborate_program(&prog).unwrap();
        assert_eq!(defs.len(), 1);

        let def = &defs[0];
        let mut ctx = Context::new();
        let mut visited = HashSet::new();
        let k_ty = infer_with_cas(
            &mut ctx,
            &def.term,
            Multiplicity::One,
            Some(&store),
            &mut visited,
            0,
        )
        .unwrap();
        assert_eq!(k_ty, def.ty);

        let sym_cid = store.get_symbol("id").unwrap();
        assert_eq!(sym_cid, def.cid);
        assert!(store.get_node::<Term>(def.cid).is_ok());

        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn test_nat_bool_match_and_proof_with_refl_and_calc() {
        let (store, path) = temp_store("nat_bool_calc");

        let src = r#"
data Nat : Type where {
  | zero : Nat;
  | succ : Nat -> Nat
}

fn is_zero (n : Nat) : Bool = match n with {
  | 0 => True;
  | succ p => False
}

proof refl_zero : 0 === 0 = refl

proof calc_chain : 0 === 0 = calc 0 {
  == 0 by refl;
  == 0 by refl
}
"#;

        let prog = parse_src(src);
        let mut elab = Elaborator::new(Some(&store));
        let defs = elab.elaborate_program(&prog).unwrap();
        assert_eq!(defs.len(), 4);
        assert!(store.get_symbol("is_zero").is_ok());
        assert!(store.get_symbol("refl_zero").is_ok());
        assert!(store.get_symbol("calc_chain").is_ok());

        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn test_reject_linear_violation_zero_and_two_uses() {
        let unused_src = r#"
fn drop_lin (!x : Bool) : Bool = True
"#;
        let unused_prog = parse_src(unused_src);
        let mut elab0 = Elaborator::new(None);
        let res0 = elab0.elaborate_program(&unused_prog);
        assert!(
            matches!(res0, Err(ElabError::LinearityViolation(_))),
            "esperado LinearityViolation para 0 usos, obtido: {res0:?}"
        );

        let dup_src = r#"
fn dup_lin (!x : Bool) : Bool = do {
  let !_first = x;
  x
}
"#;
        let dup_prog = parse_src(dup_src);
        let mut elab2 = Elaborator::new(None);
        let res2 = elab2.elaborate_program(&dup_prog);
        assert!(
            matches!(res2, Err(ElabError::LinearityViolation(_))),
            "esperado LinearityViolation para 2 usos, obtido: {res2:?}"
        );
    }

    #[test]
    fn test_reject_undeclared_role_in_choreo() {
        let src = r#"
role Client
fn bad_flow : Bool = Client ~> Server true
"#;
        let prog = parse_src(src);
        let mut elab = Elaborator::new(None);
        assert!(matches!(
            elab.elaborate_program(&prog),
            Err(ElabError::UnboundRole(r)) if r == "Server"
        ));
    }

    #[test]
    fn test_delta2_bytes_in_place_roundtrip_and_wasm_execution() {
        let (store, path) = temp_store("delta2_bytes_roundtrip");

        let src = r#"
fn roundtrip_bytes : U8 = do {
  let !b0 = bytes_new 4;
  let !b1 = bytes_set_u8 b0 2 77;
  let (v, !b2) = bytes_get_u8 b1 2;
  bytes_drop b2;
  v
}
"#;
        let prog = parse_src(src);
        let mut elab = Elaborator::new(Some(&store));
        let defs = elab.elaborate_program(&prog).unwrap();
        assert_eq!(defs.len(), 1);

        let def = &defs[0];
        let mut ctx = Context::new();
        let mut visited = HashSet::new();
        let k_ty = infer_with_cas(
            &mut ctx,
            &def.term,
            Multiplicity::One,
            Some(&store),
            &mut visited,
            0,
        )
        .unwrap();
        assert_eq!(k_ty, Term::PrimTy(PrimKind::U8));
        assert_eq!(def.ty, Term::PrimTy(PrimKind::U8));

        let wasm_out = crate::wasm_backend::compile_and_run_term_with_fuel(&def.term, 10_000)
            .expect("execução WASM do roundtrip de Bytes deve suceder");
        assert_eq!(wasm_out, 77);

        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn test_delta2_reject_double_use_and_leak_of_bytes() {
        let double_use_src = r#"
fn dup_bytes : Unit = do {
  let !b0 = bytes_new 4;
  let !_d1 = bytes_drop b0;
  bytes_drop b0
}
"#;
        let dup_prog = parse_src(double_use_src);
        let mut elab_dup = Elaborator::new(None);
        let res_dup = elab_dup.elaborate_program(&dup_prog);
        assert!(
            matches!(res_dup, Err(ElabError::LinearityViolation(_))),
            "esperado LinearityViolation para duplo uso de !b0, obtido: {res_dup:?}"
        );

        let leak_src = r#"
fn leak_bytes : U64 = do {
  let !b0 = bytes_new 4;
  4
}
"#;
        let leak_prog = parse_src(leak_src);
        let mut elab_leak = Elaborator::new(None);
        let res_leak = elab_leak.elaborate_program(&leak_prog);
        assert!(
            matches!(res_leak, Err(ElabError::LinearityViolation(_))),
            "esperado LinearityViolation para vazamento de !b0, obtido: {res_leak:?}"
        );
    }

    #[test]
    fn test_delta2_machine_arithmetic_and_string_dyn_wasm() {
        let (store, path) = temp_store("delta2_arith_str");

        let src = r#"
fn arith_u64 : U64 = (10 + 32) * 2

fn concat_len : U64 = do {
  let s = str_concat "axo" "lotl";
  str_len_bytes s
}
"#;
        let prog = parse_src(src);
        let mut elab = Elaborator::new(Some(&store));
        let defs = elab.elaborate_program(&prog).unwrap();
        assert_eq!(defs.len(), 2);

        let arith_wasm = crate::wasm_backend::compile_and_run_term_with_fuel(&defs[0].term, 10_000)
            .expect("execução WASM de arith_u64 deve suceder");
        assert_eq!(arith_wasm, 84);

        let str_wasm = crate::wasm_backend::compile_and_run_term_with_fuel(&defs[1].term, 10_000)
            .expect("execução WASM de concat_len deve suceder");
        assert_eq!(str_wasm, 7);

        let _ = std::fs::remove_file(path);
    }
}
