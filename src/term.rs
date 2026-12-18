use crate::cas::{CanonicalEncode, CasError, Cid32};

/// Maximum nesting depth permitted during type checking, canonical encoding, and decoding.
pub const MAX_TERM_DEPTH: u32 = 512;

/// Maximum number of parameters, indices, or branches in an inductive family.
pub const MAX_IND_ARITY: u32 = 256;

/// Maximum number of fields per inductive constructor.
pub const MAX_CTOR_ARGS: u32 = 256;

/// Maximum AST node budget allocated during a single canonical binary decode.
pub const MAX_DECODE_NODES: usize = 65_536;

/// Quantitative Type Theory (QTT) usage semiring:
/// - `Zero` (`0`): erased at runtime (types, proofs, static indices)
/// - `One` (`1`): strictly linear usage (consumed exactly once)
/// - `Omega` (`ω`): unrestricted usage
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Multiplicity {
    Zero = 0,
    One = 1,
    Omega = 2,
}

impl Multiplicity {
    pub fn from_tag(tag: u8) -> Result<Self, CasError> {
        match tag {
            0 => Ok(Self::Zero),
            1 => Ok(Self::One),
            2 => Ok(Self::Omega),
            _ => Err(CasError::InvalidEncoding),
        }
    }
}

/// Machine-level scalar types, dynamic UTF-8 strings, and linear/frozen buffers.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PrimKind {
    U8 = 0,
    I32 = 1,
    I64 = 2,
    U64 = 3,
    F64 = 4,
    StringDyn = 5,
    Bytes = 6,
    MutArray = 7,
    Array = 8,
}

impl PrimKind {
    pub fn from_tag(tag: u8) -> Result<Self, CasError> {
        match tag {
            0 => Ok(Self::U8),
            1 => Ok(Self::I32),
            2 => Ok(Self::I64),
            3 => Ok(Self::U64),
            4 => Ok(Self::F64),
            5 => Ok(Self::StringDyn),
            6 => Ok(Self::Bytes),
            7 => Ok(Self::MutArray),
            8 => Ok(Self::Array),
            _ => Err(CasError::InvalidEncoding),
        }
    }

    pub fn is_numeric_scalar(self) -> bool {
        matches!(
            self,
            Self::U8 | Self::I32 | Self::I64 | Self::U64 | Self::F64
        )
    }

    pub fn is_integer_scalar(self) -> bool {
        matches!(self, Self::U8 | Self::I32 | Self::I64 | Self::U64)
    }
}

/// Canonical primitive literals (`F64Bits` stores raw IEEE-754 bits for cross-platform determinism).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum PrimVal {
    U8(u8),
    I32(i32),
    I64(i64),
    U64(u64),
    F64Bits(u64),
    StringDyn(String),
}

impl PrimVal {
    pub fn kind(&self) -> PrimKind {
        match self {
            Self::U8(_) => PrimKind::U8,
            Self::I32(_) => PrimKind::I32,
            Self::I64(_) => PrimKind::I64,
            Self::U64(_) => PrimKind::U64,
            Self::F64Bits(_) => PrimKind::F64,
            Self::StringDyn(_) => PrimKind::StringDyn,
        }
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum BuiltinOp {
    Add(PrimKind),
    Sub(PrimKind),
    Mul(PrimKind),
    Div(PrimKind),
    Rem(PrimKind),
    BitAnd(PrimKind),
    BitOr(PrimKind),
    BitXor(PrimKind),
    Shl(PrimKind),
    Shr(PrimKind),
    Eq(PrimKind),
    Lt(PrimKind),
    Le(PrimKind),
    BytesNew,
    BytesLen,
    BytesGetU8,
    BytesSetU8,
    BytesSlice,
    BytesFreeze,
    BytesDrop,
    ArrNew,
    ArrLen,
    ArrGet,
    ArrSet,
    ArrFreeze,
    ArrDrop,
    StrLenBytes,
    StrConcat,
    StrSlice,
    StrFromBytes,
}

impl BuiltinOp {
    fn op_tag(self) -> u8 {
        match self {
            Self::Add(_) => 0x01,
            Self::Sub(_) => 0x02,
            Self::Mul(_) => 0x03,
            Self::Div(_) => 0x04,
            Self::Rem(_) => 0x05,
            Self::BitAnd(_) => 0x06,
            Self::BitOr(_) => 0x07,
            Self::BitXor(_) => 0x08,
            Self::Shl(_) => 0x09,
            Self::Shr(_) => 0x0A,
            Self::Eq(_) => 0x0B,
            Self::Lt(_) => 0x0C,
            Self::Le(_) => 0x0D,
            Self::BytesNew => 0x10,
            Self::BytesLen => 0x11,
            Self::BytesGetU8 => 0x12,
            Self::BytesSetU8 => 0x13,
            Self::BytesSlice => 0x14,
            Self::BytesFreeze => 0x15,
            Self::BytesDrop => 0x16,
            Self::ArrNew => 0x20,
            Self::ArrLen => 0x21,
            Self::ArrGet => 0x22,
            Self::ArrSet => 0x23,
            Self::ArrFreeze => 0x24,
            Self::ArrDrop => 0x25,
            Self::StrLenBytes => 0x30,
            Self::StrConcat => 0x31,
            Self::StrSlice => 0x32,
            Self::StrFromBytes => 0x33,
        }
    }

    fn encode_to(self, out: &mut Vec<u8>) -> Result<(), CasError> {
        out.push(self.op_tag());
        match self {
            Self::Add(k)
            | Self::Sub(k)
            | Self::Mul(k)
            | Self::Div(k)
            | Self::Rem(k)
            | Self::BitAnd(k)
            | Self::BitOr(k)
            | Self::BitXor(k)
            | Self::Shl(k)
            | Self::Shr(k)
            | Self::Eq(k)
            | Self::Lt(k)
            | Self::Le(k) => {
                out.push(k as u8);
            }
            Self::BytesNew
            | Self::BytesLen
            | Self::BytesGetU8
            | Self::BytesSetU8
            | Self::BytesSlice
            | Self::BytesFreeze
            | Self::BytesDrop
            | Self::ArrNew
            | Self::ArrLen
            | Self::ArrGet
            | Self::ArrSet
            | Self::ArrFreeze
            | Self::ArrDrop
            | Self::StrLenBytes
            | Self::StrConcat
            | Self::StrSlice
            | Self::StrFromBytes => {}
        }
        Ok(())
    }

    fn decode_from(reader: &mut Reader<'_>) -> Result<Self, CasError> {
        let code = reader.read_u8()?;
        match code {
            0x01 => Ok(Self::Add(PrimKind::from_tag(reader.read_u8()?)?)),
            0x02 => Ok(Self::Sub(PrimKind::from_tag(reader.read_u8()?)?)),
            0x03 => Ok(Self::Mul(PrimKind::from_tag(reader.read_u8()?)?)),
            0x04 => Ok(Self::Div(PrimKind::from_tag(reader.read_u8()?)?)),
            0x05 => Ok(Self::Rem(PrimKind::from_tag(reader.read_u8()?)?)),
            0x06 => Ok(Self::BitAnd(PrimKind::from_tag(reader.read_u8()?)?)),
            0x07 => Ok(Self::BitOr(PrimKind::from_tag(reader.read_u8()?)?)),
            0x08 => Ok(Self::BitXor(PrimKind::from_tag(reader.read_u8()?)?)),
            0x09 => Ok(Self::Shl(PrimKind::from_tag(reader.read_u8()?)?)),
            0x0A => Ok(Self::Shr(PrimKind::from_tag(reader.read_u8()?)?)),
            0x0B => Ok(Self::Eq(PrimKind::from_tag(reader.read_u8()?)?)),
            0x0C => Ok(Self::Lt(PrimKind::from_tag(reader.read_u8()?)?)),
            0x0D => Ok(Self::Le(PrimKind::from_tag(reader.read_u8()?)?)),
            0x10 => Ok(Self::BytesNew),
            0x11 => Ok(Self::BytesLen),
            0x12 => Ok(Self::BytesGetU8),
            0x13 => Ok(Self::BytesSetU8),
            0x14 => Ok(Self::BytesSlice),
            0x15 => Ok(Self::BytesFreeze),
            0x16 => Ok(Self::BytesDrop),
            0x20 => Ok(Self::ArrNew),
            0x21 => Ok(Self::ArrLen),
            0x22 => Ok(Self::ArrGet),
            0x23 => Ok(Self::ArrSet),
            0x24 => Ok(Self::ArrFreeze),
            0x25 => Ok(Self::ArrDrop),
            0x30 => Ok(Self::StrLenBytes),
            0x31 => Ok(Self::StrConcat),
            0x32 => Ok(Self::StrSlice),
            0x33 => Ok(Self::StrFromBytes),
            _ => Err(CasError::InvalidEncoding),
        }
    }
}

/// Content-addressed reference (`Cid32`) to a closed node stored in the CAS.
#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TermRef(pub Cid32);

/// Reference to an inductive type declaration (`Local` only inside an `InductiveBlock`, `External` in the CAS).
#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum IndRef {
    Local(u32),
    External(TermRef),
}

/// Core dependent-type + QTT term representation using De Bruijn indices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Term {
    Var(u32),
    Universe(u32),
    Pi {
        mult: Multiplicity,
        domain: Box<Term>,
        codomain: Box<Term>,
    },
    Lam {
        mult: Multiplicity,
        domain: Box<Term>,
        body: Box<Term>,
    },
    App {
        mult: Multiplicity,
        func: Box<Term>,
        arg: Box<Term>,
    },
    BoolTy,
    BoolFalse,
    BoolTrue,
    BoolElim {
        motive: Box<Term>,
        on_false: Box<Term>,
        on_true: Box<Term>,
        scrutinee: Box<Term>,
    },
    NatTy,
    NatZero,
    NatSucc(Box<Term>),
    NatElim {
        motive: Box<Term>,
        on_zero: Box<Term>,
        on_succ: Box<Term>,
        scrutinee: Box<Term>,
    },
    EqTy {
        ty: Box<Term>,
        lhs: Box<Term>,
        rhs: Box<Term>,
    },
    Refl {
        ty: Box<Term>,
        term: Box<Term>,
    },
    EqElim {
        motive: Box<Term>,
        on_refl: Box<Term>,
        lhs: Box<Term>,
        rhs: Box<Term>,
        proof: Box<Term>,
    },
    WorldTy,
    External(TermRef),
    Sigma {
        mult: Multiplicity,
        fst_ty: Box<Term>,
        snd_ty: Box<Term>,
    },
    Pair {
        mult: Multiplicity,
        ty: Box<Term>,
        fst: Box<Term>,
        snd: Box<Term>,
    },
    SigmaElim {
        motive: Box<Term>,
        body: Box<Term>,
        scrutinee: Box<Term>,
    },
    UnitTy,
    UnitVal,
    UnitElim {
        motive: Box<Term>,
        body: Box<Term>,
        scrutinee: Box<Term>,
    },
    EmptyTy,
    EmptyElim {
        mult: Multiplicity,
        motive: Box<Term>,
        scrutinee: Box<Term>,
    },
    IndTy {
        decl: IndRef,
        params: Vec<Term>,
        indices: Vec<Term>,
    },
    Ctor {
        decl: IndRef,
        ctor_idx: u32,
        params: Vec<Term>,
        args: Vec<(Multiplicity, Term)>,
    },
    IndElim {
        decl: IndRef,
        params: Vec<Term>,
        motive: Box<Term>,
        branches: Vec<Term>,
        scrutinee: Box<Term>,
    },
    Fix {
        ty: Box<Term>,
        body: Box<Term>,
    },
    StringTy,
    StringLit(String),
    PrimTy(PrimKind),
    PrimLit(PrimVal),
    PrimOp {
        op: BuiltinOp,
        type_args: Vec<Term>,
        args: Vec<Term>,
    },
}

const TAG_VAR: u8 = 0x01;
const TAG_UNIVERSE: u8 = 0x02;
const TAG_PI: u8 = 0x03;
const TAG_LAM: u8 = 0x04;
const TAG_APP: u8 = 0x05;
const TAG_BOOL_TY: u8 = 0x06;
const TAG_BOOL_FALSE: u8 = 0x07;
const TAG_BOOL_TRUE: u8 = 0x08;
const TAG_BOOL_ELIM: u8 = 0x09;
const TAG_NAT_TY: u8 = 0x0A;
const TAG_NAT_ZERO: u8 = 0x0B;
const TAG_NAT_SUCC: u8 = 0x0C;
const TAG_NAT_ELIM: u8 = 0x0D;
const TAG_EQ_TY: u8 = 0x0E;
const TAG_REFL: u8 = 0x0F;
const TAG_EQ_ELIM: u8 = 0x10;
const TAG_WORLD_TY: u8 = 0x11;
const TAG_EXTERNAL: u8 = 0x12;
const TAG_SIGMA: u8 = 0x13;
const TAG_PAIR: u8 = 0x14;
const TAG_SIGMA_ELIM: u8 = 0x15;
const TAG_UNIT_TY: u8 = 0x16;
const TAG_UNIT_VAL: u8 = 0x17;
const TAG_UNIT_ELIM: u8 = 0x18;
const TAG_EMPTY_TY: u8 = 0x19;
const TAG_EMPTY_ELIM: u8 = 0x1A;
const TAG_IND_TY: u8 = 0x1B;
const TAG_CTOR: u8 = 0x1C;
const TAG_IND_ELIM: u8 = 0x1D;
const TAG_FIX: u8 = 0x1E;
const TAG_STRING_TY: u8 = 0x1F;
const TAG_STRING_LIT: u8 = 0x20;
const TAG_PRIM_TY: u8 = 0x21;
const TAG_PRIM_LIT: u8 = 0x22;
const TAG_PRIM_OP: u8 = 0x23;

const PRIM_VAL_U8: u8 = 0x00;
const PRIM_VAL_I32: u8 = 0x01;
const PRIM_VAL_I64: u8 = 0x02;
const PRIM_VAL_U64: u8 = 0x03;
const PRIM_VAL_F64_BITS: u8 = 0x04;
const PRIM_VAL_STRING_DYN: u8 = 0x05;

fn write_u32(out: &mut Vec<u8>, val: u32) {
    out.extend_from_slice(&val.to_le_bytes());
}

fn write_u64(out: &mut Vec<u8>, val: u64) {
    out.extend_from_slice(&val.to_le_bytes());
}

fn write_cid(out: &mut Vec<u8>, cid: Cid32) {
    out.extend_from_slice(&cid.0);
}

fn write_ind_ref(out: &mut Vec<u8>, decl: IndRef) {
    match decl {
        IndRef::Local(idx) => {
            out.push(0x00);
            write_u32(out, idx);
        }
        IndRef::External(term_ref) => {
            out.push(0x01);
            write_cid(out, term_ref.0);
        }
    }
}

fn write_prim_val(out: &mut Vec<u8>, val: &PrimVal) -> Result<(), CasError> {
    match val {
        PrimVal::U8(b) => {
            out.push(PRIM_VAL_U8);
            out.push(*b);
        }
        PrimVal::I32(n) => {
            out.push(PRIM_VAL_I32);
            out.extend_from_slice(&n.to_le_bytes());
        }
        PrimVal::I64(n) => {
            out.push(PRIM_VAL_I64);
            out.extend_from_slice(&n.to_le_bytes());
        }
        PrimVal::U64(n) => {
            out.push(PRIM_VAL_U64);
            write_u64(out, *n);
        }
        PrimVal::F64Bits(bits) => {
            out.push(PRIM_VAL_F64_BITS);
            write_u64(out, *bits);
        }
        PrimVal::StringDyn(s) => {
            let bytes = s.as_bytes();
            let len = u32::try_from(bytes.len()).map_err(|_| CasError::InvalidEncoding)?;
            out.push(PRIM_VAL_STRING_DYN);
            write_u32(out, len);
            out.extend_from_slice(bytes);
        }
    }
    Ok(())
}

fn encode_with_depth(
    root: &Term,
    init_depth: u32,
    erase_zero_args: bool,
    out: &mut Vec<u8>,
) -> Result<(), CasError> {
    const ERASED_PLACEHOLDER: Term = Term::Universe(0);
    let mut stack: Vec<(&Term, u32)> = vec![(root, init_depth)];

    while let Some((term, depth)) = stack.pop() {
        if depth > MAX_TERM_DEPTH {
            return Err(CasError::InvalidEncoding);
        }
        let next = depth + 1;

        match term {
            Term::Var(idx) => {
                out.push(TAG_VAR);
                write_u32(out, *idx);
            }
            Term::Universe(level) => {
                out.push(TAG_UNIVERSE);
                write_u32(out, *level);
            }
            Term::Pi {
                mult,
                domain,
                codomain,
            } => {
                out.push(TAG_PI);
                out.push(*mult as u8);
                stack.push((codomain, next));
                stack.push((domain, next));
            }
            Term::Lam { mult, domain, body } => {
                out.push(TAG_LAM);
                out.push(*mult as u8);
                stack.push((body, next));
                stack.push((domain, next));
            }
            Term::App { mult, func, arg } => {
                out.push(TAG_APP);
                out.push(*mult as u8);
                if erase_zero_args && matches!(mult, Multiplicity::Zero) {
                    stack.push((&ERASED_PLACEHOLDER, next));
                } else {
                    stack.push((arg, next));
                }
                stack.push((func, next));
            }
            Term::BoolTy => out.push(TAG_BOOL_TY),
            Term::BoolFalse => out.push(TAG_BOOL_FALSE),
            Term::BoolTrue => out.push(TAG_BOOL_TRUE),
            Term::BoolElim {
                motive,
                on_false,
                on_true,
                scrutinee,
            } => {
                out.push(TAG_BOOL_ELIM);
                stack.push((scrutinee, next));
                stack.push((on_true, next));
                stack.push((on_false, next));
                stack.push((motive, next));
            }
            Term::NatTy => out.push(TAG_NAT_TY),
            Term::NatZero => out.push(TAG_NAT_ZERO),
            Term::NatSucc(pred) => {
                out.push(TAG_NAT_SUCC);
                stack.push((pred, next));
            }
            Term::NatElim {
                motive,
                on_zero,
                on_succ,
                scrutinee,
            } => {
                out.push(TAG_NAT_ELIM);
                stack.push((scrutinee, next));
                stack.push((on_succ, next));
                stack.push((on_zero, next));
                stack.push((motive, next));
            }
            Term::EqTy { ty, lhs, rhs } => {
                out.push(TAG_EQ_TY);
                stack.push((rhs, next));
                stack.push((lhs, next));
                stack.push((ty, next));
            }
            Term::Refl { ty, term } => {
                out.push(TAG_REFL);
                stack.push((term, next));
                stack.push((ty, next));
            }
            Term::EqElim {
                motive,
                on_refl,
                lhs,
                rhs,
                proof,
            } => {
                out.push(TAG_EQ_ELIM);
                stack.push((proof, next));
                stack.push((rhs, next));
                stack.push((lhs, next));
                stack.push((on_refl, next));
                stack.push((motive, next));
            }
            Term::WorldTy => out.push(TAG_WORLD_TY),
            Term::External(term_ref) => {
                out.push(TAG_EXTERNAL);
                write_cid(out, term_ref.0);
            }
            Term::Sigma {
                mult,
                fst_ty,
                snd_ty,
            } => {
                out.push(TAG_SIGMA);
                out.push(*mult as u8);
                stack.push((snd_ty, next));
                stack.push((fst_ty, next));
            }
            Term::Pair { mult, ty, fst, snd } => {
                out.push(TAG_PAIR);
                out.push(*mult as u8);
                stack.push((snd, next));
                if erase_zero_args && matches!(mult, Multiplicity::Zero) {
                    stack.push((&ERASED_PLACEHOLDER, next));
                } else {
                    stack.push((fst, next));
                }
                if erase_zero_args {
                    stack.push((&ERASED_PLACEHOLDER, next));
                } else {
                    stack.push((ty, next));
                }
            }
            Term::SigmaElim {
                motive,
                body,
                scrutinee,
            } => {
                out.push(TAG_SIGMA_ELIM);
                stack.push((scrutinee, next));
                stack.push((body, next));
                if erase_zero_args {
                    stack.push((&ERASED_PLACEHOLDER, next));
                } else {
                    stack.push((motive, next));
                }
            }
            Term::UnitTy => out.push(TAG_UNIT_TY),
            Term::UnitVal => out.push(TAG_UNIT_VAL),
            Term::UnitElim {
                motive,
                body,
                scrutinee,
            } => {
                out.push(TAG_UNIT_ELIM);
                stack.push((scrutinee, next));
                stack.push((body, next));
                if erase_zero_args {
                    stack.push((&ERASED_PLACEHOLDER, next));
                } else {
                    stack.push((motive, next));
                }
            }
            Term::EmptyTy => out.push(TAG_EMPTY_TY),
            Term::EmptyElim {
                mult,
                motive,
                scrutinee,
            } => {
                out.push(TAG_EMPTY_ELIM);
                out.push(*mult as u8);
                if erase_zero_args && matches!(mult, Multiplicity::Zero) {
                    stack.push((&ERASED_PLACEHOLDER, next));
                } else {
                    stack.push((scrutinee, next));
                }
                if erase_zero_args {
                    stack.push((&ERASED_PLACEHOLDER, next));
                } else {
                    stack.push((motive, next));
                }
            }
            Term::IndTy {
                decl,
                params,
                indices,
            } => {
                if params.len() > MAX_IND_ARITY as usize || indices.len() > MAX_IND_ARITY as usize {
                    return Err(CasError::InvalidEncoding);
                }
                out.push(TAG_IND_TY);
                write_ind_ref(out, *decl);
                write_u32(out, params.len() as u32);
                write_u32(out, indices.len() as u32);
                for idx_t in indices.iter().rev() {
                    stack.push((idx_t, next));
                }
                for p in params.iter().rev() {
                    stack.push((p, next));
                }
            }
            Term::Ctor {
                decl,
                ctor_idx,
                params,
                args,
            } => {
                if params.len() > MAX_IND_ARITY as usize || args.len() > MAX_CTOR_ARGS as usize {
                    return Err(CasError::InvalidEncoding);
                }
                out.push(TAG_CTOR);
                write_ind_ref(out, *decl);
                write_u32(out, *ctor_idx);
                write_u32(out, params.len() as u32);
                write_u32(out, args.len() as u32);
                for (mult, _) in args {
                    out.push(*mult as u8);
                }
                for (mult, arg) in args.iter().rev() {
                    if erase_zero_args && matches!(mult, Multiplicity::Zero) {
                        stack.push((&ERASED_PLACEHOLDER, next));
                    } else {
                        stack.push((arg, next));
                    }
                }
                for p in params.iter().rev() {
                    if erase_zero_args {
                        stack.push((&ERASED_PLACEHOLDER, next));
                    } else {
                        stack.push((p, next));
                    }
                }
            }
            Term::IndElim {
                decl,
                params,
                motive,
                branches,
                scrutinee,
            } => {
                if params.len() > MAX_IND_ARITY as usize || branches.len() > MAX_IND_ARITY as usize
                {
                    return Err(CasError::InvalidEncoding);
                }
                out.push(TAG_IND_ELIM);
                write_ind_ref(out, *decl);
                write_u32(out, params.len() as u32);
                write_u32(out, branches.len() as u32);
                stack.push((scrutinee, next));
                for br in branches.iter().rev() {
                    stack.push((br, next));
                }
                if erase_zero_args {
                    stack.push((&ERASED_PLACEHOLDER, next));
                } else {
                    stack.push((motive, next));
                }
                for p in params.iter().rev() {
                    if erase_zero_args {
                        stack.push((&ERASED_PLACEHOLDER, next));
                    } else {
                        stack.push((p, next));
                    }
                }
            }
            Term::Fix { ty, body } => {
                out.push(TAG_FIX);
                stack.push((body, next));
                if erase_zero_args {
                    stack.push((&ERASED_PLACEHOLDER, next));
                } else {
                    stack.push((ty, next));
                }
            }
            Term::StringTy => out.push(TAG_STRING_TY),
            Term::StringLit(s) => {
                let bytes = s.as_bytes();
                let len = u32::try_from(bytes.len()).map_err(|_| CasError::InvalidEncoding)?;
                out.push(TAG_STRING_LIT);
                write_u32(out, len);
                out.extend_from_slice(bytes);
            }
            Term::PrimTy(kind) => {
                out.push(TAG_PRIM_TY);
                out.push(*kind as u8);
            }
            Term::PrimLit(val) => {
                out.push(TAG_PRIM_LIT);
                write_prim_val(out, val)?;
            }
            Term::PrimOp {
                op,
                type_args,
                args,
            } => {
                if type_args.len() > MAX_IND_ARITY as usize || args.len() > MAX_CTOR_ARGS as usize {
                    return Err(CasError::InvalidEncoding);
                }
                out.push(TAG_PRIM_OP);
                op.encode_to(out)?;
                write_u32(out, type_args.len() as u32);
                write_u32(out, args.len() as u32);
                for a in args.iter().rev() {
                    stack.push((a, next));
                }
                for t_arg in type_args.iter().rev() {
                    if erase_zero_args {
                        stack.push((&ERASED_PLACEHOLDER, next));
                    } else {
                        stack.push((t_arg, next));
                    }
                }
            }
        }
    }

    Ok(())
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
    allow_local: bool,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            allow_local: false,
        }
    }

    fn new_in_block(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            allow_local: true,
        }
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn read_u8(&mut self) -> Result<u8, CasError> {
        if self.pos >= self.data.len() {
            return Err(CasError::InvalidEncoding);
        }
        let b = self.data[self.pos];
        self.pos += 1;
        Ok(b)
    }

    fn read_u32(&mut self) -> Result<u32, CasError> {
        if self.remaining() < 4 {
            return Err(CasError::InvalidEncoding);
        }
        let mut buf = [0u8; 4];
        buf.copy_from_slice(&self.data[self.pos..self.pos + 4]);
        self.pos += 4;
        Ok(u32::from_le_bytes(buf))
    }

    fn read_u64(&mut self) -> Result<u64, CasError> {
        if self.remaining() < 8 {
            return Err(CasError::InvalidEncoding);
        }
        let mut buf = [0u8; 8];
        buf.copy_from_slice(&self.data[self.pos..self.pos + 8]);
        self.pos += 8;
        Ok(u64::from_le_bytes(buf))
    }

    fn read_i32(&mut self) -> Result<i32, CasError> {
        if self.remaining() < 4 {
            return Err(CasError::InvalidEncoding);
        }
        let mut buf = [0u8; 4];
        buf.copy_from_slice(&self.data[self.pos..self.pos + 4]);
        self.pos += 4;
        Ok(i32::from_le_bytes(buf))
    }

    fn read_i64(&mut self) -> Result<i64, CasError> {
        if self.remaining() < 8 {
            return Err(CasError::InvalidEncoding);
        }
        let mut buf = [0u8; 8];
        buf.copy_from_slice(&self.data[self.pos..self.pos + 8]);
        self.pos += 8;
        Ok(i64::from_le_bytes(buf))
    }

    fn read_cid32(&mut self) -> Result<Cid32, CasError> {
        if self.remaining() < 32 {
            return Err(CasError::InvalidEncoding);
        }
        let mut buf = [0u8; 32];
        buf.copy_from_slice(&self.data[self.pos..self.pos + 32]);
        self.pos += 32;
        Ok(Cid32(buf))
    }

    fn read_ind_ref(&mut self) -> Result<IndRef, CasError> {
        match self.read_u8()? {
            0x00 if self.allow_local => Ok(IndRef::Local(self.read_u32()?)),
            0x00 => Err(CasError::InvalidEncoding),
            0x01 => Ok(IndRef::External(TermRef(self.read_cid32()?))),
            _ => Err(CasError::InvalidEncoding),
        }
    }

    fn read_prim_val(&mut self) -> Result<PrimVal, CasError> {
        match self.read_u8()? {
            PRIM_VAL_U8 => Ok(PrimVal::U8(self.read_u8()?)),
            PRIM_VAL_I32 => Ok(PrimVal::I32(self.read_i32()?)),
            PRIM_VAL_I64 => Ok(PrimVal::I64(self.read_i64()?)),
            PRIM_VAL_U64 => Ok(PrimVal::U64(self.read_u64()?)),
            PRIM_VAL_F64_BITS => Ok(PrimVal::F64Bits(self.read_u64()?)),
            PRIM_VAL_STRING_DYN => {
                let len = self.read_u32()? as usize;
                if self.remaining() < len {
                    return Err(CasError::InvalidEncoding);
                }
                let slice = &self.data[self.pos..self.pos + len];
                self.pos += len;
                let s = std::str::from_utf8(slice)
                    .map_err(|_| CasError::InvalidEncoding)?
                    .to_string();
                Ok(PrimVal::StringDyn(s))
            }
            _ => Err(CasError::InvalidEncoding),
        }
    }

    fn decode_one(&mut self) -> Result<Term, CasError> {
        enum DecodeWork {
            ReadTerm(u32),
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

        let mut work = vec![DecodeWork::ReadTerm(0)];
        let mut results: Vec<Term> = Vec::new();
        let mut decoded_nodes: usize = 0;

        while let Some(item) = work.pop() {
            match item {
                DecodeWork::ReadTerm(depth) => {
                    if depth > MAX_TERM_DEPTH {
                        return Err(CasError::InvalidEncoding);
                    }
                    decoded_nodes += 1;
                    if decoded_nodes > MAX_DECODE_NODES {
                        return Err(CasError::InvalidEncoding);
                    }
                    let next = depth + 1;
                    let tag = self.read_u8()?;
                    match tag {
                        TAG_VAR => results.push(Term::Var(self.read_u32()?)),
                        TAG_UNIVERSE => results.push(Term::Universe(self.read_u32()?)),
                        TAG_PI => {
                            let mult = Multiplicity::from_tag(self.read_u8()?)?;
                            work.push(DecodeWork::BuildPi(mult));
                            work.push(DecodeWork::ReadTerm(next));
                            work.push(DecodeWork::ReadTerm(next));
                        }
                        TAG_LAM => {
                            let mult = Multiplicity::from_tag(self.read_u8()?)?;
                            work.push(DecodeWork::BuildLam(mult));
                            work.push(DecodeWork::ReadTerm(next));
                            work.push(DecodeWork::ReadTerm(next));
                        }
                        TAG_APP => {
                            let mult = Multiplicity::from_tag(self.read_u8()?)?;
                            work.push(DecodeWork::BuildApp(mult));
                            work.push(DecodeWork::ReadTerm(next));
                            work.push(DecodeWork::ReadTerm(next));
                        }
                        TAG_BOOL_TY => results.push(Term::BoolTy),
                        TAG_BOOL_FALSE => results.push(Term::BoolFalse),
                        TAG_BOOL_TRUE => results.push(Term::BoolTrue),
                        TAG_BOOL_ELIM => {
                            work.push(DecodeWork::BuildBoolElim);
                            work.push(DecodeWork::ReadTerm(next));
                            work.push(DecodeWork::ReadTerm(next));
                            work.push(DecodeWork::ReadTerm(next));
                            work.push(DecodeWork::ReadTerm(next));
                        }
                        TAG_NAT_TY => results.push(Term::NatTy),
                        TAG_NAT_ZERO => results.push(Term::NatZero),
                        TAG_NAT_SUCC => {
                            work.push(DecodeWork::BuildNatSucc);
                            work.push(DecodeWork::ReadTerm(next));
                        }
                        TAG_NAT_ELIM => {
                            work.push(DecodeWork::BuildNatElim);
                            work.push(DecodeWork::ReadTerm(next));
                            work.push(DecodeWork::ReadTerm(next));
                            work.push(DecodeWork::ReadTerm(next));
                            work.push(DecodeWork::ReadTerm(next));
                        }
                        TAG_EQ_TY => {
                            work.push(DecodeWork::BuildEqTy);
                            work.push(DecodeWork::ReadTerm(next));
                            work.push(DecodeWork::ReadTerm(next));
                            work.push(DecodeWork::ReadTerm(next));
                        }
                        TAG_REFL => {
                            work.push(DecodeWork::BuildRefl);
                            work.push(DecodeWork::ReadTerm(next));
                            work.push(DecodeWork::ReadTerm(next));
                        }
                        TAG_EQ_ELIM => {
                            work.push(DecodeWork::BuildEqElim);
                            work.push(DecodeWork::ReadTerm(next));
                            work.push(DecodeWork::ReadTerm(next));
                            work.push(DecodeWork::ReadTerm(next));
                            work.push(DecodeWork::ReadTerm(next));
                            work.push(DecodeWork::ReadTerm(next));
                        }
                        TAG_WORLD_TY => results.push(Term::WorldTy),
                        TAG_EXTERNAL => results.push(Term::External(TermRef(self.read_cid32()?))),
                        TAG_SIGMA => {
                            let mult = Multiplicity::from_tag(self.read_u8()?)?;
                            work.push(DecodeWork::BuildSigma(mult));
                            work.push(DecodeWork::ReadTerm(next));
                            work.push(DecodeWork::ReadTerm(next));
                        }
                        TAG_PAIR => {
                            let mult = Multiplicity::from_tag(self.read_u8()?)?;
                            work.push(DecodeWork::BuildPair(mult));
                            work.push(DecodeWork::ReadTerm(next));
                            work.push(DecodeWork::ReadTerm(next));
                            work.push(DecodeWork::ReadTerm(next));
                        }
                        TAG_SIGMA_ELIM => {
                            work.push(DecodeWork::BuildSigmaElim);
                            work.push(DecodeWork::ReadTerm(next));
                            work.push(DecodeWork::ReadTerm(next));
                            work.push(DecodeWork::ReadTerm(next));
                        }
                        TAG_UNIT_TY => results.push(Term::UnitTy),
                        TAG_UNIT_VAL => results.push(Term::UnitVal),
                        TAG_UNIT_ELIM => {
                            work.push(DecodeWork::BuildUnitElim);
                            work.push(DecodeWork::ReadTerm(next));
                            work.push(DecodeWork::ReadTerm(next));
                            work.push(DecodeWork::ReadTerm(next));
                        }
                        TAG_EMPTY_TY => results.push(Term::EmptyTy),
                        TAG_EMPTY_ELIM => {
                            let mult = Multiplicity::from_tag(self.read_u8()?)?;
                            work.push(DecodeWork::BuildEmptyElim(mult));
                            work.push(DecodeWork::ReadTerm(next));
                            work.push(DecodeWork::ReadTerm(next));
                        }
                        TAG_IND_TY => {
                            let decl = self.read_ind_ref()?;
                            let n_params = self.read_u32()?;
                            let n_indices = self.read_u32()?;
                            if n_params > MAX_IND_ARITY || n_indices > MAX_IND_ARITY {
                                return Err(CasError::InvalidEncoding);
                            }
                            let np = n_params as usize;
                            let ni = n_indices as usize;
                            work.push(DecodeWork::BuildIndTy {
                                decl,
                                n_params: np,
                                n_indices: ni,
                            });
                            for _ in 0..ni {
                                work.push(DecodeWork::ReadTerm(next));
                            }
                            for _ in 0..np {
                                work.push(DecodeWork::ReadTerm(next));
                            }
                        }
                        TAG_CTOR => {
                            let decl = self.read_ind_ref()?;
                            let ctor_idx = self.read_u32()?;
                            let n_params = self.read_u32()?;
                            let n_args = self.read_u32()?;
                            if n_params > MAX_IND_ARITY || n_args > MAX_CTOR_ARGS {
                                return Err(CasError::InvalidEncoding);
                            }
                            let np = n_params as usize;
                            let na = n_args as usize;
                            let mut mults = Vec::with_capacity(na);
                            for _ in 0..na {
                                mults.push(Multiplicity::from_tag(self.read_u8()?)?);
                            }
                            work.push(DecodeWork::BuildCtor {
                                decl,
                                ctor_idx,
                                n_params: np,
                                mults,
                            });
                            for _ in 0..na {
                                work.push(DecodeWork::ReadTerm(next));
                            }
                            for _ in 0..np {
                                work.push(DecodeWork::ReadTerm(next));
                            }
                        }
                        TAG_IND_ELIM => {
                            let decl = self.read_ind_ref()?;
                            let n_params = self.read_u32()?;
                            let n_branches = self.read_u32()?;
                            if n_params > MAX_IND_ARITY || n_branches > MAX_IND_ARITY {
                                return Err(CasError::InvalidEncoding);
                            }
                            let np = n_params as usize;
                            let nb = n_branches as usize;
                            work.push(DecodeWork::BuildIndElim {
                                decl,
                                n_params: np,
                                n_branches: nb,
                            });
                            work.push(DecodeWork::ReadTerm(next));
                            for _ in 0..nb {
                                work.push(DecodeWork::ReadTerm(next));
                            }
                            work.push(DecodeWork::ReadTerm(next));
                            for _ in 0..np {
                                work.push(DecodeWork::ReadTerm(next));
                            }
                        }
                        TAG_FIX => {
                            work.push(DecodeWork::BuildFix);
                            work.push(DecodeWork::ReadTerm(next));
                            work.push(DecodeWork::ReadTerm(next));
                        }
                        TAG_STRING_TY => results.push(Term::StringTy),
                        TAG_STRING_LIT => {
                            let len = self.read_u32()? as usize;
                            if self.remaining() < len {
                                return Err(CasError::InvalidEncoding);
                            }
                            let slice = &self.data[self.pos..self.pos + len];
                            self.pos += len;
                            let s = std::str::from_utf8(slice)
                                .map_err(|_| CasError::InvalidEncoding)?
                                .to_string();
                            results.push(Term::StringLit(s));
                        }
                        TAG_PRIM_TY => {
                            let kind = PrimKind::from_tag(self.read_u8()?)?;
                            results.push(Term::PrimTy(kind));
                        }
                        TAG_PRIM_LIT => {
                            let val = self.read_prim_val()?;
                            results.push(Term::PrimLit(val));
                        }
                        TAG_PRIM_OP => {
                            let op = BuiltinOp::decode_from(self)?;
                            let n_type_args = self.read_u32()?;
                            let n_args = self.read_u32()?;
                            if n_type_args > MAX_IND_ARITY || n_args > MAX_CTOR_ARGS {
                                return Err(CasError::InvalidEncoding);
                            }
                            let nt = n_type_args as usize;
                            let na = n_args as usize;
                            work.push(DecodeWork::BuildPrimOp {
                                op,
                                n_type_args: nt,
                                n_args: na,
                            });
                            for _ in 0..na {
                                work.push(DecodeWork::ReadTerm(next));
                            }
                            for _ in 0..nt {
                                work.push(DecodeWork::ReadTerm(next));
                            }
                        }
                        _ => return Err(CasError::InvalidEncoding),
                    }
                }

                DecodeWork::BuildPi(mult) => {
                    let codomain = Box::new(results.pop().ok_or(CasError::InvalidEncoding)?);
                    let domain = Box::new(results.pop().ok_or(CasError::InvalidEncoding)?);
                    results.push(Term::Pi {
                        mult,
                        domain,
                        codomain,
                    });
                }
                DecodeWork::BuildLam(mult) => {
                    let body = Box::new(results.pop().ok_or(CasError::InvalidEncoding)?);
                    let domain = Box::new(results.pop().ok_or(CasError::InvalidEncoding)?);
                    results.push(Term::Lam { mult, domain, body });
                }
                DecodeWork::BuildApp(mult) => {
                    let arg = Box::new(results.pop().ok_or(CasError::InvalidEncoding)?);
                    let func = Box::new(results.pop().ok_or(CasError::InvalidEncoding)?);
                    results.push(Term::App { mult, func, arg });
                }
                DecodeWork::BuildBoolElim => {
                    let scrutinee = Box::new(results.pop().ok_or(CasError::InvalidEncoding)?);
                    let on_true = Box::new(results.pop().ok_or(CasError::InvalidEncoding)?);
                    let on_false = Box::new(results.pop().ok_or(CasError::InvalidEncoding)?);
                    let motive = Box::new(results.pop().ok_or(CasError::InvalidEncoding)?);
                    results.push(Term::BoolElim {
                        motive,
                        on_false,
                        on_true,
                        scrutinee,
                    });
                }
                DecodeWork::BuildNatSucc => {
                    let pred = Box::new(results.pop().ok_or(CasError::InvalidEncoding)?);
                    results.push(Term::NatSucc(pred));
                }
                DecodeWork::BuildNatElim => {
                    let scrutinee = Box::new(results.pop().ok_or(CasError::InvalidEncoding)?);
                    let on_succ = Box::new(results.pop().ok_or(CasError::InvalidEncoding)?);
                    let on_zero = Box::new(results.pop().ok_or(CasError::InvalidEncoding)?);
                    let motive = Box::new(results.pop().ok_or(CasError::InvalidEncoding)?);
                    results.push(Term::NatElim {
                        motive,
                        on_zero,
                        on_succ,
                        scrutinee,
                    });
                }
                DecodeWork::BuildEqTy => {
                    let rhs = Box::new(results.pop().ok_or(CasError::InvalidEncoding)?);
                    let lhs = Box::new(results.pop().ok_or(CasError::InvalidEncoding)?);
                    let ty = Box::new(results.pop().ok_or(CasError::InvalidEncoding)?);
                    results.push(Term::EqTy { ty, lhs, rhs });
                }
                DecodeWork::BuildRefl => {
                    let term = Box::new(results.pop().ok_or(CasError::InvalidEncoding)?);
                    let ty = Box::new(results.pop().ok_or(CasError::InvalidEncoding)?);
                    results.push(Term::Refl { ty, term });
                }
                DecodeWork::BuildEqElim => {
                    let proof = Box::new(results.pop().ok_or(CasError::InvalidEncoding)?);
                    let rhs = Box::new(results.pop().ok_or(CasError::InvalidEncoding)?);
                    let lhs = Box::new(results.pop().ok_or(CasError::InvalidEncoding)?);
                    let on_refl = Box::new(results.pop().ok_or(CasError::InvalidEncoding)?);
                    let motive = Box::new(results.pop().ok_or(CasError::InvalidEncoding)?);
                    results.push(Term::EqElim {
                        motive,
                        on_refl,
                        lhs,
                        rhs,
                        proof,
                    });
                }
                DecodeWork::BuildSigma(mult) => {
                    let snd_ty = Box::new(results.pop().ok_or(CasError::InvalidEncoding)?);
                    let fst_ty = Box::new(results.pop().ok_or(CasError::InvalidEncoding)?);
                    results.push(Term::Sigma {
                        mult,
                        fst_ty,
                        snd_ty,
                    });
                }
                DecodeWork::BuildPair(mult) => {
                    let snd = Box::new(results.pop().ok_or(CasError::InvalidEncoding)?);
                    let fst = Box::new(results.pop().ok_or(CasError::InvalidEncoding)?);
                    let ty = Box::new(results.pop().ok_or(CasError::InvalidEncoding)?);
                    results.push(Term::Pair { mult, ty, fst, snd });
                }
                DecodeWork::BuildSigmaElim => {
                    let scrutinee = Box::new(results.pop().ok_or(CasError::InvalidEncoding)?);
                    let body = Box::new(results.pop().ok_or(CasError::InvalidEncoding)?);
                    let motive = Box::new(results.pop().ok_or(CasError::InvalidEncoding)?);
                    results.push(Term::SigmaElim {
                        motive,
                        body,
                        scrutinee,
                    });
                }
                DecodeWork::BuildUnitElim => {
                    let scrutinee = Box::new(results.pop().ok_or(CasError::InvalidEncoding)?);
                    let body = Box::new(results.pop().ok_or(CasError::InvalidEncoding)?);
                    let motive = Box::new(results.pop().ok_or(CasError::InvalidEncoding)?);
                    results.push(Term::UnitElim {
                        motive,
                        body,
                        scrutinee,
                    });
                }
                DecodeWork::BuildEmptyElim(mult) => {
                    let scrutinee = Box::new(results.pop().ok_or(CasError::InvalidEncoding)?);
                    let motive = Box::new(results.pop().ok_or(CasError::InvalidEncoding)?);
                    results.push(Term::EmptyElim {
                        mult,
                        motive,
                        scrutinee,
                    });
                }
                DecodeWork::BuildIndTy {
                    decl,
                    n_params,
                    n_indices,
                } => {
                    let mut indices = Vec::with_capacity(n_indices);
                    for _ in 0..n_indices {
                        indices.push(results.pop().ok_or(CasError::InvalidEncoding)?);
                    }
                    indices.reverse();
                    let mut params = Vec::with_capacity(n_params);
                    for _ in 0..n_params {
                        params.push(results.pop().ok_or(CasError::InvalidEncoding)?);
                    }
                    params.reverse();
                    results.push(Term::IndTy {
                        decl,
                        params,
                        indices,
                    });
                }
                DecodeWork::BuildCtor {
                    decl,
                    ctor_idx,
                    n_params,
                    mults,
                } => {
                    let mut raw_args = Vec::with_capacity(mults.len());
                    for _ in 0..mults.len() {
                        raw_args.push(results.pop().ok_or(CasError::InvalidEncoding)?);
                    }
                    raw_args.reverse();
                    let args = mults.into_iter().zip(raw_args).collect();
                    let mut params = Vec::with_capacity(n_params);
                    for _ in 0..n_params {
                        params.push(results.pop().ok_or(CasError::InvalidEncoding)?);
                    }
                    params.reverse();
                    results.push(Term::Ctor {
                        decl,
                        ctor_idx,
                        params,
                        args,
                    });
                }
                DecodeWork::BuildIndElim {
                    decl,
                    n_params,
                    n_branches,
                } => {
                    let scrutinee = Box::new(results.pop().ok_or(CasError::InvalidEncoding)?);
                    let mut branches = Vec::with_capacity(n_branches);
                    for _ in 0..n_branches {
                        branches.push(results.pop().ok_or(CasError::InvalidEncoding)?);
                    }
                    branches.reverse();
                    let motive = Box::new(results.pop().ok_or(CasError::InvalidEncoding)?);
                    let mut params = Vec::with_capacity(n_params);
                    for _ in 0..n_params {
                        params.push(results.pop().ok_or(CasError::InvalidEncoding)?);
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
                DecodeWork::BuildFix => {
                    let body = Box::new(results.pop().ok_or(CasError::InvalidEncoding)?);
                    let ty = Box::new(results.pop().ok_or(CasError::InvalidEncoding)?);
                    results.push(Term::Fix { ty, body });
                }
                DecodeWork::BuildPrimOp {
                    op,
                    n_type_args,
                    n_args,
                } => {
                    let mut args = Vec::with_capacity(n_args);
                    for _ in 0..n_args {
                        args.push(results.pop().ok_or(CasError::InvalidEncoding)?);
                    }
                    args.reverse();
                    let mut type_args = Vec::with_capacity(n_type_args);
                    for _ in 0..n_type_args {
                        type_args.push(results.pop().ok_or(CasError::InvalidEncoding)?);
                    }
                    type_args.reverse();
                    results.push(Term::PrimOp {
                        op,
                        type_args,
                        args,
                    });
                }
            }
        }
        results.pop().ok_or(CasError::InvalidEncoding)
    }
}

impl Term {
    /// Iteratively verifies that AST nesting depth does not exceed `MAX_TERM_DEPTH`.
    pub fn check_depth(&self) -> Result<u32, CasError> {
        let mut max_depth = 0u32;
        let mut stack: Vec<(&Term, u32)> = vec![(self, 0)];

        while let Some((t, d)) = stack.pop() {
            if d > MAX_TERM_DEPTH {
                return Err(CasError::InvalidEncoding);
            }
            if d > max_depth {
                max_depth = d;
            }
            let next = d + 1;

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
                    stack.push((codomain, next));
                    stack.push((domain, next));
                }
                Term::Lam { domain, body, .. } => {
                    stack.push((body, next));
                    stack.push((domain, next));
                }
                Term::App { func, arg, .. } => {
                    stack.push((arg, next));
                    stack.push((func, next));
                }
                Term::NatSucc(pred) => {
                    stack.push((pred, next));
                }
                Term::BoolElim {
                    motive,
                    on_false,
                    on_true,
                    scrutinee,
                } => {
                    stack.push((scrutinee, next));
                    stack.push((on_true, next));
                    stack.push((on_false, next));
                    stack.push((motive, next));
                }
                Term::NatElim {
                    motive,
                    on_zero,
                    on_succ,
                    scrutinee,
                } => {
                    stack.push((scrutinee, next));
                    stack.push((on_succ, next));
                    stack.push((on_zero, next));
                    stack.push((motive, next));
                }
                Term::EqTy { ty, lhs, rhs } => {
                    stack.push((rhs, next));
                    stack.push((lhs, next));
                    stack.push((ty, next));
                }
                Term::Refl { ty, term } => {
                    stack.push((term, next));
                    stack.push((ty, next));
                }
                Term::EqElim {
                    motive,
                    on_refl,
                    lhs,
                    rhs,
                    proof,
                } => {
                    stack.push((proof, next));
                    stack.push((rhs, next));
                    stack.push((lhs, next));
                    stack.push((on_refl, next));
                    stack.push((motive, next));
                }
                Term::Sigma { fst_ty, snd_ty, .. } => {
                    stack.push((snd_ty, next));
                    stack.push((fst_ty, next));
                }
                Term::Pair { ty, fst, snd, .. } => {
                    stack.push((snd, next));
                    stack.push((fst, next));
                    stack.push((ty, next));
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
                    stack.push((scrutinee, next));
                    stack.push((body, next));
                    stack.push((motive, next));
                }
                Term::EmptyElim {
                    motive, scrutinee, ..
                } => {
                    stack.push((scrutinee, next));
                    stack.push((motive, next));
                }
                Term::IndTy {
                    params, indices, ..
                } => {
                    for idx_t in indices.iter().rev() {
                        stack.push((idx_t, next));
                    }
                    for p in params.iter().rev() {
                        stack.push((p, next));
                    }
                }
                Term::Ctor { params, args, .. } => {
                    for (_, arg) in args.iter().rev() {
                        stack.push((arg, next));
                    }
                    for p in params.iter().rev() {
                        stack.push((p, next));
                    }
                }
                Term::IndElim {
                    params,
                    motive,
                    branches,
                    scrutinee,
                    ..
                } => {
                    stack.push((scrutinee, next));
                    for br in branches.iter().rev() {
                        stack.push((br, next));
                    }
                    stack.push((motive, next));
                    for p in params.iter().rev() {
                        stack.push((p, next));
                    }
                }
                Term::Fix { ty, body } => {
                    stack.push((body, next));
                    stack.push((ty, next));
                }
                Term::PrimOp {
                    type_args, args, ..
                } => {
                    for a in args.iter().rev() {
                        stack.push((a, next));
                    }
                    for t_arg in type_args.iter().rev() {
                        stack.push((t_arg, next));
                    }
                }
            }
        }

        Ok(max_depth)
    }

    pub fn to_checked_canonical_bytes(&self) -> Result<Vec<u8>, CasError> {
        self.check_depth()?;
        let mut out = Vec::new();
        encode_with_depth(self, 0, false, &mut out)?;
        Ok(out)
    }
}

impl CanonicalEncode for Term {
    fn try_encode_canonical(&self, out: &mut Vec<u8>) -> Result<(), CasError> {
        self.check_depth()?;
        encode_with_depth(self, 0, false, out)
    }

    fn decode_canonical(input: &[u8]) -> Result<Self, CasError> {
        let mut reader = Reader::new(input);
        let term = reader.decode_one()?;
        if reader.remaining() != 0 {
            return Err(CasError::InvalidEncoding);
        }
        Ok(term)
    }

    fn to_erased_cid_bytes(&self) -> Result<Vec<u8>, CasError> {
        self.check_depth()?;
        let mut out = Vec::new();
        encode_with_depth(self, 0, true, &mut out)?;
        Ok(out)
    }
}

impl Term {
    /// Decodes a `Term` inside an `InductiveBlock`, permitting `IndRef::Local` self-references.
    pub fn decode_canonical_in_block(input: &[u8]) -> Result<Self, CasError> {
        let mut reader = Reader::new_in_block(input);
        let term = reader.decode_one()?;
        if reader.remaining() != 0 {
            return Err(CasError::InvalidEncoding);
        }
        Ok(term)
    }

    /// Drops deep AST trees iteratively on the heap to avoid call-stack overflow.
    pub fn drop_iterative(self) {
        let mut stack: Vec<Term> = vec![self];
        while let Some(node) = stack.pop() {
            match node {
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
                Term::NatSucc(pred) => {
                    stack.push(*pred);
                }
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
                    for (_, arg) in args {
                        stack.push(arg);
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
                Term::Fix { ty, body } => {
                    stack.push(*ty);
                    stack.push(*body);
                }
                Term::PrimOp {
                    type_args, args, ..
                } => {
                    stack.extend(type_args);
                    stack.extend(args);
                }
            }
        }
    }
}
