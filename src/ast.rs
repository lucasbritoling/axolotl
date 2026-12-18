use crate::lexer::Span;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Ident {
    pub name: String,
    pub span: Span,
}

impl Ident {
    pub fn new(name: impl Into<String>, span: Span) -> Self {
        Self {
            name: name.into(),
            span,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct QualIdent {
    pub parts: Vec<Ident>,
    pub span: Span,
}

/// Content-addressed hash literal (`#BASE32HEX[.UINT][#UINT]`) or built-in primitive hash (`##Ident`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum HashRef {
    Content { raw: String, span: Span },
    Builtin { name: String, span: Span },
}

/// Surface multiplicity annotation sigils (`~` for erased `0`, `!` for linear `1`).
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum MultSigil {
    /// `~` -> `Multiplicity::Zero`
    Tilde,
    /// `!` -> `Multiplicity::One`
    Bang,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum Visibility {
    Pub,
    Private,
}

/// Hybrid layout block supporting either offside-rule indentation or explicit braces `{ ... }`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Block<T> {
    Indented { items: Vec<T>, span: Span },
    Braced { items: Vec<T>, span: Span },
}

impl<T> Block<T> {
    pub fn items(&self) -> &[T] {
        match self {
            Block::Indented { items, .. } | Block::Braced { items, .. } => items,
        }
    }

    pub fn span(&self) -> Span {
        match self {
            Block::Indented { span, .. } | Block::Braced { span, .. } => *span,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Program {
    pub module: Option<ModuleDecl>,
    pub imports: Vec<ImportDecl>,
    pub decls: Vec<TopDecl>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModuleDecl {
    pub name: QualIdent,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImportTarget {
    QualIdent(QualIdent),
    Hash(HashRef),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportDecl {
    pub target: ImportTarget,
    pub alias: Option<Ident>,
    pub only_items: Option<Vec<Ident>>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TopDecl {
    pub visibility: Option<Visibility>,
    pub kind: TopDeclKind,
    pub span: Span,
}

/// Top-level module declarations covering GADTs, records, typeclasses, proofs, choreographies, and FFI.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TopDeclKind {
    Data(DataDecl),
    Record(RecordDecl),
    Mutual(MutualDecl),
    Class(ClassDecl),
    Instance(InstanceDecl),
    Role(RoleDecl),
    Fn(FnDecl),
    Proof(ProofDecl),
    Choreo(ChoreoDecl),
    Extern(ExternDecl),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TypeParam {
    pub kind: TypeParamKind,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TypeParamKind {
    Explicit {
        binders: Vec<(Option<MultSigil>, Ident)>,
        ty: Box<Expr>,
    },

    Implicit {
        binders: Vec<(Option<MultSigil>, Ident)>,
        ty: Option<Box<Expr>>,
    },

    Instance {
        name: Option<(Option<MultSigil>, Ident)>,
        ty: Box<Expr>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CtorDecl {
    pub name: Ident,
    pub ty: Expr,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DataDecl {
    pub name: Ident,
    pub params: Vec<TypeParam>,
    pub ty: Option<Expr>,
    pub ctors: Block<CtorDecl>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FieldDecl {
    pub mult: Option<MultSigil>,
    pub name: Ident,
    pub ty: Expr,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordDecl {
    pub no_eta: bool,
    pub name: Ident,
    pub params: Vec<TypeParam>,
    pub ty: Option<Expr>,
    pub fields: Block<FieldDecl>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MutualItem {
    Data(DataDecl),
    Record(RecordDecl),
    Fn(FnDecl),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MutualDecl {
    pub items: Block<MutualItem>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MethodSig {
    pub name: Ident,
    pub ty: Expr,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClassDecl {
    pub name: Ident,
    pub params: Vec<TypeParam>,
    pub methods: Option<Block<MethodSig>>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InstanceItem {
    Equation {
        name: Ident,
        patterns: Vec<Pattern>,
        rhs: Expr,
        span: Span,
    },
    DoBlock {
        name: Ident,
        body: DoBlock,
        span: Span,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstanceDecl {
    pub named: Option<Ident>,
    pub class_name: QualIdent,
    pub args: Vec<Expr>,
    pub items: Block<InstanceItem>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoleDecl {
    pub roles: Vec<Ident>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Binder {
    pub kind: BinderKind,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BinderKind {
    Unit,
    Explicit {
        binders: Vec<(Option<MultSigil>, Ident)>,
        ty: Box<Expr>,
    },
    Implicit {
        binders: Vec<(Option<MultSigil>, Ident)>,
        ty: Option<Box<Expr>>,
    },
    Instance {
        name: Option<(Option<MultSigil>, Ident)>,
        ty: Box<Expr>,
    },
    Named {
        mult: Option<MultSigil>,
        ident: Ident,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternDecl {
    pub name: Ident,
    pub binders: Vec<Binder>,
    pub ty: Expr,
    pub symbol: String,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RewriteItem {
    pub reverse: bool,
    pub expr: Expr,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FnClause {
    pub patterns: Vec<Pattern>,
    pub rewrites: Vec<RewriteItem>,
    pub body: Expr,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FnBody {
    Expr(Expr),
    Clauses(Block<FnClause>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FnDecl {
    pub name: Ident,
    pub binders: Vec<Binder>,
    pub ret_ty: Expr,
    pub body: FnBody,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProofDecl {
    pub name: Ident,
    pub binders: Vec<Binder>,
    pub ret_ty: Expr,
    pub body: FnBody,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChoreoDecl {
    pub name: Ident,
    pub binders: Vec<Binder>,
    pub ret_ty: Expr,
    pub body: DoExpr,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Expr {
    pub kind: ExprKind,
    pub span: Span,
}

/// Function arrow distinguishing pure dependent functions (`->`) from `%World`-effectful arrows (`!->`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PiArrow {
    Arrow,
    BangArrow,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PiDomain {
    Unit,
    Explicit {
        binders: Vec<(Option<MultSigil>, Ident)>,
        ty: Box<Expr>,
    },
    Implicit {
        binders: Vec<(Option<MultSigil>, Ident)>,
        ty: Option<Box<Expr>>,
    },
    Instance {
        name: Option<(Option<MultSigil>, Ident)>,
        ty: Box<Expr>,
    },
    Sigma {
        mult: Option<MultSigil>,
        sigma: Box<Expr>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LetSep {
    In,
    Semi,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatchClause {
    pub pattern: Pattern,
    pub rewrites: Vec<RewriteItem>,
    pub body: Expr,
    pub span: Span,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum BinOp {
    Or,
    And,
    EqEqEq,
    EqEq,
    BangEq,
    Lt,
    LtEq,
    Gt,
    GtEq,
    BitOr,
    BitXor,
    BitAnd,
    Shl,
    Shr,
    Add,
    Sub,
    Concat,
    Mul,
    Div,
    Rem,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum UnaryOp {
    Not,
    Neg,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AppArg {
    NamedImplicit {
        mult: Option<MultSigil>,
        name: Ident,
        value: Expr,
        span: Span,
    },
    PositionalImplicit {
        value: Expr,
        span: Span,
    },
    Positional(Expr),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PostfixOp {
    Field(Ident),
    Try,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FieldAssign {
    pub name: Ident,
    pub value: Expr,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Literal {
    Uint(String),
    Int(String),
    Float(String),
    String(String),
    Char(char),
    Bool(bool),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExprKind {
    Pi {
        domain: PiDomain,
        arrow: PiArrow,
        codomain: Box<Expr>,
    },

    BangArrowPrefix(Box<Expr>),
    Sigma {
        mult: Option<MultSigil>,
        binder: Option<(Ident, Box<Expr>)>,
        fst: Box<Expr>,
        snd: Box<Expr>,
    },
    Lam {
        patterns: Vec<Pattern>,
        body: Box<Expr>,
    },
    Let {
        mult: Option<MultSigil>,
        pattern: Pattern,
        ty: Option<Box<Expr>>,
        value: Box<Expr>,
        sep: LetSep,
        body: Box<Expr>,
    },
    Match {
        scrutinee: Box<Expr>,
        clauses: Block<MatchClause>,
    },
    If {
        cond: Box<Expr>,
        then_branch: Box<Expr>,
        else_branch: Box<Expr>,
    },
    Do(DoExpr),
    Calc(Box<CalcExpr>),
    Rewrite {
        rewrites: Vec<RewriteItem>,
        body: Box<Expr>,
    },
    Choreo(Box<ChoreoExpr>),

    Bin {
        op: BinOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    Unary {
        op: UnaryOp,
        operand: Box<Expr>,
    },
    At {
        expr: Box<Expr>,
        role: Ident,
    },
    App {
        func: Box<Expr>,
        args: Vec<AppArg>,
    },
    Postfix {
        expr: Box<Expr>,
        ops: Vec<PostfixOp>,
    },
    QualIdent(QualIdent),
    Hash(HashRef),
    Literal(Literal),
    World,
    Refl,
    Wildcard,
    Type {
        level: Option<TypeLevelArg>,
    },
    Hole {
        name: Option<Ident>,
    },
    Tuple(Vec<Expr>),
    List(Vec<Expr>),
    RecordUpdate {
        target: Box<Expr>,
        updates: Vec<FieldAssign>,
    },
    RecordLit {
        type_name: Option<QualIdent>,
        fields: Vec<FieldAssign>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TypeLevelArg {
    Uint(String),
    Ident(Ident),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CalcStepKind {
    Rewrite {
        rewrites: Vec<RewriteItem>,
        extra: Option<Box<Expr>>,
    },
    Refl,
    ByExpr(Box<Expr>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CalcStep {
    pub target: Expr,
    pub kind: CalcStepKind,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CalcExpr {
    pub start: Expr,
    pub steps: Block<CalcStep>,
    pub span: Span,
}

pub type DoBlock = Block<DoStmt>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DoExpr {
    pub block: DoBlock,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DoBranchBody {
    Block(DoBlock),
    Stmt(Box<DoStmt>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DoMatchClause {
    pub pattern: Pattern,
    pub body: DoBranchBody,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DoStmt {
    LetMut {
        mult: Option<MultSigil>,
        name: Ident,
        ty: Option<Expr>,
        value: Expr,
        span: Span,
    },
    LetBind {
        mult: Option<MultSigil>,
        pattern: Pattern,
        ty: Option<Expr>,
        value: Expr,
        span: Span,
    },
    LetVal {
        mult: Option<MultSigil>,
        pattern: Pattern,
        ty: Option<Expr>,
        value: Expr,
        span: Span,
    },
    Assign {
        name: Ident,
        value: Expr,
        span: Span,
    },
    While {
        cond: Expr,
        body: DoBlock,
        span: Span,
    },
    Loop {
        body: DoBlock,
        span: Span,
    },
    Break {
        span: Span,
    },
    Continue {
        span: Span,
    },
    Return {
        value: Expr,
        span: Span,
    },
    If {
        cond: Expr,
        then_has_do: bool,
        then_block: DoBlock,
        else_branch: Option<(bool, DoBlock)>,
        span: Span,
    },
    Match {
        scrutinee: Expr,
        clauses: Block<DoMatchClause>,
        span: Span,
    },
    Expr(Expr),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChoiceClause {
    pub pattern: Pattern,
    pub body: DoBranchBody,
    pub span: Span,
}

/// Multiparty session-typed choreographic expressions (`at Role do ...`, `A ~> B msg`, `choice`, `select`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChoreoExpr {
    At {
        role: Ident,
        block: DoBlock,
        span: Span,
    },
    Send {
        from: Ident,
        to: Ident,
        payload: Expr,
        span: Span,
    },
    Choice {
        role: Ident,
        scrutinee: Expr,
        clauses: Block<ChoiceClause>,
        span: Span,
    },
    Select {
        from: Ident,
        targets: Vec<Ident>,
        label: Expr,
        span: Span,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PatField {
    pub name: Ident,
    pub pattern: Pattern,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pattern {
    pub kind: PatternKind,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PatternKind {
    Impossible,
    Refl,
    Wildcard,
    Forced(Box<Expr>),
    Implicit {
        mult: Option<MultSigil>,
        name: Ident,
        pattern: Option<Box<Pattern>>,
    },
    Binder {
        mult: Option<MultSigil>,
        name: Ident,
        as_pattern: Option<Box<Pattern>>,
    },
    CtorApp {
        name: QualIdent,
        args: Vec<Pattern>,
    },
    Tuple(Vec<Pattern>),
    List(Vec<Pattern>),
    Record {
        type_name: QualIdent,
        fields: Vec<PatField>,
    },
    Literal(Literal),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum LevelExpr {
    Zero,
    Succ(Box<LevelExpr>),
    Max(Box<LevelExpr>, Box<LevelExpr>),
    IMax(Box<LevelExpr>, Box<LevelExpr>),
    Param(u32),
}

#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum PrimKind {
    U8,
    I32,
    I64,
    U64,
    F64,
    StringDyn,
    Bytes,
    MutArray,
    Array,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum PrimVal {
    U8(u8),
    I32(i32),
    I64(i64),
    U64(u64),
    F64Bits(u64),
    StringDyn(String),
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternCallSpec<T> {
    pub cap: Box<T>,
    pub abi_module: String,
    pub symbol: String,
    pub args: Vec<T>,
    pub ret_ty: Box<T>,
}
