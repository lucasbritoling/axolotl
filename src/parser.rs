use crate::ast::{
    AppArg, BinOp, Binder, BinderKind, Block, CalcExpr, CalcStep, CalcStepKind, ChoiceClause,
    ChoreoDecl, ChoreoExpr, ClassDecl, CtorDecl, DataDecl, DoBlock, DoBranchBody, DoExpr,
    DoMatchClause, DoStmt, Expr, ExprKind, ExternDecl, FieldAssign, FieldDecl, FnBody, FnClause,
    FnDecl, HashRef, Ident, ImportDecl, ImportTarget, InstanceDecl, InstanceItem, LetSep, Literal,
    MatchClause, MethodSig, ModuleDecl, MultSigil, MutualDecl, MutualItem, PatField, Pattern,
    PatternKind, PiArrow, PiDomain, PostfixOp, Program, ProofDecl, QualIdent, RecordDecl,
    RewriteItem, RoleDecl, TopDecl, TopDeclKind, TypeLevelArg, TypeParam, TypeParamKind, UnaryOp,
    Visibility,
};
use crate::lexer::{LexError, Lexer, Span, SpannedToken, Token};
use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError {
    pub message: String,
    pub span: Span,
}

impl ParseError {
    pub fn new(message: impl Into<String>, span: Span) -> Self {
        Self {
            message: message.into(),
            span,
        }
    }
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "syntax error at {}:{}: {}",
            self.span.line, self.span.col, self.message
        )
    }
}

impl std::error::Error for ParseError {}

impl From<LexError> for ParseError {
    fn from(err: LexError) -> Self {
        Self::new(err.message, err.span)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParamGroupKind {
    Explicit,
    Implicit,
    Instance,
}

enum ParsedParamGroup {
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

/// Recursive-descent parser with backtracking lookahead (`mark`/`reset`) for Pi/Sigma/tuple
/// disambiguation and Pratt operator-precedence parsing for binary expressions.
pub struct Parser {
    tokens: Vec<SpannedToken>,
    pos: usize,
}

impl Parser {
    pub fn new(tokens: Vec<SpannedToken>) -> Self {
        Self { tokens, pos: 0 }
    }

    pub fn from_lexer(mut lexer: Lexer<'_>) -> Result<Self, ParseError> {
        let tokens = lexer.tokenize()?;
        Ok(Self { tokens, pos: 0 })
    }

    pub fn from_source(src: &str) -> Result<Self, ParseError> {
        Self::from_lexer(Lexer::new(src))
    }

    fn mark(&self) -> usize {
        self.pos
    }

    fn reset(&mut self, mark: usize) {
        self.pos = mark;
    }

    fn peek_nth(&self, offset: usize) -> &SpannedToken {
        let idx = self.pos + offset;
        if idx < self.tokens.len() {
            &self.tokens[idx]
        } else {
            self.tokens
                .last()
                .expect("token stream always ends with Eof")
        }
    }

    fn peek(&self) -> &SpannedToken {
        self.peek_nth(0)
    }

    fn advance(&mut self) -> SpannedToken {
        let tok = self.peek().clone();
        if self.pos < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn expect(
        &mut self,
        expected: &str,
        pred: impl FnOnce(&Token) -> bool,
    ) -> Result<SpannedToken, ParseError> {
        let tok = self.peek().clone();
        if pred(&tok.token) {
            Ok(self.advance())
        } else {
            Err(ParseError::new(
                format!("expected {expected}, found {:?}", tok.token),
                tok.span,
            ))
        }
    }

    fn eat_sep(&mut self) {
        while matches!(self.peek().token, Token::Sep) {
            self.advance();
        }
    }

    fn span_between(start: Span, end: Span) -> Span {
        Span::new(start.start, end.end, start.line, start.col)
    }

    /// Parses a complete source file (`module` header, `import` list, and top-level declarations).
    pub fn parse_program(&mut self) -> Result<Program, ParseError> {
        let start = self.peek().span;
        self.eat_sep();

        let module = if matches!(self.peek().token, Token::Module) {
            Some(self.parse_module_decl()?)
        } else {
            None
        };
        self.eat_sep();

        let mut imports = Vec::new();
        while matches!(self.peek().token, Token::Import) {
            imports.push(self.parse_import_decl()?);
            self.eat_sep();
        }

        let mut decls = Vec::new();
        while !matches!(self.peek().token, Token::Eof) {
            decls.push(self.parse_top_decl()?);
            self.eat_sep();
        }

        let end_span = self.peek().span;
        Ok(Program {
            module,
            imports,
            decls,
            span: Self::span_between(start, end_span),
        })
    }

    fn parse_module_decl(&mut self) -> Result<ModuleDecl, ParseError> {
        let kw = self.expect("'module' keyword", |t| matches!(t, Token::Module))?;
        let name = self.parse_qual_ident()?;
        let end = self.peek().span;
        self.eat_sep();
        Ok(ModuleDecl {
            name,
            span: Self::span_between(kw.span, end),
        })
    }

    fn parse_import_decl(&mut self) -> Result<ImportDecl, ParseError> {
        let kw = self.expect("'import' keyword", |t| matches!(t, Token::Import))?;
        let target = match &self.peek().token {
            Token::HashRef(_) | Token::BuiltinHash(_) => ImportTarget::Hash(self.parse_hash_ref()?),
            _ => ImportTarget::QualIdent(self.parse_qual_ident()?),
        };

        let alias = if matches!(self.peek().token, Token::As) {
            self.advance();
            Some(self.parse_ident()?)
        } else {
            None
        };

        let only_items = if matches!(self.peek().token, Token::LParen) {
            self.advance();
            let list = self.parse_ident_list()?;
            self.expect("')'", |t| matches!(t, Token::RParen))?;
            Some(list)
        } else {
            None
        };

        let end = self.peek().span;
        self.eat_sep();
        Ok(ImportDecl {
            target,
            alias,
            only_items,
            span: Self::span_between(kw.span, end),
        })
    }

    fn parse_hash_ref(&mut self) -> Result<HashRef, ParseError> {
        let tok = self.advance();
        match tok.token {
            Token::HashRef(raw) => Ok(HashRef::Content {
                raw,
                span: tok.span,
            }),
            Token::BuiltinHash(name) => Ok(HashRef::Builtin {
                name,
                span: tok.span,
            }),
            other => Err(ParseError::new(
                format!("expected hash reference, found {other:?}"),
                tok.span,
            )),
        }
    }

    fn parse_ident(&mut self) -> Result<Ident, ParseError> {
        let tok = self.advance();
        match tok.token {
            Token::Ident(name) => Ok(Ident::new(name, tok.span)),
            other => Err(ParseError::new(
                format!("expected identifier, found {other:?}"),
                tok.span,
            )),
        }
    }

    fn parse_qual_ident(&mut self) -> Result<QualIdent, ParseError> {
        let first = self.parse_ident()?;
        let start = first.span;
        let mut parts = vec![first];
        let mut last_span = start;
        while matches!(self.peek().token, Token::Dot) {
            self.advance();
            let part = self.parse_ident()?;
            last_span = part.span;
            parts.push(part);
        }
        Ok(QualIdent {
            parts,
            span: Self::span_between(start, last_span),
        })
    }

    fn parse_ident_list(&mut self) -> Result<Vec<Ident>, ParseError> {
        let mut items = vec![self.parse_ident()?];
        while matches!(self.peek().token, Token::Comma) {
            self.advance();
            items.push(self.parse_ident()?);
        }
        Ok(items)
    }

    fn parse_mult_sigil(&mut self) -> Option<MultSigil> {
        match self.peek().token {
            Token::Tilde => {
                self.advance();
                Some(MultSigil::Tilde)
            }
            Token::Bang => {
                self.advance();
                Some(MultSigil::Bang)
            }
            _ => None,
        }
    }

    fn parse_top_decl(&mut self) -> Result<TopDecl, ParseError> {
        let start = self.peek().span;
        let visibility = match self.peek().token {
            Token::Pub => {
                self.advance();
                Some(Visibility::Pub)
            }
            Token::Private => {
                self.advance();
                Some(Visibility::Private)
            }
            _ => None,
        };

        let kind = match self.peek().token {
            Token::Data => TopDeclKind::Data(self.parse_data_decl()?),
            Token::NoEta | Token::Record => TopDeclKind::Record(self.parse_record_decl()?),
            Token::Mutual => TopDeclKind::Mutual(self.parse_mutual_decl()?),
            Token::Class => TopDeclKind::Class(self.parse_class_decl()?),
            Token::Instance => TopDeclKind::Instance(self.parse_instance_decl()?),
            Token::Role => TopDeclKind::Role(self.parse_role_decl()?),
            Token::Fn => TopDeclKind::Fn(self.parse_fn_decl()?),
            Token::Proof => TopDeclKind::Proof(self.parse_proof_decl()?),
            Token::Choreo => TopDeclKind::Choreo(self.parse_choreo_decl()?),
            Token::Extern => TopDeclKind::Extern(self.parse_extern_decl()?),
            _ => {
                let tok = self.peek().clone();
                return Err(ParseError::new(
                    format!("expected top-level declaration, found {:?}", tok.token),
                    tok.span,
                ));
            }
        };

        let end = self.peek().span;
        Ok(TopDecl {
            visibility,
            kind,
            span: Self::span_between(start, end),
        })
    }

    fn parse_block<T>(
        &mut self,
        elem_desc: &str,
        parse_item: impl Fn(&mut Self) -> Result<T, ParseError>,
    ) -> Result<Block<T>, ParseError> {
        if matches!(self.peek().token, Token::LBrace) {
            let open = self.advance();
            let mut items = Vec::new();
            while !matches!(self.peek().token, Token::RBrace | Token::Eof) {
                items.push(parse_item(self)?);
                if matches!(self.peek().token, Token::Semicolon) {
                    self.advance();
                } else {
                    break;
                }
            }
            let close = self.expect("closing '}' for block", |t| matches!(t, Token::RBrace))?;
            Ok(Block::Braced {
                items,
                span: Self::span_between(open.span, close.span),
            })
        } else {
            let indent = self.expect(&format!("INDENT for {elem_desc}"), |t| {
                matches!(t, Token::Indent)
            })?;
            let mut items = Vec::new();
            while !matches!(self.peek().token, Token::Dedent | Token::Eof) {
                items.push(parse_item(self)?);
                if matches!(self.peek().token, Token::Sep) {
                    self.eat_sep();
                } else {
                    break;
                }
            }
            let dedent = self.expect(&format!("closing DEDENT for {elem_desc}"), |t| {
                matches!(t, Token::Dedent)
            })?;
            Ok(Block::Indented {
                items,
                span: Self::span_between(indent.span, dedent.span),
            })
        }
    }

    fn parse_sigiled_ident_list(&mut self) -> Result<Vec<(Option<MultSigil>, Ident)>, ParseError> {
        let mut out = Vec::new();
        loop {
            let sigil = self.parse_mult_sigil();
            if !matches!(self.peek().token, Token::Ident(_)) {
                if out.is_empty() {
                    let tok = self.peek().clone();
                    return Err(ParseError::new(
                        format!("expected identifier in binder, found {:?}", tok.token),
                        tok.span,
                    ));
                }
                break;
            }
            let ident = self.parse_ident()?;
            out.push((sigil, ident));
        }
        Ok(out)
    }

    fn parse_param_group(
        &mut self,
        group_kind: ParamGroupKind,
    ) -> Result<ParsedParamGroup, ParseError> {
        match group_kind {
            ParamGroupKind::Explicit => {
                self.expect("'('", |t| matches!(t, Token::LParen))?;
                let binders = self.parse_sigiled_ident_list()?;
                self.expect("':'", |t| matches!(t, Token::Colon))?;
                let ty = Box::new(self.parse_expr()?);
                self.expect("')'", |t| matches!(t, Token::RParen))?;
                Ok(ParsedParamGroup::Explicit { binders, ty })
            }
            ParamGroupKind::Implicit => {
                self.expect("'{'", |t| matches!(t, Token::LBrace))?;
                let binders = self.parse_sigiled_ident_list()?;
                let ty = if matches!(self.peek().token, Token::Colon) {
                    self.advance();
                    Some(Box::new(self.parse_expr()?))
                } else {
                    None
                };
                self.expect("'}'", |t| matches!(t, Token::RBrace))?;
                Ok(ParsedParamGroup::Implicit { binders, ty })
            }
            ParamGroupKind::Instance => {
                self.expect("'{'", |t| matches!(t, Token::LBrace))?;
                self.expect("'{'", |t| matches!(t, Token::LBrace))?;

                let saved = self.mark();
                let maybe_sigil = self.parse_mult_sigil();
                let name = if let Token::Ident(_) = self.peek().token {
                    let ident = self.parse_ident()?;
                    if matches!(self.peek().token, Token::Colon) {
                        self.advance();
                        Some((maybe_sigil, ident))
                    } else {
                        self.reset(saved);
                        None
                    }
                } else {
                    self.reset(saved);
                    None
                };

                let ty = Box::new(self.parse_expr()?);
                self.expect("'}'", |t| matches!(t, Token::RBrace))?;
                self.expect("'}'", |t| matches!(t, Token::RBrace))?;
                Ok(ParsedParamGroup::Instance { name, ty })
            }
        }
    }

    fn try_parse_type_param(&mut self) -> Result<Option<TypeParam>, ParseError> {
        let start = self.peek().span;
        let group = match self.peek().token {
            Token::LParen => {
                let saved = self.mark();
                match self.parse_param_group(ParamGroupKind::Explicit) {
                    Ok(g) => g,
                    Err(_) => {
                        self.reset(saved);
                        return Ok(None);
                    }
                }
            }
            Token::LBrace => {
                let saved = self.mark();
                let parsed = if matches!(self.peek_nth(1).token, Token::LBrace) {
                    self.parse_param_group(ParamGroupKind::Instance)
                } else {
                    self.parse_param_group(ParamGroupKind::Implicit)
                };
                match parsed {
                    Ok(g) => g,
                    Err(_) => {
                        self.reset(saved);
                        return Ok(None);
                    }
                }
            }
            _ => return Ok(None),
        };

        let end = self.peek().span;
        let kind = match group {
            ParsedParamGroup::Explicit { binders, ty } => TypeParamKind::Explicit { binders, ty },
            ParsedParamGroup::Implicit { binders, ty } => TypeParamKind::Implicit { binders, ty },
            ParsedParamGroup::Instance { name, ty } => TypeParamKind::Instance { name, ty },
        };

        Ok(Some(TypeParam {
            kind,
            span: Self::span_between(start, end),
        }))
    }

    fn try_parse_binder(&mut self) -> Result<Option<Binder>, ParseError> {
        let start = self.peek().span;
        match self.peek().token {
            Token::LParen => {
                if matches!(self.peek_nth(1).token, Token::RParen) {
                    self.advance();
                    let rparen = self.advance();
                    return Ok(Some(Binder {
                        kind: BinderKind::Unit,
                        span: Self::span_between(start, rparen.span),
                    }));
                }
                let saved = self.mark();
                match self.parse_param_group(ParamGroupKind::Explicit) {
                    Ok(ParsedParamGroup::Explicit { binders, ty }) => {
                        let end = self.peek().span;
                        Ok(Some(Binder {
                            kind: BinderKind::Explicit { binders, ty },
                            span: Self::span_between(start, end),
                        }))
                    }
                    _ => {
                        self.reset(saved);
                        Ok(None)
                    }
                }
            }
            Token::LBrace => {
                let saved = self.mark();
                let parsed = if matches!(self.peek_nth(1).token, Token::LBrace) {
                    self.parse_param_group(ParamGroupKind::Instance)
                } else {
                    self.parse_param_group(ParamGroupKind::Implicit)
                };
                match parsed {
                    Ok(ParsedParamGroup::Implicit { binders, ty }) => {
                        let end = self.peek().span;
                        Ok(Some(Binder {
                            kind: BinderKind::Implicit { binders, ty },
                            span: Self::span_between(start, end),
                        }))
                    }
                    Ok(ParsedParamGroup::Instance { name, ty }) => {
                        let end = self.peek().span;
                        Ok(Some(Binder {
                            kind: BinderKind::Instance { name, ty },
                            span: Self::span_between(start, end),
                        }))
                    }
                    _ => {
                        self.reset(saved);
                        Ok(None)
                    }
                }
            }
            Token::Tilde | Token::Bang => {
                let saved = self.mark();
                let mult = self.parse_mult_sigil();
                if matches!(self.peek().token, Token::Ident(_)) {
                    let ident = self.parse_ident()?;
                    if matches!(
                        self.peek().token,
                        Token::Arrow | Token::BangArrow | Token::Star
                    ) {
                        self.reset(saved);
                        return Ok(None);
                    }
                    let end = ident.span;
                    Ok(Some(Binder {
                        kind: BinderKind::Named { mult, ident },
                        span: Self::span_between(start, end),
                    }))
                } else {
                    self.reset(saved);
                    Ok(None)
                }
            }
            Token::Ident(_) => {
                let saved = self.mark();
                let ident = self.parse_ident()?;
                if matches!(
                    self.peek().token,
                    Token::Colon
                        | Token::Eq
                        | Token::Where
                        | Token::Arrow
                        | Token::BangArrow
                        | Token::Star
                ) {
                    self.reset(saved);
                    return Ok(None);
                }
                let end = ident.span;
                Ok(Some(Binder {
                    kind: BinderKind::Named { mult: None, ident },
                    span: Self::span_between(start, end),
                }))
            }
            _ => Ok(None),
        }
    }

    fn parse_data_decl(&mut self) -> Result<DataDecl, ParseError> {
        let kw = self.expect("'data'", |t| matches!(t, Token::Data))?;
        let name = self.parse_ident()?;
        let mut params = Vec::new();
        while let Some(tp) = self.try_parse_type_param()? {
            params.push(tp);
        }
        let ty = if matches!(self.peek().token, Token::Colon) {
            self.advance();
            Some(self.parse_expr()?)
        } else {
            None
        };
        self.expect("'where'", |t| matches!(t, Token::Where))?;
        let ctors = self.parse_block("data constructors", Self::parse_ctor_decl)?;
        let end = ctors.span();
        Ok(DataDecl {
            name,
            params,
            ty,
            ctors,
            span: Self::span_between(kw.span, end),
        })
    }

    fn parse_ctor_decl(&mut self) -> Result<CtorDecl, ParseError> {
        let pipe = self.expect("'|'", |t| matches!(t, Token::Pipe))?;
        let name = self.parse_ident()?;
        self.expect("':'", |t| matches!(t, Token::Colon))?;
        let ty = self.parse_expr()?;
        let end = ty.span;
        Ok(CtorDecl {
            name,
            ty,
            span: Self::span_between(pipe.span, end),
        })
    }

    fn parse_record_decl(&mut self) -> Result<RecordDecl, ParseError> {
        let start = self.peek().span;
        let no_eta = if matches!(self.peek().token, Token::NoEta) {
            self.advance();
            true
        } else {
            false
        };
        self.expect("'record'", |t| matches!(t, Token::Record))?;
        let name = self.parse_ident()?;
        let mut params = Vec::new();
        while let Some(tp) = self.try_parse_type_param()? {
            params.push(tp);
        }
        let ty = if matches!(self.peek().token, Token::Colon) {
            self.advance();
            Some(self.parse_expr()?)
        } else {
            None
        };
        self.expect("'where'", |t| matches!(t, Token::Where))?;
        let fields = self.parse_block("record fields", Self::parse_field_decl)?;
        let end = fields.span();
        Ok(RecordDecl {
            no_eta,
            name,
            params,
            ty,
            fields,
            span: Self::span_between(start, end),
        })
    }

    fn parse_field_decl(&mut self) -> Result<FieldDecl, ParseError> {
        let start = self.peek().span;
        let mult = self.parse_mult_sigil();
        let name = self.parse_ident()?;
        self.expect("':'", |t| matches!(t, Token::Colon))?;
        let ty = self.parse_expr()?;
        let end = ty.span;
        Ok(FieldDecl {
            mult,
            name,
            ty,
            span: Self::span_between(start, end),
        })
    }

    fn parse_mutual_decl(&mut self) -> Result<MutualDecl, ParseError> {
        let kw = self.expect("'mutual'", |t| matches!(t, Token::Mutual))?;
        let items = self.parse_block("mutual items", Self::parse_mutual_item)?;
        let end = items.span();
        Ok(MutualDecl {
            items,
            span: Self::span_between(kw.span, end),
        })
    }

    fn parse_mutual_item(&mut self) -> Result<MutualItem, ParseError> {
        match self.peek().token {
            Token::Data => Ok(MutualItem::Data(self.parse_data_decl()?)),
            Token::NoEta | Token::Record => Ok(MutualItem::Record(self.parse_record_decl()?)),
            Token::Fn => Ok(MutualItem::Fn(self.parse_fn_decl()?)),
            _ => {
                let tok = self.peek().clone();
                Err(ParseError::new(
                    format!(
                        "expected mutual item (data, record, or fn), found {:?}",
                        tok.token
                    ),
                    tok.span,
                ))
            }
        }
    }

    fn parse_class_decl(&mut self) -> Result<ClassDecl, ParseError> {
        let kw = self.expect("'class'", |t| matches!(t, Token::Class))?;
        let name = self.parse_ident()?;
        let mut params = Vec::new();
        while let Some(tp) = self.try_parse_type_param()? {
            params.push(tp);
        }
        let methods = if matches!(self.peek().token, Token::Where) {
            self.advance();
            Some(self.parse_block("class methods", Self::parse_method_sig)?)
        } else {
            None
        };
        let end = methods.as_ref().map(|b| b.span()).unwrap_or(name.span);
        Ok(ClassDecl {
            name,
            params,
            methods,
            span: Self::span_between(kw.span, end),
        })
    }

    fn parse_method_sig(&mut self) -> Result<MethodSig, ParseError> {
        let name = self.parse_ident()?;
        let name_span = name.span;
        self.expect("':'", |t| matches!(t, Token::Colon))?;
        let ty = self.parse_expr()?;
        let end = ty.span;
        Ok(MethodSig {
            name,
            ty,
            span: Self::span_between(name_span, end),
        })
    }

    fn parse_instance_decl(&mut self) -> Result<InstanceDecl, ParseError> {
        let kw = self.expect("'instance'", |t| matches!(t, Token::Instance))?;
        let named = if let Token::Ident(_) = self.peek().token {
            if matches!(self.peek_nth(1).token, Token::Colon) {
                let id = self.parse_ident()?;
                self.advance();
                Some(id)
            } else {
                None
            }
        } else {
            None
        };

        let class_name = self.parse_qual_ident()?;
        let mut args = Vec::new();
        loop {
            self.eat_sep();
            if matches!(self.peek().token, Token::Where | Token::Eof) {
                break;
            }
            args.push(self.parse_atom_expr()?);
        }

        self.expect("'where'", |t| matches!(t, Token::Where))?;
        let items = self.parse_block("instance items", Self::parse_instance_item)?;
        let end = items.span();
        Ok(InstanceDecl {
            named,
            class_name,
            args,
            items,
            span: Self::span_between(kw.span, end),
        })
    }

    fn parse_instance_item(&mut self) -> Result<InstanceItem, ParseError> {
        let name = self.parse_ident()?;
        let name_span = name.span;
        if matches!(self.peek().token, Token::Do) {
            let body = self.parse_do_block()?;
            let end = body.span();
            return Ok(InstanceItem::DoBlock {
                name,
                body,
                span: Self::span_between(name_span, end),
            });
        }

        let mut patterns = Vec::new();
        while !matches!(
            self.peek().token,
            Token::Eq | Token::Sep | Token::Semicolon | Token::Dedent | Token::RBrace | Token::Eof
        ) {
            patterns.push(self.parse_pattern()?);
        }
        self.expect("'='", |t| matches!(t, Token::Eq))?;
        let rhs = self.parse_expr()?;
        let end = rhs.span;
        Ok(InstanceItem::Equation {
            name,
            patterns,
            rhs,
            span: Self::span_between(name_span, end),
        })
    }

    fn parse_role_decl(&mut self) -> Result<RoleDecl, ParseError> {
        let kw = self.expect("'role'", |t| matches!(t, Token::Role))?;
        let roles = self.parse_ident_list()?;
        let end = roles.last().map(|i| i.span).unwrap_or(kw.span);
        self.eat_sep();
        Ok(RoleDecl {
            roles,
            span: Self::span_between(kw.span, end),
        })
    }

    fn parse_extern_decl(&mut self) -> Result<ExternDecl, ParseError> {
        let kw = self.expect("'extern'", |t| matches!(t, Token::Extern))?;
        self.expect("'fn'", |t| matches!(t, Token::Fn))?;
        let name = self.parse_ident()?;
        let mut binders = Vec::new();
        while let Some(b) = self.try_parse_binder()? {
            binders.push(b);
        }
        self.expect("':'", |t| matches!(t, Token::Colon))?;
        let ty = self.parse_expr()?;
        self.expect("'='", |t| matches!(t, Token::Eq))?;
        let str_tok = self.expect("string literal for extern symbol", |t| {
            matches!(t, Token::StringLit(_))
        })?;
        let symbol = match str_tok.token {
            Token::StringLit(s) => s,
            _ => unreachable!(),
        };
        self.eat_sep();
        Ok(ExternDecl {
            name,
            binders,
            ty,
            symbol,
            span: Self::span_between(kw.span, str_tok.span),
        })
    }

    fn parse_rewrite_item(&mut self) -> Result<RewriteItem, ParseError> {
        let start = self.peek().span;
        let reverse = if matches!(self.peek().token, Token::LeftArrow) {
            self.advance();
            true
        } else {
            false
        };
        let expr = self.parse_expr()?;
        let end = expr.span;
        Ok(RewriteItem {
            reverse,
            expr,
            span: Self::span_between(start, end),
        })
    }

    fn parse_rewrite_list(&mut self) -> Result<Vec<RewriteItem>, ParseError> {
        let mut items = vec![self.parse_rewrite_item()?];
        while matches!(self.peek().token, Token::Comma) {
            self.advance();
            items.push(self.parse_rewrite_item()?);
        }
        Ok(items)
    }

    fn parse_fn_clause(&mut self) -> Result<FnClause, ParseError> {
        let pipe = self.expect("'|'", |t| matches!(t, Token::Pipe))?;
        let mut patterns = vec![self.parse_pattern()?];
        while matches!(self.peek().token, Token::Comma) {
            self.advance();
            patterns.push(self.parse_pattern()?);
        }
        let rewrites = if matches!(self.peek().token, Token::Rewrite) {
            self.advance();
            self.expect("'['", |t| matches!(t, Token::LBracket))?;
            let list = self.parse_rewrite_list()?;
            self.expect("']'", |t| matches!(t, Token::RBracket))?;
            list
        } else {
            Vec::new()
        };
        self.expect("'=>'", |t| matches!(t, Token::FatArrow))?;
        let body = self.parse_expr()?;
        let end = body.span;
        Ok(FnClause {
            patterns,
            rewrites,
            body,
            span: Self::span_between(pipe.span, end),
        })
    }

    fn parse_fn_body(&mut self) -> Result<FnBody, ParseError> {
        if matches!(self.peek().token, Token::Eq) {
            self.advance();
            let expr = self.parse_expr()?;
            self.eat_sep();
            Ok(FnBody::Expr(expr))
        } else {
            self.expect("'where' or '='", |t| matches!(t, Token::Where))?;
            let clauses = self.parse_block("function clauses", Self::parse_fn_clause)?;
            Ok(FnBody::Clauses(clauses))
        }
    }

    fn parse_fn_decl(&mut self) -> Result<FnDecl, ParseError> {
        let kw = self.expect("'fn'", |t| matches!(t, Token::Fn))?;
        let name = self.parse_ident()?;
        let mut binders = Vec::new();
        while let Some(b) = self.try_parse_binder()? {
            binders.push(b);
        }
        self.expect("':'", |t| matches!(t, Token::Colon))?;
        let ret_ty = self.parse_expr()?;
        let body = self.parse_fn_body()?;
        let end = match &body {
            FnBody::Expr(e) => e.span,
            FnBody::Clauses(b) => b.span(),
        };
        Ok(FnDecl {
            name,
            binders,
            ret_ty,
            body,
            span: Self::span_between(kw.span, end),
        })
    }

    fn parse_proof_decl(&mut self) -> Result<ProofDecl, ParseError> {
        let kw = self.expect("'proof'", |t| matches!(t, Token::Proof))?;
        let name = self.parse_ident()?;
        let mut binders = Vec::new();
        while let Some(b) = self.try_parse_binder()? {
            binders.push(b);
        }
        self.expect("':'", |t| matches!(t, Token::Colon))?;
        let ret_ty = self.parse_expr()?;
        let body = self.parse_fn_body()?;
        let end = match &body {
            FnBody::Expr(e) => e.span,
            FnBody::Clauses(b) => b.span(),
        };
        Ok(ProofDecl {
            name,
            binders,
            ret_ty,
            body,
            span: Self::span_between(kw.span, end),
        })
    }

    fn parse_choreo_decl(&mut self) -> Result<ChoreoDecl, ParseError> {
        let kw = self.expect("'choreo'", |t| matches!(t, Token::Choreo))?;
        let name = self.parse_ident()?;
        let mut binders = Vec::new();
        while let Some(b) = self.try_parse_binder()? {
            binders.push(b);
        }
        self.expect("':'", |t| matches!(t, Token::Colon))?;
        let ret_ty = self.parse_expr()?;
        self.expect("'='", |t| matches!(t, Token::Eq))?;
        let body = self.parse_do_expr()?;
        let end = body.span;
        self.eat_sep();
        Ok(ChoreoDecl {
            name,
            binders,
            ret_ty,
            body,
            span: Self::span_between(kw.span, end),
        })
    }

    /// Parses a surface expression (`!->`, dependent `Pi`, `Sigma`, `\`, `let`, `match`, `if`,
    /// `do`, `calc`, `rewrite`, `choreo`, or binary/application expressions).
    pub fn parse_expr(&mut self) -> Result<Expr, ParseError> {
        let start = self.peek().span;

        if matches!(self.peek().token, Token::BangArrow) {
            self.advance();
            let codomain = self.parse_expr()?;
            let end = codomain.span;
            return Ok(Expr {
                kind: ExprKind::BangArrowPrefix(Box::new(codomain)),
                span: Self::span_between(start, end),
            });
        }

        if let Some((domain, arrow)) = self.try_parse_pi_head()? {
            let codomain = self.parse_expr()?;
            let end = codomain.span;
            return Ok(Expr {
                kind: ExprKind::Pi {
                    domain,
                    arrow,
                    codomain: Box::new(codomain),
                },
                span: Self::span_between(start, end),
            });
        }

        if let Some(sigma_expr) = self.try_parse_sigma_expr()? {
            return Ok(sigma_expr);
        }

        match self.peek().token {
            Token::Backslash => self.parse_lam_expr(),
            Token::Let => self.parse_let_expr(),
            Token::Match => self.parse_match_expr(),
            Token::If => self.parse_if_expr(),
            Token::Do => {
                let d = self.parse_do_expr()?;
                let span = d.span;
                Ok(Expr {
                    kind: ExprKind::Do(d),
                    span,
                })
            }
            Token::Calc => {
                let c = self.parse_calc_expr()?;
                let span = c.span;
                Ok(Expr {
                    kind: ExprKind::Calc(Box::new(c)),

                    span,
                })
            }
            Token::Rewrite => self.parse_rewrite_expr(),
            Token::AtKw | Token::Choice | Token::Select => {
                let c = self.parse_choreo_expr()?;
                let span = match &c {
                    ChoreoExpr::At { span, .. }
                    | ChoreoExpr::Send { span, .. }
                    | ChoreoExpr::Select { span, .. }
                    | ChoreoExpr::Choice { span, .. } => *span,
                };
                Ok(Expr {
                    kind: ExprKind::Choreo(Box::new(c)),
                    span,
                })
            }
            Token::Ident(_) if matches!(self.peek_nth(1).token, Token::TildeGt) => {
                let c = self.parse_choreo_expr()?;
                let span = match &c {
                    ChoreoExpr::At { span, .. }
                    | ChoreoExpr::Send { span, .. }
                    | ChoreoExpr::Select { span, .. }
                    | ChoreoExpr::Choice { span, .. } => *span,
                };
                Ok(Expr {
                    kind: ExprKind::Choreo(Box::new(c)),
                    span,
                })
            }

            _ => self.parse_bin_expr(),
        }
    }

    fn try_parse_pi_head(&mut self) -> Result<Option<(PiDomain, PiArrow)>, ParseError> {
        let saved = self.mark();

        let domain = match self.peek().token {
            Token::LParen => {
                if matches!(self.peek_nth(1).token, Token::RParen) {
                    self.advance();
                    self.advance();
                    PiDomain::Unit
                } else {
                    match self.parse_param_group(ParamGroupKind::Explicit) {
                        Ok(ParsedParamGroup::Explicit { binders, ty }) => {
                            PiDomain::Explicit { binders, ty }
                        }
                        _ => {
                            self.reset(saved);
                            return Ok(None);
                        }
                    }
                }
            }
            Token::LBrace => {
                let parsed = if matches!(self.peek_nth(1).token, Token::LBrace) {
                    self.parse_param_group(ParamGroupKind::Instance)
                } else {
                    self.parse_param_group(ParamGroupKind::Implicit)
                };
                match parsed {
                    Ok(ParsedParamGroup::Implicit { binders, ty }) => {
                        PiDomain::Implicit { binders, ty }
                    }
                    Ok(ParsedParamGroup::Instance { name, ty }) => PiDomain::Instance { name, ty },
                    _ => {
                        self.reset(saved);
                        return Ok(None);
                    }
                }
            }
            _ => {
                let mult = self.parse_mult_sigil();
                if mult.is_some() {
                    if let Some(sigma) = self.try_parse_sigma_expr()? {
                        PiDomain::Sigma {
                            mult,
                            sigma: Box::new(sigma),
                        }
                    } else {
                        self.reset(saved);
                        return Ok(None);
                    }
                } else if let Ok(dom_expr) = self.parse_bin_expr() {
                    PiDomain::Explicit {
                        binders: vec![(None, Ident::new("_", dom_expr.span))],
                        ty: Box::new(dom_expr),
                    }
                } else {
                    self.reset(saved);
                    return Ok(None);
                }
            }
        };

        let arrow = match self.peek().token {
            Token::Arrow => {
                self.advance();
                PiArrow::Arrow
            }
            Token::BangArrow => {
                self.advance();
                PiArrow::BangArrow
            }
            _ => {
                self.reset(saved);
                return Ok(None);
            }
        };

        Ok(Some((domain, arrow)))
    }

    fn try_parse_sigma_expr(&mut self) -> Result<Option<Expr>, ParseError> {
        let saved = self.mark();
        let start = self.peek().span;

        let has_sigil_after_lparen = matches!(self.peek().token, Token::LParen)
            && matches!(self.peek_nth(1).token, Token::Tilde | Token::Bang)
            && matches!(self.peek_nth(2).token, Token::Ident(_))
            && matches!(self.peek_nth(3).token, Token::Colon);
        let has_plain_after_lparen = matches!(self.peek().token, Token::LParen)
            && matches!(self.peek_nth(1).token, Token::Ident(_))
            && matches!(self.peek_nth(2).token, Token::Colon);

        if has_sigil_after_lparen || has_plain_after_lparen {
            self.advance();
            let mult = self.parse_mult_sigil();
            let binder_ident = self.parse_ident()?;
            self.advance();
            let fst_ty = self.parse_expr()?;
            if matches!(self.peek().token, Token::RParen)
                && matches!(self.peek_nth(1).token, Token::Star)
            {
                self.advance();
                self.advance();
                let snd = self.parse_expr()?;
                let end = snd.span;
                return Ok(Some(Expr {
                    kind: ExprKind::Sigma {
                        mult,
                        binder: Some((binder_ident, Box::new(fst_ty.clone()))),
                        fst: Box::new(fst_ty),
                        snd: Box::new(snd),
                    },
                    span: Self::span_between(start, end),
                }));
            }
            self.reset(saved);
        }

        let Some(mult) = self.parse_mult_sigil() else {
            return Ok(None);
        };

        let lhs = match self.parse_bin_expr() {
            Ok(e) => e,
            Err(_) => {
                self.reset(saved);
                return Ok(None);
            }
        };

        if matches!(self.peek().token, Token::Star) {
            self.advance();
            if let Some(rhs_sigma) = self.try_parse_sigma_expr()? {
                let end = rhs_sigma.span;
                return Ok(Some(Expr {
                    kind: ExprKind::Sigma {
                        mult: Some(mult),
                        binder: None,
                        fst: Box::new(lhs),
                        snd: Box::new(rhs_sigma),
                    },
                    span: Self::span_between(start, end),
                }));
            }
            match self.parse_expr() {
                Ok(rhs) => {
                    let end = rhs.span;
                    return Ok(Some(Expr {
                        kind: ExprKind::Sigma {
                            mult: Some(mult),
                            binder: None,
                            fst: Box::new(lhs),
                            snd: Box::new(rhs),
                        },
                        span: Self::span_between(start, end),
                    }));
                }
                Err(_) => {
                    self.reset(saved);
                    return Ok(None);
                }
            }
        }

        self.reset(saved);
        Ok(None)
    }

    fn parse_lam_expr(&mut self) -> Result<Expr, ParseError> {
        let start = self.expect("'\\'", |t| matches!(t, Token::Backslash))?;
        let mut patterns = vec![self.parse_pattern()?];
        while !matches!(self.peek().token, Token::FatArrow | Token::Eof) {
            patterns.push(self.parse_pattern()?);
        }
        self.expect("'=>'", |t| matches!(t, Token::FatArrow))?;
        let body = self.parse_expr()?;
        let end = body.span;
        Ok(Expr {
            kind: ExprKind::Lam {
                patterns,
                body: Box::new(body),
            },
            span: Self::span_between(start.span, end),
        })
    }

    fn parse_let_expr(&mut self) -> Result<Expr, ParseError> {
        let start = self.expect("'let'", |t| matches!(t, Token::Let))?;
        let mult = self.parse_mult_sigil();
        let pattern = self.parse_pattern()?;
        let ty = if matches!(self.peek().token, Token::Colon) {
            self.advance();
            Some(Box::new(self.parse_expr()?))
        } else {
            None
        };
        self.expect("'='", |t| matches!(t, Token::Eq))?;
        let value = Box::new(self.parse_expr()?);
        let sep = if matches!(self.peek().token, Token::In) {
            self.advance();
            LetSep::In
        } else {
            self.expect("'in' or ';'", |t| matches!(t, Token::Semicolon))?;
            LetSep::Semi
        };
        let body = Box::new(self.parse_expr()?);
        let end = body.span;
        Ok(Expr {
            kind: ExprKind::Let {
                mult,
                pattern,
                ty,
                value,
                sep,
                body,
            },
            span: Self::span_between(start.span, end),
        })
    }

    fn parse_match_clause(&mut self) -> Result<MatchClause, ParseError> {
        let pipe = self.expect("'|'", |t| matches!(t, Token::Pipe))?;
        let pattern = self.parse_pattern()?;
        let rewrites = if matches!(self.peek().token, Token::Rewrite) {
            self.advance();
            self.expect("'['", |t| matches!(t, Token::LBracket))?;
            let list = self.parse_rewrite_list()?;
            self.expect("']'", |t| matches!(t, Token::RBracket))?;
            list
        } else {
            Vec::new()
        };
        self.expect("'=>'", |t| matches!(t, Token::FatArrow))?;
        let body = self.parse_expr()?;
        let end = body.span;
        Ok(MatchClause {
            pattern,
            rewrites,
            body,
            span: Self::span_between(pipe.span, end),
        })
    }

    fn parse_match_expr(&mut self) -> Result<Expr, ParseError> {
        let start = self.expect("'match'", |t| matches!(t, Token::Match))?;
        let scrutinee = Box::new(self.parse_expr()?);
        self.expect("'with'", |t| matches!(t, Token::With))?;
        let clauses = self.parse_block("match clauses", Self::parse_match_clause)?;
        let end = clauses.span();
        Ok(Expr {
            kind: ExprKind::Match { scrutinee, clauses },
            span: Self::span_between(start.span, end),
        })
    }

    fn parse_if_expr(&mut self) -> Result<Expr, ParseError> {
        let start = self.expect("'if'", |t| matches!(t, Token::If))?;
        let cond = Box::new(self.parse_expr()?);
        self.expect("'then'", |t| matches!(t, Token::Then))?;
        let then_branch = Box::new(self.parse_expr()?);
        self.expect("'else'", |t| matches!(t, Token::Else))?;
        let else_branch = Box::new(self.parse_expr()?);
        let end = else_branch.span;
        Ok(Expr {
            kind: ExprKind::If {
                cond,
                then_branch,
                else_branch,
            },
            span: Self::span_between(start.span, end),
        })
    }

    fn parse_rewrite_expr(&mut self) -> Result<Expr, ParseError> {
        let start = self.expect("'rewrite'", |t| matches!(t, Token::Rewrite))?;
        self.expect("'['", |t| matches!(t, Token::LBracket))?;
        let rewrites = self.parse_rewrite_list()?;
        self.expect("']'", |t| matches!(t, Token::RBracket))?;
        self.expect("'in'", |t| matches!(t, Token::In))?;
        let body = Box::new(self.parse_expr()?);
        let end = body.span;
        Ok(Expr {
            kind: ExprKind::Rewrite { rewrites, body },
            span: Self::span_between(start.span, end),
        })
    }

    fn parse_bin_expr(&mut self) -> Result<Expr, ParseError> {
        self.parse_pratt(0)
    }

    fn infix_bp(token: &Token) -> Option<(u8, u8, BinOp, bool)> {
        match token {
            Token::Or => Some((1, 2, BinOp::Or, false)),
            Token::And => Some((3, 4, BinOp::And, false)),
            Token::EqEqEq => Some((5, 6, BinOp::EqEqEq, true)),
            Token::EqEq => Some((5, 6, BinOp::EqEq, true)),
            Token::BangEq => Some((5, 6, BinOp::BangEq, true)),
            Token::Lt => Some((5, 6, BinOp::Lt, true)),
            Token::LtEq => Some((5, 6, BinOp::LtEq, true)),
            Token::Gt => Some((5, 6, BinOp::Gt, true)),
            Token::GtEq => Some((5, 6, BinOp::GtEq, true)),
            Token::Pipe => Some((7, 8, BinOp::BitOr, false)),
            Token::Caret => Some((9, 10, BinOp::BitXor, false)),
            Token::Amp => Some((11, 12, BinOp::BitAnd, false)),
            Token::Shl => Some((13, 14, BinOp::Shl, false)),
            Token::Shr => Some((13, 14, BinOp::Shr, false)),
            Token::Plus => Some((15, 16, BinOp::Add, false)),
            Token::Minus => Some((15, 16, BinOp::Sub, false)),
            Token::PlusPlus => Some((15, 16, BinOp::Concat, false)),
            Token::Star => Some((17, 18, BinOp::Mul, false)),
            Token::Slash => Some((17, 18, BinOp::Div, false)),
            Token::Percent => Some((17, 18, BinOp::Rem, false)),
            _ => None,
        }
    }

    fn parse_pratt(&mut self, min_bp: u8) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_unary_expr()?;

        loop {
            let Some((l_bp, r_bp, op, is_cmp)) = Self::infix_bp(&self.peek().token) else {
                break;
            };
            if l_bp < min_bp {
                break;
            }
            let op_tok = self.advance();
            let rhs = self.parse_pratt(r_bp)?;
            let span = Self::span_between(lhs.span, rhs.span);
            lhs = Expr {
                kind: ExprKind::Bin {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                span,
            };

            if is_cmp
                && Self::infix_bp(&self.peek().token)
                    .map(|x| x.3)
                    .unwrap_or(false)
            {
                let bad = self.peek().clone();
                return Err(ParseError::new(
                    format!(
                        "comparison operators cannot be chained at {:?}",
                        op_tok.token
                    ),
                    bad.span,
                ));
            }
        }

        Ok(lhs)
    }

    fn parse_unary_expr(&mut self) -> Result<Expr, ParseError> {
        let start = self.peek().span;
        match self.peek().token {
            Token::Not => {
                self.advance();
                let operand = Box::new(self.parse_unary_expr()?);
                let end = operand.span;
                Ok(Expr {
                    kind: ExprKind::Unary {
                        op: UnaryOp::Not,
                        operand,
                    },
                    span: Self::span_between(start, end),
                })
            }
            Token::Minus => {
                self.advance();
                let operand = Box::new(self.parse_unary_expr()?);
                let end = operand.span;
                Ok(Expr {
                    kind: ExprKind::Unary {
                        op: UnaryOp::Neg,
                        operand,
                    },
                    span: Self::span_between(start, end),
                })
            }
            _ => self.parse_at_expr(),
        }
    }

    fn parse_at_expr(&mut self) -> Result<Expr, ParseError> {
        let mut expr = self.parse_app_expr()?;
        if matches!(self.peek().token, Token::At) {
            self.advance();
            let role = self.parse_ident()?;
            let span = Self::span_between(expr.span, role.span);
            expr = Expr {
                kind: ExprKind::At {
                    expr: Box::new(expr),
                    role,
                },
                span,
            };
        }
        Ok(expr)
    }

    fn can_start_app_arg(&self) -> bool {
        if matches!(self.peek().token, Token::LBrace)
            && matches!(
                self.peek_nth(1).token,
                Token::LBrace | Token::EqEq | Token::EqEqEq
            )
        {
            return false;
        }
        matches!(
            self.peek().token,
            Token::Tilde
                | Token::Bang
                | Token::LBrace
                | Token::Ident(_)
                | Token::HashRef(_)
                | Token::BuiltinHash(_)
                | Token::Uint(_)
                | Token::Int(_)
                | Token::Float(_)
                | Token::StringLit(_)
                | Token::CharLit(_)
                | Token::BoolLit(_)
                | Token::WorldKw
                | Token::Refl
                | Token::Underscore
                | Token::TypeKw
                | Token::Question
                | Token::LParen
                | Token::LBracket
                | Token::LBraceBar
        )
    }

    fn parse_app_expr(&mut self) -> Result<Expr, ParseError> {
        let mut func = self.parse_postfix_expr()?;
        let mut args = Vec::new();

        while self.can_start_app_arg() {
            if matches!(self.peek().token, Token::LBrace)
                && !matches!(self.peek_nth(1).token, Token::LBrace)
            {
                let saved = self.mark();
                let open = self.advance();
                let mult = self.parse_mult_sigil();
                if let Token::Ident(_) = self.peek().token {
                    let name = self.parse_ident()?;
                    if matches!(self.peek().token, Token::Eq) {
                        self.advance();
                        let value = self.parse_expr()?;
                        let close = self.expect("'}'", |t| matches!(t, Token::RBrace))?;
                        args.push(AppArg::NamedImplicit {
                            mult,
                            name,
                            value,
                            span: Self::span_between(open.span, close.span),
                        });
                        continue;
                    }
                }
                self.reset(saved);

                let open = self.advance();
                let value = self.parse_expr()?;
                let close = self.expect("'}'", |t| matches!(t, Token::RBrace))?;
                args.push(AppArg::PositionalImplicit {
                    value,
                    span: Self::span_between(open.span, close.span),
                });
            } else {
                let sigil_span = if matches!(self.peek().token, Token::Tilde | Token::Bang) {
                    Some(self.peek().span)
                } else {
                    None
                };
                let _mult = self.parse_mult_sigil();
                let mut arg_expr = self.parse_postfix_expr()?;
                if let Some(s_span) = sigil_span {
                    arg_expr.span = Self::span_between(s_span, arg_expr.span);
                }
                args.push(AppArg::Positional(arg_expr));
            }
        }

        if args.is_empty() {
            Ok(func)
        } else {
            let end = match args.last().expect("args não vazio") {
                AppArg::NamedImplicit { span, .. } => *span,
                AppArg::PositionalImplicit { span, .. } => *span,
                AppArg::Positional(e) => e.span,
            };
            let span = Self::span_between(func.span, end);
            func = Expr {
                kind: ExprKind::App {
                    func: Box::new(func),
                    args,
                },
                span,
            };
            Ok(func)
        }
    }

    fn parse_postfix_expr(&mut self) -> Result<Expr, ParseError> {
        let mut expr = self.parse_atom_expr()?;
        let mut ops = Vec::new();

        loop {
            match self.peek().token {
                Token::Dot => {
                    self.advance();
                    let field = self.parse_ident()?;
                    ops.push(PostfixOp::Field(field));
                }
                Token::Question => {
                    self.advance();
                    ops.push(PostfixOp::Try);
                }
                _ => break,
            }
        }

        if ops.is_empty() {
            Ok(expr)
        } else {
            let end = match ops.last().expect("ops não vazio") {
                PostfixOp::Field(id) => id.span,
                PostfixOp::Try => self.peek().span,
            };
            let span = Self::span_between(expr.span, end);
            expr = Expr {
                kind: ExprKind::Postfix {
                    expr: Box::new(expr),
                    ops,
                },
                span,
            };
            Ok(expr)
        }
    }

    fn parse_field_assign(&mut self) -> Result<FieldAssign, ParseError> {
        let name = self.parse_ident()?;
        let name_span = name.span;
        self.expect("':='", |t| matches!(t, Token::ColonEq))?;
        let value = self.parse_expr()?;
        let end = value.span;
        Ok(FieldAssign {
            name,
            value,
            span: Self::span_between(name_span, end),
        })
    }

    fn parse_field_assign_list(&mut self) -> Result<Vec<FieldAssign>, ParseError> {
        if matches!(self.peek().token, Token::RBraceBar) {
            return Ok(Vec::new());
        }
        let mut list = vec![self.parse_field_assign()?];
        while matches!(self.peek().token, Token::Comma) {
            self.advance();
            if matches!(self.peek().token, Token::RBraceBar) {
                break;
            }
            list.push(self.parse_field_assign()?);
        }
        Ok(list)
    }

    fn parse_atom_expr(&mut self) -> Result<Expr, ParseError> {
        let tok = self.peek().clone();
        match tok.token {
            Token::HashRef(_) | Token::BuiltinHash(_) => {
                let h = self.parse_hash_ref()?;
                let span = match &h {
                    HashRef::Content { span, .. } | HashRef::Builtin { span, .. } => *span,
                };
                Ok(Expr {
                    kind: ExprKind::Hash(h),
                    span,
                })
            }
            Token::Uint(v) => {
                self.advance();
                Ok(Expr {
                    kind: ExprKind::Literal(Literal::Uint(v)),
                    span: tok.span,
                })
            }
            Token::Int(v) => {
                self.advance();
                Ok(Expr {
                    kind: ExprKind::Literal(Literal::Int(v)),
                    span: tok.span,
                })
            }
            Token::Float(v) => {
                self.advance();
                Ok(Expr {
                    kind: ExprKind::Literal(Literal::Float(v)),
                    span: tok.span,
                })
            }
            Token::StringLit(v) => {
                self.advance();
                Ok(Expr {
                    kind: ExprKind::Literal(Literal::String(v)),
                    span: tok.span,
                })
            }
            Token::CharLit(v) => {
                self.advance();
                Ok(Expr {
                    kind: ExprKind::Literal(Literal::Char(v)),
                    span: tok.span,
                })
            }
            Token::BoolLit(v) => {
                self.advance();
                Ok(Expr {
                    kind: ExprKind::Literal(Literal::Bool(v)),
                    span: tok.span,
                })
            }
            Token::WorldKw => {
                self.advance();
                Ok(Expr {
                    kind: ExprKind::World,
                    span: tok.span,
                })
            }
            Token::Refl => {
                self.advance();
                Ok(Expr {
                    kind: ExprKind::Refl,
                    span: tok.span,
                })
            }
            Token::Underscore => {
                self.advance();
                Ok(Expr {
                    kind: ExprKind::Wildcard,
                    span: tok.span,
                })
            }
            Token::TypeKw => {
                self.advance();
                let mut end = tok.span;
                let level = match self.peek().token {
                    Token::Uint(ref u) => {
                        let u_val = u.clone();
                        let t = self.advance();
                        end = t.span;
                        Some(TypeLevelArg::Uint(u_val))
                    }

                    Token::Ident(_) => {
                        let id = self.parse_ident()?;
                        end = id.span;
                        Some(TypeLevelArg::Ident(id))
                    }
                    _ => None,
                };
                Ok(Expr {
                    kind: ExprKind::Type { level },
                    span: Self::span_between(tok.span, end),
                })
            }
            Token::Question => {
                self.advance();
                let mut end = tok.span;
                let name = if let Token::Ident(_) = self.peek().token {
                    let id = self.parse_ident()?;
                    end = id.span;
                    Some(id)
                } else {
                    None
                };
                Ok(Expr {
                    kind: ExprKind::Hole { name },
                    span: Self::span_between(tok.span, end),
                })
            }
            Token::LParen => {
                self.advance();
                if matches!(self.peek().token, Token::RParen) {
                    let close = self.advance();
                    return Ok(Expr {
                        kind: ExprKind::Tuple(Vec::new()),
                        span: Self::span_between(tok.span, close.span),
                    });
                }
                let first = self.parse_expr()?;
                if matches!(self.peek().token, Token::Comma) {
                    let mut elems = vec![first];
                    while matches!(self.peek().token, Token::Comma) {
                        self.advance();
                        elems.push(self.parse_expr()?);
                    }
                    let close = self.expect("')'", |t| matches!(t, Token::RParen))?;
                    Ok(Expr {
                        kind: ExprKind::Tuple(elems),
                        span: Self::span_between(tok.span, close.span),
                    })
                } else {
                    let close = self.expect("')'", |t| matches!(t, Token::RParen))?;
                    Ok(Expr {
                        kind: first.kind,
                        span: Self::span_between(tok.span, close.span),
                    })
                }
            }
            Token::LBracket => {
                self.advance();
                if matches!(self.peek().token, Token::RBracket) {
                    let close = self.advance();
                    return Ok(Expr {
                        kind: ExprKind::List(Vec::new()),
                        span: Self::span_between(tok.span, close.span),
                    });
                }
                let mut elems = vec![self.parse_expr()?];
                while matches!(self.peek().token, Token::Comma) {
                    self.advance();
                    elems.push(self.parse_expr()?);
                }
                let close = self.expect("']'", |t| matches!(t, Token::RBracket))?;
                Ok(Expr {
                    kind: ExprKind::List(elems),
                    span: Self::span_between(tok.span, close.span),
                })
            }
            Token::LBraceBar => {
                self.advance();
                let saved = self.mark();
                if let Ok(target) = self.parse_expr() {
                    if matches!(self.peek().token, Token::With) {
                        self.advance();
                        let updates = self.parse_field_assign_list()?;
                        let close = self.expect("'|}'", |t| matches!(t, Token::RBraceBar))?;
                        return Ok(Expr {
                            kind: ExprKind::RecordUpdate {
                                target: Box::new(target),
                                updates,
                            },
                            span: Self::span_between(tok.span, close.span),
                        });
                    }
                }
                self.reset(saved);
                let fields = self.parse_field_assign_list()?;
                let close = self.expect("'|}'", |t| matches!(t, Token::RBraceBar))?;
                Ok(Expr {
                    kind: ExprKind::RecordLit {
                        type_name: None,
                        fields,
                    },
                    span: Self::span_between(tok.span, close.span),
                })
            }
            Token::Ident(_) => {
                let saved = self.mark();
                let qident = self.parse_qual_ident()?;
                if matches!(self.peek().token, Token::LBraceBar) {
                    self.advance();
                    let fields = self.parse_field_assign_list()?;
                    let close = self.expect("'|}'", |t| matches!(t, Token::RBraceBar))?;
                    Ok(Expr {
                        kind: ExprKind::RecordLit {
                            type_name: Some(qident),
                            fields,
                        },
                        span: Self::span_between(tok.span, close.span),
                    })
                } else {
                    self.reset(saved);
                    let qident = self.parse_qual_ident()?;
                    let qspan = qident.span;
                    Ok(Expr {
                        kind: ExprKind::QualIdent(qident),
                        span: qspan,
                    })
                }
            }
            _ => Err(ParseError::new(
                format!("expected atomic expression, found {:?}", tok.token),
                tok.span,
            )),
        }
    }

    fn parse_calc_step(&mut self) -> Result<CalcStep, ParseError> {
        let start = self.expect("'===' or '=='", |t| {
            matches!(t, Token::EqEqEq | Token::EqEq)
        })?;
        let target = self.parse_expr()?;
        self.expect("'by'", |t| matches!(t, Token::By))?;

        let kind = if matches!(self.peek().token, Token::Rewrite) {
            self.advance();
            self.expect("'['", |t| matches!(t, Token::LBracket))?;
            let rewrites = self.parse_rewrite_list()?;
            self.expect("']'", |t| matches!(t, Token::RBracket))?;
            let extra = if matches!(self.peek().token, Token::Semicolon) {
                self.advance();
                Some(Box::new(self.parse_expr()?))
            } else {
                None
            };
            CalcStepKind::Rewrite { rewrites, extra }
        } else if matches!(self.peek().token, Token::Refl) {
            self.advance();
            CalcStepKind::Refl
        } else {
            CalcStepKind::ByExpr(Box::new(self.parse_expr()?))
        };

        let end = self.peek().span;
        Ok(CalcStep {
            target,
            kind,
            span: Self::span_between(start.span, end),
        })
    }

    fn parse_calc_expr(&mut self) -> Result<CalcExpr, ParseError> {
        let kw = self.expect("'calc'", |t| matches!(t, Token::Calc))?;
        let start = self.parse_bin_expr()?;
        let steps = self.parse_block("calc steps", Self::parse_calc_step)?;
        let end = steps.span();
        Ok(CalcExpr {
            start,
            steps,
            span: Self::span_between(kw.span, end),
        })
    }

    fn parse_do_block(&mut self) -> Result<DoBlock, ParseError> {
        self.parse_block("do-block statements", Self::parse_do_stmt)
    }

    fn parse_do_expr(&mut self) -> Result<DoExpr, ParseError> {
        let kw = self.expect("'do'", |t| matches!(t, Token::Do))?;
        let block = self.parse_do_block()?;
        let end = block.span();
        Ok(DoExpr {
            block,
            span: Self::span_between(kw.span, end),
        })
    }

    fn parse_do_branch_body(&mut self) -> Result<DoBranchBody, ParseError> {
        if matches!(self.peek().token, Token::Indent | Token::LBrace) {
            Ok(DoBranchBody::Block(self.parse_do_block()?))
        } else {
            Ok(DoBranchBody::Stmt(Box::new(self.parse_do_stmt()?)))
        }
    }

    fn parse_do_match_clause(&mut self) -> Result<DoMatchClause, ParseError> {
        let pipe = self.expect("'|'", |t| matches!(t, Token::Pipe))?;
        let pattern = self.parse_pattern()?;
        self.expect("'=>'", |t| matches!(t, Token::FatArrow))?;
        let body = self.parse_do_branch_body()?;
        let end = match &body {
            DoBranchBody::Block(b) => b.span(),
            DoBranchBody::Stmt(s) => match s.as_ref() {
                DoStmt::Break { span } | DoStmt::Continue { span } => *span,
                DoStmt::LetMut { span, .. }
                | DoStmt::LetBind { span, .. }
                | DoStmt::LetVal { span, .. }
                | DoStmt::Assign { span, .. }
                | DoStmt::While { span, .. }
                | DoStmt::Loop { span, .. }
                | DoStmt::Return { span, .. }
                | DoStmt::If { span, .. }
                | DoStmt::Match { span, .. } => *span,
                DoStmt::Expr(e) => e.span,
            },
        };
        Ok(DoMatchClause {
            pattern,
            body,
            span: Self::span_between(pipe.span, end),
        })
    }

    fn parse_do_stmt(&mut self) -> Result<DoStmt, ParseError> {
        let start = self.peek().span;
        match self.peek().token {
            Token::Let => {
                self.advance();
                if matches!(self.peek().token, Token::Mut) {
                    self.advance();
                    let mult = self.parse_mult_sigil();
                    let name = self.parse_ident()?;
                    let ty = if matches!(self.peek().token, Token::Colon) {
                        self.advance();
                        Some(self.parse_expr()?)
                    } else {
                        None
                    };
                    self.expect("'='", |t| matches!(t, Token::Eq))?;
                    let value = self.parse_expr()?;
                    let end = value.span;
                    Ok(DoStmt::LetMut {
                        mult,
                        name,
                        ty,
                        value,
                        span: Self::span_between(start, end),
                    })
                } else {
                    let mult = self.parse_mult_sigil();
                    let pattern = self.parse_pattern()?;
                    let ty = if matches!(self.peek().token, Token::Colon) {
                        self.advance();
                        Some(self.parse_expr()?)
                    } else {
                        None
                    };
                    if matches!(self.peek().token, Token::LeftArrow) {
                        self.advance();
                        let value = self.parse_expr()?;
                        let end = value.span;
                        Ok(DoStmt::LetBind {
                            mult,
                            pattern,
                            ty,
                            value,
                            span: Self::span_between(start, end),
                        })
                    } else {
                        self.expect("'=' or '<-'", |t| matches!(t, Token::Eq))?;
                        let value = self.parse_expr()?;
                        let end = value.span;
                        Ok(DoStmt::LetVal {
                            mult,
                            pattern,
                            ty,
                            value,
                            span: Self::span_between(start, end),
                        })
                    }
                }
            }
            Token::While => {
                self.advance();
                let cond = self.parse_expr()?;
                self.expect("'do'", |t| matches!(t, Token::Do))?;
                let body = self.parse_do_block()?;
                let end = body.span();
                Ok(DoStmt::While {
                    cond,
                    body,
                    span: Self::span_between(start, end),
                })
            }
            Token::Loop => {
                self.advance();
                self.expect("'do'", |t| matches!(t, Token::Do))?;
                let body = self.parse_do_block()?;
                let end = body.span();
                Ok(DoStmt::Loop {
                    body,
                    span: Self::span_between(start, end),
                })
            }
            Token::Break => {
                self.advance();
                Ok(DoStmt::Break { span: start })
            }
            Token::Continue => {
                self.advance();
                Ok(DoStmt::Continue { span: start })
            }
            Token::Return => {
                self.advance();
                let value = self.parse_expr()?;
                let end = value.span;
                Ok(DoStmt::Return {
                    value,
                    span: Self::span_between(start, end),
                })
            }
            Token::If => {
                self.advance();
                let cond = self.parse_expr()?;
                self.expect("'then'", |t| matches!(t, Token::Then))?;
                let then_has_do = if matches!(self.peek().token, Token::Do) {
                    self.advance();
                    true
                } else {
                    false
                };
                let then_block = self.parse_do_block()?;
                let mut end = then_block.span();
                let else_branch = if matches!(self.peek().token, Token::Else) {
                    self.advance();
                    let else_has_do = if matches!(self.peek().token, Token::Do) {
                        self.advance();
                        true
                    } else {
                        false
                    };
                    let else_block = self.parse_do_block()?;
                    end = else_block.span();
                    Some((else_has_do, else_block))
                } else {
                    None
                };
                Ok(DoStmt::If {
                    cond,
                    then_has_do,
                    then_block,
                    else_branch,
                    span: Self::span_between(start, end),
                })
            }
            Token::Match => {
                self.advance();
                let scrutinee = self.parse_expr()?;
                self.expect("'with'", |t| matches!(t, Token::With))?;
                let clauses =
                    self.parse_block("do-block match clauses", Self::parse_do_match_clause)?;
                let end = clauses.span();
                Ok(DoStmt::Match {
                    scrutinee,
                    clauses,
                    span: Self::span_between(start, end),
                })
            }
            Token::Ident(_) if matches!(self.peek_nth(1).token, Token::ColonEq) => {
                let name = self.parse_ident()?;
                self.advance();
                let value = self.parse_expr()?;
                let end = value.span;
                Ok(DoStmt::Assign {
                    name,
                    value,
                    span: Self::span_between(start, end),
                })
            }
            _ => {
                let expr = self.parse_expr()?;
                Ok(DoStmt::Expr(expr))
            }
        }
    }

    fn parse_choice_clause(&mut self) -> Result<ChoiceClause, ParseError> {
        let pipe = self.expect("'|'", |t| matches!(t, Token::Pipe))?;
        let pattern = self.parse_pattern()?;
        self.expect("'=>'", |t| matches!(t, Token::FatArrow))?;
        let body = self.parse_do_branch_body()?;
        let end = match &body {
            DoBranchBody::Block(b) => b.span(),
            DoBranchBody::Stmt(s) => match s.as_ref() {
                DoStmt::Break { span } | DoStmt::Continue { span } => *span,
                DoStmt::LetMut { span, .. }
                | DoStmt::LetBind { span, .. }
                | DoStmt::LetVal { span, .. }
                | DoStmt::Assign { span, .. }
                | DoStmt::While { span, .. }
                | DoStmt::Loop { span, .. }
                | DoStmt::Return { span, .. }
                | DoStmt::If { span, .. }
                | DoStmt::Match { span, .. } => *span,
                DoStmt::Expr(e) => e.span,
            },
        };
        Ok(ChoiceClause {
            pattern,
            body,
            span: Self::span_between(pipe.span, end),
        })
    }

    fn parse_choreo_expr(&mut self) -> Result<ChoreoExpr, ParseError> {
        let start = self.peek().span;
        match self.peek().token {
            Token::AtKw => {
                self.advance();
                let role = self.parse_ident()?;
                self.expect("'do'", |t| matches!(t, Token::Do))?;
                let block = self.parse_do_block()?;
                let end = block.span();
                Ok(ChoreoExpr::At {
                    role,
                    block,
                    span: Self::span_between(start, end),
                })
            }
            Token::Choice => {
                self.advance();
                let role = self.parse_ident()?;
                self.expect("'on'", |t| matches!(t, Token::Ident(s) if s == "on"))?;

                let scrutinee = self.parse_expr()?;
                self.expect("'with'", |t| matches!(t, Token::With))?;
                let clauses = self.parse_block("choice clauses", Self::parse_choice_clause)?;
                let end = clauses.span();
                Ok(ChoreoExpr::Choice {
                    role,
                    scrutinee,
                    clauses,
                    span: Self::span_between(start, end),
                })
            }
            Token::Select => {
                self.advance();
                let from = self.parse_ident()?;
                self.expect("'~>'", |t| matches!(t, Token::TildeGt))?;
                self.expect("'['", |t| matches!(t, Token::LBracket))?;
                let targets = self.parse_ident_list()?;
                self.expect("']'", |t| matches!(t, Token::RBracket))?;
                let label = self.parse_postfix_expr()?;
                let end = label.span;
                Ok(ChoreoExpr::Select {
                    from,
                    targets,
                    label,
                    span: Self::span_between(start, end),
                })
            }
            Token::Ident(_) => {
                let from = self.parse_ident()?;
                self.expect("'~>'", |t| matches!(t, Token::TildeGt))?;
                let to = self.parse_ident()?;
                let payload = self.parse_postfix_expr()?;
                let end = payload.span;
                Ok(ChoreoExpr::Send {
                    from,
                    to,
                    payload,
                    span: Self::span_between(start, end),
                })
            }
            _ => Err(ParseError::new(
                format!(
                    "expected choreographic expression, found {:?}",
                    self.peek().token
                ),
                start,
            )),
        }
    }

    fn can_start_pattern(&self) -> bool {
        matches!(
            self.peek().token,
            Token::Impossible
                | Token::Refl
                | Token::Underscore
                | Token::Dot
                | Token::LBrace
                | Token::Tilde
                | Token::Bang
                | Token::Ident(_)
                | Token::LParen
                | Token::LBracket
                | Token::Uint(_)
                | Token::Int(_)
                | Token::Float(_)
                | Token::StringLit(_)
                | Token::CharLit(_)
                | Token::BoolLit(_)
        )
    }

    /// Parses a clause/match pattern (`impossible`, `refl`, `_`, `.forced`, `{implicit}`,
    /// `~`/`!` sigiled binders, constructors, records, tuples, lists, and literals).
    pub fn parse_pattern(&mut self) -> Result<Pattern, ParseError> {
        let tok = self.peek().clone();
        match tok.token {
            Token::Impossible => {
                self.advance();
                Ok(Pattern {
                    kind: PatternKind::Impossible,
                    span: tok.span,
                })
            }
            Token::Refl => {
                self.advance();
                Ok(Pattern {
                    kind: PatternKind::Refl,
                    span: tok.span,
                })
            }
            Token::Underscore => {
                self.advance();
                Ok(Pattern {
                    kind: PatternKind::Wildcard,
                    span: tok.span,
                })
            }
            Token::Dot => {
                self.advance();
                let atom = self.parse_atom_expr()?;
                let end = atom.span;
                Ok(Pattern {
                    kind: PatternKind::Forced(Box::new(atom)),
                    span: Self::span_between(tok.span, end),
                })
            }
            Token::LBrace => {
                self.advance();
                let mult = self.parse_mult_sigil();
                let name = self.parse_ident()?;
                let pattern = if matches!(self.peek().token, Token::Eq) {
                    self.advance();
                    Some(Box::new(self.parse_pattern()?))
                } else {
                    None
                };
                let close = self.expect("'}'", |t| matches!(t, Token::RBrace))?;
                Ok(Pattern {
                    kind: PatternKind::Implicit {
                        mult,
                        name,
                        pattern,
                    },
                    span: Self::span_between(tok.span, close.span),
                })
            }
            Token::Tilde | Token::Bang => {
                let mult = self.parse_mult_sigil();
                let name = self.parse_ident()?;
                let mut end = name.span;
                let as_pattern = if matches!(self.peek().token, Token::At) {
                    self.advance();
                    let pat = self.parse_pattern()?;
                    end = pat.span;
                    Some(Box::new(pat))
                } else {
                    None
                };
                Ok(Pattern {
                    kind: PatternKind::Binder {
                        mult,
                        name,
                        as_pattern,
                    },
                    span: Self::span_between(tok.span, end),
                })
            }
            Token::Ident(_) => {
                let saved = self.mark();
                let qident = self.parse_qual_ident()?;
                if matches!(self.peek().token, Token::LBraceBar) {
                    self.advance();
                    let mut fields = Vec::new();
                    while !matches!(self.peek().token, Token::RBraceBar | Token::Eof) {
                        let fname = self.parse_ident()?;
                        self.expect("':='", |t| matches!(t, Token::ColonEq))?;
                        let fpat = self.parse_pattern()?;
                        let fspan = Self::span_between(fname.span, fpat.span);
                        fields.push(PatField {
                            name: fname,
                            pattern: fpat,
                            span: fspan,
                        });
                        if matches!(self.peek().token, Token::Comma) {
                            self.advance();
                        } else {
                            break;
                        }
                    }
                    let close = self.expect("'|}'", |t| matches!(t, Token::RBraceBar))?;
                    return Ok(Pattern {
                        kind: PatternKind::Record {
                            type_name: qident,
                            fields,
                        },
                        span: Self::span_between(tok.span, close.span),
                    });
                }

                let mut args = Vec::new();
                while self.can_start_pattern() {
                    args.push(self.parse_pattern()?);
                }
                if !args.is_empty() {
                    let end = args.last().expect("args não vazio").span;
                    return Ok(Pattern {
                        kind: PatternKind::CtorApp { name: qident, args },
                        span: Self::span_between(tok.span, end),
                    });
                }

                if qident.parts.len() > 1 {
                    let qspan = qident.span;
                    return Ok(Pattern {
                        kind: PatternKind::CtorApp {
                            name: qident,
                            args: Vec::new(),
                        },
                        span: qspan,
                    });
                }

                self.reset(saved);
                let name = self.parse_ident()?;
                let mut end = name.span;
                let as_pattern = if matches!(self.peek().token, Token::At) {
                    self.advance();
                    let pat = self.parse_pattern()?;
                    end = pat.span;
                    Some(Box::new(pat))
                } else {
                    None
                };
                Ok(Pattern {
                    kind: PatternKind::Binder {
                        mult: None,
                        name,
                        as_pattern,
                    },
                    span: Self::span_between(tok.span, end),
                })
            }
            Token::LParen => {
                self.advance();
                if matches!(self.peek().token, Token::RParen) {
                    let close = self.advance();
                    return Ok(Pattern {
                        kind: PatternKind::Tuple(Vec::new()),
                        span: Self::span_between(tok.span, close.span),
                    });
                }
                let mut elems = vec![self.parse_pattern()?];
                while matches!(self.peek().token, Token::Comma) {
                    self.advance();
                    elems.push(self.parse_pattern()?);
                }
                let close = self.expect("')'", |t| matches!(t, Token::RParen))?;
                Ok(Pattern {
                    kind: PatternKind::Tuple(elems),
                    span: Self::span_between(tok.span, close.span),
                })
            }
            Token::LBracket => {
                self.advance();
                if matches!(self.peek().token, Token::RBracket) {
                    let close = self.advance();
                    return Ok(Pattern {
                        kind: PatternKind::List(Vec::new()),
                        span: Self::span_between(tok.span, close.span),
                    });
                }
                let mut elems = vec![self.parse_pattern()?];
                while matches!(self.peek().token, Token::Comma) {
                    self.advance();
                    elems.push(self.parse_pattern()?);
                }
                let close = self.expect("']'", |t| matches!(t, Token::RBracket))?;
                Ok(Pattern {
                    kind: PatternKind::List(elems),
                    span: Self::span_between(tok.span, close.span),
                })
            }
            Token::Uint(v) => {
                self.advance();
                Ok(Pattern {
                    kind: PatternKind::Literal(Literal::Uint(v)),
                    span: tok.span,
                })
            }
            Token::Int(v) => {
                self.advance();
                Ok(Pattern {
                    kind: PatternKind::Literal(Literal::Int(v)),
                    span: tok.span,
                })
            }
            Token::Float(v) => {
                self.advance();
                Ok(Pattern {
                    kind: PatternKind::Literal(Literal::Float(v)),
                    span: tok.span,
                })
            }
            Token::StringLit(v) => {
                self.advance();
                Ok(Pattern {
                    kind: PatternKind::Literal(Literal::String(v)),
                    span: tok.span,
                })
            }
            Token::CharLit(v) => {
                self.advance();
                Ok(Pattern {
                    kind: PatternKind::Literal(Literal::Char(v)),
                    span: tok.span,
                })
            }
            Token::BoolLit(v) => {
                self.advance();
                Ok(Pattern {
                    kind: PatternKind::Literal(Literal::Bool(v)),
                    span: tok.span,
                })
            }
            _ => Err(ParseError::new(
                format!("expected pattern, found {:?}", tok.token),
                tok.span,
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_data_and_fn_with_clauses() {
        let src = "\
module Data.VecProof

fn add_nat (m n : Nat) : Nat where
  | Zero, n => n
  | (Succ m), n => Succ (add_nat m n)
";
        let prog = Parser::from_source(src)
            .expect("lex/parse init")
            .parse_program()
            .expect("deve parsear programa");
        assert!(prog.module.is_some());
        assert_eq!(prog.decls.len(), 1);
        assert!(matches!(prog.decls[0].kind, TopDeclKind::Fn(_)));
    }

    #[test]
    fn test_parse_pi_and_tuple_disambiguation() {
        let pi_expr = Parser::from_source("(x : Nat) -> Nat -> Bool")
            .expect("lex/parse")
            .parse_expr()
            .expect("deve parsear tipo Pi");
        assert!(matches!(pi_expr.kind, ExprKind::Pi { .. }));

        let tup_expr = Parser::from_source("(1, 2)")
            .expect("lex/parse")
            .parse_expr()
            .expect("deve parsear tupla");
        assert!(matches!(tup_expr.kind, ExprKind::Tuple(_)));

        let mul_expr = Parser::from_source("Nat * Bool")
            .expect("lex/parse")
            .parse_expr()
            .expect("deve parsear produto binário");
        assert!(matches!(
            mul_expr.kind,
            ExprKind::Bin { op: BinOp::Mul, .. }
        ));
    }

    #[test]
    fn test_parse_non_chained_comparison_rejected() {
        let err = Parser::from_source("1 < 2 < 3")
            .expect("lex")
            .parse_expr()
            .expect_err("chained comparison must be rejected");
        assert!(err.message.contains("chained"));
    }

    #[test]
    fn test_parse_do_match_single_stmt_branch() {
        let src = "\
do
  match x with
    | True => return 1
    | False => return 0
";
        let expr = Parser::from_source(src)
            .expect("lex")
            .parse_expr()
            .expect("deve parsear do com match de instrução única");
        assert!(matches!(expr.kind, ExprKind::Do(_)));
    }

    #[test]
    fn test_parse_sigiled_app_arg_qual_nullary_ctor_and_instance_newline() {
        let app_expr = Parser::from_source("Result !Listener WorkerErr")
            .expect("lex")
            .parse_expr()
            .expect("deve parsear argumento com sigilo em aplicação");
        assert!(matches!(app_expr.kind, ExprKind::App { .. }));

        let pat = Parser::from_source("Option.None")
            .expect("lex")
            .parse_pattern()
            .expect("deve parsear construtor qualificado sem argumentos");
        assert!(matches!(
            pat.kind,
            PatternKind::CtorApp { ref args, .. } if args.is_empty()
        ));

        let inst_src = "\
instance EqNat : Eq Nat
where
  eq x y = True
";
        let prog = Parser::from_source(inst_src)
            .expect("lex")
            .parse_program()
            .expect("deve parsear instance com quebra antes de where");
        assert!(matches!(prog.decls[0].kind, TopDeclKind::Instance(_)));
    }
}
