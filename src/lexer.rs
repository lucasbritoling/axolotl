use std::fmt;

/// Byte offset and 1-based `(line, col)` source location attached to every token and AST node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Span {
    pub start: usize,
    pub end: usize,
    pub line: usize,
    pub col: usize,
}

impl Span {
    pub fn new(start: usize, end: usize, line: usize, col: usize) -> Self {
        Self {
            start,
            end,
            line,
            col,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LexError {
    pub message: String,
    pub span: Span,
}

impl LexError {
    pub fn new(message: impl Into<String>, span: Span) -> Self {
        Self {
            message: message.into(),
            span,
        }
    }
}

impl fmt::Display for LexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "lex error at {}:{}: {}",
            self.span.line, self.span.col, self.message
        )
    }
}

impl std::error::Error for LexError {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Token {
    Module,
    Import,
    As,
    Pub,
    Private,
    Data,
    NoEta,
    Record,
    Mutual,
    Class,
    Instance,
    Role,
    Extern,
    Fn,
    Proof,
    Choreo,

    Where,
    Rewrite,
    In,
    Match,
    With,
    If,
    Then,
    Else,
    Do,
    Calc,
    By,
    Refl,
    Impossible,
    AtKw,
    Choice,
    Select,
    Let,
    Mut,
    While,
    Loop,
    Break,
    Continue,
    Return,
    TypeKw,
    WorldKw,

    Or,
    And,
    Not,

    Ident(String),
    HashRef(String),
    BuiltinHash(String),
    Uint(String),
    Int(String),
    Float(String),
    StringLit(String),
    CharLit(char),
    BoolLit(bool),

    LParen,
    RParen,
    LBracket,
    RBracket,
    LBrace,
    RBrace,
    LBraceBar,
    RBraceBar,
    Comma,
    Semicolon,
    Colon,
    Dot,
    Pipe,
    At,
    Question,
    Backslash,
    Underscore,

    Tilde,
    Bang,
    Eq,
    EqEq,
    EqEqEq,
    BangEq,
    Lt,
    LtEq,
    Gt,
    GtEq,
    Shl,
    Shr,
    Plus,
    Minus,
    PlusPlus,
    Star,
    Slash,
    Percent,
    Caret,
    Amp,
    Arrow,
    BangArrow,
    FatArrow,
    LeftArrow,
    TildeGt,
    ColonEq,

    /// Synthetic token emitted when entering an offside-rule indented block.
    Indent,
    /// Synthetic token emitted when closing one or more offside-rule indented blocks.
    Dedent,
    /// Synthetic statement/declaration separator emitted at matching indentation columns.
    Sep,
    Eof,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpannedToken {
    pub token: Token,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlockKind {
    Indented(usize),
    Braced,
}

/// Layout-sensitive lexer supporting both offside-rule indentation (`Indent`/`Dedent`/`Sep`)
/// and brace-delimited escape blocks (`{ ... }`), while suspending layout inside `(...)` and `[...]`.
pub struct Lexer<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    line: usize,
    col: usize,
    paren_depth: usize,
    bracket_depth: usize,
    brace_depth: usize,
    brace_bar_depth: usize,
    pending_block_keyword: bool,
    pending_newline_block_keyword: bool,
    at_line_start: bool,
    block_stack: Vec<BlockKind>,
    queue: Vec<SpannedToken>,
}

impl<'a> Lexer<'a> {
    pub fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
            line: 1,
            col: 1,
            paren_depth: 0,
            bracket_depth: 0,
            brace_depth: 0,
            brace_bar_depth: 0,
            pending_block_keyword: false,
            pending_newline_block_keyword: false,
            at_line_start: true,
            block_stack: Vec::new(),
            queue: Vec::new(),
        }
    }

    fn in_delimited_group(&self) -> bool {
        self.paren_depth > 0
            || self.bracket_depth > 0
            || self.brace_depth > 0
            || self.brace_bar_depth > 0
    }

    fn peek_byte(&self, offset: usize) -> Option<u8> {
        self.bytes.get(self.pos + offset).copied()
    }

    fn peek_char(&self) -> Option<char> {
        self.src[self.pos..].chars().next()
    }

    fn advance_char(&mut self) -> Option<char> {
        let ch = self.peek_char()?;
        self.pos += ch.len_utf8();
        if ch == '\n' {
            self.line += 1;
            self.col = 1;
        } else {
            self.col += 1;
        }
        Some(ch)
    }

    fn current_span(&self, start: usize, line: usize, col: usize) -> Span {
        Span::new(start, self.pos, line, col)
    }

    fn emit(&mut self, token: Token, span: Span) {
        self.queue.push(SpannedToken { token, span });
    }

    fn skip_horizontal_whitespace(&mut self) {
        while let Some(b) = self.peek_byte(0) {
            if b == b' ' || b == b'\t' || b == b'\r' {
                self.advance_char();
            } else {
                break;
            }
        }
    }

    fn skip_line_comment(&mut self) {
        while let Some(b) = self.peek_byte(0) {
            if b == b'\n' {
                break;
            }
            self.advance_char();
        }
    }

    fn measure_indent_and_skip_blank_lines(&mut self) -> Option<usize> {
        loop {
            let mut current_col = 1usize;
            while let Some(b) = self.peek_byte(0) {
                match b {
                    b' ' => {
                        current_col += 1;
                        self.advance_char();
                    }
                    b'\t' => {
                        current_col += 4;
                        self.advance_char();
                    }
                    b'\r' => {
                        self.advance_char();
                    }
                    _ => break,
                }
            }

            if self.peek_byte(0) == Some(b'-') && self.peek_byte(1) == Some(b'-') {
                self.skip_line_comment();
            }

            if self.peek_byte(0) == Some(b'\n') {
                self.advance_char();
                continue;
            }

            if self.pos >= self.bytes.len() {
                return None;
            }

            return Some(current_col);
        }
    }

    fn close_indented_blocks_up_to(&mut self, target_col: usize, span: Span) {
        while let Some(&BlockKind::Indented(block_col)) = self.block_stack.last() {
            if target_col < block_col {
                self.block_stack.pop();
                self.emit(Token::Dedent, span);
            } else {
                break;
            }
        }
    }

    fn open_block_if_needed(&mut self, next_tok: &Token, span: Span) {
        if self.pending_newline_block_keyword {
            self.pending_newline_block_keyword = false;
            if matches!(next_tok, Token::LBrace) {
                self.pending_block_keyword = false;
                self.block_stack.push(BlockKind::Braced);
            }
            return;
        }

        if !self.pending_block_keyword {
            return;
        }
        self.pending_block_keyword = false;

        if matches!(next_tok, Token::LBrace) {
            self.block_stack.push(BlockKind::Braced);
        } else {
            let col = span.col;
            let should_open = match self.block_stack.last() {
                Some(BlockKind::Indented(prev_col)) => col > *prev_col,
                _ => true,
            };
            if should_open {
                self.block_stack.push(BlockKind::Indented(col));
                self.emit(Token::Indent, span);
            }
        }
    }

    fn handle_newline_layout(&mut self) -> Result<bool, LexError> {
        let nl_start = self.pos;
        let nl_line = self.line;
        let nl_col = self.col;
        self.advance_char();

        if self.in_delimited_group() {
            self.pending_newline_block_keyword = false;
            self.at_line_start = false;
            return Ok(false);
        }

        let Some(next_indent) = self.measure_indent_and_skip_blank_lines() else {
            self.pending_newline_block_keyword = false;
            return Ok(false);
        };

        let span = Span::new(nl_start, self.pos, nl_line, nl_col);

        if self.pending_newline_block_keyword {
            self.pending_newline_block_keyword = false;
            self.pending_block_keyword = false;
            let should_open = match self.block_stack.last() {
                Some(BlockKind::Indented(prev_col)) => next_indent > *prev_col,
                _ => true,
            };
            if should_open {
                self.block_stack.push(BlockKind::Indented(next_indent));
                self.emit(Token::Indent, span);
                self.at_line_start = false;
                return Ok(true);
            }
        }

        if self.pending_block_keyword {
            self.pending_block_keyword = false;
            let should_open = match self.block_stack.last() {
                Some(BlockKind::Indented(prev_col)) => next_indent > *prev_col,
                _ => true,
            };
            if should_open {
                self.block_stack.push(BlockKind::Indented(next_indent));
                self.emit(Token::Indent, span);
                self.at_line_start = false;
                return Ok(true);
            }
        }

        let mut emitted = false;
        while let Some(&BlockKind::Indented(block_col)) = self.block_stack.last() {
            if next_indent < block_col {
                self.block_stack.pop();
                self.emit(Token::Dedent, span);
                emitted = true;
            } else {
                break;
            }
        }

        if let Some(&BlockKind::Indented(block_col)) = self.block_stack.last() {
            if next_indent == block_col {
                self.emit(Token::Sep, span);
                emitted = true;
            }
        } else if next_indent == 1 {
            self.emit(Token::Sep, span);
            emitted = true;
        }

        self.at_line_start = false;
        Ok(emitted)
    }

    fn read_ident_or_keyword(&mut self, start: usize, line: usize, col: usize) -> SpannedToken {
        while let Some(ch) = self.peek_char() {
            if ch.is_ascii_alphanumeric() || ch == '_' || ch == '\'' {
                self.advance_char();
            } else {
                break;
            }
        }
        let lexeme = &self.src[start..self.pos];
        let span = self.current_span(start, line, col);
        let token = match lexeme {
            "module" => Token::Module,
            "import" => Token::Import,
            "as" => Token::As,
            "pub" => Token::Pub,
            "private" => Token::Private,
            "data" => Token::Data,
            "no_eta" => Token::NoEta,
            "record" => Token::Record,
            "mutual" => Token::Mutual,
            "class" => Token::Class,
            "instance" => Token::Instance,
            "role" => Token::Role,
            "extern" => Token::Extern,
            "fn" => Token::Fn,
            "proof" => Token::Proof,
            "choreo" => Token::Choreo,
            "where" => Token::Where,
            "rewrite" => Token::Rewrite,
            "in" => Token::In,
            "match" => Token::Match,
            "with" => Token::With,
            "if" => Token::If,
            "then" => Token::Then,
            "else" => Token::Else,
            "do" => Token::Do,
            "calc" => Token::Calc,
            "by" => Token::By,
            "refl" => Token::Refl,
            "impossible" => Token::Impossible,
            "at" => Token::AtKw,
            "choice" => Token::Choice,
            "select" => Token::Select,
            "let" => Token::Let,
            "mut" => Token::Mut,
            "while" => Token::While,
            "loop" => Token::Loop,
            "break" => Token::Break,
            "continue" => Token::Continue,
            "return" => Token::Return,
            "Type" => Token::TypeKw,
            "or" => Token::Or,
            "and" => Token::And,
            "not" => Token::Not,
            "True" => Token::BoolLit(true),
            "False" => Token::BoolLit(false),
            "_" => Token::Underscore,
            _ => Token::Ident(lexeme.to_string()),
        };

        if !self.in_delimited_group() {
            if matches!(
                token,
                Token::Where | Token::Do | Token::Mutual | Token::With
            ) {
                self.pending_block_keyword = true;
                self.pending_newline_block_keyword = false;
            } else if matches!(token, Token::Then | Token::Else) {
                self.pending_newline_block_keyword = true;
            }
        }

        SpannedToken { token, span }
    }

    fn read_number(&mut self, start: usize, line: usize, col: usize) -> SpannedToken {
        if self.peek_byte(0) == Some(b'0') {
            match self.peek_byte(1) {
                Some(b'x') | Some(b'X') => {
                    self.advance_char();
                    self.advance_char();
                    while let Some(b) = self.peek_byte(0) {
                        if b.is_ascii_hexdigit() || b == b'_' {
                            self.advance_char();
                        } else {
                            break;
                        }
                    }
                    let raw = self.src[start..self.pos].replace('_', "");
                    return SpannedToken {
                        token: Token::Uint(raw),
                        span: self.current_span(start, line, col),
                    };
                }
                Some(b'b') | Some(b'B') => {
                    self.advance_char();
                    self.advance_char();
                    while let Some(b) = self.peek_byte(0) {
                        if b == b'0' || b == b'1' || b == b'_' {
                            self.advance_char();
                        } else {
                            break;
                        }
                    }
                    let raw = self.src[start..self.pos].replace('_', "");
                    return SpannedToken {
                        token: Token::Uint(raw),
                        span: self.current_span(start, line, col),
                    };
                }
                Some(b'o') | Some(b'O') => {
                    self.advance_char();
                    self.advance_char();
                    while let Some(b) = self.peek_byte(0) {
                        if (b'0'..=b'7').contains(&b) || b == b'_' {
                            self.advance_char();
                        } else {
                            break;
                        }
                    }
                    let raw = self.src[start..self.pos].replace('_', "");
                    return SpannedToken {
                        token: Token::Uint(raw),
                        span: self.current_span(start, line, col),
                    };
                }
                _ => {}
            }
        }

        while let Some(b) = self.peek_byte(0) {
            if b.is_ascii_digit() || b == b'_' {
                self.advance_char();
            } else {
                break;
            }
        }

        let mut is_float = false;
        if self.peek_byte(0) == Some(b'.')
            && self
                .peek_byte(1)
                .map(|b| b.is_ascii_digit())
                .unwrap_or(false)
        {
            is_float = true;
            self.advance_char();
            while let Some(b) = self.peek_byte(0) {
                if b.is_ascii_digit() || b == b'_' {
                    self.advance_char();
                } else {
                    break;
                }
            }
        }

        let raw = self.src[start..self.pos].replace('_', "");
        let span = self.current_span(start, line, col);
        let token = if is_float {
            Token::Float(raw)
        } else {
            Token::Uint(raw)
        };
        SpannedToken { token, span }
    }

    fn read_string(
        &mut self,
        start: usize,
        line: usize,
        col: usize,
    ) -> Result<SpannedToken, LexError> {
        self.advance_char();
        let mut out = String::new();
        while let Some(ch) = self.advance_char() {
            match ch {
                '"' => {
                    return Ok(SpannedToken {
                        token: Token::StringLit(out),
                        span: self.current_span(start, line, col),
                    });
                }
                '\\' => {
                    let Some(esc) = self.advance_char() else {
                        return Err(LexError::new(
                            "incomplete escape in string literal",
                            self.current_span(start, line, col),
                        ));
                    };
                    match esc {
                        'n' => out.push('\n'),
                        'r' => out.push('\r'),
                        't' => out.push('\t'),
                        '\\' => out.push('\\'),
                        '"' => out.push('"'),
                        '\'' => out.push('\''),
                        '0' => out.push('\0'),
                        other => out.push(other),
                    }
                }
                other => out.push(other),
            }
        }
        Err(LexError::new(
            "unterminated string literal",
            self.current_span(start, line, col),
        ))
    }

    fn read_char(
        &mut self,
        start: usize,
        line: usize,
        col: usize,
    ) -> Result<SpannedToken, LexError> {
        self.advance_char();
        let Some(ch) = self.advance_char() else {
            return Err(LexError::new(
                "unterminated character literal",
                self.current_span(start, line, col),
            ));
        };
        let value = if ch == '\\' {
            let Some(esc) = self.advance_char() else {
                return Err(LexError::new(
                    "incomplete escape in character literal",
                    self.current_span(start, line, col),
                ));
            };
            match esc {
                'n' => '\n',
                'r' => '\r',
                't' => '\t',
                '\\' => '\\',
                '\'' => '\'',
                '"' => '"',
                '0' => '\0',
                other => other,
            }
        } else {
            ch
        };

        if self.advance_char() != Some('\'') {
            return Err(LexError::new(
                "invalid or unterminated character literal",
                self.current_span(start, line, col),
            ));
        }

        Ok(SpannedToken {
            token: Token::CharLit(value),
            span: self.current_span(start, line, col),
        })
    }

    fn read_hash(
        &mut self,
        start: usize,
        line: usize,
        col: usize,
    ) -> Result<SpannedToken, LexError> {
        self.advance_char();
        if self.peek_byte(0) == Some(b'#') {
            self.advance_char();
            let name_start = self.pos;
            while let Some(ch) = self.peek_char() {
                if ch.is_ascii_alphanumeric() || ch == '_' {
                    self.advance_char();
                } else {
                    break;
                }
            }
            if self.pos == name_start {
                return Err(LexError::new(
                    "expected identifier after '##'",
                    self.current_span(start, line, col),
                ));
            }
            let ident = self.src[name_start..self.pos].to_string();
            return Ok(SpannedToken {
                token: Token::BuiltinHash(ident),
                span: self.current_span(start, line, col),
            });
        }

        let hash_start = self.pos;
        while let Some(b) = self.peek_byte(0) {
            if b.is_ascii_alphanumeric() {
                self.advance_char();
            } else {
                break;
            }
        }
        if self.pos == hash_start {
            return Err(LexError::new(
                "expected BASE32HEX hash after '#'",
                self.current_span(start, line, col),
            ));
        }

        if self.peek_byte(0) == Some(b'.')
            && self
                .peek_byte(1)
                .map(|b| b.is_ascii_digit())
                .unwrap_or(false)
        {
            self.advance_char();
            while let Some(b) = self.peek_byte(0) {
                if b.is_ascii_digit() {
                    self.advance_char();
                } else {
                    break;
                }
            }
        }

        if self.peek_byte(0) == Some(b'#')
            && self
                .peek_byte(1)
                .map(|b| b.is_ascii_digit())
                .unwrap_or(false)
        {
            self.advance_char();
            while let Some(b) = self.peek_byte(0) {
                if b.is_ascii_digit() {
                    self.advance_char();
                } else {
                    break;
                }
            }
        }

        Ok(SpannedToken {
            token: Token::HashRef(self.src[hash_start..self.pos].to_string()),
            span: self.current_span(start, line, col),
        })
    }

    pub fn next_token(&mut self) -> Result<SpannedToken, LexError> {
        if !self.queue.is_empty() {
            return Ok(self.queue.remove(0));
        }

        loop {
            if self.at_line_start && !self.in_delimited_group() {
                let Some(indent) = self.measure_indent_and_skip_blank_lines() else {
                    let eof_span = Span::new(self.pos, self.pos, self.line, self.col);
                    self.close_indented_blocks_up_to(1, eof_span);
                    self.emit(Token::Eof, eof_span);
                    return Ok(self.queue.remove(0));
                };
                let span = Span::new(self.pos, self.pos, self.line, self.col);
                self.close_indented_blocks_up_to(indent, span);
                self.at_line_start = false;
                if !self.queue.is_empty() {
                    return Ok(self.queue.remove(0));
                }
            }

            self.skip_horizontal_whitespace();

            if self.peek_byte(0) == Some(b'-') && self.peek_byte(1) == Some(b'-') {
                self.skip_line_comment();
            }

            if self.peek_byte(0) == Some(b'\n') {
                let emitted = self.handle_newline_layout()?;
                if !self.queue.is_empty() {
                    return Ok(self.queue.remove(0));
                }
                if emitted {
                    continue;
                }
                continue;
            }

            if self.pos >= self.bytes.len() {
                let eof_span = Span::new(self.pos, self.pos, self.line, self.col);
                self.close_indented_blocks_up_to(1, eof_span);
                self.emit(Token::Eof, eof_span);
                return Ok(self.queue.remove(0));
            }

            let start = self.pos;
            let line = self.line;
            let col = self.col;
            let Some(ch) = self.peek_char() else {
                let eof_span = Span::new(self.pos, self.pos, self.line, self.col);
                return Ok(SpannedToken {
                    token: Token::Eof,
                    span: eof_span,
                });
            };

            let was_pending = self.pending_block_keyword || self.pending_newline_block_keyword;
            let spanned = match ch {
                '#' => self.read_hash(start, line, col)?,
                '"' => self.read_string(start, line, col)?,
                '\'' => self.read_char(start, line, col)?,
                '%' => {
                    self.advance_char();
                    let rest = &self.src[self.pos..];
                    let word_len = rest
                        .chars()
                        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                        .map(|c| c.len_utf8())
                        .sum::<usize>();
                    if &rest[..word_len] == "World" {
                        for _ in 0.."World".chars().count() {
                            self.advance_char();
                        }
                        SpannedToken {
                            token: Token::WorldKw,
                            span: self.current_span(start, line, col),
                        }
                    } else {
                        SpannedToken {
                            token: Token::Percent,
                            span: self.current_span(start, line, col),
                        }
                    }
                }
                '(' => {
                    self.advance_char();
                    self.paren_depth += 1;
                    SpannedToken {
                        token: Token::LParen,
                        span: self.current_span(start, line, col),
                    }
                }
                ')' => {
                    self.advance_char();
                    self.paren_depth = self.paren_depth.saturating_sub(1);
                    SpannedToken {
                        token: Token::RParen,
                        span: self.current_span(start, line, col),
                    }
                }
                '[' => {
                    self.advance_char();
                    self.bracket_depth += 1;
                    SpannedToken {
                        token: Token::LBracket,
                        span: self.current_span(start, line, col),
                    }
                }
                ']' => {
                    self.advance_char();
                    self.bracket_depth = self.bracket_depth.saturating_sub(1);
                    SpannedToken {
                        token: Token::RBracket,
                        span: self.current_span(start, line, col),
                    }
                }
                '{' => {
                    self.advance_char();
                    if self.peek_byte(0) == Some(b'|') {
                        self.advance_char();
                        self.brace_bar_depth += 1;
                        SpannedToken {
                            token: Token::LBraceBar,
                            span: self.current_span(start, line, col),
                        }
                    } else {
                        self.brace_depth += 1;
                        SpannedToken {
                            token: Token::LBrace,
                            span: self.current_span(start, line, col),
                        }
                    }
                }
                '}' => {
                    self.advance_char();
                    self.brace_depth = self.brace_depth.saturating_sub(1);
                    if matches!(self.block_stack.last(), Some(BlockKind::Braced)) {
                        self.block_stack.pop();
                    }
                    SpannedToken {
                        token: Token::RBrace,
                        span: self.current_span(start, line, col),
                    }
                }
                '|' => {
                    self.advance_char();
                    if self.peek_byte(0) == Some(b'}') && self.brace_bar_depth > 0 {
                        self.advance_char();
                        self.brace_bar_depth -= 1;
                        SpannedToken {
                            token: Token::RBraceBar,
                            span: self.current_span(start, line, col),
                        }
                    } else {
                        SpannedToken {
                            token: Token::Pipe,
                            span: self.current_span(start, line, col),
                        }
                    }
                }
                ',' => {
                    self.advance_char();
                    SpannedToken {
                        token: Token::Comma,
                        span: self.current_span(start, line, col),
                    }
                }
                ';' => {
                    self.advance_char();
                    SpannedToken {
                        token: Token::Semicolon,
                        span: self.current_span(start, line, col),
                    }
                }
                ':' => {
                    self.advance_char();
                    if self.peek_byte(0) == Some(b'=') {
                        self.advance_char();
                        SpannedToken {
                            token: Token::ColonEq,
                            span: self.current_span(start, line, col),
                        }
                    } else {
                        SpannedToken {
                            token: Token::Colon,
                            span: self.current_span(start, line, col),
                        }
                    }
                }
                '.' => {
                    self.advance_char();
                    SpannedToken {
                        token: Token::Dot,
                        span: self.current_span(start, line, col),
                    }
                }
                '@' => {
                    self.advance_char();
                    SpannedToken {
                        token: Token::At,
                        span: self.current_span(start, line, col),
                    }
                }
                '?' => {
                    self.advance_char();
                    SpannedToken {
                        token: Token::Question,
                        span: self.current_span(start, line, col),
                    }
                }
                '\\' => {
                    self.advance_char();
                    SpannedToken {
                        token: Token::Backslash,
                        span: self.current_span(start, line, col),
                    }
                }
                '~' => {
                    self.advance_char();
                    if self.peek_byte(0) == Some(b'>') {
                        self.advance_char();
                        SpannedToken {
                            token: Token::TildeGt,
                            span: self.current_span(start, line, col),
                        }
                    } else {
                        SpannedToken {
                            token: Token::Tilde,
                            span: self.current_span(start, line, col),
                        }
                    }
                }
                '!' => {
                    self.advance_char();
                    if self.peek_byte(0) == Some(b'=') {
                        self.advance_char();
                        SpannedToken {
                            token: Token::BangEq,
                            span: self.current_span(start, line, col),
                        }
                    } else if self.peek_byte(0) == Some(b'-') && self.peek_byte(1) == Some(b'>') {
                        self.advance_char();
                        self.advance_char();
                        SpannedToken {
                            token: Token::BangArrow,
                            span: self.current_span(start, line, col),
                        }
                    } else {
                        SpannedToken {
                            token: Token::Bang,
                            span: self.current_span(start, line, col),
                        }
                    }
                }
                '=' => {
                    self.advance_char();
                    if self.peek_byte(0) == Some(b'=') {
                        self.advance_char();
                        if self.peek_byte(0) == Some(b'=') {
                            self.advance_char();
                            SpannedToken {
                                token: Token::EqEqEq,
                                span: self.current_span(start, line, col),
                            }
                        } else {
                            SpannedToken {
                                token: Token::EqEq,
                                span: self.current_span(start, line, col),
                            }
                        }
                    } else if self.peek_byte(0) == Some(b'>') {
                        self.advance_char();
                        SpannedToken {
                            token: Token::FatArrow,
                            span: self.current_span(start, line, col),
                        }
                    } else {
                        SpannedToken {
                            token: Token::Eq,
                            span: self.current_span(start, line, col),
                        }
                    }
                }
                '<' => {
                    self.advance_char();
                    if self.peek_byte(0) == Some(b'=') {
                        self.advance_char();
                        SpannedToken {
                            token: Token::LtEq,
                            span: self.current_span(start, line, col),
                        }
                    } else if self.peek_byte(0) == Some(b'<') {
                        self.advance_char();
                        SpannedToken {
                            token: Token::Shl,
                            span: self.current_span(start, line, col),
                        }
                    } else if self.peek_byte(0) == Some(b'-') {
                        self.advance_char();
                        SpannedToken {
                            token: Token::LeftArrow,
                            span: self.current_span(start, line, col),
                        }
                    } else {
                        SpannedToken {
                            token: Token::Lt,
                            span: self.current_span(start, line, col),
                        }
                    }
                }
                '>' => {
                    self.advance_char();
                    if self.peek_byte(0) == Some(b'=') {
                        self.advance_char();
                        SpannedToken {
                            token: Token::GtEq,
                            span: self.current_span(start, line, col),
                        }
                    } else if self.peek_byte(0) == Some(b'>') {
                        self.advance_char();
                        SpannedToken {
                            token: Token::Shr,
                            span: self.current_span(start, line, col),
                        }
                    } else {
                        SpannedToken {
                            token: Token::Gt,
                            span: self.current_span(start, line, col),
                        }
                    }
                }
                '+' => {
                    self.advance_char();
                    if self.peek_byte(0) == Some(b'+') {
                        self.advance_char();
                        SpannedToken {
                            token: Token::PlusPlus,
                            span: self.current_span(start, line, col),
                        }
                    } else {
                        SpannedToken {
                            token: Token::Plus,
                            span: self.current_span(start, line, col),
                        }
                    }
                }
                '-' => {
                    self.advance_char();
                    if self.peek_byte(0) == Some(b'>') {
                        self.advance_char();
                        SpannedToken {
                            token: Token::Arrow,
                            span: self.current_span(start, line, col),
                        }
                    } else {
                        SpannedToken {
                            token: Token::Minus,
                            span: self.current_span(start, line, col),
                        }
                    }
                }
                '*' => {
                    self.advance_char();
                    SpannedToken {
                        token: Token::Star,
                        span: self.current_span(start, line, col),
                    }
                }
                '/' => {
                    self.advance_char();
                    SpannedToken {
                        token: Token::Slash,
                        span: self.current_span(start, line, col),
                    }
                }
                '^' => {
                    self.advance_char();
                    SpannedToken {
                        token: Token::Caret,
                        span: self.current_span(start, line, col),
                    }
                }
                '&' => {
                    self.advance_char();
                    SpannedToken {
                        token: Token::Amp,
                        span: self.current_span(start, line, col),
                    }
                }
                c if c.is_ascii_digit() => self.read_number(start, line, col),
                c if c.is_ascii_alphabetic() || c == '_' => {
                    self.read_ident_or_keyword(start, line, col)
                }
                other => {
                    return Err(LexError::new(
                        format!("unexpected character '{other}'"),
                        self.current_span(start, line, col),
                    ));
                }
            };

            let just_armed =
                !was_pending && (self.pending_block_keyword || self.pending_newline_block_keyword);
            if !just_armed {
                self.open_block_if_needed(&spanned.token, spanned.span);
            }
            if !self.queue.is_empty() {
                self.queue.push(spanned);
                return Ok(self.queue.remove(0));
            }
            return Ok(spanned);
        }
    }

    pub fn tokenize(&mut self) -> Result<Vec<SpannedToken>, LexError> {
        let mut tokens = Vec::new();
        loop {
            let tok = self.next_token()?;
            let is_eof = tok.token == Token::Eof;
            tokens.push(tok);
            if is_eof {
                break;
            }
        }
        Ok(tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kinds(src: &str) -> Vec<Token> {
        let mut lex = Lexer::new(src);
        lex.tokenize()
            .expect("lexing deve ter sucesso")
            .into_iter()
            .map(|t| t.token)
            .collect()
    }

    #[test]
    fn test_operators_sigils_and_at_keyword() {
        let toks = kinds("~ ! @ at === == != <= >= << >> ++ -> !-> => <- ~> := %World");
        assert_eq!(
            toks,
            vec![
                Token::Tilde,
                Token::Bang,
                Token::At,
                Token::AtKw,
                Token::EqEqEq,
                Token::EqEq,
                Token::BangEq,
                Token::LtEq,
                Token::GtEq,
                Token::Shl,
                Token::Shr,
                Token::PlusPlus,
                Token::Arrow,
                Token::BangArrow,
                Token::FatArrow,
                Token::LeftArrow,
                Token::TildeGt,
                Token::ColonEq,
                Token::WorldKw,
                Token::Eof,
            ]
        );
    }

    #[test]
    fn test_percent_modulo_and_non_world_prefix() {
        let toks = kinds("a % b %foo %World");
        assert_eq!(
            toks,
            vec![
                Token::Ident("a".to_string()),
                Token::Percent,
                Token::Ident("b".to_string()),
                Token::Percent,
                Token::Ident("foo".to_string()),
                Token::WorldKw,
                Token::Eof,
            ]
        );
    }

    #[test]
    fn test_hex_bin_oct_and_minus_separation() {
        let toks = kinds("0x5A 0b1010 0o77 x -1");
        assert_eq!(
            toks,
            vec![
                Token::Uint("0x5A".to_string()),
                Token::Uint("0b1010".to_string()),
                Token::Uint("0o77".to_string()),
                Token::Ident("x".to_string()),
                Token::Minus,
                Token::Uint("1".to_string()),
                Token::Eof,
            ]
        );
    }

    #[test]
    fn test_if_then_inline_vs_indented() {
        let inline_toks = kinds("if cond then 1 else 2");
        assert!(!inline_toks.contains(&Token::Indent));
        assert!(!inline_toks.contains(&Token::Dedent));

        let indented_src = "\
if cond then
  1
else
  2";
        let indented_toks = kinds(indented_src);
        assert!(indented_toks.contains(&Token::Indent));
        assert!(indented_toks.contains(&Token::Dedent));
    }

    #[test]
    fn test_indented_where_block_layout_and_column_one() {
        let src = "\
data Bool where
  | True : Bool
  | False : Bool
fn id (x : Bool) : Bool = x";
        let mut lex = Lexer::new(src);
        let toks = lex.tokenize().expect("lexing deve ter sucesso");
        let first_fn = toks
            .iter()
            .find(|t| t.token == Token::Fn)
            .expect("deve encontrar token fn");
        assert_eq!(first_fn.span.col, 1);
        assert!(toks.iter().any(|t| t.token == Token::Indent));
        assert!(toks.iter().any(|t| t.token == Token::Sep));
        assert!(toks.iter().any(|t| t.token == Token::Dedent));
        assert_eq!(toks.last().map(|t| &t.token), Some(&Token::Eof));
    }

    #[test]
    fn test_braced_escape_block() {
        let src = "let r = do { let x = 1; return x }";
        let toks = kinds(src);
        assert!(toks.contains(&Token::Do));
        assert!(toks.contains(&Token::LBrace));
        assert!(toks.contains(&Token::Semicolon));
        assert!(toks.contains(&Token::RBrace));
        assert!(!toks.contains(&Token::Indent));
        assert!(!toks.contains(&Token::Dedent));
    }

    #[test]
    fn test_comments_and_literals() {
        let src = "-- comentário ignorado\n\"oi\\n\" 'a' 42 3.14";
        let toks = kinds(src);
        assert_eq!(
            toks,
            vec![
                Token::StringLit("oi\n".to_string()),
                Token::CharLit('a'),
                Token::Uint("42".to_string()),
                Token::Float("3.14".to_string()),
                Token::Eof,
            ]
        );
    }
}
