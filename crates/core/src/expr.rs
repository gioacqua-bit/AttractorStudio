//! Equation language: lexer, parser and resolved program.
//!
//! A program describes one step of a discrete map on the state `(x, y, z, w)`:
//!
//! ```text
//! # comments start with '#' or '//'
//! param a, b, c, dt          # optional when the caller supplies parameter names
//! let r2 = x*x + y*y         # local values, evaluated in order
//! x' = x + a*dt*(y - x)      # next state; all right-hand sides see the old state
//! y' = y + dt*(b*x - y - z*x)
//! z' = z + dt*(x*y - c*z)
//! plot = (x, y, z)           # optional: the 3D point that is drawn (default x, y, z)
//! ```
//!
//! Identifiers: state `x y z w`, the per-step uniform random number `u` in [0, 1),
//! the constant `pi`, declared parameters, and earlier `let` locals.
//! Operators: `+ - * / ^` (right-associative power), unary minus, and comparisons
//! `< > <= >= == !=`, which are only valid as the first argument of `if(c, a, b)`.
//! Functions: sin cos tan tanh exp ln log sqrt abs floor sign atan2 min max pow if.

use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub struct ParseError {
    pub line: usize,
    pub msg: String,
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "line {}: {}", self.line, self.msg)
    }
}

impl std::error::Error for ParseError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Func1 {
    Sin,
    Cos,
    Tan,
    Tanh,
    Exp,
    Ln,
    Sqrt,
    Abs,
    Floor,
    Sign,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Func2 {
    Atan2,
    Min,
    Max,
    Pow,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cmp {
    Lt,
    Gt,
    Le,
    Ge,
    Eq,
    Ne,
}

/// Resolved expression tree.
#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Const(f64),
    Param(usize),
    State(usize),
    Local(usize),
    Rand,
    Neg(Box<Expr>),
    Add(Box<Expr>, Box<Expr>),
    Sub(Box<Expr>, Box<Expr>),
    Mul(Box<Expr>, Box<Expr>),
    Div(Box<Expr>, Box<Expr>),
    /// Power with a small integer exponent, expanded to multiplications.
    PowI(Box<Expr>, i32),
    F1(Func1, Box<Expr>),
    F2(Func2, Box<Expr>, Box<Expr>),
    If(Box<Cond>, Box<Expr>, Box<Expr>),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Cond {
    pub op: Cmp,
    pub a: Expr,
    pub b: Expr,
}

/// A compiled equation.
#[derive(Debug, Clone, PartialEq)]
pub struct Program {
    pub params: Vec<String>,
    pub locals: Vec<(String, Expr)>,
    /// Next-state expressions for x, y, z, w; `None` keeps the component unchanged.
    pub next: [Option<Expr>; 4],
    /// Plotted point; `None` means `(x, y, z)`.
    pub plot: Option<[Expr; 3]>,
    pub uses_rand: bool,
    /// True when `w` is read or written (4D state).
    pub uses_w: bool,
}

// ---------------------------------------------------------------- lexer

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Num(f64),
    Ident(String),
    Sym(&'static str),
    Newline,
}

fn lex(src: &str) -> Result<Vec<(Tok, usize)>, ParseError> {
    let mut out = Vec::new();
    for (ln, line) in src.lines().enumerate() {
        let line_no = ln + 1;
        let line = match (line.find('#'), line.find("//")) {
            (Some(a), Some(b)) => &line[..a.min(b)],
            (Some(a), None) | (None, Some(a)) => &line[..a],
            _ => line,
        };
        let b = line.as_bytes();
        let mut i = 0;
        while i < b.len() {
            let c = b[i] as char;
            if c.is_whitespace() {
                i += 1;
            } else if c.is_ascii_digit()
                || (c == '.' && i + 1 < b.len() && (b[i + 1] as char).is_ascii_digit())
            {
                let st = i;
                while i < b.len() && ((b[i] as char).is_ascii_digit() || b[i] == b'.') {
                    i += 1;
                }
                if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
                    let save = i;
                    i += 1;
                    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
                        i += 1;
                    }
                    if i < b.len() && (b[i] as char).is_ascii_digit() {
                        while i < b.len() && (b[i] as char).is_ascii_digit() {
                            i += 1;
                        }
                    } else {
                        i = save;
                    }
                }
                let s = &line[st..i];
                let v: f64 = s.parse().map_err(|_| ParseError {
                    line: line_no,
                    msg: format!("bad number '{s}'"),
                })?;
                out.push((Tok::Num(v), line_no));
            } else if c.is_ascii_alphabetic() || c == '_' {
                let st = i;
                while i < b.len() && ((b[i] as char).is_ascii_alphanumeric() || b[i] == b'_') {
                    i += 1;
                }
                out.push((Tok::Ident(line[st..i].to_string()), line_no));
            } else {
                let two = if i + 1 < b.len() { &line[i..i + 2] } else { "" };
                let sym2 = ["<=", ">=", "==", "!="].iter().find(|s| **s == two);
                if let Some(s) = sym2 {
                    out.push((Tok::Sym(s), line_no));
                    i += 2;
                    continue;
                }
                let sym = match c {
                    '+' => "+",
                    '-' => "-",
                    '*' => "*",
                    '/' => "/",
                    '^' => "^",
                    '(' => "(",
                    ')' => ")",
                    ',' => ",",
                    '=' => "=",
                    ';' => ";",
                    '\'' => "'",
                    '<' => "<",
                    '>' => ">",
                    _ => {
                        return Err(ParseError {
                            line: line_no,
                            msg: format!("unexpected character '{c}'"),
                        });
                    }
                };
                out.push((Tok::Sym(sym), line_no));
                i += 1;
            }
        }
        out.push((Tok::Newline, line_no));
    }
    // Continuation lines: a statement never starts with a binary operator,
    // so a newline before one (or after one, or after a comma) is whitespace.
    let binop = |t: Option<&(Tok, usize)>| matches!(t, Some((Tok::Sym(s), _)) if matches!(*s, "+" | "-" | "*" | "/" | "^" | ","));
    let mut kept: Vec<(Tok, usize)> = Vec::with_capacity(out.len());
    for k in 0..out.len() {
        if matches!(out[k].0, Tok::Newline) {
            // Look past blank lines for the next real token.
            let next = out[k + 1..].iter().find(|t| !matches!(t.0, Tok::Newline));
            if binop(kept.last()) || binop(next) {
                continue;
            }
        }
        kept.push(out[k].clone());
    }
    Ok(kept)
}

// ---------------------------------------------------------------- parser

struct Parser {
    toks: Vec<(Tok, usize)>,
    pos: usize,
    depth: usize,
    params: Vec<String>,
    params_fixed: bool,
    locals: Vec<(String, Expr)>,
    uses_rand: bool,
    uses_w: bool,
}

impl Parser {
    fn line(&self) -> usize {
        self.toks
            .get(self.pos)
            .map(|t| t.1)
            .unwrap_or_else(|| self.toks.last().map(|t| t.1).unwrap_or(0))
    }
    fn err<T>(&self, msg: impl Into<String>) -> Result<T, ParseError> {
        Err(ParseError {
            line: self.line(),
            msg: msg.into(),
        })
    }
    fn skip_nl_in_parens(&mut self) {
        if self.depth > 0 {
            while matches!(self.toks.get(self.pos), Some((Tok::Newline, _))) {
                self.pos += 1;
            }
        }
    }
    fn peek(&mut self) -> Option<&Tok> {
        self.skip_nl_in_parens();
        self.toks.get(self.pos).map(|t| &t.0)
    }
    fn next(&mut self) -> Option<Tok> {
        self.skip_nl_in_parens();
        let t = self.toks.get(self.pos).map(|t| t.0.clone());
        self.pos += 1;
        t
    }
    fn eat_sym(&mut self, s: &str) -> bool {
        if let Some(Tok::Sym(x)) = self.peek()
            && *x == s
        {
            self.pos += 1;
            return true;
        }
        false
    }
    fn expect_sym(&mut self, s: &str) -> Result<(), ParseError> {
        if self.eat_sym(s) {
            Ok(())
        } else {
            self.err(format!("expected '{s}'"))
        }
    }
    fn expect_ident(&mut self) -> Result<String, ParseError> {
        match self.next() {
            Some(Tok::Ident(s)) => Ok(s),
            _ => {
                self.pos -= 1;
                self.err("expected a name")
            }
        }
    }
    fn end_stmt(&mut self) -> Result<(), ParseError> {
        match self.toks.get(self.pos).map(|t| &t.0) {
            None => Ok(()),
            Some(Tok::Newline) => {
                self.pos += 1;
                Ok(())
            }
            Some(Tok::Sym(";")) => {
                self.pos += 1;
                Ok(())
            }
            _ => self.err("expected end of statement"),
        }
    }

    // cond := sum (cmp sum)?
    fn cond(&mut self) -> Result<Cond, ParseError> {
        let a = self.sum()?;
        let op = match self.peek() {
            Some(Tok::Sym("<")) => Cmp::Lt,
            Some(Tok::Sym(">")) => Cmp::Gt,
            Some(Tok::Sym("<=")) => Cmp::Le,
            Some(Tok::Sym(">=")) => Cmp::Ge,
            Some(Tok::Sym("==")) => Cmp::Eq,
            Some(Tok::Sym("!=")) => Cmp::Ne,
            _ => return self.err("expected a comparison in if(...)"),
        };
        self.pos += 1;
        let b = self.sum()?;
        Ok(Cond { op, a, b })
    }

    fn expr(&mut self) -> Result<Expr, ParseError> {
        let e = self.sum()?;
        if let Some(Tok::Sym(s)) = self.peek()
            && ["<", ">", "<=", ">=", "==", "!="].contains(s)
        {
            return self.err("comparisons are only allowed as the first argument of if(...)");
        }
        Ok(e)
    }

    fn sum(&mut self) -> Result<Expr, ParseError> {
        let mut e = self.product()?;
        loop {
            if self.eat_sym("+") {
                e = Expr::Add(Box::new(e), Box::new(self.product()?));
            } else if self.eat_sym("-") {
                e = Expr::Sub(Box::new(e), Box::new(self.product()?));
            } else {
                return Ok(e);
            }
        }
    }

    fn product(&mut self) -> Result<Expr, ParseError> {
        let mut e = self.unary()?;
        loop {
            if self.eat_sym("*") {
                e = Expr::Mul(Box::new(e), Box::new(self.unary()?));
            } else if self.eat_sym("/") {
                e = Expr::Div(Box::new(e), Box::new(self.unary()?));
            } else {
                return Ok(e);
            }
        }
    }

    fn unary(&mut self) -> Result<Expr, ParseError> {
        if self.eat_sym("-") {
            let e = self.unary()?;
            return Ok(match e {
                Expr::Const(v) => Expr::Const(-v),
                e => Expr::Neg(Box::new(e)),
            });
        }
        if self.eat_sym("+") {
            return self.unary();
        }
        self.power()
    }

    fn power(&mut self) -> Result<Expr, ParseError> {
        let base = self.primary()?;
        if self.eat_sym("^") {
            let exp = self.unary()?; // right-associative, allows x^-2
            return Ok(make_pow(base, exp));
        }
        Ok(base)
    }

    fn primary(&mut self) -> Result<Expr, ParseError> {
        match self.next() {
            Some(Tok::Num(v)) => Ok(Expr::Const(v)),
            Some(Tok::Sym("(")) => {
                self.depth += 1;
                let e = self.expr()?;
                self.expect_sym(")")?;
                self.depth -= 1;
                Ok(e)
            }
            Some(Tok::Ident(name)) => {
                if let Some(Tok::Sym("(")) = self.peek() {
                    self.pos += 1;
                    self.depth += 1;
                    let e = self.call(&name)?;
                    self.expect_sym(")")?;
                    self.depth -= 1;
                    return Ok(e);
                }
                self.resolve(&name)
            }
            _ => {
                self.pos -= 1;
                self.err("expected a value")
            }
        }
    }

    fn call(&mut self, name: &str) -> Result<Expr, ParseError> {
        if name == "if" {
            let c = self.cond()?;
            self.expect_sym(",")?;
            let a = self.expr()?;
            self.expect_sym(",")?;
            let b = self.expr()?;
            return Ok(Expr::If(Box::new(c), Box::new(a), Box::new(b)));
        }
        let f1 = match name {
            "sin" => Some(Func1::Sin),
            "cos" => Some(Func1::Cos),
            "tan" => Some(Func1::Tan),
            "tanh" => Some(Func1::Tanh),
            "exp" => Some(Func1::Exp),
            "ln" | "log" => Some(Func1::Ln),
            "sqrt" => Some(Func1::Sqrt),
            "abs" => Some(Func1::Abs),
            "floor" => Some(Func1::Floor),
            "sign" => Some(Func1::Sign),
            _ => None,
        };
        if let Some(f) = f1 {
            let a = self.expr()?;
            return Ok(Expr::F1(f, Box::new(a)));
        }
        let f2 = match name {
            "atan2" => Some(Func2::Atan2),
            "min" => Some(Func2::Min),
            "max" => Some(Func2::Max),
            "pow" => Some(Func2::Pow),
            _ => None,
        };
        if let Some(f) = f2 {
            let a = self.expr()?;
            self.expect_sym(",")?;
            let b = self.expr()?;
            if f == Func2::Pow {
                return Ok(make_pow(a, b));
            }
            return Ok(Expr::F2(f, Box::new(a), Box::new(b)));
        }
        self.err(format!("unknown function '{name}'"))
    }

    fn resolve(&mut self, name: &str) -> Result<Expr, ParseError> {
        match name {
            "x" => return Ok(Expr::State(0)),
            "y" => return Ok(Expr::State(1)),
            "z" => return Ok(Expr::State(2)),
            "w" => {
                self.uses_w = true;
                return Ok(Expr::State(3));
            }
            "u" => {
                self.uses_rand = true;
                return Ok(Expr::Rand);
            }
            "pi" => return Ok(Expr::Const(std::f64::consts::PI)),
            _ => {}
        }
        if let Some(i) = self.locals.iter().rposition(|(n, _)| n == name) {
            return Ok(Expr::Local(i));
        }
        if let Some(i) = self.params.iter().position(|n| n == name) {
            return Ok(Expr::Param(i));
        }
        self.err(format!("unknown name '{name}'"))
    }
}

fn make_pow(base: Expr, exp: Expr) -> Expr {
    if let Expr::Const(v) = exp
        && v.fract() == 0.0
        && v.abs() <= 16.0
    {
        return Expr::PowI(Box::new(base), v as i32);
    }
    Expr::F2(Func2::Pow, Box::new(base), Box::new(exp))
}

const RESERVED: &[&str] = &["x", "y", "z", "w", "u", "pi", "let", "param", "plot", "if"];

/// Parse an equation. `params` pre-declares parameter names (in order); a
/// `param` statement in the source appends more.
pub fn parse(src: &str, params: &[String]) -> Result<Program, ParseError> {
    let toks = lex(src)?;
    let mut p = Parser {
        toks,
        pos: 0,
        depth: 0,
        params: params.to_vec(),
        params_fixed: false,
        locals: Vec::new(),
        uses_rand: false,
        uses_w: false,
    };
    let mut next: [Option<Expr>; 4] = [None, None, None, None];
    let mut plot = None;
    loop {
        let tok = match p.toks.get(p.pos) {
            None => break,
            Some((t, _)) => t.clone(),
        };
        match tok {
            Tok::Newline | Tok::Sym(";") => {
                p.pos += 1;
            }
            Tok::Ident(kw) if kw == "param" => {
                p.pos += 1;
                if p.params_fixed {
                    return p.err("'param' must come before other statements");
                }
                loop {
                    let n = p.expect_ident()?;
                    if RESERVED.contains(&n.as_str()) {
                        return p.err(format!("'{n}' is reserved"));
                    }
                    if !p.params.contains(&n) {
                        p.params.push(n);
                    }
                    if !p.eat_sym(",") {
                        break;
                    }
                }
                p.end_stmt()?;
            }
            Tok::Ident(kw) if kw == "let" => {
                p.pos += 1;
                p.params_fixed = true;
                let n = p.expect_ident()?;
                if RESERVED.contains(&n.as_str()) || p.params.contains(&n) {
                    return p.err(format!("'{n}' is reserved or already a parameter"));
                }
                p.expect_sym("=")?;
                let e = p.expr()?;
                p.locals.push((n, e));
                p.end_stmt()?;
            }
            Tok::Ident(kw) if kw == "plot" => {
                p.pos += 1;
                p.params_fixed = true;
                p.expect_sym("=")?;
                p.expect_sym("(")?;
                p.depth += 1;
                let a = p.expr()?;
                p.expect_sym(",")?;
                let b = p.expr()?;
                p.expect_sym(",")?;
                let c = p.expr()?;
                p.expect_sym(")")?;
                p.depth -= 1;
                plot = Some([a, b, c]);
                p.end_stmt()?;
            }
            Tok::Ident(v) if ["x", "y", "z", "w"].contains(&v.as_str()) => {
                p.pos += 1;
                p.params_fixed = true;
                p.expect_sym("'")?;
                p.expect_sym("=")?;
                let idx = ["x", "y", "z", "w"].iter().position(|s| *s == v).unwrap();
                if idx == 3 {
                    p.uses_w = true;
                }
                if next[idx].is_some() {
                    return p.err(format!("{v}' assigned twice"));
                }
                next[idx] = Some(p.expr()?);
                p.end_stmt()?;
            }
            _ => return p.err("expected 'param', 'let', 'plot' or a state update like x' = ..."),
        }
    }
    if next[..3].iter().all(|e| e.is_none()) {
        return Err(ParseError {
            line: 0,
            msg: "the equation updates none of x, y, z".into(),
        });
    }
    Ok(Program {
        params: p.params,
        locals: p.locals,
        next,
        plot,
        uses_rand: p.uses_rand,
        uses_w: p.uses_w,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_lorenz() {
        let src = "param a, b, c, dt\nx' = x + a*dt*(y - x)\ny' = y + dt*(b*x - y - z*x)\nz' = z + dt*(x*y - c*z)\n";
        let p = parse(src, &[]).unwrap();
        assert_eq!(p.params, vec!["a", "b", "c", "dt"]);
        assert!(p.next[0].is_some() && p.next[3].is_none());
        assert!(!p.uses_rand && !p.uses_w);
    }

    #[test]
    fn power_and_precedence() {
        let p = parse("x' = -x^2 + 2^-1*y\ny' = y\nz' = z", &[]).unwrap();
        // -x^2 parses as -(x^2)
        match &p.next[0] {
            Some(Expr::Add(a, _)) => assert!(matches!(**a, Expr::Neg(_))),
            e => panic!("{e:?}"),
        }
    }

    #[test]
    fn rejects_bare_comparison() {
        assert!(parse("x' = x < y\ny'=y\nz'=z", &[]).is_err());
        assert!(parse("x' = if(x < y, 1, 2)\ny'=y\nz'=z", &[]).is_ok());
    }

    #[test]
    fn multiline_parens() {
        let p = parse("x' = (x +\n  y)\ny' = y; z' = z", &[]).unwrap();
        assert!(p.next[2].is_some());
    }

    #[test]
    fn continuation_lines() {
        let a = parse("x' = x\ny' = y\nz' = z\n  + 0.1*sin(y)\n", &[]).unwrap();
        let b = parse("x' = x\ny' = y +\n\n  x\nz' = z", &[]).unwrap();
        let ev = |p: &Program| {
            crate::eval::Evaluator::new(p, &[]).step([1.0, 2.0, 3.0, 0.0], 0.0, &mut Vec::new())
        };
        assert!((ev(&a)[2] - (3.0 + 0.1 * 2f64.sin())).abs() < 1e-12);
        assert_eq!(ev(&b)[1], 3.0);
    }

    #[test]
    fn unknown_name_reports_line() {
        let e = parse("x' = x\ny' = q\nz'=z", &[]).unwrap_err();
        assert_eq!(e.line, 2);
    }
}
