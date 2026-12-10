//! CPU evaluation of a [`Program`], generic over the number type so the same
//! code yields values (`f64`) and Jacobian columns (forward-mode [`Dual4`]).

use crate::expr::{Cmp, Expr, Func1, Func2, Program};
use std::ops::{Add, Div, Mul, Neg, Sub};

pub trait Num:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    fn c(v: f64) -> Self;
    fn v(self) -> f64;
    fn f1(self, f: Func1) -> Self;
    fn pow(self, e: Self) -> Self;
    fn atan2(self, x: Self) -> Self;
    fn powi(self, n: i32) -> Self {
        if n == 0 {
            return Self::c(1.0);
        }
        let mut acc = self;
        for _ in 1..n.unsigned_abs() {
            acc = acc * self;
        }
        if n < 0 { Self::c(1.0) / acc } else { acc }
    }
}

impl Num for f64 {
    fn c(v: f64) -> Self {
        v
    }
    fn v(self) -> f64 {
        self
    }
    fn f1(self, f: Func1) -> Self {
        match f {
            Func1::Sin => self.sin(),
            Func1::Cos => self.cos(),
            Func1::Tan => self.tan(),
            Func1::Tanh => self.tanh(),
            Func1::Exp => self.exp(),
            Func1::Ln => self.ln(),
            Func1::Sqrt => self.sqrt(),
            Func1::Abs => self.abs(),
            Func1::Floor => self.floor(),
            Func1::Sign => {
                if self > 0.0 {
                    1.0
                } else if self < 0.0 {
                    -1.0
                } else {
                    0.0
                }
            }
        }
    }
    fn pow(self, e: Self) -> Self {
        self.powf(e)
    }
    fn atan2(self, x: Self) -> Self {
        f64::atan2(self, x)
    }
}

/// Value plus derivatives with respect to the four state components.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dual4 {
    pub v: f64,
    pub d: [f64; 4],
}

impl Dual4 {
    pub fn var(v: f64, i: usize) -> Self {
        let mut d = [0.0; 4];
        d[i] = 1.0;
        Dual4 { v, d }
    }
    fn scale(self, k: f64) -> [f64; 4] {
        [self.d[0] * k, self.d[1] * k, self.d[2] * k, self.d[3] * k]
    }
}

impl Add for Dual4 {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Dual4 {
            v: self.v + o.v,
            d: std::array::from_fn(|i| self.d[i] + o.d[i]),
        }
    }
}
impl Sub for Dual4 {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        Dual4 {
            v: self.v - o.v,
            d: std::array::from_fn(|i| self.d[i] - o.d[i]),
        }
    }
}
#[allow(clippy::suspicious_arithmetic_impl)] // product rule
impl Mul for Dual4 {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        Dual4 {
            v: self.v * o.v,
            d: std::array::from_fn(|i| self.d[i] * o.v + self.v * o.d[i]),
        }
    }
}
#[allow(clippy::suspicious_arithmetic_impl)] // quotient rule
impl Div for Dual4 {
    type Output = Self;
    fn div(self, o: Self) -> Self {
        let inv = 1.0 / o.v;
        Dual4 {
            v: self.v * inv,
            d: std::array::from_fn(|i| (self.d[i] * o.v - self.v * o.d[i]) * inv * inv),
        }
    }
}
impl Neg for Dual4 {
    type Output = Self;
    fn neg(self) -> Self {
        Dual4 {
            v: -self.v,
            d: self.scale(-1.0),
        }
    }
}

impl Num for Dual4 {
    fn c(v: f64) -> Self {
        Dual4 { v, d: [0.0; 4] }
    }
    fn v(self) -> f64 {
        self.v
    }
    fn f1(self, f: Func1) -> Self {
        let x = self.v;
        let (v, dv) = match f {
            Func1::Sin => (x.sin(), x.cos()),
            Func1::Cos => (x.cos(), -x.sin()),
            Func1::Tan => {
                let t = x.tan();
                (t, 1.0 + t * t)
            }
            Func1::Tanh => {
                let t = x.tanh();
                (t, 1.0 - t * t)
            }
            Func1::Exp => {
                let e = x.exp();
                (e, e)
            }
            Func1::Ln => (x.ln(), 1.0 / x),
            Func1::Sqrt => {
                let s = x.sqrt();
                (s, if s > 0.0 { 0.5 / s } else { 0.0 })
            }
            Func1::Abs => (
                x.abs(),
                if x > 0.0 {
                    1.0
                } else if x < 0.0 {
                    -1.0
                } else {
                    0.0
                },
            ),
            Func1::Floor => (x.floor(), 0.0),
            Func1::Sign => (x.f1(Func1::Sign), 0.0),
        };
        Dual4 {
            v,
            d: self.scale(dv),
        }
    }
    fn pow(self, e: Self) -> Self {
        let v = self.v.powf(e.v);
        // d(a^b) = a^b (b' ln a + b a'/a)
        let ln_a = self.v.ln();
        let d = std::array::from_fn(|i| {
            let t1 = if e.d[i] != 0.0 { e.d[i] * ln_a } else { 0.0 };
            let t2 = if self.d[i] != 0.0 {
                e.v * self.d[i] / self.v
            } else {
                0.0
            };
            v * (t1 + t2)
        });
        Dual4 { v, d }
    }
    fn atan2(self, x: Self) -> Self {
        let (y0, x0) = (self.v, x.v);
        let r2 = x0 * x0 + y0 * y0;
        let d = std::array::from_fn(|i| {
            if r2 > 0.0 {
                (x0 * self.d[i] - y0 * x.d[i]) / r2
            } else {
                0.0
            }
        });
        Dual4 { v: y0.atan2(x0), d }
    }
}

fn eval_expr<T: Num>(e: &Expr, s: &[T; 4], params: &[f64], locals: &[T], u: f64) -> T {
    let ev = |e: &Expr| eval_expr(e, s, params, locals, u);
    match e {
        Expr::Const(v) => T::c(*v),
        Expr::Param(i) => T::c(params[*i]),
        Expr::State(i) => s[*i],
        Expr::Local(i) => locals[*i],
        Expr::Rand => T::c(u),
        Expr::Neg(a) => -ev(a),
        Expr::Add(a, b) => ev(a) + ev(b),
        Expr::Sub(a, b) => ev(a) - ev(b),
        Expr::Mul(a, b) => ev(a) * ev(b),
        Expr::Div(a, b) => ev(a) / ev(b),
        Expr::PowI(a, n) => ev(a).powi(*n),
        Expr::F1(f, a) => ev(a).f1(*f),
        Expr::F2(f, a, b) => {
            let (a, b) = (ev(a), ev(b));
            match f {
                Func2::Atan2 => a.atan2(b),
                Func2::Min => {
                    if a.v() <= b.v() {
                        a
                    } else {
                        b
                    }
                }
                Func2::Max => {
                    if a.v() >= b.v() {
                        a
                    } else {
                        b
                    }
                }
                Func2::Pow => a.pow(b),
            }
        }
        Expr::If(c, a, b) => {
            let (l, r) = (ev(&c.a).v(), ev(&c.b).v());
            let t = match c.op {
                Cmp::Lt => l < r,
                Cmp::Gt => l > r,
                Cmp::Le => l <= r,
                Cmp::Ge => l >= r,
                Cmp::Eq => l == r,
                Cmp::Ne => l != r,
            };
            if t { ev(a) } else { ev(b) }
        }
    }
}

/// Reusable evaluator; holds scratch space for locals.
pub struct Evaluator<'p> {
    pub prog: &'p Program,
    pub params: Vec<f64>,
}

impl<'p> Evaluator<'p> {
    pub fn new(prog: &'p Program, params: &[f64]) -> Self {
        let mut p = params.to_vec();
        p.resize(prog.params.len(), 0.0);
        Evaluator { prog, params: p }
    }

    pub fn step_generic<T: Num>(&self, s: &[T; 4], u: f64, locals: &mut Vec<T>) -> [T; 4] {
        locals.clear();
        for (_, e) in &self.prog.locals {
            let v = eval_expr(e, s, &self.params, locals, u);
            locals.push(v);
        }
        std::array::from_fn(|i| match &self.prog.next[i] {
            Some(e) => eval_expr(e, s, &self.params, locals, u),
            None => s[i],
        })
    }

    pub fn step(&self, s: [f64; 4], u: f64, scratch: &mut Vec<f64>) -> [f64; 4] {
        self.step_generic(&s, u, scratch)
    }

    /// The drawn point for a state.
    pub fn plot(&self, s: [f64; 4], u: f64, scratch: &mut Vec<f64>) -> [f64; 3] {
        match &self.prog.plot {
            None => [s[0], s[1], s[2]],
            Some(p) => {
                // Locals are recomputed against the current state for plot expressions.
                scratch.clear();
                for (_, e) in &self.prog.locals {
                    let v = eval_expr(e, &s, &self.params, scratch, u);
                    scratch.push(v);
                }
                std::array::from_fn(|i| eval_expr(&p[i], &s, &self.params, scratch, u))
            }
        }
    }

    /// Next state and Jacobian `J[i][j] = d next_i / d s_j`.
    pub fn step_jacobian(
        &self,
        s: [f64; 4],
        u: f64,
        scratch: &mut Vec<Dual4>,
    ) -> ([f64; 4], [[f64; 4]; 4]) {
        let sd: [Dual4; 4] = std::array::from_fn(|i| Dual4::var(s[i], i));
        let n = self.step_generic(&sd, u, scratch);
        (
            std::array::from_fn(|i| n[i].v),
            std::array::from_fn(|i| n[i].d),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::parse;

    #[test]
    fn jacobian_matches_finite_differences() {
        let src = "param a\nlet r = sqrt(x*x + y*y) + 1\nx' = sin(a*y) - z*cos(x)/r\ny' = atan2(y, x + 2) * pow(abs(z) + 1, a)\nz' = if(x < 0, x^3, exp(-x)) + tanh(z)";
        let p = parse(src, &[]).unwrap();
        let ev = Evaluator::new(&p, &[1.3]);
        let s = [0.3, -0.7, 0.45, 0.0];
        let (_, j) = ev.step_jacobian(s, 0.0, &mut Vec::new());
        let h = 1e-6;
        for col in 0..3 {
            let mut sp = s;
            sp[col] += h;
            let mut sm = s;
            sm[col] -= h;
            let fp = ev.step(sp, 0.0, &mut Vec::new());
            let fm = ev.step(sm, 0.0, &mut Vec::new());
            for row in 0..3 {
                let fd = (fp[row] - fm[row]) / (2.0 * h);
                assert!(
                    (fd - j[row][col]).abs() < 1e-5,
                    "J[{row}][{col}] {} vs fd {}",
                    j[row][col],
                    fd
                );
            }
        }
    }
}
