//! WGSL code generation for a [`Program`].
//!
//! Emits two functions used by the GPU kernels:
//! `fn eq_step(s: vec4<f32>, u: f32) -> vec4<f32>` and `fn eq_plot(s: vec4<f32>) -> vec3<f32>`.
//! Parameters are read through `pv(i: u32) -> f32`, which each kernel defines
//! (a uniform buffer when rendering, a per-candidate array when searching).
//! [`generate_tangent`] adds `eq_step_t`, the step and its directional
//! derivative J·v by forward-mode differentiation, for Lyapunov exponents.

use crate::expr::{Cmp, Expr, Func1, Func2, Program};
use std::fmt::Write;

/// Upper bound on parameters (array<vec4<f32>, 64> in the uniform buffer).
pub const MAX_PARAMS: usize = 256;

fn lit(v: f64) -> String {
    let f = v as f32;
    if f.is_finite() {
        let s = format!("{f:?}");
        if s.contains('.') || s.contains('e') {
            s
        } else {
            format!("{s}.0")
        }
    } else if f.is_nan() {
        "(0.0 / 0.0)".into()
    } else if f > 0.0 {
        "3.4e38".into()
    } else {
        "-3.4e38".into()
    }
}

fn param(i: usize) -> String {
    format!("pv({i}u)")
}

fn emit(e: &Expr, out: &mut String) {
    match e {
        Expr::Const(v) => out.push_str(&lit(*v)),
        Expr::Param(i) => out.push_str(&param(*i)),
        Expr::State(i) => {
            out.push_str("s.");
            out.push_str(["x", "y", "z", "w"][*i]);
        }
        Expr::Local(i) => {
            let _ = write!(out, "l{i}");
        }
        Expr::Rand => out.push('u'),
        Expr::Neg(a) => {
            out.push_str("(-");
            emit(a, out);
            out.push(')');
        }
        Expr::Add(a, b) | Expr::Sub(a, b) | Expr::Mul(a, b) | Expr::Div(a, b) => {
            let op = match e {
                Expr::Add(..) => " + ",
                Expr::Sub(..) => " - ",
                Expr::Mul(..) => " * ",
                _ => " / ",
            };
            out.push('(');
            emit(a, out);
            out.push_str(op);
            emit(b, out);
            out.push(')');
        }
        Expr::PowI(a, n) => {
            let _ = write!(out, "ipow(");
            emit(a, out);
            let _ = write!(out, ", {n})");
        }
        Expr::F1(f, a) => {
            let name = match f {
                Func1::Sin => "sin",
                Func1::Cos => "cos",
                Func1::Tan => "tan",
                Func1::Tanh => "tanh",
                Func1::Exp => "exp",
                Func1::Ln => "log",
                Func1::Sqrt => "sqrt",
                Func1::Abs => "abs",
                Func1::Floor => "floor",
                Func1::Sign => "sign",
            };
            out.push_str(name);
            out.push('(');
            emit(a, out);
            out.push(')');
        }
        Expr::F2(f, a, b) => {
            let name = match f {
                Func2::Atan2 => "atan2",
                Func2::Min => "min",
                Func2::Max => "max",
                Func2::Pow => "pow",
            };
            out.push_str(name);
            out.push('(');
            emit(a, out);
            out.push_str(", ");
            emit(b, out);
            out.push(')');
        }
        Expr::If(c, a, b) => {
            // WGSL select(false_value, true_value, condition)
            out.push_str("select(");
            emit(b, out);
            out.push_str(", ");
            emit(a, out);
            out.push_str(", ");
            out.push('(');
            emit(&c.a, out);
            out.push_str(match c.op {
                Cmp::Lt => " < ",
                Cmp::Gt => " > ",
                Cmp::Le => " <= ",
                Cmp::Ge => " >= ",
                Cmp::Eq => " == ",
                Cmp::Ne => " != ",
            });
            emit(&c.b, out);
            out.push_str("))");
        }
    }
}

/// Generate the WGSL functions for a program.
pub fn generate(prog: &Program) -> String {
    let mut out = String::new();
    out.push_str("fn ipow(b: f32, n: i32) -> f32 {\n    var r = 1.0;\n    for (var i = 0; i < abs(n); i++) { r = r * b; }\n    return select(r, 1.0 / r, n < 0);\n}\n\n");
    let locals = |out: &mut String| {
        for (i, (name, e)) in prog.locals.iter().enumerate() {
            let _ = write!(out, "    let l{i} = ");
            emit(e, out);
            let _ = writeln!(out, "; // {name}");
        }
    };
    out.push_str("fn eq_step(s: vec4<f32>, u: f32) -> vec4<f32> {\n");
    locals(&mut out);
    let comps: Vec<String> = (0..4)
        .map(|i| match &prog.next[i] {
            Some(e) => {
                let mut t = String::new();
                emit(e, &mut t);
                t
            }
            None => format!("s.{}", ["x", "y", "z", "w"][i]),
        })
        .collect();
    let _ = writeln!(
        out,
        "    return vec4<f32>({}, {}, {}, {});\n}}\n",
        comps[0], comps[1], comps[2], comps[3]
    );
    out.push_str("fn eq_plot(s: vec4<f32>) -> vec3<f32> {\n");
    match &prog.plot {
        None => out.push_str("    return s.xyz;\n"),
        Some(p) => {
            // `u` is not available when plotting; bind it to zero.
            out.push_str("    let u = 0.0;\n");
            locals(&mut out);
            let c: Vec<String> = p
                .iter()
                .map(|e| {
                    let mut t = String::new();
                    emit(e, &mut t);
                    t
                })
                .collect();
            let _ = writeln!(out, "    return vec3<f32>({}, {}, {});", c[0], c[1], c[2]);
        }
    }
    out.push_str("}\n");
    out
}

/// Forward-mode code: SSA temporaries a_k (value) and b_k (derivative along `tv`).
struct Tangent {
    out: String,
    n: usize,
}

impl Tangent {
    fn tmp(&mut self, val: String, der: String) -> (String, String) {
        let i = self.n;
        self.n += 1;
        let _ = writeln!(self.out, "    let a{i} = {val};\n    let b{i} = {der};");
        (format!("a{i}"), format!("b{i}"))
    }

    fn cond(&mut self, c: &crate::expr::Cond) -> String {
        let (a, _) = self.e(&c.a);
        let (b, _) = self.e(&c.b);
        let op = match c.op {
            Cmp::Lt => "<",
            Cmp::Gt => ">",
            Cmp::Le => "<=",
            Cmp::Ge => ">=",
            Cmp::Eq => "==",
            Cmp::Ne => "!=",
        };
        format!("({a} {op} {b})")
    }

    fn e(&mut self, e: &Expr) -> (String, String) {
        match e {
            Expr::Const(v) => (format!("({})", lit(*v)), "0.0".into()),
            Expr::Param(i) => (param(*i), "0.0".into()),
            Expr::State(i) => {
                let c = ["x", "y", "z", "w"][*i];
                (format!("s.{c}"), format!("tv.{c}"))
            }
            Expr::Local(i) => (format!("l{i}"), format!("dl{i}")),
            Expr::Rand => ("u".into(), "0.0".into()),
            Expr::Neg(a) => {
                let (x, d) = self.e(a);
                self.tmp(format!("-({x})"), format!("-({d})"))
            }
            Expr::Add(a, b) | Expr::Sub(a, b) | Expr::Mul(a, b) | Expr::Div(a, b) => {
                let (x, dx) = self.e(a);
                let (y, dy) = self.e(b);
                match e {
                    Expr::Add(..) => self.tmp(format!("{x} + {y}"), format!("{dx} + {dy}")),
                    Expr::Sub(..) => self.tmp(format!("{x} - {y}"), format!("{dx} - {dy}")),
                    Expr::Mul(..) => {
                        self.tmp(format!("{x} * {y}"), format!("{dx} * {y} + {x} * {dy}"))
                    }
                    _ => self.tmp(
                        format!("{x} / {y}"),
                        format!("({dx} * {y} - {x} * {dy}) / ({y} * {y})"),
                    ),
                }
            }
            Expr::PowI(a, n) => {
                let (x, dx) = self.e(a);
                if *n == 0 {
                    return ("1.0".into(), "0.0".into());
                }
                self.tmp(
                    format!("ipow({x}, {n})"),
                    format!("{}.0 * ipow({x}, {}) * {dx}", n, n - 1),
                )
            }
            Expr::F1(f, a) => {
                let (x, d) = self.e(a);
                match f {
                    Func1::Sin => self.tmp(format!("sin({x})"), format!("cos({x}) * {d}")),
                    Func1::Cos => self.tmp(format!("cos({x})"), format!("-sin({x}) * {d}")),
                    Func1::Tan => self.tmp(
                        format!("tan({x})"),
                        format!("(1.0 + tan({x}) * tan({x})) * {d}"),
                    ),
                    Func1::Tanh => self.tmp(
                        format!("tanh({x})"),
                        format!("(1.0 - tanh({x}) * tanh({x})) * {d}"),
                    ),
                    Func1::Exp => self.tmp(format!("exp({x})"), format!("exp({x}) * {d}")),
                    Func1::Ln => self.tmp(format!("log({x})"), format!("{d} / {x}")),
                    Func1::Sqrt => self.tmp(
                        format!("sqrt({x})"),
                        format!("select(0.0, {d} / (2.0 * sqrt({x})), {x} > 0.0)"),
                    ),
                    Func1::Abs => self.tmp(format!("abs({x})"), format!("sign({x}) * {d}")),
                    Func1::Floor => self.tmp(format!("floor({x})"), "0.0".into()),
                    Func1::Sign => self.tmp(format!("sign({x})"), "0.0".into()),
                }
            }
            Expr::F2(f, a, b) => {
                let (x, dx) = self.e(a);
                let (y, dy) = self.e(b);
                match f {
                    Func2::Atan2 => self.tmp(format!("atan2({x}, {y})"), format!("({y} * {dx} - {x} * {dy}) / max({x} * {x} + {y} * {y}, 1e-30)")),
                    Func2::Min => self.tmp(format!("min({x}, {y})"), format!("select({dy}, {dx}, {x} <= {y})")),
                    Func2::Max => self.tmp(format!("max({x}, {y})"), format!("select({dy}, {dx}, {x} >= {y})")),
                    Func2::Pow => self.tmp(
                        format!("pow({x}, {y})"),
                        format!("pow({x}, {y}) * (select(0.0, {dy} * log(max({x}, 1e-30)), {dy} != 0.0) + {y} * {dx} / {x})"),
                    ),
                }
            }
            Expr::If(c, a, b) => {
                let cnd = self.cond(c);
                let (x, dx) = self.e(a);
                let (y, dy) = self.e(b);
                self.tmp(
                    format!("select({y}, {x}, {cnd})"),
                    format!("select({dy}, {dx}, {cnd})"),
                )
            }
        }
    }
}

/// `fn eq_step_t(s, tv, u) -> array<vec4<f32>, 2>`: next state and J·tv.
pub fn generate_tangent(prog: &Program) -> String {
    let mut t = Tangent {
        out: String::new(),
        n: 0,
    };
    t.out
        .push_str("fn eq_step_t(s: vec4<f32>, tv: vec4<f32>, u: f32) -> array<vec4<f32>, 2> {\n");
    for (i, (name, e)) in prog.locals.iter().enumerate() {
        let (x, d) = t.e(e);
        let _ = writeln!(t.out, "    let l{i} = {x}; // {name}\n    let dl{i} = {d};");
    }
    let mut vals = Vec::new();
    let mut ders = Vec::new();
    for i in 0..4 {
        let c = ["x", "y", "z", "w"][i];
        match &prog.next[i] {
            Some(e) => {
                let (x, d) = t.e(e);
                vals.push(x);
                ders.push(d);
            }
            None => {
                vals.push(format!("s.{c}"));
                ders.push(format!("tv.{c}"));
            }
        }
    }
    let _ = writeln!(
        t.out,
        "    return array<vec4<f32>, 2>(vec4<f32>({}, {}, {}, {}), vec4<f32>({}, {}, {}, {}));\n}}",
        vals[0], vals[1], vals[2], vals[3], ders[0], ders[1], ders[2], ders[3]
    );
    t.out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::parse;

    #[test]
    fn emits_select_in_wgsl_order() {
        let p = parse("param r\nx' = if(x > r, 1, 2)\ny' = y\nz' = z", &[]).unwrap();
        let w = generate(&p);
        assert!(w.contains("select(2.0, 1.0, (s.x > pv(0u)))"), "{w}");
    }

    #[test]
    fn literals_are_floats() {
        assert_eq!(lit(3.0), "3.0");
        assert_eq!(lit(-0.5), "-0.5");
        assert!(lit(1e-12).contains('e'));
    }
}
