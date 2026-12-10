//! Built-in attractor families, expressed in the equation language.
//!
//! Formulas are transcribed from the equation images in the Chaoscope 0.3.1
//! manual. Where the images leave a choice open, the choice made here is noted
//! at the family; exact Chaoscope fidelity is not a goal.

use crate::expr::{self, ParseError, Program};
use serde::{Deserialize, Serialize};
use std::fmt::Write;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum PolyFunction {
    #[default]
    Abs,
    Power,
    Sin,
}

/// Which equation, with the structural options that change its shape.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "family", rename_all = "snake_case")]
pub enum Family {
    ChaoticFlow,
    Icon,
    Ifs {
        matrices: usize,
        /// Raw affine coefficients (12 per map + probability) instead of transforms.
        #[serde(default)]
        coefficients: bool,
    },
    Julia,
    Lorenz,
    Lorenz84,
    Pickover,
    PolynomialA,
    PolynomialB,
    PolynomialC,
    PolynomialSprott {
        order: usize,
    },
    PolynomialFunc {
        function: PolyFunction,
    },
    Unravel,
    Custom {
        source: String,
    },
}

/// A family instantiated with parameter values, ready to compile.
#[derive(Debug, Clone)]
pub struct Built {
    pub source: String,
    /// Parameter names of the compiled program, in order.
    pub param_names: Vec<String>,
    /// Values for those parameters (may be derived from the user-facing values).
    pub values: Vec<f64>,
    /// Suggested initial state for the reference orbit.
    pub initial: [f64; 4],
}

impl Built {
    pub fn compile(&self) -> Result<Program, ParseError> {
        expr::parse(&self.source, &self.param_names)
    }
}

#[derive(Debug, thiserror::Error)]
pub enum BuildError {
    #[error("{family} expects {expected} parameters, got {got}")]
    ParamCount {
        family: &'static str,
        expected: usize,
        got: usize,
    },
    #[error("{0}")]
    Invalid(String),
}

fn names(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| s.to_string()).collect()
}

fn check(family: &'static str, params: &[f64], expected: usize) -> Result<(), BuildError> {
    if params.len() != expected {
        return Err(BuildError::ParamCount {
            family,
            expected,
            got: params.len(),
        });
    }
    Ok(())
}

impl Family {
    /// The built-in families with default structural options.
    pub fn builtin() -> Vec<Family> {
        vec![
            Family::ChaoticFlow,
            Family::Icon,
            Family::Ifs {
                matrices: 2,
                coefficients: false,
            },
            Family::Julia,
            Family::Lorenz,
            Family::Lorenz84,
            Family::Pickover,
            Family::PolynomialA,
            Family::PolynomialB,
            Family::PolynomialC,
            Family::PolynomialSprott { order: 2 },
            Family::PolynomialFunc {
                function: PolyFunction::Abs,
            },
            Family::Unravel,
        ]
    }

    pub fn label(&self) -> &'static str {
        match self {
            Family::ChaoticFlow => "chaotic_flow",
            Family::Icon => "icon",
            Family::Ifs { .. } => "ifs",
            Family::Julia => "julia",
            Family::Lorenz => "lorenz",
            Family::Lorenz84 => "lorenz_84",
            Family::Pickover => "pickover",
            Family::PolynomialA => "polynomial_a",
            Family::PolynomialB => "polynomial_b",
            Family::PolynomialC => "polynomial_c",
            Family::PolynomialSprott { .. } => "polynomial_sprott",
            Family::PolynomialFunc { .. } => "polynomial_func",
            Family::Unravel => "unravel",
            Family::Custom { .. } => "custom",
        }
    }

    /// User-facing parameter names, in the order Chaoscope stores them.
    pub fn param_names(&self) -> Vec<String> {
        match self {
            Family::ChaoticFlow => {
                let mut v = Vec::new();
                for i in 0..12 {
                    v.push(format!("m{i}"));
                    if i % 4 != 3 {
                        v.push(format!("m{i}_op"));
                    }
                }
                v.push("dt".into());
                v
            }
            Family::Icon => names(&["degree", "alpha", "beta", "lambda", "gamma", "omega"]),
            Family::Ifs {
                matrices,
                coefficients,
            } => {
                let mut v = Vec::new();
                for m in 0..*matrices {
                    if *coefficients {
                        for c in 0..12 {
                            v.push(format!("m{m}_c{c}"));
                        }
                    } else {
                        for k in ["rot_x", "rot_y", "rot_z", "scale_x", "scale_y", "scale_z"] {
                            v.push(format!("m{m}_{k}"));
                        }
                        for k in 0..6 {
                            v.push(format!("m{m}_shear{k}"));
                        }
                        for k in ["tr_x", "tr_y", "tr_z"] {
                            v.push(format!("m{m}_{k}"));
                        }
                    }
                    v.push(format!("m{m}_prob"));
                }
                v
            }
            Family::Julia => names(&["level", "c_real", "c_imag", "phi"]),
            Family::Lorenz => names(&["a", "b", "c", "dt"]),
            Family::Lorenz84 => names(&["a", "b", "f", "g", "dt"]),
            Family::Pickover => names(&["a", "b", "c", "d"]),
            Family::PolynomialA => (0..3).map(|i| format!("p{i}")).collect(),
            Family::PolynomialB => (0..6).map(|i| format!("p{i}")).collect(),
            Family::PolynomialC => (0..18).map(|i| format!("p{i}")).collect(),
            Family::PolynomialSprott { order } => (0..3 * sprott_monomials(*order).len())
                .map(|i| format!("p{i}"))
                .collect(),
            Family::PolynomialFunc { function } => {
                let n = match function {
                    PolyFunction::Abs => 21,
                    PolyFunction::Power => 24,
                    PolyFunction::Sin => 39,
                };
                (0..n).map(|i| format!("p{i}")).collect()
            }
            Family::Unravel => names(&["a", "e", "u", "l", "n", "v", "r"]),
            Family::Custom { source } => expr::parse(source, &[])
                .map(|p| p.params)
                .unwrap_or_default(),
        }
    }

    pub fn build(&self, params: &[f64]) -> Result<Built, BuildError> {
        let label = self.label();
        let expected = self.param_names().len();
        if !matches!(self, Family::Custom { .. }) {
            check(label, params, expected)?;
        }
        let default_init = [0.1, 0.1, 0.1, 0.0];
        let b = |source: String, param_names: Vec<String>, values: Vec<f64>| Built {
            source,
            param_names,
            values,
            initial: default_init,
        };
        Ok(match self {
            Family::Lorenz => b(
                "x' = x + a*dt*(y - x)\ny' = y + dt*(b*x - y - z*x)\nz' = z + dt*(x*y - c*z)\n".into(),
                self.param_names(),
                params.to_vec(),
            ),
            Family::Lorenz84 => b(
                "x' = x + dt*(-a*x - y^2 - z^2 + a*f)\ny' = y + dt*(-y + x*y - b*x*z + g)\nz' = z + dt*(-z + b*x*y + x*z)\n".into(),
                self.param_names(),
                params.to_vec(),
            ),
            Family::Pickover => b(
                "x' = sin(a*y) - z*cos(b*x)\ny' = z*sin(c*x) - cos(d*y)\nz' = sin(x)\n".into(),
                self.param_names(),
                params.to_vec(),
            ),
            Family::PolynomialA => b("x' = p0 + y - z*y\ny' = p1 + z - x*z\nz' = p2 + x - y*x\n".into(), self.param_names(), params.to_vec()),
            Family::PolynomialB => b(
                "x' = p0 + y - z*(p1 + y)\ny' = p2 + z - x*(p3 + z)\nz' = p4 + x - y*(p5 + x)\n".into(),
                self.param_names(),
                params.to_vec(),
            ),
            Family::PolynomialC => b(
                "x' = p0 + x*(p1 + p2*x + p3*y) + y*(p4 + p5*y)\n\
                 y' = p6 + y*(p7 + p8*y + p9*z) + z*(p10 + p11*z)\n\
                 z' = p12 + z*(p13 + p14*z + p15*x) + x*(p16 + p17*x)\n"
                    .into(),
                self.param_names(),
                params.to_vec(),
            ),
            Family::PolynomialSprott { order } => {
                if !(1..=6).contains(order) {
                    return Err(BuildError::Invalid(format!("Sprott order {order} outside 1..=6")));
                }
                let mons = sprott_monomials(*order);
                let mut src = String::new();
                for (row, var) in ["x", "y", "z"].iter().enumerate() {
                    let _ = write!(src, "{var}' = ");
                    for (k, m) in mons.iter().enumerate() {
                        if k > 0 {
                            src.push_str(" + ");
                        }
                        let _ = write!(src, "p{}", row * mons.len() + k);
                        for v in m {
                            let _ = write!(src, "*{v}");
                        }
                    }
                    src.push('\n');
                }
                b(src, self.param_names(), params.to_vec())
            }
            Family::PolynomialFunc { function } => {
                // Image reading: abs and power use 7 (8) coefficients per row; the power
                // exponent (P7, P15, P23) applies to the last |z| term only, as printed
                // (applying it to every |.| term makes the bundled sample escape).
                // Sin: the image prints P4*sin(P5 P6 x); read as P4*sin(P5*x + P6), the
                // reading under which the bundled sample is chaotic.
                let mut src = String::new();
                for (row, var) in ["x", "y", "z"].iter().enumerate() {
                    let o = row
                        * match function {
                            PolyFunction::Abs => 7,
                            PolyFunction::Power => 8,
                            PolyFunction::Sin => 13,
                        };
                    let p = |k: usize| format!("p{}", o + k);
                    let line = match function {
                        PolyFunction::Abs => format!(
                            "{var}' = {} + {}*x + {}*y + {}*z + {}*abs(x) + {}*abs(y) + {}*abs(z)",
                            p(0),
                            p(1),
                            p(2),
                            p(3),
                            p(4),
                            p(5),
                            p(6)
                        ),
                        PolyFunction::Power => format!(
                            "{var}' = {} + {}*x + {}*y + {}*z + {}*abs(x) + {}*abs(y) + {}*abs(z)^{}",
                            p(0),
                            p(1),
                            p(2),
                            p(3),
                            p(4),
                            p(5),
                            p(6),
                            p(7)
                        ),
                        PolyFunction::Sin => format!(
                            "{var}' = {} + {}*x + {}*y + {}*z + {}*sin({}*x + {}) + {}*sin({}*y + {}) + {}*sin({}*z + {})",
                            p(0),
                            p(1),
                            p(2),
                            p(3),
                            p(4),
                            p(5),
                            p(6),
                            p(7),
                            p(8),
                            p(9),
                            p(10),
                            p(11),
                            p(12)
                        ),
                    };
                    src.push_str(&line);
                    src.push('\n');
                }
                b(src, self.param_names(), params.to_vec())
            }
            Family::Icon => {
                // Field and Golubitsky's symmetric icons: `degree` is their n, so
                // r = (x + iy)^(n-1), and |v| is x^2 + y^2 (their z z-bar). This reading
                // makes the bundled sample and their published parameter sets chaotic.
                let src = "let r2 = x*x + y*y\n\
                           let th = atan2(y, x)\n\
                           let dm = degree - 1\n\
                           let rd = pow(r2, 0.5*dm)\n\
                           let rr = rd*cos(dm*th)\n\
                           let ri = rd*sin(dm*th)\n\
                           let p = lambda + alpha*r2 + beta*(x*rr - y*ri)\n\
                           x' = p*x + gamma*rr - omega*y\n\
                           y' = p*y - gamma*ri + omega*x\n\
                           z' = r2\n";
                b(src.into(), self.param_names(), params.to_vec())
            }
            Family::Julia => {
                // Inverse quaternion iteration z -> +-sqrt(z - c), with the sign drawn
                // at random each step (a random walk down Chaoscope's root tree).
                // The 4D point is shown in the 3D slice rotated by phi in the (z, w) plane.
                // `level` is kept for compatibility and does not affect this sampler.
                let src = "let a = x - c_real\n\
                           let b = y - c_imag\n\
                           let n = sqrt(a*a + b*b + z*z + w*w)\n\
                           let vn = sqrt(b*b + z*z + w*w)\n\
                           let sr = sqrt(max(0.5*(n + a), 0))\n\
                           let si = sqrt(max(0.5*(n - a), 0))\n\
                           let k = if(vn > 0.000001, si/vn, 0)\n\
                           let sg = if(u < 0.5, 1, -1)\n\
                           x' = sg*sr\n\
                           y' = sg*if(vn > 0.000001, k*b, si)\n\
                           z' = sg*k*z\n\
                           w' = sg*k*w\n\
                           plot = (x, y, z*cos(phi) + w*sin(phi))\n";
                let mut bt = b(src.into(), self.param_names(), params.to_vec());
                bt.initial = [0.5, 0.3, 0.2, 0.1];
                bt
            }
            Family::Unravel => {
                // The user-facing parameter "u" is renamed: `u` is the random number.
                // Components are updated in sequence (y uses the new x, z the new y);
                // the simultaneous reading collapses most bundled samples to a point.
                let src = "let nx = l*(z + a)\n\
                           let ny = n*(nx + e)\n\
                           let nz = v*(ny + uo)\n\
                           let m = sqrt(nx*nx + ny*ny + nz*nz)\n\
                           let p = if(m > r, 1 - r*(floor(m/r) + 1)/m, 1)\n\
                           x' = p*nx\n\
                           y' = p*ny\n\
                           z' = p*nz\n";
                b(src.into(), names(&["a", "e", "uo", "l", "n", "v", "r"]), params.to_vec())
            }
            Family::ChaoticFlow => {
                // Stored order: m0, op0, m1, op1, m2, op2, m3, m4, op4, ..., m11, dt.
                // Operand codes: 0 -> 1, 1 -> x, 2 -> y, 3 -> z.
                let mut m = [0.0; 12];
                let mut op = [0usize; 12];
                let mut k = 0;
                for i in 0..12 {
                    m[i] = params[k];
                    k += 1;
                    if i % 4 != 3 {
                        let code = params[k].round();
                        if !(0.0..=3.0).contains(&code) {
                            return Err(BuildError::Invalid(format!("chaotic_flow operand code {code} at m{i}")));
                        }
                        op[i] = code as usize;
                        k += 1;
                    }
                }
                let dt = params[k];
                let opname = ["1", "x", "y", "z"];
                let mut src = String::new();
                for (row, var) in ["x", "y", "z"].iter().enumerate() {
                    let base = row * 4;
                    let _ = writeln!(
                        src,
                        "{var}' = {var} + dt*(m{a}*{oa}*x + m{b}*{ob}*y + m{c}*{oc}*z + m{d})",
                        a = base,
                        b = base + 1,
                        c = base + 2,
                        d = base + 3,
                        oa = opname[op[base]],
                        ob = opname[op[base + 1]],
                        oc = opname[op[base + 2]],
                    );
                }
                let mut pn: Vec<String> = (0..12).map(|i| format!("m{i}")).collect();
                pn.push("dt".into());
                let mut vals = m.to_vec();
                vals.push(dt);
                b(src, pn, vals)
            }
            Family::Ifs { matrices, coefficients } => {
                let n = *matrices;
                if !(2..=8).contains(&n) {
                    return Err(BuildError::Invalid(format!("IFS needs 2 to 8 maps, got {n}")));
                }
                let per = if *coefficients { 13 } else { 16 };
                let mut coefs: Vec<[f64; 12]> = Vec::new();
                let mut probs = Vec::new();
                for i in 0..n {
                    let q = &params[i * per..(i + 1) * per];
                    if *coefficients {
                        coefs.push(std::array::from_fn(|k| q[k]));
                        probs.push(q[12].abs());
                    } else {
                        coefs.push(ifs_transform_to_coefficients(q));
                        probs.push(q[15].abs());
                    }
                }
                let total: f64 = probs.iter().sum();
                if total <= 0.0 {
                    return Err(BuildError::Invalid("IFS probabilities sum to zero".into()));
                }
                let mut cum = Vec::new();
                let mut acc = 0.0;
                for p in &probs {
                    acc += p / total;
                    cum.push(acc);
                }
                let mut pn = Vec::new();
                let mut vals = Vec::new();
                for (i, c) in coefs.iter().enumerate() {
                    for (k, v) in c.iter().enumerate() {
                        pn.push(format!("c{i}_{k}"));
                        vals.push(*v);
                    }
                    pn.push(format!("q{i}"));
                    vals.push(cum[i]);
                }
                let mut src = String::new();
                for (row, var) in ["x", "y", "z"].iter().enumerate() {
                    let term = |i: usize| format!("c{i}_{a}*x + c{i}_{b}*y + c{i}_{c}*z + c{i}_{d}", a = row * 3, b = row * 3 + 1, c = row * 3 + 2, d = 9 + row);
                    let mut e = term(n - 1);
                    for i in (0..n - 1).rev() {
                        e = format!("if(u < q{i}, {}, {})", term(i), e);
                    }
                    let _ = writeln!(src, "{var}' = {e}");
                }
                b(src, pn, vals)
            }
            Family::Custom { source } => {
                let prog = expr::parse(source, &[]).map_err(|e| BuildError::Invalid(e.to_string()))?;
                let mut v = params.to_vec();
                v.resize(prog.params.len(), 0.0);
                b(source.clone(), prog.params, v)
            }
        })
    }
}

/// Monomials of total degree <= n in Chaoscope's order: 1, x, x*x, x*y, x*z, y, y*y, y*z, z, z*z, ...
pub fn sprott_monomials(n: usize) -> Vec<Vec<&'static str>> {
    fn rec(
        vars_from: usize,
        deg_left: usize,
        prefix: &mut Vec<&'static str>,
        out: &mut Vec<Vec<&'static str>>,
    ) {
        out.push(prefix.clone());
        if deg_left == 0 {
            return;
        }
        for v in vars_from..3 {
            prefix.push(["x", "y", "z"][v]);
            rec(v, deg_left - 1, prefix, out);
            prefix.pop();
        }
    }
    let mut out = Vec::new();
    rec(0, n, &mut Vec::new(), &mut out);
    out
}

/// Affine map from Chaoscope's transform form: rotations (rad), scales, six
/// shears, translation. Composition chosen here: M = Rz * Ry * Rx * Shear * Scale.
/// Returns [m0..m8 row-major, t0, t1, t2].
pub fn ifs_transform_to_coefficients(q: &[f64]) -> [f64; 12] {
    let (rx, ry, rz) = (q[0], q[1], q[2]);
    let (sx, sy, sz) = (q[3], q[4], q[5]);
    let sh = &q[6..12];
    let rxm = [
        [1.0, 0.0, 0.0],
        [0.0, rx.cos(), -rx.sin()],
        [0.0, rx.sin(), rx.cos()],
    ];
    let rym = [
        [ry.cos(), 0.0, ry.sin()],
        [0.0, 1.0, 0.0],
        [-ry.sin(), 0.0, ry.cos()],
    ];
    let rzm = [
        [rz.cos(), -rz.sin(), 0.0],
        [rz.sin(), rz.cos(), 0.0],
        [0.0, 0.0, 1.0],
    ];
    let shm = [
        [1.0, sh[0], sh[1]],
        [sh[2], 1.0, sh[3]],
        [sh[4], sh[5], 1.0],
    ];
    let scm = [[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, sz]];
    let mul = |a: [[f64; 3]; 3], b: [[f64; 3]; 3]| -> [[f64; 3]; 3] {
        std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
    };
    let m = mul(mul(mul(mul(rzm, rym), rxm), shm), scm);
    [
        m[0][0], m[0][1], m[0][2], m[1][0], m[1][1], m[1][2], m[2][0], m[2][1], m[2][2], q[12],
        q[13], q[14],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sprott_counts_match_manual() {
        assert_eq!(sprott_monomials(2).len(), 10);
        assert_eq!(3 * sprott_monomials(5).len(), 168);
        let m2: Vec<String> = sprott_monomials(2).iter().map(|m| m.join("")).collect();
        assert_eq!(
            m2,
            vec!["", "x", "xx", "xy", "xz", "y", "yy", "yz", "z", "zz"]
        );
    }

    #[test]
    fn param_counts_match_manual() {
        assert_eq!(Family::ChaoticFlow.param_names().len(), 22);
        assert_eq!(Family::Unravel.param_names().len(), 7);
        assert_eq!(
            Family::Ifs {
                matrices: 8,
                coefficients: false
            }
            .param_names()
            .len(),
            128
        );
        assert_eq!(
            Family::PolynomialFunc {
                function: PolyFunction::Sin
            }
            .param_names()
            .len(),
            39
        );
    }

    #[test]
    fn every_family_compiles() {
        let fams = [
            Family::ChaoticFlow,
            Family::Icon,
            Family::Ifs {
                matrices: 3,
                coefficients: false,
            },
            Family::Ifs {
                matrices: 2,
                coefficients: true,
            },
            Family::Julia,
            Family::Lorenz,
            Family::Lorenz84,
            Family::Pickover,
            Family::PolynomialA,
            Family::PolynomialB,
            Family::PolynomialC,
            Family::PolynomialSprott { order: 5 },
            Family::PolynomialFunc {
                function: PolyFunction::Abs,
            },
            Family::PolynomialFunc {
                function: PolyFunction::Power,
            },
            Family::PolynomialFunc {
                function: PolyFunction::Sin,
            },
            Family::Unravel,
        ];
        for f in fams {
            let n = f.param_names().len();
            let mut p = vec![0.5; n];
            if f == Family::ChaoticFlow {
                for (i, name) in f.param_names().iter().enumerate() {
                    if name.ends_with("_op") {
                        p[i] = 1.0;
                    }
                }
            }
            let built = f.build(&p).unwrap_or_else(|e| panic!("{}: {e}", f.label()));
            let prog = built
                .compile()
                .unwrap_or_else(|e| panic!("{}: {e}\n{}", f.label(), built.source));
            assert_eq!(prog.params.len(), built.values.len(), "{}", f.label());
            let _ = crate::wgsl::generate(&prog);
        }
    }
}
