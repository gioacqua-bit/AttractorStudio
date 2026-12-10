//! Import of Chaoscope 0.3 project files (`.csproj`, `.csattr`).
//!
//! The grammar: lowercase keywords; blocks in `{ }`; values; value arrays in
//! `< >` separated by commas; enumerated identifiers; strings in quotes;
//! single-keyword switches. The import is a convenience: parameters, rotation,
//! size and gradient carry over; framing is re-fitted and the look uses the
//! new tone mapping unless `chaoscope_look` is requested.

use crate::camera::Camera;
use crate::families::{Family, PolyFunction};
use crate::project::{Equation, Info, Mode, Project, Render};
use crate::tonemap::{Curve, Tone};
use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Num(f64),
    Array(Vec<f64>),
    Ident(String),
    Str(String),
    Switch,
    Block(Block),
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Block {
    pub entries: Vec<(String, Value)>,
}

impl Block {
    pub fn get(&self, k: &str) -> Option<&Value> {
        self.entries.iter().find(|(n, _)| n == k).map(|(_, v)| v)
    }
    pub fn all<'a>(&'a self, k: &'a str) -> impl Iterator<Item = &'a Value> + 'a {
        self.entries
            .iter()
            .filter(move |(n, _)| n == k)
            .map(|(_, v)| v)
    }
    pub fn num(&self, k: &str) -> Option<f64> {
        match self.get(k) {
            Some(Value::Num(v)) => Some(*v),
            _ => None,
        }
    }
    pub fn arr(&self, k: &str) -> Option<&[f64]> {
        match self.get(k) {
            Some(Value::Array(v)) => Some(v),
            _ => None,
        }
    }
    pub fn ident(&self, k: &str) -> Option<&str> {
        match self.get(k) {
            Some(Value::Ident(v)) => Some(v),
            _ => None,
        }
    }
    pub fn string(&self, k: &str) -> Option<&str> {
        match self.get(k) {
            Some(Value::Str(v)) => Some(v),
            _ => None,
        }
    }
    pub fn block(&self, k: &str) -> Option<&Block> {
        match self.get(k) {
            Some(Value::Block(b)) => Some(b),
            _ => None,
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ImportError {
    #[error("syntax error near byte {0}: {1}")]
    Syntax(usize, String),
    #[error("missing '{0}'")]
    Missing(&'static str),
    #[error("unsupported attractor type '{0}'")]
    UnknownType(String),
    #[error(transparent)]
    Build(#[from] crate::families::BuildError),
}

struct Lexer<'a> {
    s: &'a [u8],
    i: usize,
}

impl Lexer<'_> {
    fn ws(&mut self) {
        while self.i < self.s.len() && (self.s[self.i] as char).is_whitespace() {
            self.i += 1;
        }
    }
    fn word(&mut self) -> String {
        let st = self.i;
        while self.i < self.s.len()
            && ((self.s[self.i] as char).is_ascii_alphanumeric() || self.s[self.i] == b'_')
        {
            self.i += 1;
        }
        String::from_utf8_lossy(&self.s[st..self.i]).into_owned()
    }
    fn number(&mut self) -> Result<f64, ImportError> {
        let st = self.i;
        while self.i < self.s.len()
            && matches!(
                self.s[self.i],
                b'0'..=b'9' | b'.' | b'-' | b'+' | b'e' | b'E'
            )
        {
            self.i += 1;
        }
        let t = String::from_utf8_lossy(&self.s[st..self.i]);
        t.parse()
            .map_err(|_| ImportError::Syntax(st, format!("bad number '{t}'")))
    }
    fn block_body(&mut self, closing: Option<u8>) -> Result<Block, ImportError> {
        let mut b = Block::default();
        loop {
            self.ws();
            if self.i >= self.s.len() {
                if closing.is_some() {
                    return Err(ImportError::Syntax(self.i, "unclosed block".into()));
                }
                return Ok(b);
            }
            if Some(self.s[self.i]) == closing {
                self.i += 1;
                return Ok(b);
            }
            let key = self.word();
            if key.is_empty() {
                return Err(ImportError::Syntax(
                    self.i,
                    format!("unexpected '{}'", self.s[self.i] as char),
                ));
            }
            // Value on the same line, if any.
            while self.i < self.s.len() && (self.s[self.i] == b' ' || self.s[self.i] == b'\t') {
                self.i += 1;
            }
            let v = match self.s.get(self.i) {
                Some(b'{') => {
                    self.i += 1;
                    Value::Block(self.block_body(Some(b'}'))?)
                }
                Some(b'<') => {
                    self.i += 1;
                    let mut v = Vec::new();
                    loop {
                        self.ws();
                        if self.s.get(self.i) == Some(&b'>') {
                            self.i += 1;
                            break;
                        }
                        v.push(self.number()?);
                        self.ws();
                        if self.s.get(self.i) == Some(&b',') {
                            self.i += 1;
                        }
                    }
                    Value::Array(v)
                }
                Some(b'"') => {
                    self.i += 1;
                    let st = self.i;
                    while self.i < self.s.len() && self.s[self.i] != b'"' {
                        self.i += 1;
                    }
                    let t = String::from_utf8_lossy(&self.s[st..self.i]).into_owned();
                    self.i += 1;
                    Value::Str(t)
                }
                Some(c) if c.is_ascii_digit() || *c == b'-' || *c == b'.' => {
                    Value::Num(self.number()?)
                }
                Some(c) if c.is_ascii_alphabetic() => Value::Ident(self.word()),
                _ => Value::Switch,
            };
            b.entries.push((key, v));
        }
    }
}

pub fn parse(src: &str) -> Result<Block, ImportError> {
    Lexer {
        s: src.as_bytes(),
        i: 0,
    }
    .block_body(None)
}

fn family_from(att: &Block) -> Result<Family, ImportError> {
    let t = att
        .ident("type")
        .ok_or(ImportError::Missing("attractor.type"))?;
    Ok(match t {
        "chaotic_flow" => Family::ChaoticFlow,
        "icon" => Family::Icon,
        "ifs" => Family::Ifs {
            matrices: att.num("matrices").unwrap_or(4.0) as usize,
            coefficients: att.get("coefficients").is_some(),
        },
        "julia" => Family::Julia,
        "lorenz" => Family::Lorenz,
        "lorenz_84" => Family::Lorenz84,
        "pickover" => Family::Pickover,
        "polynomial_a" => Family::PolynomialA,
        "polynomial_b" => Family::PolynomialB,
        "polynomial_c" => Family::PolynomialC,
        "polynomial_sprott" => Family::PolynomialSprott {
            order: att.num("order").unwrap_or(2.0) as usize,
        },
        "polynomial_func" => Family::PolynomialFunc {
            function: match att.ident("function") {
                Some("power") => PolyFunction::Power,
                Some("sin") => PolyFunction::Sin,
                _ => PolyFunction::Abs,
            },
        },
        "unravel" => Family::Unravel,
        other => return Err(ImportError::UnknownType(other.to_string())),
    })
}

/// Convert a Chaoscope project into a native project.
pub fn import(src: &str, chaoscope_look: bool) -> Result<Project, ImportError> {
    let root = parse(src)?;
    let att = root
        .block("attractor")
        .ok_or(ImportError::Missing("attractor"))?;
    let family = family_from(att)?;
    let params = att
        .arr("parameters")
        .ok_or(ImportError::Missing("attractor.parameters"))?
        .to_vec();
    family.build(&params)?; // validate now
    let mut info = Info::default();
    if let Some(i) = root.block("info") {
        info.author = i.string("author").unwrap_or_default().to_string();
        info.imported_from = format!("Chaoscope {}", i.string("version").unwrap_or("?"));
    }
    let mut camera = Camera::default();
    let mut render = Render::default();
    if let Some(it) = att.num("iterations") {
        render.iterations = it;
    }
    if let Some(v) = root.block("view") {
        render.mode = match v.ident("mode") {
            Some("liquid") => Mode::Liquid,
            Some("light") => Mode::Light,
            Some("plasma") => Mode::Plasma,
            Some("solid") => Mode::Solid,
            _ => Mode::Gas,
        };
        if let (Some(w), Some(h)) = (v.num("width"), v.num("height")) {
            render.width = w as u32;
            render.height = h as u32;
        }
        if let Some(r) = v.arr("rotation")
            && r.len() == 4
        {
            camera.rotation = Camera::from_axis_angle([r[0], r[1], r[2]], r[3]);
        }
        // Gradient for Gas/Liquid: block with `variable color`.
        let grads: HashMap<String, Vec<f64>> = v
            .all("gradient")
            .filter_map(|g| match g {
                Value::Block(b) => Some((
                    b.ident("variable").unwrap_or("color").to_string(),
                    b.arr("colors")?.to_vec(),
                )),
                _ => None,
            })
            .collect();
        if let Some(c) = grads.get("color")
            && c.len() >= 8
        {
            render.stops = Some(
                c.chunks_exact(4)
                    .map(|q| [q[0], q[1], q[2], q[3]])
                    .collect(),
            );
        }
        // Light / Plasma: speed and angle gradients.
        let to_stops = |c: &Vec<f64>| -> Vec<crate::tonemap::Stop> {
            c.chunks_exact(4)
                .map(|q| [q[0], q[1], q[2], q[3]])
                .collect()
        };
        if let Some(c) = grads.get("speed").filter(|c| c.len() >= 8) {
            render.color.stops_a = Some(to_stops(c));
        }
        if let Some(c) = grads.get("angle").filter(|c| c.len() >= 8) {
            render.color.stops_b = Some(to_stops(c));
        }
        if chaoscope_look {
            render.tone = Tone {
                curve: Curve::Chaoscope,
                gamma: v.num("gamma").map(|g| 1.0 / g.max(1e-3)).unwrap_or(2.5),
                exposure: v.num("contrast").or(v.num("brightness")).unwrap_or(2.0),
                white_quantile: 1.0,
                white: None,
                mean: None,
            };
            render.density_estimation.enabled = false;
        }
    }
    Ok(Project {
        format: crate::project::FORMAT_VERSION,
        info,
        equation: Equation { family, params },
        camera,
        render,
        timeline: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const LORENZ: &str = "info {\n\tversion \"0.3.0\"\n\tauthor \"Nicolas Desprez\"\n}\nattractor {\n\ttype lorenz\n\titerations 200000000\n\tparameters <16.29, 11.426, 4.669, 0.058>\n}\nview {\n\tmode gas\n\twidth 640\n\theight 480\n\trotation <0.271810952747844, -0.947504429162189, 0.168386943330961, 2.05464886844655>\n\tgamma 0.1\n\tgradient {\n\t\tvariable color\n\t\tcolors <0, 1, 1, 1,\n\t\t        1, 0, 0, 0>\n\t}\n}\n";

    #[test]
    fn imports_lorenz() {
        let p = import(LORENZ, false).unwrap();
        assert_eq!(p.equation.family, Family::Lorenz);
        assert_eq!(p.equation.params, vec![16.29, 11.426, 4.669, 0.058]);
        assert_eq!((p.render.width, p.render.height), (640, 480));
        assert_eq!(p.render.stops.as_ref().unwrap().len(), 2);
        assert_eq!(p.info.author, "Nicolas Desprez");
    }

    #[test]
    fn switch_and_exponent() {
        let b = parse(
            "attractor {\n type ifs\n matrices 2\n coefficients\n parameters <1e-3, -2.5E+1>\n}",
        )
        .unwrap();
        let a = b.block("attractor").unwrap();
        assert_eq!(a.get("coefficients"), Some(&Value::Switch));
        assert_eq!(a.arr("parameters").unwrap(), &[1e-3, -25.0]);
    }
}
