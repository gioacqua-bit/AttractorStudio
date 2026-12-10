//! Double-precision CPU reference: orbit sampling, seed pools, Lyapunov
//! exponent, and a low-resolution density histogram for cross-checking the GPU.

use crate::camera::View;
use crate::eval::Evaluator;
use crate::expr::Program;
use crate::rng::Pcg32;
use rayon::prelude::*;

/// Squared state norm above which an orbit is treated as escaping.
pub const ESCAPE_R2: f64 = 1e10;

/// Negated comparison on purpose: NaN also counts as escaped.
#[inline]
#[allow(clippy::neg_cmp_op_on_partial_ord)]
pub fn escaped(s: &[f64; 4]) -> bool {
    let m = s[0] * s[0] + s[1] * s[1] + s[2] * s[2] + s[3] * s[3];
    !(m < ESCAPE_R2)
}

#[derive(Debug, Clone)]
pub struct OrbitSample {
    /// States on the attractor (after the transient).
    pub states: Vec<[f64; 4]>,
    /// Plotted points for the same states.
    pub points: Vec<[f64; 3]>,
}

#[derive(Debug, thiserror::Error)]
pub enum OrbitError {
    #[error("no attractor: every trial orbit escaped to infinity")]
    Escapes,
    #[error("no attractor: orbits collapse onto a fixed point")]
    FixedPoint,
}

/// Iterate from `initial` (and jittered restarts) until an orbit survives the
/// transient, then collect `n` samples, keeping every `stride`-th state.
pub fn sample_orbit(
    prog: &Program,
    params: &[f64],
    initial: [f64; 4],
    transient: usize,
    n: usize,
    stride: usize,
    seed: u64,
) -> Result<OrbitSample, OrbitError> {
    let ev = Evaluator::new(prog, params);
    let mut rng = Pcg32::new(seed, 7);
    let mut scratch = Vec::new();
    for trial in 0..32 {
        let mut s = initial;
        if trial > 0 {
            let r = 0.5 * trial as f64;
            for c in s.iter_mut().take(if prog.uses_w { 4 } else { 3 }) {
                *c += (rng.next_f64() - 0.5) * r;
            }
        }
        let mut ok = true;
        for _ in 0..transient {
            s = ev.step(s, rng.next_f64(), &mut scratch);
            if escaped(&s) {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }
        let mut states = Vec::with_capacity(n);
        let mut points = Vec::with_capacity(n);
        let mut k = 0;
        while states.len() < n {
            s = ev.step(s, rng.next_f64(), &mut scratch);
            if escaped(&s) {
                ok = false;
                break;
            }
            k += 1;
            if k % stride.max(1) == 0 {
                states.push(s);
                points.push(ev.plot(s, 0.0, &mut scratch));
            }
        }
        if !ok {
            continue;
        }
        // Detect collapse onto a fixed point (all samples identical to ~1e-9).
        let first = points[0];
        let spread = points
            .iter()
            .map(|p| (p[0] - first[0]).abs() + (p[1] - first[1]).abs() + (p[2] - first[2]).abs())
            .fold(0.0, f64::max);
        if spread < 1e-9 {
            return Err(OrbitError::FixedPoint);
        }
        return Ok(OrbitSample { states, points });
    }
    Err(OrbitError::Escapes)
}

/// Largest Lyapunov exponent (natural log per iteration), Benettin method with
/// the forward-mode Jacobian.
pub fn lyapunov(
    prog: &Program,
    params: &[f64],
    start: [f64; 4],
    steps: usize,
    seed: u64,
) -> Option<f64> {
    let ev = Evaluator::new(prog, params);
    let mut rng = Pcg32::new(seed, 11);
    let mut s = start;
    let dim = if prog.uses_w { 4 } else { 3 };
    let mut v = [1.0, 1.0, 1.0, if dim == 4 { 1.0 } else { 0.0 }];
    let n0 = (v.iter().map(|a| a * a).sum::<f64>()).sqrt();
    v.iter_mut().for_each(|a| *a /= n0);
    let mut scratch = Vec::new();
    let mut sum = 0.0;
    for _ in 0..steps {
        let (ns, j) = ev.step_jacobian(s, rng.next_f64(), &mut scratch);
        let mut nv = [0.0; 4];
        for i in 0..dim {
            for k in 0..dim {
                nv[i] += j[i][k] * v[k];
            }
        }
        let norm = nv.iter().map(|a| a * a).sum::<f64>().sqrt();
        if !norm.is_finite() || norm == 0.0 || escaped(&ns) {
            return None;
        }
        sum += norm.ln();
        for i in 0..4 {
            v[i] = nv[i] / norm;
        }
        s = ns;
    }
    Some(sum / steps as f64)
}

/// CPU density histogram (bilinear splat, same convention as the GPU),
/// parallel over independent orbits started from `seeds`.
pub fn histogram(
    prog: &Program,
    params: &[f64],
    seeds: &[[f64; 4]],
    view: &View,
    iterations: u64,
    orbits: usize,
    seed: u64,
) -> Vec<f64> {
    let npix = (view.width * view.height) as usize;
    let per = iterations / orbits as u64;
    let parts: Vec<Vec<f64>> = (0..orbits)
        .into_par_iter()
        .map(|o| {
            let ev = Evaluator::new(prog, params);
            let mut rng = Pcg32::new(seed, 1000 + o as u64);
            let mut h = vec![0.0f64; npix];
            let mut scratch = Vec::new();
            let mut s = seeds[(rng.next_u32() as usize) % seeds.len()];
            for _ in 0..64 {
                s = ev.step(s, rng.next_f64(), &mut scratch);
            }
            for _ in 0..per {
                s = ev.step(s, rng.next_f64(), &mut scratch);
                if escaped(&s) {
                    s = seeds[(rng.next_u32() as usize) % seeds.len()];
                    continue;
                }
                let p = ev.plot(s, 0.0, &mut scratch);
                if let Some((x, y, _)) = view.project(p) {
                    splat(&mut h, view.width, view.height, x, y, 1.0);
                }
            }
            h
        })
        .collect();
    let mut out = vec![0.0; npix];
    for p in parts {
        for (o, v) in out.iter_mut().zip(p) {
            *o += v;
        }
    }
    out
}

#[inline]
pub fn splat(h: &mut [f64], w: u32, hgt: u32, x: f64, y: f64, weight: f64) {
    let fx = x - 0.5;
    let fy = y - 0.5;
    let ix = fx.floor();
    let iy = fy.floor();
    let tx = fx - ix;
    let ty = fy - iy;
    let (ix, iy) = (ix as i64, iy as i64);
    if ix < 0 || iy < 0 || ix + 1 >= w as i64 || iy + 1 >= hgt as i64 {
        return;
    }
    let i = (iy as usize) * w as usize + ix as usize;
    let wd = w as usize;
    h[i] += weight * (1.0 - tx) * (1.0 - ty);
    h[i + 1] += weight * tx * (1.0 - ty);
    h[i + wd] += weight * (1.0 - tx) * ty;
    h[i + wd + 1] += weight * tx * ty;
}

/// Total-variation distance between two non-negative histograms after normalisation.
pub fn tv_distance(a: &[f64], b: &[f64]) -> f64 {
    let sa: f64 = a.iter().sum();
    let sb: f64 = b.iter().sum();
    if sa <= 0.0 || sb <= 0.0 {
        return 1.0;
    }
    0.5 * a
        .iter()
        .zip(b)
        .map(|(x, y)| (x / sa - y / sb).abs())
        .sum::<f64>()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::Family;

    #[test]
    fn lorenz_is_chaotic() {
        let b = Family::Lorenz
            .build(&[10.0, 28.0, 8.0 / 3.0, 0.005])
            .unwrap();
        let p = b.compile().unwrap();
        let o = sample_orbit(&p, &b.values, b.initial, 2000, 100, 10, 1).unwrap();
        let l = lyapunov(&p, &b.values, o.states[50], 200_000, 2).unwrap();
        // Continuous-time exponent is about 0.906 per unit time.
        let per_time = l / 0.005;
        assert!(
            (per_time - 0.9).abs() < 0.1,
            "lambda per unit time {per_time}"
        );
    }

    #[test]
    fn escaping_map_reports_escape() {
        let src = "x' = 2*x + 1\ny' = y\nz' = z";
        let p = crate::expr::parse(src, &[]).unwrap();
        assert!(matches!(
            sample_orbit(&p, &[], [0.1; 4], 1000, 10, 1, 0),
            Err(OrbitError::Escapes)
        ));
    }
}
