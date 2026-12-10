//! Attractor search: candidate generation, ranking and f64 verification.
//!
//! Candidates are the current parameters perturbed by `randomness` (relative,
//! per parameter), as in Chaoscope. The GPU measures each candidate (escape,
//! largest Lyapunov exponent, occupancy of a 16x16 grid in three projections);
//! the best are re-checked on the CPU in double precision.

use crate::expr::Program;
use crate::families::Family;
use crate::reference::{lyapunov, sample_orbit};
use crate::rng::Pcg32;

#[derive(Debug, Clone)]
pub struct SearchConfig {
    pub count: usize,
    /// Relative perturbation: p += randomness * (|p| + 0.2) * U(-1, 1).
    pub randomness: f64,
    pub keep: usize,
    /// Minimum largest Lyapunov exponent (per iteration).
    pub lambda_min: f64,
    /// Minimum occupied fraction of the projection grids.
    pub fill_min: f64,
    pub transient: u32,
    pub steps: u32,
    pub seed: u64,
    /// Parameter indices never changed (in addition to discrete ones).
    pub exclude: Vec<usize>,
}

impl Default for SearchConfig {
    fn default() -> Self {
        SearchConfig {
            count: 4096,
            randomness: 0.3,
            keep: 12,
            lambda_min: 1e-3,
            fill_min: 0.03,
            transient: 1000,
            steps: 4000,
            seed: 1,
            exclude: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Candidate {
    /// User-facing parameters (what the project stores).
    pub params: Vec<f64>,
    /// Program parameter values (what the kernel reads).
    pub values: Vec<f64>,
}

/// GPU measurement of one candidate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Measure {
    pub lambda: f32,
    pub fill: f32,
    pub extent: f32,
    /// 0 = bounded, 1 = escaped or not finite, 2 = collapsed to a point.
    pub status: u32,
}

#[derive(Debug, Clone)]
pub struct Found {
    pub params: Vec<f64>,
    pub lambda: f64,
    pub fill: f64,
}

/// Parameters that must not be perturbed: discrete switches and structure.
pub fn discrete(family: &Family) -> Vec<usize> {
    family
        .param_names()
        .iter()
        .enumerate()
        .filter(|(_, n)| n.ends_with("_op") || *n == "degree" || *n == "level")
        .map(|(i, _)| i)
        .collect()
}

/// Perturbed candidates sharing the base program (same compiled source).
pub fn candidates(
    family: &Family,
    base: &[f64],
    cfg: &SearchConfig,
) -> Result<(Program, [f64; 4], Vec<Candidate>), crate::scene::SceneError> {
    let b0 = family.build(base)?;
    let prog = b0.compile()?;
    let mut fixed = discrete(family);
    fixed.extend(&cfg.exclude);
    let mut rng = Pcg32::new(cfg.seed, 23);
    let mut out = Vec::with_capacity(cfg.count);
    let mut tries = 0;
    while out.len() < cfg.count && tries < cfg.count * 4 {
        tries += 1;
        let mut p = base.to_vec();
        for (i, v) in p.iter_mut().enumerate() {
            if !fixed.contains(&i) {
                *v += cfg.randomness * (v.abs() + 0.2) * (2.0 * rng.next_f64() - 1.0);
            }
        }
        if let Ok(b) = family.build(&p)
            && b.source == b0.source
        {
            out.push(Candidate {
                params: p,
                values: b.values,
            });
        }
    }
    Ok((prog, b0.initial, out))
}

/// Candidates passing the thresholds, best first (largest occupancy).
pub fn rank(cands: &[Candidate], measures: &[Measure], cfg: &SearchConfig) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..cands.len().min(measures.len()))
        .filter(|&i| {
            let m = measures[i];
            m.status == 0
                && m.lambda.is_finite()
                && (m.lambda as f64) > cfg.lambda_min
                && (m.fill as f64) > cfg.fill_min
        })
        .collect();
    idx.sort_by(|&a, &b| measures[b].fill.total_cmp(&measures[a].fill));
    idx
}

/// Reorders `order` so that the first entries are mutually distant in
/// parameter space: greedy, in rank order, each pick at least `min_dist`
/// away (max over parameters of |a - b| / (|base| + 0.2)) from earlier picks.
/// Skipped entries follow, still in rank order, as fallbacks.
pub fn diverse(order: &[usize], cands: &[Candidate], base: &[f64], min_dist: f64) -> Vec<usize> {
    let dist = |a: &[f64], b: &[f64]| {
        a.iter()
            .zip(b)
            .zip(base)
            .map(|((x, y), p)| (x - y).abs() / (p.abs() + 0.2))
            .fold(0.0, f64::max)
    };
    let (mut picked, mut rest) = (Vec::new(), Vec::new());
    for &i in order {
        if picked
            .iter()
            .all(|&j: &usize| dist(&cands[i].params, &cands[j].params) >= min_dist)
        {
            picked.push(i);
        } else {
            rest.push(i);
        }
    }
    picked.extend(rest);
    picked
}

/// Double-precision check: bounded, not collapsed, Lyapunov exponent above threshold.
pub fn verify(prog: &Program, values: &[f64], initial: [f64; 4], lambda_min: f64) -> Option<f64> {
    let o = sample_orbit(prog, values, initial, 5_000, 1_000, 4, 3).ok()?;
    let l = lyapunov(prog, values, o.states[o.states.len() / 2], 20_000, 4)?;
    (l > lambda_min).then_some(l)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diverse_separates_neighbours() {
        let c = |v: f64| Candidate {
            params: vec![v],
            values: vec![v],
        };
        let cands = vec![c(1.0), c(1.01), c(2.0), c(1.02)];
        assert_eq!(
            diverse(&[0, 1, 2, 3], &cands, &[1.0], 0.1),
            vec![0, 2, 1, 3]
        );
    }

    #[test]
    fn candidates_keep_structure_and_discrete_params() {
        let mut base = vec![0.5; Family::ChaoticFlow.param_names().len()];
        for i in discrete(&Family::ChaoticFlow) {
            base[i] = 2.0;
        }
        let cfg = SearchConfig {
            count: 50,
            ..Default::default()
        };
        let (_, _, c) = candidates(&Family::ChaoticFlow, &base, &cfg).unwrap();
        assert_eq!(c.len(), 50);
        for cand in &c {
            for i in discrete(&Family::ChaoticFlow) {
                assert_eq!(cand.params[i], 2.0);
            }
        }
        assert!(c.iter().any(|x| x.params[0] != 0.5));
    }

    #[test]
    fn ranking_filters_and_orders() {
        let cands: Vec<Candidate> = (0..4)
            .map(|_| Candidate {
                params: vec![],
                values: vec![],
            })
            .collect();
        let m = |l, f, s| Measure {
            lambda: l,
            fill: f,
            extent: 1.0,
            status: s,
        };
        let ms = [
            m(0.1, 0.2, 0),
            m(0.1, 0.5, 0),
            m(-0.1, 0.9, 0),
            m(0.1, 0.9, 1),
        ];
        assert_eq!(rank(&cands, &ms, &SearchConfig::default()), vec![1, 0]);
    }
}
