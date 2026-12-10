//! Keyframe timeline: tracks of keys on project properties, evaluated at a time.
//!
//! ```toml
//! [timeline]
//! fps = 30
//! duration = 10
//! [[timeline.tracks]]
//! target = "param:b"            # parameter by name or index ("param:2")
//! keys = [{ t = 0, v = [28] }, { t = 10, v = [35] }]
//! [[timeline.tracks]]
//! target = "camera.yaw"         # degrees about the view's vertical axis
//! keys = [{ t = 0, v = [0] }, { t = 10, v = [360], ease = "linear" }]
//! ```
//!
//! Targets: `param:<name|index>`, `camera.rotation` (quaternion x y z w,
//! slerped), `camera.yaw`, `camera.pitch` (degrees, applied on top of the
//! rotation), `camera.zoom`, `camera.perspective`, `tone.exposure`,
//! `tone.gamma`, `volume.opacity`, `volume.haze`.

use crate::project::Project;
use glam::DQuat;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Ease {
    /// Catmull-Rom through neighbouring keys (C1 continuous).
    #[default]
    Smooth,
    Linear,
    /// Hold the previous key's value.
    Step,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Key {
    pub t: f64,
    pub v: Vec<f64>,
    /// Interpolation from this key to the next.
    #[serde(default)]
    pub ease: Ease,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Track {
    pub target: String,
    pub keys: Vec<Key>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Timeline {
    pub fps: f64,
    pub duration: f64,
    /// Fraction of a frame interval the shutter is open (motion blur).
    pub shutter: f64,
    /// Sub-frames sampled within the shutter interval.
    pub subframes: u32,
    pub tracks: Vec<Track>,
}

impl Default for Timeline {
    fn default() -> Self {
        Timeline {
            fps: 30.0,
            duration: 10.0,
            shutter: 0.5,
            subframes: 4,
            tracks: Vec::new(),
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum TimelineError {
    #[error("track '{0}': unknown target")]
    Target(String),
    #[error("track '{target}': expected {expected} values per key, got {got}")]
    Arity {
        target: String,
        expected: usize,
        got: usize,
    },
    #[error("track '{0}': no keys")]
    Empty(String),
}

fn arity(target: &str) -> usize {
    if target == "camera.rotation" { 4 } else { 1 }
}

impl Track {
    fn sorted(&self) -> Vec<&Key> {
        let mut k: Vec<&Key> = self.keys.iter().collect();
        k.sort_by(|a, b| a.t.total_cmp(&b.t));
        k
    }

    /// Scalar (or per-component) value at time t.
    pub fn eval(&self, t: f64) -> Vec<f64> {
        let k = self.sorted();
        if k.is_empty() {
            return vec![];
        }
        if t <= k[0].t || k.len() == 1 {
            return k[0].v.clone();
        }
        let last = k.len() - 1;
        if t >= k[last].t {
            return k[last].v.clone();
        }
        let i = k
            .iter()
            .rposition(|key| key.t <= t)
            .unwrap_or(0)
            .min(last - 1);
        let (a, b) = (k[i], k[i + 1]);
        let span = (b.t - a.t).max(1e-12);
        let u = (t - a.t) / span;
        let n = a.v.len().min(b.v.len());
        if self.target == "camera.rotation" && n == 4 {
            let qa = DQuat::from_xyzw(a.v[0], a.v[1], a.v[2], a.v[3]).normalize();
            let qb = DQuat::from_xyzw(b.v[0], b.v[1], b.v[2], b.v[3]).normalize();
            let s = match a.ease {
                Ease::Step => 0.0,
                Ease::Linear => u,
                Ease::Smooth => u * u * (3.0 - 2.0 * u),
            };
            let q = qa.slerp(qb, s);
            return vec![q.x, q.y, q.z, q.w];
        }
        (0..n)
            .map(|c| match a.ease {
                Ease::Step => a.v[c],
                Ease::Linear => a.v[c] + (b.v[c] - a.v[c]) * u,
                Ease::Smooth => {
                    // Cubic Hermite with Catmull-Rom tangents (non-uniform spacing).
                    let p0 = if i > 0 { Some(k[i - 1]) } else { None };
                    let p3 = if i + 2 <= last { Some(k[i + 2]) } else { None };
                    let m = |prev: Option<&Key>, cur: &Key, next: Option<&Key>| -> f64 {
                        match (prev, next) {
                            (Some(p), Some(nx)) => (nx.v[c] - p.v[c]) / (nx.t - p.t),
                            (None, Some(nx)) => (nx.v[c] - cur.v[c]) / (nx.t - cur.t),
                            (Some(p), None) => (cur.v[c] - p.v[c]) / (cur.t - p.t),
                            (None, None) => 0.0,
                        }
                    };
                    // Ends of the whole track get zero slope (ease in/out).
                    let ma = if p0.is_some() { m(p0, a, Some(b)) } else { 0.0 };
                    let mb = if p3.is_some() { m(Some(a), b, p3) } else { 0.0 };
                    let (u2, u3) = (u * u, u * u * u);
                    let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
                    let h10 = u3 - 2.0 * u2 + u;
                    let h01 = -2.0 * u3 + 3.0 * u2;
                    let h11 = u3 - u2;
                    h00 * a.v[c] + h10 * span * ma + h01 * b.v[c] + h11 * span * mb
                }
            })
            .collect()
    }
}

impl Timeline {
    pub fn frames(&self) -> u32 {
        (self.duration * self.fps).round().max(1.0) as u32
    }

    /// Check targets and key arity against a project.
    pub fn validate(&self, p: &Project) -> Result<(), TimelineError> {
        let names = p.equation.family.param_names();
        for tr in &self.tracks {
            if tr.keys.is_empty() {
                return Err(TimelineError::Empty(tr.target.clone()));
            }
            let ok = match tr.target.strip_prefix("param:") {
                Some(n) => {
                    names.iter().any(|x| x == n)
                        || n.parse::<usize>()
                            .map(|i| i < p.equation.params.len())
                            .unwrap_or(false)
                }
                None => [
                    "camera.rotation",
                    "camera.yaw",
                    "camera.pitch",
                    "camera.zoom",
                    "camera.perspective",
                    "tone.exposure",
                    "tone.gamma",
                    "volume.opacity",
                    "volume.haze",
                ]
                .contains(&tr.target.as_str()),
            };
            if !ok {
                return Err(TimelineError::Target(tr.target.clone()));
            }
            let a = arity(&tr.target);
            if let Some(k) = tr.keys.iter().find(|k| k.v.len() != a) {
                return Err(TimelineError::Arity {
                    target: tr.target.clone(),
                    expected: a,
                    got: k.v.len(),
                });
            }
        }
        Ok(())
    }

    /// The project as it is at time t (base project + track values).
    pub fn apply(&self, base: &Project, t: f64) -> Project {
        let mut p = base.clone();
        let names = p.equation.family.param_names();
        let (mut yaw, mut pitch) = (0.0f64, 0.0f64);
        for tr in &self.tracks {
            let v = tr.eval(t);
            if v.is_empty() {
                continue;
            }
            match tr.target.as_str() {
                "camera.rotation" if v.len() == 4 => p.camera.rotation = [v[0], v[1], v[2], v[3]],
                "camera.yaw" => yaw = v[0],
                "camera.pitch" => pitch = v[0],
                "camera.zoom" => p.camera.zoom = v[0],
                "camera.perspective" => p.camera.perspective = v[0],
                "tone.exposure" => p.render.tone.exposure = v[0],
                "tone.gamma" => p.render.tone.gamma = v[0],
                "volume.opacity" => p.render.volume.opacity = v[0],
                "volume.haze" => p.render.volume.haze = v[0],
                other => {
                    if let Some(n) = other.strip_prefix("param:") {
                        let idx = names.iter().position(|x| x == n).or_else(|| n.parse().ok());
                        if let Some(i) = idx
                            && i < p.equation.params.len()
                        {
                            p.equation.params[i] = v[0];
                        }
                    }
                }
            }
        }
        if yaw != 0.0 || pitch != 0.0 {
            let q = DQuat::from_rotation_x(pitch.to_radians())
                * DQuat::from_rotation_y(yaw.to_radians())
                * p.camera.quat();
            let q = q.normalize();
            p.camera.rotation = [q.x, q.y, q.z, q.w];
        }
        p
    }

    /// True when any track moves the camera orientation.
    pub fn rotates(&self) -> bool {
        self.tracks.iter().any(|t| {
            matches!(
                t.target.as_str(),
                "camera.rotation" | "camera.yaw" | "camera.pitch"
            )
        })
    }

    /// Insert or replace a key on a track (created if missing).
    pub fn set_key(&mut self, target: &str, t: f64, v: Vec<f64>) {
        let tr = match self.tracks.iter_mut().position(|x| x.target == target) {
            Some(i) => &mut self.tracks[i],
            None => {
                self.tracks.push(Track {
                    target: target.to_string(),
                    keys: Vec::new(),
                });
                self.tracks.last_mut().unwrap()
            }
        };
        match tr.keys.iter_mut().find(|k| (k.t - t).abs() < 1e-6) {
            Some(k) => k.v = v,
            None => tr.keys.push(Key {
                t,
                v,
                ease: Ease::Smooth,
            }),
        }
        tr.keys.sort_by(|a, b| a.t.total_cmp(&b.t));
    }

    /// Times of all keys, sorted and de-duplicated.
    pub fn key_times(&self) -> Vec<f64> {
        let mut v: Vec<f64> = self
            .tracks
            .iter()
            .flat_map(|t| t.keys.iter().map(|k| k.t))
            .collect();
        v.sort_by(|a, b| a.total_cmp(b));
        v.dedup_by(|a, b| (*a - *b).abs() < 1e-6);
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn track(target: &str, keys: &[(f64, f64)], ease: Ease) -> Track {
        Track {
            target: target.into(),
            keys: keys
                .iter()
                .map(|(t, v)| Key {
                    t: *t,
                    v: vec![*v],
                    ease,
                })
                .collect(),
        }
    }

    #[test]
    fn interpolation_hits_keys_and_eases() {
        let tr = track(
            "tone.exposure",
            &[(0.0, 1.0), (1.0, 3.0), (3.0, 2.0)],
            Ease::Smooth,
        );
        assert_eq!(tr.eval(-1.0), vec![1.0]);
        assert!((tr.eval(1.0)[0] - 3.0).abs() < 1e-12);
        assert_eq!(tr.eval(5.0), vec![2.0]);
        // Zero slope at the start (ease in): tiny change near t = 0.
        assert!(tr.eval(0.01)[0] - 1.0 < 0.001);
        let lin = track("x", &[(0.0, 0.0), (2.0, 4.0)], Ease::Linear);
        assert!((lin.eval(0.5)[0] - 1.0).abs() < 1e-12);
        let step = track("x", &[(0.0, 0.0), (2.0, 4.0)], Ease::Step);
        assert_eq!(step.eval(1.9), vec![0.0]);
    }

    #[test]
    fn smooth_is_c1_at_inner_key() {
        let tr = track("x", &[(0.0, 0.0), (1.0, 1.0), (3.0, 0.0)], Ease::Smooth);
        let h = 1e-5;
        let left = (tr.eval(1.0)[0] - tr.eval(1.0 - h)[0]) / h;
        let right = (tr.eval(1.0 + h)[0] - tr.eval(1.0)[0]) / h;
        assert!((left - right).abs() < 1e-3, "{left} {right}");
    }

    #[test]
    fn applies_to_project() {
        let base = Project::from_toml(
            "[equation]\nfamily = \"lorenz\"\nparams = [10.0, 28.0, 2.667, 0.005]\n",
        )
        .unwrap();
        let mut tl = Timeline::default();
        tl.set_key("param:b", 0.0, vec![28.0]);
        tl.set_key("param:b", 10.0, vec![38.0]);
        tl.set_key("camera.yaw", 0.0, vec![0.0]);
        tl.set_key("camera.yaw", 10.0, vec![180.0]);
        tl.validate(&base).unwrap();
        let p = tl.apply(&base, 10.0);
        assert_eq!(p.equation.params[1], 38.0);
        // 180 degrees about y: quaternion (0, 1, 0, 0) up to sign.
        assert!((p.camera.rotation[1].abs() - 1.0).abs() < 1e-9);
        assert!(tl.rotates());
        let mut bad = tl.clone();
        bad.set_key("param:nope", 0.0, vec![1.0]);
        assert!(bad.validate(&base).is_err());
    }
}
