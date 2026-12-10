//! Camera: rotation, framing, optional perspective.

use glam::{DMat3, DQuat, DVec3};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Camera {
    /// Rotation as a quaternion [x, y, z, w].
    pub rotation: [f64; 4],
    /// World point at the image centre; `None` = fit to the attractor.
    pub center: Option<[f64; 3]>,
    /// Multiplier on the fitted scale (1 = attractor fills about 90% of the frame).
    pub zoom: f64,
    /// Explicit pixels per world unit at 1080 lines; overrides fitting when set.
    pub scale: Option<f64>,
    /// 0 = orthographic; > 0 = perspective strength (1 / camera distance in fitted units).
    pub perspective: f64,
}

impl Default for Camera {
    fn default() -> Self {
        Camera {
            rotation: [0.0, 0.0, 0.0, 1.0],
            center: None,
            zoom: 1.0,
            scale: None,
            perspective: 0.0,
        }
    }
}

impl Camera {
    pub fn quat(&self) -> DQuat {
        let r = self.rotation;
        let q = DQuat::from_xyzw(r[0], r[1], r[2], r[3]);
        if q.length_squared() > 0.0 {
            q.normalize()
        } else {
            DQuat::IDENTITY
        }
    }

    pub fn from_axis_angle(axis: [f64; 3], angle: f64) -> [f64; 4] {
        let a = DVec3::from(axis);
        let q = if a.length_squared() > 0.0 {
            DQuat::from_axis_angle(a.normalize(), angle)
        } else {
            DQuat::IDENTITY
        };
        [q.x, q.y, q.z, q.w]
    }
}

/// Resolved view used by renderers: p_screen = W/2 + s * R (p - c), y flipped.
#[derive(Debug, Clone, Copy)]
pub struct View {
    pub rot: DMat3,
    pub center: DVec3,
    /// Pixels per world unit.
    pub scale: f64,
    pub perspective: f64,
    pub width: u32,
    pub height: u32,
}

impl View {
    /// Project a world point; returns pixel coordinates (continuous) and view depth.
    #[inline]
    pub fn project(&self, p: [f64; 3]) -> Option<(f64, f64, f64)> {
        let v = self.rot * (DVec3::from(p) - self.center);
        let k = if self.perspective > 0.0 {
            let d = 1.0 - self.perspective * v.z * self.scale / (self.height as f64);
            if d < 0.05 {
                return None;
            }
            1.0 / d
        } else {
            1.0
        };
        let x = self.width as f64 * 0.5 + v.x * self.scale * k;
        let y = self.height as f64 * 0.5 - v.y * self.scale * k;
        Some((x, y, v.z))
    }
}

/// Fit a view to sample points: robust bounds (0.05% .. 99.95% quantiles).
pub fn fit_view(cam: &Camera, points: &[[f64; 3]], width: u32, height: u32) -> View {
    let rot = DMat3::from_quat(cam.quat());
    let (center, scale) = if points.is_empty() {
        (DVec3::ZERO, height as f64 * 0.25)
    } else {
        let mut xs: Vec<f64> = Vec::with_capacity(points.len());
        let mut ys: Vec<f64> = Vec::with_capacity(points.len());
        let mut zs: Vec<f64> = Vec::with_capacity(points.len());
        for p in points {
            let v = rot * DVec3::from(*p);
            xs.push(v.x);
            ys.push(v.y);
            zs.push(v.z);
        }
        let q = |v: &mut Vec<f64>, lo: f64, hi: f64| {
            v.sort_by(|a, b| a.total_cmp(b));
            let n = v.len();
            let a = v[((n as f64 - 1.0) * lo) as usize];
            let b = v[((n as f64 - 1.0) * hi) as usize];
            (a, b)
        };
        let (x0, x1) = q(&mut xs, 0.0005, 0.9995);
        let (y0, y1) = q(&mut ys, 0.0005, 0.9995);
        let (z0, z1) = q(&mut zs, 0.0005, 0.9995);
        let c_view = DVec3::new(0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1));
        let center = rot.transpose() * c_view;
        let w = (x1 - x0).max(1e-12);
        let h = (y1 - y0).max(1e-12);
        let s = 0.9 * (width as f64 / w).min(height as f64 / h);
        (center, s)
    };
    let center = cam.center.map(DVec3::from).unwrap_or(center);
    let scale = match cam.scale {
        Some(s) => s * height as f64 / 1080.0,
        None => scale,
    } * cam.zoom;
    View {
        rot,
        center,
        scale,
        perspective: cam.perspective,
        width,
        height,
    }
}
