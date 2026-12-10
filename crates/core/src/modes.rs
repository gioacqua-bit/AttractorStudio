//! Render modes: what the GPU accumulates per pixel and how it is resolved.
//!
//! | Mode   | Depth bins | Channels per bin            | Resolve                                  |
//! |--------|-----------:|-----------------------------|------------------------------------------|
//! | Gas    | 1          | density                     | density -> tone curve -> gradient        |
//! | Light  | 1          | density + RGB of sample colour | colour sum (or mean) -> tone on luminance |
//! | Liquid | D          | density                     | front-to-back emission-absorption, mono  |
//! | Plasma | D          | density + RGB               | front-to-back emission-absorption, colour|
//!
//! Sample colour = blend(gradient A(attribute A), gradient B(attribute B)), as
//! in Chaoscope's Light mode (speed gradient + angle gradient), generalised.

use crate::camera::View;
use crate::eval::Evaluator;
use crate::expr::Program;
use crate::project::Mode;
use crate::rng::Pcg32;
use crate::tonemap::{Stop, gradient_lut, gradient_preset};
use glam::DVec3;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Attribute {
    /// Distance between successive plotted points ("orbit speed").
    #[default]
    Speed,
    /// Turning angle between successive displacements.
    Angle,
    /// View depth (towards the viewer is larger).
    Depth,
    /// Vertical screen coordinate.
    Height,
    /// Distance from the view centre.
    Radius,
}

impl Attribute {
    pub fn index(self) -> u32 {
        match self {
            Attribute::Speed => 0,
            Attribute::Angle => 1,
            Attribute::Depth => 2,
            Attribute::Height => 3,
            Attribute::Radius => 4,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Blend {
    /// A + B (Chaoscope).
    #[default]
    Add,
    Multiply,
    /// (A + B) / 2.
    Mix,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Composite {
    /// Colours add up: dense regions get brighter and whiter (Chaoscope look).
    #[default]
    Sum,
    /// Brightness from density, hue from the mean sample colour.
    Mean,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ColorSettings {
    pub attr_a: Attribute,
    pub attr_b: Attribute,
    pub gradient_a: String,
    pub gradient_b: String,
    pub stops_a: Option<Vec<Stop>>,
    pub stops_b: Option<Vec<Stop>>,
    pub blend: Blend,
    pub composite: Composite,
}

impl Default for ColorSettings {
    fn default() -> Self {
        ColorSettings {
            attr_a: Attribute::Speed,
            attr_b: Attribute::Angle,
            gradient_a: "chaoscope_speed".into(),
            gradient_b: "chaoscope_angle".into(),
            stops_a: None,
            stops_b: None,
            blend: Blend::Add,
            composite: Composite::Sum,
        }
    }
}

impl ColorSettings {
    fn stops(name: &str, explicit: &Option<Vec<Stop>>) -> Vec<Stop> {
        explicit
            .clone()
            .or_else(|| gradient_preset(name))
            .unwrap_or_else(|| gradient_preset("mono").unwrap())
    }
    pub fn stops_a(&self) -> Vec<Stop> {
        Self::stops(&self.gradient_a, &self.stops_a)
    }
    pub fn stops_b(&self) -> Vec<Stop> {
        Self::stops(&self.gradient_b, &self.stops_b)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct VolumeSettings {
    /// Optical depth of a pixel at the white density level.
    pub opacity: f64,
    /// Depth slices per pixel for Liquid and Plasma.
    pub depth_bins: u32,
    /// Extra attenuation with depth (0 = none): emission scaled by exp(-haze * d), d in [0, 1] front to back.
    pub haze: f64,
}

impl Default for VolumeSettings {
    fn default() -> Self {
        VolumeSettings {
            opacity: 4.0,
            depth_bins: 24,
            haze: 0.0,
        }
    }
}

/// Solid mode: iso-surface of the smoothed density, one directional light.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SurfaceSettings {
    /// Iso level as a multiple of the mean non-zero smoothed density.
    pub iso: f64,
    /// Gaussian smoothing of the density grid (voxels).
    pub smoothing: f64,
    /// GGX roughness (0 = mirror, 1 = matte).
    pub roughness: f64,
    pub diffuse: [f64; 3],
    /// Colour of the parts turned away from the light.
    pub secondary: [f64; 3],
    pub specular: [f64; 3],
    pub ambient: [f64; 3],
    pub background: [f64; 3],
    /// Direction towards the light, in view space (x right, y up, z towards the viewer).
    pub light: [f64; 3],
    pub light_color: [f64; 3],
    /// Shadow darkness: optical depth per voxel at the iso level.
    pub shadow: f64,
    /// Ambient occlusion strength.
    pub occlusion: f64,
}

impl Default for SurfaceSettings {
    fn default() -> Self {
        SurfaceSettings {
            iso: 1.0,
            smoothing: 1.2,
            roughness: 0.3,
            diffuse: [0.85, 0.82, 0.78],
            secondary: [0.55, 0.28, 0.22],
            specular: [1.0, 1.0, 1.0],
            ambient: [0.22, 0.23, 0.27],
            background: [0.006, 0.006, 0.008],
            light: [-0.5, 0.7, 0.6],
            light_color: [1.3, 1.26, 1.2],
            shadow: 0.2,
            occlusion: 0.35,
        }
    }
}

/// Volumetric mode: single scattering from one directional light plus an
/// ambient term standing in for multiple scattering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MediumSettings {
    /// Extinction per voxel at the mean non-zero density.
    pub density: f64,
    /// Scattering albedo (0..1).
    pub albedo: f64,
    /// Henyey-Greenstein anisotropy (-1 back, 0 isotropic, 1 forward).
    pub anisotropy: f64,
    pub smoothing: f64,
    pub ambient: [f64; 3],
    pub background: [f64; 3],
    pub light: [f64; 3],
    pub light_color: [f64; 3],
    /// Tint the medium with the mono gradient by local density.
    pub tint: bool,
}

impl Default for MediumSettings {
    fn default() -> Self {
        MediumSettings {
            density: 0.08,
            albedo: 0.9,
            anisotropy: 0.4,
            smoothing: 0.8,
            ambient: [0.05, 0.06, 0.09],
            background: [0.0, 0.0, 0.0],
            light: [-0.4, 0.6, -0.7],
            light_color: [3.0, 2.85, 2.6],
            tint: true,
        }
    }
}

/// World-space box and resolution of the 3D density grid.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Grid {
    pub dims: [u32; 3],
    pub lo: [f32; 3],
    pub hi: [f32; 3],
}

impl Grid {
    pub fn voxels(&self) -> u64 {
        self.dims.iter().map(|d| *d as u64).product()
    }

    /// Fit a grid around sample points (0.05%..99.95% quantiles, 4% margin);
    /// voxels are close to cubic.
    pub fn fit(points: &[[f64; 3]], longest: u32) -> Grid {
        let mut lo = [0f32; 3];
        let mut hi = [1f32; 3];
        for c in 0..3 {
            let mut v: Vec<f64> = points.iter().map(|p| p[c]).collect();
            if v.is_empty() {
                continue;
            }
            v.sort_by(|a, b| a.total_cmp(b));
            let n = v.len() - 1;
            let (a, b) = (
                v[(n as f64 * 0.0005) as usize],
                v[(n as f64 * 0.9995) as usize],
            );
            let m = 0.04 * (b - a).max(1e-9);
            lo[c] = (a - m) as f32;
            hi[c] = (b + m) as f32;
        }
        let ext: Vec<f32> = (0..3).map(|c| hi[c] - lo[c]).collect();
        let emax = ext.iter().cloned().fold(0.0, f32::max).max(1e-12);
        let dims =
            std::array::from_fn(|c| ((longest as f32 * ext[c] / emax).round() as u32).max(8));
        Grid { dims, lo, hi }
    }
}

pub fn is_volume(mode: Mode) -> bool {
    matches!(mode, Mode::Solid | Mode::Volumetric)
}

/// Buffer layout on the GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout {
    pub bins: u32,
    pub channels: u32,
}

impl Layout {
    pub fn for_mode(mode: Mode, vol: &VolumeSettings) -> Layout {
        let d = vol.depth_bins.clamp(2, 64);
        match mode {
            Mode::Gas | Mode::Solid | Mode::Volumetric => Layout {
                bins: 1,
                channels: 1,
            },
            Mode::Light => Layout {
                bins: 1,
                channels: 4,
            },
            Mode::Liquid => Layout {
                bins: d,
                channels: 1,
            },
            // Plasma stores 4 channels per bin: half the bins keeps 1080p near 0.8 GB.
            Mode::Plasma => Layout {
                bins: (d / 2).max(2),
                channels: 4,
            },
        }
    }
    pub fn values_per_pixel(&self) -> u32 {
        self.bins * self.channels
    }
}

/// Everything the GPU kernel needs beyond the equation and the view.
#[derive(Debug, Clone)]
pub struct Setup {
    pub layout: Layout,
    /// View-depth range mapped onto the depth bins (near = high z).
    pub depth_range: [f32; 2],
    /// Attribute kinds for gradients A and B.
    pub attrs: [u32; 2],
    /// Normalisation range [lo, hi] for each attribute.
    pub ranges: [[f32; 2]; 2],
    pub blend: u32,
    /// 2 x 256 linear-RGB entries (A then B).
    pub lut: Vec<[f32; 4]>,
    /// Solid / Volumetric: accumulate into this 3D grid instead of the image.
    pub grid: Option<Grid>,
}

/// Attribute values of a short orbit, for normalisation ranges.
fn attribute_values(
    prog: &Program,
    params: &[f64],
    start: [f64; 4],
    view: &View,
    steps: usize,
) -> [Vec<f64>; 5] {
    let ev = Evaluator::new(prog, params);
    let mut rng = Pcg32::new(99, 1);
    let mut scratch = Vec::new();
    let mut s = start;
    let mut out: [Vec<f64>; 5] = Default::default();
    let mut prev: Option<DVec3> = None;
    let mut prev_d: Option<DVec3> = None;
    for _ in 0..steps {
        s = ev.step(s, rng.next_f64(), &mut scratch);
        if crate::reference::escaped(&s) {
            break;
        }
        let p = DVec3::from(ev.plot(s, 0.0, &mut scratch));
        let v = view.rot * (p - view.center);
        if let Some(q) = prev {
            let d = p - q;
            out[0].push(d.length());
            if let Some(pd) = prev_d {
                let c = d
                    .normalize_or_zero()
                    .dot(pd.normalize_or_zero())
                    .clamp(-1.0, 1.0);
                out[1].push(c.acos());
            }
            prev_d = Some(d);
        }
        out[2].push(v.z);
        out[3].push(v.y);
        out[4].push((p - view.center).length());
        prev = Some(p);
    }
    out
}

fn quantile_range(v: &mut [f64], lo: f64, hi: f64) -> [f32; 2] {
    if v.is_empty() {
        return [0.0, 1.0];
    }
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len() - 1;
    let a = v[(n as f64 * lo) as usize];
    let b = v[(n as f64 * hi) as usize];
    if b > a {
        [a as f32, b as f32]
    } else {
        [a as f32, a as f32 + 1.0]
    }
}

pub fn setup(
    mode: Mode,
    color: &ColorSettings,
    vol: &VolumeSettings,
    prog: &Program,
    params: &[f64],
    start: [f64; 4],
    view: &View,
) -> Setup {
    let layout = Layout::for_mode(mode, vol);
    let mut vals = attribute_values(prog, params, start, view, 100_000);
    let mut ranges = [[0.0, 1.0]; 2];
    for (i, a) in [color.attr_a, color.attr_b].iter().enumerate() {
        ranges[i] = quantile_range(&mut vals[a.index() as usize], 0.01, 0.99);
    }
    // Depth bins cover nearly the whole depth extent.
    let depth_range = quantile_range(&mut vals[2], 0.0005, 0.9995);
    let mut lut: Vec<[f32; 4]> = Vec::with_capacity(512);
    for stops in [color.stops_a(), color.stops_b()] {
        for c in gradient_lut(&stops, 256) {
            lut.push([c[0] as f32, c[1] as f32, c[2] as f32, 1.0]);
        }
    }
    let blend = match color.blend {
        Blend::Add => 0,
        Blend::Multiply => 1,
        Blend::Mix => 2,
    };
    Setup {
        layout,
        depth_range,
        attrs: [color.attr_a.index(), color.attr_b.index()],
        ranges,
        blend,
        lut,
        grid: None,
    }
}

/// Resolved image before tone mapping.
pub struct Resolved {
    /// Total density per pixel (guides density estimation and exposure).
    pub density: Vec<f32>,
    /// Radiance: one channel (Gas, Liquid) or three (Light, Plasma).
    pub radiance: Vec<Vec<f32>>,
}

fn quantile_f32(v: &[f32], q: f64) -> f64 {
    let mut nz: Vec<f32> = v.iter().copied().filter(|x| *x > 0.0).collect();
    if nz.is_empty() {
        return 1.0;
    }
    let k = ((nz.len() - 1) as f64 * q) as usize;
    let (_, x, _) = nz.select_nth_unstable_by(k, |a, b| a.total_cmp(b));
    *x as f64
}

/// Turn accumulated GPU values into density and radiance.
#[allow(clippy::needless_range_loop)]
pub fn resolve(
    acc: &[f32],
    npix: usize,
    layout: Layout,
    color: &ColorSettings,
    vol: &VolumeSettings,
    white_quantile: f64,
) -> Resolved {
    let (d, c) = (layout.bins as usize, layout.channels as usize);
    assert_eq!(acc.len(), npix * d * c, "accumulator size");
    let at = |p: usize, bin: usize, ch: usize| acc[(p * d + bin) * c + ch];
    let density: Vec<f32> = (0..npix)
        .map(|p| (0..d).map(|b| at(p, b, 0)).sum())
        .collect();
    if d == 1 {
        if c == 1 {
            return Resolved {
                radiance: vec![density.clone()],
                density,
            };
        }
        // Light: colour sums.
        let mut rgb = vec![vec![0f32; npix]; 3];
        for p in 0..npix {
            let (r, g, b) = (at(p, 0, 1), at(p, 0, 2), at(p, 0, 3));
            let (r, g, b) = match color.composite {
                Composite::Sum => (r, g, b),
                Composite::Mean => {
                    let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                    let k = if y > 0.0 { density[p] / y } else { 0.0 };
                    (r * k, g * k, b * k)
                }
            };
            rgb[0][p] = r;
            rgb[1][p] = g;
            rgb[2][p] = b;
        }
        return Resolved {
            density,
            radiance: rgb,
        };
    }
    // Liquid / Plasma: front-to-back emission-absorption over depth bins.
    // Bin d-1 is nearest the viewer. Within a bin emitters and absorbers are
    // taken as uniformly mixed: contribution = T * E * (1 - exp(-tau)) / tau.
    let white = quantile_f32(&density, white_quantile);
    let sigma = (vol.opacity / white.max(1e-30)) as f32;
    let nch = if c == 1 { 1 } else { 3 };
    let mut out = vec![vec![0f32; npix]; nch];
    for p in 0..npix {
        let mut t = 1.0f32;
        let mut acc_ch = [0f32; 3];
        for (k, bin) in (0..d).rev().enumerate() {
            let n = at(p, bin, 0);
            if n <= 0.0 {
                continue;
            }
            let tau = sigma * n;
            let f = if tau > 1e-4 {
                (1.0 - (-tau).exp()) / tau
            } else {
                1.0 - 0.5 * tau
            };
            let haze = (-(vol.haze as f32) * k as f32 / (d - 1).max(1) as f32).exp();
            let w = t * f * haze;
            if c == 1 {
                acc_ch[0] += w * n;
            } else {
                for ch in 0..3 {
                    acc_ch[ch] += w * at(p, bin, ch + 1);
                }
            }
            t *= (-tau).exp();
            if t < 1e-4 {
                break;
            }
        }
        for ch in 0..nch {
            out[ch][p] = acc_ch[ch];
        }
    }
    Resolved {
        density,
        radiance: out,
    }
}

/// Accumulator to 16-bit sRGB: resolve the mode, density estimation guided by
/// total density, then tone mapping (gradient for mono modes, luminance for colour).
pub fn develop(
    acc: &[f32],
    width: u32,
    height: u32,
    layout: Layout,
    render: &crate::project::Render,
) -> Vec<u16> {
    let (w, h) = (width as usize, height as usize);
    let r = resolve(
        acc,
        w * h,
        layout,
        &render.color,
        &render.volume,
        render.tone.white_quantile,
    );
    let chans: Vec<&[f32]> = r.radiance.iter().map(|c| c.as_slice()).collect();
    let mut est = crate::tonemap::density_estimate_guided(
        &r.density,
        &chans,
        w,
        h,
        &render.density_estimation,
    );
    if est.len() == 1 {
        crate::tonemap::tonemap(&est.pop().unwrap(), &render.tone, &render.stops())
    } else {
        crate::tonemap::tonemap_rgb(&est, &render.tone)
    }
}

/// Exposure statistics (white, mean) the tone mapping would measure for this
/// accumulator: density for mono modes, luminance for colour modes.
pub fn develop_stats(
    acc: &[f32],
    width: u32,
    height: u32,
    layout: Layout,
    render: &crate::project::Render,
) -> (f64, f64) {
    let (w, h) = (width as usize, height as usize);
    let r = resolve(
        acc,
        w * h,
        layout,
        &render.color,
        &render.volume,
        render.tone.white_quantile,
    );
    let chans: Vec<&[f32]> = r.radiance.iter().map(|c| c.as_slice()).collect();
    let est = crate::tonemap::density_estimate_guided(
        &r.density,
        &chans,
        w,
        h,
        &render.density_estimation,
    );
    let lum: Vec<f32> = if est.len() == 1 {
        est[0].clone()
    } else {
        (0..w * h)
            .map(|i| 0.2126 * est[0][i] + 0.7152 * est[1][i] + 0.0722 * est[2][i])
            .collect()
    };
    crate::tonemap::white_level(&lum, render.tone.white_quantile)
}

/// Convenience: setup for a prepared scene and its project.
pub fn setup_for(p: &crate::project::Project, sc: &crate::scene::Scene, view: &View) -> Setup {
    setup_for_limit(p, sc, view, u64::MAX)
}

/// As [`setup_for`], reducing depth bins so one accumulator fits in `max_bytes`
/// (the GPU's storage-buffer binding limit).
pub fn setup_for_limit(
    p: &crate::project::Project,
    sc: &crate::scene::Scene,
    view: &View,
    max_bytes: u64,
) -> Setup {
    let start = sc.orbit.states[sc.orbit.states.len() / 2];
    let mut s = setup(
        p.render.mode,
        &p.render.color,
        &p.render.volume,
        &sc.program,
        &sc.values,
        start,
        view,
    );
    if is_volume(p.render.mode) {
        // Largest grid that fits the buffer limit (4 bytes per voxel).
        let mut n = p.render.grid.clamp(32, 512);
        loop {
            let g = Grid::fit(&sc.orbit.points, n);
            if g.voxels() * 4 <= max_bytes || n <= 32 {
                s.grid = Some(g);
                break;
            }
            n = n * 7 / 8;
        }
        return s;
    }
    let per_bin = view.width as u64 * view.height as u64 * s.layout.channels as u64 * 4;
    if s.layout.bins > 1 && per_bin > 0 {
        let fit = (max_bytes / per_bin).min(u32::MAX as u64) as u32;
        s.layout.bins = s.layout.bins.min(fit.max(2));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opaque_front_bin_hides_back() {
        let layout = Layout {
            bins: 2,
            channels: 1,
        };
        // One pixel: back bin (0) dense, front bin (1) dense.
        let acc = vec![100.0, 100.0];
        let vol = VolumeSettings {
            opacity: 50.0,
            depth_bins: 2,
            haze: 0.0,
        };
        let r = resolve(&acc, 1, layout, &ColorSettings::default(), &vol, 1.0);
        // sigma = 50/200 per hit; front tau = 25: emission ~ 100/25 = 4, back hidden.
        assert!(
            (r.radiance[0][0] - 4.0).abs() < 0.05,
            "{}",
            r.radiance[0][0]
        );
        assert_eq!(r.density[0], 200.0);
    }

    #[test]
    fn transparent_limit_is_density() {
        let layout = Layout {
            bins: 4,
            channels: 1,
        };
        let acc = vec![1.0, 2.0, 3.0, 4.0];
        let vol = VolumeSettings {
            opacity: 1e-6,
            depth_bins: 4,
            haze: 0.0,
        };
        let r = resolve(&acc, 1, layout, &ColorSettings::default(), &vol, 1.0);
        assert!((r.radiance[0][0] - 10.0).abs() < 1e-3);
    }
}
