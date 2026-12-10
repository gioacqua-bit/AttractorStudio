//! Density image to colour: adaptive density estimation, tone curves and
//! gradients interpolated in OKLab.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Curve {
    /// log(1 + g d) / log(1 + g white), then gamma.
    #[default]
    Log,
    /// Chaoscope-style: (contrast * d / white)^(1/gamma).
    Chaoscope,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Tone {
    pub curve: Curve,
    pub gamma: f64,
    /// Log curve: gain relative to the mean non-zero density. Chaoscope curve: contrast.
    pub exposure: f64,
    /// Density mapped to full brightness, as a quantile of non-zero pixels.
    pub white_quantile: f64,
    /// Fixed white level; overrides the quantile (use for flicker-free sequences).
    pub white: Option<f64>,
    /// Fixed mean level for the log curve's gain; overrides the measured mean.
    pub mean: Option<f64>,
}

impl Default for Tone {
    fn default() -> Self {
        Tone {
            curve: Curve::Log,
            gamma: 1.0,
            exposure: 1.0,
            white_quantile: 0.999,
            white: None,
            mean: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DensityEstimation {
    pub enabled: bool,
    /// Largest blur radius (Gaussian sigma, pixels) applied to the sparsest pixels.
    pub max_sigma: f64,
    /// sigma = max_sigma / (1 + count)^alpha
    pub alpha: f64,
}

impl Default for DensityEstimation {
    fn default() -> Self {
        DensityEstimation {
            enabled: true,
            max_sigma: 3.0,
            alpha: 0.4,
        }
    }
}

/// Gradient stop: position in [0, 1] and sRGB colour components in [0, 1].
pub type Stop = [f64; 4];

pub fn gradient_preset(name: &str) -> Option<Vec<Stop>> {
    Some(match name {
        "mono" => vec![[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]],
        "ember" => vec![
            [0.0, 0.0, 0.0, 0.0],
            [0.25, 0.30, 0.02, 0.10],
            [0.55, 0.85, 0.25, 0.05],
            [0.8, 1.0, 0.70, 0.30],
            [1.0, 1.0, 0.97, 0.88],
        ],
        "ice" => vec![
            [0.0, 0.0, 0.0, 0.01],
            [0.3, 0.02, 0.12, 0.30],
            [0.65, 0.25, 0.60, 0.85],
            [1.0, 0.92, 0.98, 1.0],
        ],
        "nebula" => vec![
            [0.0, 0.0, 0.0, 0.0],
            [0.25, 0.18, 0.03, 0.32],
            [0.5, 0.62, 0.10, 0.55],
            [0.75, 0.98, 0.55, 0.45],
            [1.0, 1.0, 0.95, 0.85],
        ],
        // Chaoscope's default Light gradients: speed.map (spectrum) and angle.map (black to grey).
        "chaoscope_speed" => vec![
            [0.0, 1.0, 0.0, 0.0],
            [0.2, 1.0, 1.0, 0.0],
            [0.4, 0.0, 1.0, 0.0],
            [0.6, 0.0, 1.0, 1.0],
            [0.8, 0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0, 1.0],
        ],
        "chaoscope_angle" => vec![[0.0, 0.0, 0.0, 0.0], [1.0, 0.5, 0.5, 0.5]],
        "spectral" => vec![
            [0.0, 0.0, 0.0, 0.0],
            [0.15, 0.25, 0.0, 0.45],
            [0.35, 0.0, 0.45, 0.9],
            [0.55, 0.1, 0.85, 0.5],
            [0.75, 0.95, 0.85, 0.1],
            [1.0, 1.0, 0.98, 0.9],
        ],
        _ => return None,
    })
}

fn srgb_to_linear(c: f64) -> f64 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(c: f64) -> f64 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

fn lin_to_oklab([r, g, b]: [f64; 3]) -> [f64; 3] {
    let l = 0.412_221_470_8 * r + 0.536_332_536_3 * g + 0.051_445_992_9 * b;
    let m = 0.211_903_498_2 * r + 0.680_699_545_1 * g + 0.107_396_956_6 * b;
    let s = 0.088_302_461_9 * r + 0.281_718_837_6 * g + 0.629_978_700_5 * b;
    let (l, m, s) = (l.cbrt(), m.cbrt(), s.cbrt());
    [
        0.210_454_255_3 * l + 0.793_617_785_0 * m - 0.004_072_046_8 * s,
        1.977_998_495_1 * l - 2.428_592_205_0 * m + 0.450_593_709_9 * s,
        0.025_904_037_1 * l + 0.782_771_766_2 * m - 0.808_675_766_0 * s,
    ]
}

fn oklab_to_lin([l, a, b]: [f64; 3]) -> [f64; 3] {
    let l_ = l + 0.396_337_777_4 * a + 0.215_803_757_3 * b;
    let m_ = l - 0.105_561_345_8 * a - 0.063_854_172_8 * b;
    let s_ = l - 0.089_484_177_5 * a - 1.291_485_548_0 * b;
    let (l, m, s) = (l_ * l_ * l_, m_ * m_ * m_, s_ * s_ * s_);
    [
        4.076_741_662_1 * l - 3.307_711_591_3 * m + 0.230_969_929_2 * s,
        -1.268_438_004_6 * l + 2.609_757_401_1 * m - 0.341_319_396_5 * s,
        -0.004_196_086_3 * l - 0.703_418_614_7 * m + 1.707_614_701_0 * s,
    ]
}

/// Lookup table of `n` linear-RGB colours sampled along the gradient (interpolated in OKLab).
pub fn gradient_lut(stops: &[Stop], n: usize) -> Vec<[f64; 3]> {
    let mut st: Vec<Stop> = stops.to_vec();
    st.sort_by(|a, b| a[0].total_cmp(&b[0]));
    if st.is_empty() {
        st = gradient_preset("mono").unwrap();
    }
    let labs: Vec<[f64; 3]> = st
        .iter()
        .map(|s| {
            lin_to_oklab([
                srgb_to_linear(s[1]),
                srgb_to_linear(s[2]),
                srgb_to_linear(s[3]),
            ])
        })
        .collect();
    (0..n)
        .map(|i| {
            let t = i as f64 / (n - 1) as f64;
            let k = st.iter().position(|s| s[0] >= t).unwrap_or(st.len() - 1);
            let lab = if k == 0 {
                labs[0]
            } else {
                let (a, b) = (st[k - 1][0], st[k][0]);
                let f = if b > a { (t - a) / (b - a) } else { 1.0 };
                std::array::from_fn(|c| labs[k - 1][c] * (1.0 - f) + labs[k][c] * f)
            };
            let l = oklab_to_lin(lab);
            [l[0].max(0.0), l[1].max(0.0), l[2].max(0.0)]
        })
        .collect()
}

fn gaussian_blur(src: &[f32], w: usize, h: usize, sigma: f64) -> Vec<f32> {
    let r = (3.0 * sigma).ceil() as isize;
    let k: Vec<f32> = (-r..=r)
        .map(|i| (-(i * i) as f64 / (2.0 * sigma * sigma)).exp() as f32)
        .collect();
    let ks: f32 = k.iter().sum();
    let k: Vec<f32> = k.iter().map(|v| v / ks).collect();
    let mut tmp = vec![0.0f32; w * h];
    for y in 0..h {
        let row = &src[y * w..(y + 1) * w];
        for x in 0..w {
            let mut acc = 0.0;
            for (j, kv) in k.iter().enumerate() {
                let xx = (x as isize + j as isize - r).clamp(0, w as isize - 1) as usize;
                acc += row[xx] * kv;
            }
            tmp[y * w + x] = acc;
        }
    }
    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0;
            for (j, kv) in k.iter().enumerate() {
                let yy = (y as isize + j as isize - r).clamp(0, h as isize - 1) as usize;
                acc += tmp[yy * w + x] * kv;
            }
            out[y * w + x] = acc;
        }
    }
    out
}

/// Adaptive density estimation: sparse pixels are blurred more than dense ones,
/// which removes Monte Carlo speckle without softening well-sampled detail.
pub fn density_estimate(d: &[f32], w: usize, h: usize, de: &DensityEstimation) -> Vec<f32> {
    density_estimate_guided(d, &[d], w, h, de).pop().unwrap()
}

/// Density estimation of several channels, with the kernel for each pixel
/// chosen from the `guide` density (so colour channels blur consistently).
pub fn density_estimate_guided(
    guide: &[f32],
    channels: &[&[f32]],
    w: usize,
    h: usize,
    de: &DensityEstimation,
) -> Vec<Vec<f32>> {
    if !de.enabled || de.max_sigma <= 0.0 {
        return channels.iter().map(|c| c.to_vec()).collect();
    }
    let d = guide;
    // Scatter formulation: each pixel spreads its own value with a normalised
    // kernel chosen from its local count, so total density is conserved.
    // Kernel widths are quantised to 16 levels between 0 and max_sigma.
    const LEVELS: usize = 16;
    let kernels: Vec<(isize, Vec<f32>)> = (0..LEVELS)
        .map(|l| {
            let sigma = de.max_sigma * l as f64 / (LEVELS - 1) as f64;
            if sigma < 0.2 {
                return (0, vec![1.0]);
            }
            let r = (2.5 * sigma).ceil() as isize;
            let n = (2 * r + 1) as usize;
            let mut k = vec![0.0f32; n * n];
            let mut sum = 0.0;
            for dy in -r..=r {
                for dx in -r..=r {
                    let v = (-((dx * dx + dy * dy) as f64) / (2.0 * sigma * sigma)).exp();
                    k[((dy + r) as usize) * n + (dx + r) as usize] = v as f32;
                    sum += v;
                }
            }
            k.iter_mut().for_each(|v| *v /= sum as f32);
            (r, k)
        })
        .collect();
    // Local count estimate from a light blur, so isolated hits are not taken as dense.
    let local = gaussian_blur(d, w, h, 0.7);
    let mut outs = vec![vec![0.0f32; w * h]; channels.len()];
    for y in 0..h {
        for x in 0..w {
            if d[y * w + x] <= 0.0 && channels.iter().all(|c| c[y * w + x] <= 0.0) {
                continue;
            }
            let want = de.max_sigma / (1.0 + local[y * w + x] as f64).powf(de.alpha);
            let l = ((want / de.max_sigma) * (LEVELS - 1) as f64)
                .round()
                .clamp(0.0, (LEVELS - 1) as f64) as usize;
            let (r, k) = &kernels[l];
            for (out, ch) in outs.iter_mut().zip(channels) {
                let v = ch[y * w + x];
                if v == 0.0 {
                    continue;
                }
                if *r == 0 {
                    out[y * w + x] += v;
                    continue;
                }
                let n = (2 * r + 1) as usize;
                for dy in -*r..=*r {
                    let yy = y as isize + dy;
                    if yy < 0 || yy >= h as isize {
                        continue;
                    }
                    let row = &k[((dy + r) as usize) * n..((dy + r) as usize + 1) * n];
                    let base = yy as usize * w;
                    for dx in -*r..=*r {
                        let xx = x as isize + dx;
                        if xx < 0 || xx >= w as isize {
                            continue;
                        }
                        out[base + xx as usize] += v * row[(dx + r) as usize];
                    }
                }
            }
        }
    }
    outs
}

/// Statistics used to set exposure.
pub fn white_level(d: &[f32], q: f64) -> (f64, f64) {
    let mut nz: Vec<f32> = d.iter().copied().filter(|v| *v > 0.0).collect();
    if nz.is_empty() {
        return (1.0, 1.0);
    }
    let mean = nz.iter().map(|v| *v as f64).sum::<f64>() / nz.len() as f64;
    let k = (((nz.len() - 1) as f64) * q.clamp(0.0, 1.0)) as usize;
    let (_, v, _) = nz.select_nth_unstable_by(k, |a, b| a.total_cmp(b));
    ((*v as f64).max(1e-30), mean)
}

/// Map densities to 16-bit sRGB (RGB interleaved).
pub fn tonemap(d: &[f32], tone: &Tone, stops: &[Stop]) -> Vec<u16> {
    let lut = gradient_lut(stops, 4096);
    let (wq, mq) = white_level(d, tone.white_quantile);
    let white = tone.white.unwrap_or(wq);
    let mean = tone.mean.unwrap_or(mq);
    let inv_g = 1.0 / tone.gamma.max(1e-3);
    let gain = tone.exposure / mean.max(1e-30);
    let denom = (1.0 + gain * white).ln();
    let mut out = Vec::with_capacity(d.len() * 3);
    for &v in d {
        let v = v.max(0.0) as f64;
        let t = match tone.curve {
            Curve::Log => (1.0 + gain * v).ln() / denom,
            Curve::Chaoscope => tone.exposure * v / white,
        }
        .clamp(0.0, 1.0)
        .powf(inv_g);
        let c = lut[(t * 4095.0).round() as usize];
        for ch in c {
            out.push((linear_to_srgb(ch) * 65535.0).round() as u16);
        }
    }
    out
}

/// Tone-map linear RGB radiance on its luminance, preserving hue; 16-bit sRGB out.
pub fn tonemap_rgb(rgb: &[Vec<f32>], tone: &Tone) -> Vec<u16> {
    let n = rgb[0].len();
    let lum: Vec<f32> = (0..n)
        .map(|i| 0.2126 * rgb[0][i] + 0.7152 * rgb[1][i] + 0.0722 * rgb[2][i])
        .collect();
    let (wq, mq) = white_level(&lum, tone.white_quantile);
    let white = tone.white.unwrap_or(wq);
    let mean = tone.mean.unwrap_or(mq);
    let inv_g = 1.0 / tone.gamma.max(1e-3);
    let gain = tone.exposure / mean.max(1e-30);
    let denom = (1.0 + gain * white).ln();
    let mut out = Vec::with_capacity(n * 3);
    for i in 0..n {
        let y = lum[i].max(0.0) as f64;
        let t = match tone.curve {
            Curve::Log => (1.0 + gain * y).ln() / denom,
            Curve::Chaoscope => tone.exposure * y / white,
        }
        .clamp(0.0, 1.0)
        .powf(inv_g);
        let k = if y > 0.0 { t / y } else { 0.0 };
        let mut c = [
            rgb[0][i] as f64 * k,
            rgb[1][i] as f64 * k,
            rgb[2][i] as f64 * k,
        ];
        // Over-range colours: blend towards white at constant luminance cap.
        let m = c[0].max(c[1]).max(c[2]);
        if m > 1.0 {
            let s = ((m - 1.0) / m).min(1.0);
            for ch in c.iter_mut() {
                *ch = (*ch / m) * (1.0 - s) + s;
            }
        }
        for ch in c {
            out.push((linear_to_srgb(ch) * 65535.0).round() as u16);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oklab_round_trip() {
        for c in [[0.2, 0.5, 0.9], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]] {
            let r = oklab_to_lin(lin_to_oklab(c));
            for i in 0..3 {
                assert!((r[i] - c[i]).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn de_conserves_mass_roughly() {
        let (w, h) = (64, 64);
        let mut d = vec![0.0f32; w * h];
        d[32 * w + 32] = 1.0;
        d[10 * w + 10] = 500.0;
        let o = density_estimate(&d, w, h, &DensityEstimation::default());
        let s0: f32 = d.iter().sum();
        let s1: f32 = o.iter().sum();
        assert!((s0 - s1).abs() / s0 < 0.05, "{s0} {s1}");
        // The dense pixel keeps most of its value; the lone hit is spread out.
        assert!(o[10 * w + 10] > 300.0);
        assert!(o[32 * w + 32] < 0.2);
    }
}
