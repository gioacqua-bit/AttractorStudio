//! Timeline rendering: path validation and video export.
//!
//! Video pipeline per frame: clear the accumulator; for each sub-frame inside
//! the shutter interval evaluate the timeline, update parameters, seeds and
//! view, and iterate a share of the frame's budget (motion blur); develop with
//! the frame's stabilised exposure; stream 16-bit RGB to ffmpeg. Frames are
//! encoded in segments that are kept on disk, so an interrupted export resumes
//! at the first missing segment; segments are joined without re-encoding.

use anyhow::{Context, Result, anyhow, bail};
use attractor_core::camera::{View, fit_view};
use attractor_core::families::Built;
use attractor_core::modes;
use attractor_core::project::Project;
use attractor_core::reference::{lyapunov, sample_orbit};
use attractor_core::timeline::Timeline;
use attractor_gpu::{Ensemble, EnsembleConfig, Gpu};
use glam::{DMat3, DVec3};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

fn timeline(p: &Project) -> Result<&Timeline> {
    let tl = p
        .timeline
        .as_ref()
        .ok_or_else(|| anyhow!("the project has no [timeline]"))?;
    tl.validate(p)?;
    Ok(tl)
}

fn build_at(tl: &Timeline, base: &Project, t: f64) -> Result<(Project, Built)> {
    let p = tl.apply(base, t);
    let b = p.equation.family.build(&p.equation.params)?;
    Ok((p, b))
}

/// Sample the parameter path: Lyapunov exponent and escape/collapse status.
pub fn validate(p: &Project, samples: usize) -> Result<bool> {
    let tl = timeline(p)?;
    println!("{:>8}  {:>10}  status", "time s", "lambda");
    let mut ok = true;
    for i in 0..samples {
        let t = tl.duration * i as f64 / (samples - 1).max(1) as f64;
        let (_, b) = build_at(tl, p, t)?;
        let prog = b.compile()?;
        let line = match sample_orbit(&prog, &b.values, b.initial, 5_000, 1_000, 4, 1) {
            Err(e) => {
                ok = false;
                format!("{:>8.2}  {:>10}  {e}", t, "-")
            }
            Ok(o) => match lyapunov(&prog, &b.values, o.states[o.states.len() / 2], 30_000, 2) {
                Some(l) => {
                    let bar = "#".repeat(((l.max(0.0) * 40.0).min(40.0)) as usize);
                    if l <= 0.0 {
                        ok = false;
                    }
                    format!(
                        "{:>8.2}  {:>10.5}  {} {bar}",
                        t,
                        l,
                        if l > 0.0 { "chaotic" } else { "NOT CHAOTIC" }
                    )
                }
                None => {
                    ok = false;
                    format!("{:>8.2}  {:>10}  escapes", t, "-")
                }
            },
        };
        println!("{line}");
    }
    println!(
        "{}",
        if ok {
            "path OK: chaotic attractor at every sample"
        } else {
            "path has problems: see rows above"
        }
    );
    Ok(ok)
}

#[derive(Debug, Clone)]
pub struct VideoOptions {
    pub output: PathBuf,
    pub width: u32,
    pub height: u32,
    pub iterations: f64,
    pub codec: String,
    pub quality: Option<f64>,
    pub segment: u32,
    pub stabilize: bool,
    pub start: u32,
    pub end: Option<u32>,
    pub png_dir: Option<PathBuf>,
    pub ffmpeg: String,
}

fn codec_args(codec: &str, q: Option<f64>) -> Result<Vec<String>> {
    let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
    Ok(match codec {
        // Intel Quick Sync hardware HEVC, 10-bit.
        "qsv" => {
            let mut a = s(&[
                "-c:v",
                "hevc_qsv",
                "-preset",
                "slow",
                "-pix_fmt",
                "p010le",
                "-global_quality",
            ]);
            a.push(format!("{}", q.unwrap_or(22.0)));
            a
        }
        // Software HEVC, 10-bit.
        "x265" => {
            let mut a = s(&[
                "-c:v",
                "libx265",
                "-preset",
                "slow",
                "-pix_fmt",
                "yuv420p10le",
                "-tag:v",
                "hvc1",
                "-x265-params",
                "log-level=error",
                "-crf",
            ]);
            a.push(format!("{}", q.unwrap_or(20.0)));
            a
        }
        // Software AV1 (SVT-AV1), 10-bit: smallest files.
        "av1" => {
            let mut a = s(&[
                "-c:v",
                "libsvtav1",
                "-preset",
                "6",
                "-pix_fmt",
                "yuv420p10le",
                "-crf",
            ]);
            a.push(format!("{}", q.unwrap_or(30.0)));
            a
        }
        other => bail!("unknown codec '{other}' (x265, qsv, av1)"),
    })
}

/// `ffmpeg` given as the bare name resolves to an `ffmpeg` executable next to
/// this program first (portable installs), then to the PATH.
pub fn resolve_ffmpeg(name: &str) -> String {
    if name == "ffmpeg"
        && let Ok(exe) = std::env::current_exe()
    {
        let local = exe.with_file_name(format!("ffmpeg{}", std::env::consts::EXE_SUFFIX));
        if local.is_file() {
            return local.display().to_string();
        }
    }
    name.to_string()
}

fn spawn_ffmpeg(o: &VideoOptions, fps: f64, out: &Path) -> Result<std::process::Child> {
    let mut args: Vec<String> = [
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb48le",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    args.extend([
        "-s".into(),
        format!("{}x{}", o.width, o.height),
        "-r".into(),
        format!("{fps}"),
        "-i".into(),
        "-".into(),
    ]);
    args.extend([
        "-vf".into(),
        "scale=out_color_matrix=bt709:out_range=tv".into(),
    ]);
    args.extend(codec_args(&o.codec, o.quality)?);
    args.extend(
        [
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-colorspace",
            "bt709",
        ]
        .iter()
        .map(|s| s.to_string()),
    );
    args.push(out.to_string_lossy().into_owned());
    Command::new(&o.ffmpeg)
        .args(&args)
        .stdin(Stdio::piped())
        .spawn()
        .with_context(|| format!("starting {} (is ffmpeg installed and on PATH?)", o.ffmpeg))
}

/// Camera framing shared by every frame: fitted on orbits sampled along the
/// timeline; a bounding sphere when the camera rotates.
fn base_framing(tl: &Timeline, p: &Project, w: u32, h: u32) -> Result<(DVec3, f64, Vec<[f64; 3]>)> {
    let mut pts = Vec::new();
    for k in 0..8 {
        let t = tl.duration * k as f64 / 7.0;
        let (_, b) = build_at(tl, p, t)?;
        let prog = b.compile()?;
        if let Ok(o) = sample_orbit(&prog, &b.values, b.initial, 20_000, 16_384, 8, 1) {
            pts.extend(o.points);
        }
    }
    if pts.is_empty() {
        bail!("no attractor at any of 8 sample times");
    }
    if tl.rotates() {
        let n = pts.len() as f64;
        let c = pts.iter().fold(DVec3::ZERO, |a, q| a + DVec3::from(*q)) / n;
        let mut r: Vec<f64> = pts.iter().map(|q| (DVec3::from(*q) - c).length()).collect();
        r.sort_by(|a, b| a.total_cmp(b));
        let radius = r[((r.len() - 1) as f64 * 0.999) as usize].max(1e-12);
        Ok((c, 0.9 * w.min(h) as f64 / (2.0 * radius), pts))
    } else {
        let mut cam = tl.apply(p, 0.0).camera;
        cam.zoom = 1.0;
        let v = fit_view(&cam, &pts, w, h);
        Ok((v.center, v.scale, pts))
    }
}

fn view_at(p: &Project, center: DVec3, scale: f64, w: u32, h: u32) -> View {
    View {
        rot: DMat3::from_quat(p.camera.quat()),
        center,
        scale: scale * p.camera.zoom,
        perspective: p.camera.perspective,
        width: w,
        height: h,
    }
}

struct Renderer {
    ens: Ensemble,
    layout: modes::Layout,
    source: String,
    last_values: Vec<f64>,
    center: DVec3,
    scale: f64,
}

impl Renderer {
    /// `iterations`: per frame; sets steps per dispatch so a sub-frame's share
    /// is not rounded up to a full 256-step dispatch.
    fn new(
        gpu: &Gpu,
        tl: &Timeline,
        p: &Project,
        w: u32,
        h: u32,
        iterations: f64,
    ) -> Result<Renderer> {
        let (center, scale, pts) = base_framing(tl, p, w, h)?;
        let (p0, b) = build_at(tl, p, 0.0)?;
        let mut q = p0.clone();
        q.render.width = w;
        q.render.height = h;
        let sc = attractor_core::scene::prepare_sized(&q, w, h)?;
        let view = view_at(&p0, center, scale, w, h);
        let mut setup =
            modes::setup_for_limit(&q, &sc, &view, gpu.limits.max_storage_buffer_binding_size);
        if let Some(g) = setup.grid {
            // Grid around the attractor over the whole timeline, same resolution.
            setup.grid = Some(modes::Grid::fit(&pts, *g.dims.iter().max().unwrap()));
        }
        let per_sub = iterations / tl.subframes.max(1) as f64;
        let particles = p.render.particles.max(64);
        let steps = ((per_sub / particles as f64).ceil() as u32).clamp(1, 256);
        let cfg = EnsembleConfig {
            particles,
            seed: p.render.seed,
            steps: Some(steps),
            warm_steps: 16,
            ..Default::default()
        };
        let ens = Ensemble::new(
            gpu,
            &sc.program,
            &sc.values,
            &view,
            &sc.orbit.states,
            &cfg,
            &setup,
        )?;
        Ok(Renderer {
            ens,
            layout: setup.layout,
            source: b.source,
            last_values: b.values,
            center,
            scale,
        })
    }

    /// Render one frame (with motion blur) and return its accumulator.
    #[allow(clippy::too_many_arguments)]
    fn frame(
        &mut self,
        gpu: &Gpu,
        tl: &Timeline,
        p: &Project,
        f: u32,
        iterations: f64,
        w: u32,
        h: u32,
    ) -> Result<(Vec<f32>, Project)> {
        self.frame_opt(gpu, tl, p, f, iterations, w, h, true)
    }

    /// As `frame`; `read` = false skips reading the accumulator back (volume modes).
    #[allow(clippy::too_many_arguments)]
    fn frame_opt(
        &mut self,
        gpu: &Gpu,
        tl: &Timeline,
        p: &Project,
        f: u32,
        iterations: f64,
        w: u32,
        h: u32,
        read: bool,
    ) -> Result<(Vec<f32>, Project)> {
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        self.ens.encode_clear(&mut enc);
        gpu.queue.submit([enc.finish()]);
        let k = tl.subframes.max(1);
        let per = (iterations / k as f64) as u64;
        for s in 0..k {
            let t = (f as f64 + (s as f64 + 0.5) / k as f64 * tl.shutter.clamp(0.0, 1.0)) / tl.fps;
            let (pt, b) = build_at(tl, p, t)?;
            if b.source != self.source {
                bail!(
                    "the equation's structure changes along the timeline (frame {f}); only numeric parameters can be animated"
                );
            }
            if b.values != self.last_values {
                let prog = b.compile()?;
                if let Ok(o) = sample_orbit(&prog, &b.values, b.initial, 2_000, 4_096, 8, f as u64)
                {
                    self.ens.set_seeds(gpu, &o.states);
                }
                self.ens.set_params(gpu, &b.values);
                self.last_values = b.values;
            }
            self.ens
                .update_view(gpu, &view_at(&pt, self.center, self.scale, w, h));
            self.ens.run(gpu, per.max(1), |_| true)?;
        }
        let mid = tl.apply(p, (f as f64 + 0.5 * tl.shutter) / tl.fps);
        Ok((
            if read {
                self.ens.accumulated(gpu)?
            } else {
                Vec::new()
            },
            mid,
        ))
    }
}

/// Zero-phase Gaussian smoothing of a series in the log domain.
fn smooth_log(v: &[f64], sigma: f64) -> Vec<f64> {
    if sigma <= 0.0 || v.len() < 3 {
        return v.to_vec();
    }
    let r = (3.0 * sigma).ceil() as isize;
    let lv: Vec<f64> = v.iter().map(|x| x.max(1e-30).ln()).collect();
    (0..v.len() as isize)
        .map(|i| {
            let (mut s, mut ws) = (0.0, 0.0);
            for d in -r..=r {
                let j = (i + d).clamp(0, v.len() as isize - 1) as usize;
                let w = (-(d * d) as f64 / (2.0 * sigma * sigma)).exp();
                s += w * lv[j];
                ws += w;
            }
            (s / ws).exp()
        })
        .collect()
}

/// Per-frame (white, mean) exposure from a low-resolution pre-pass, smoothed
/// over 0.5 s. Densities per pixel match the full render in expectation (1/4
/// the size in each axis, 1/16 the iterations).
fn exposure_track(
    gpu: &Gpu,
    tl: &Timeline,
    p: &Project,
    o: &VideoOptions,
    frames: u32,
) -> Result<Vec<(f64, f64)>> {
    let (w, h) = ((o.width / 4).max(32), (o.height / 4).max(32));
    let mut q = p.clone();
    q.render.particles = (p.render.particles / 16).max(4096);
    let it = o.iterations / 16.0;
    let mut r = Renderer::new(gpu, tl, &q, w, h, it)?;
    r.frame(gpu, tl, &q, 0, it, w, h)?; // settle particles; discarded
    let mut whites = Vec::new();
    let mut means = Vec::new();
    for f in 0..frames {
        let (acc, mid) = r.frame(gpu, tl, &q, f, it, w, h)?;
        let (wq, m) = modes::develop_stats(&acc, w, h, r.layout, &mid.render);
        whites.push(wq);
        means.push(m);
        eprint!("\rexposure pre-pass {}/{}", f + 1, frames);
        let _ = std::io::stderr().flush();
    }
    eprintln!();
    let sigma = 0.5 * tl.fps;
    let (ws, ms) = (smooth_log(&whites, sigma), smooth_log(&means, sigma));
    Ok(ws.into_iter().zip(ms).collect())
}

pub fn video(gpu: &Gpu, p: &Project, o: &VideoOptions) -> Result<()> {
    let tl = timeline(p)?.clone();
    let total = tl.frames();
    let end = o.end.unwrap_or(total).min(total);
    if o.start >= end {
        bail!("empty frame range {}..{}", o.start, end);
    }
    let parts = o.output.with_extension("parts");
    std::fs::create_dir_all(&parts)?;
    if let Some(d) = &o.png_dir {
        std::fs::create_dir_all(d)?;
    }

    // Exposure: computed once, cached next to the segments.
    let exp_file = parts.join("exposure.txt");
    let volume = modes::is_volume(p.render.mode);
    let exposure: Option<Vec<(f64, f64)>> = if !o.stabilize || volume {
        None
    } else if let Ok(txt) = std::fs::read_to_string(&exp_file)
        && txt.lines().count() == total as usize
    {
        Some(
            txt.lines()
                .map(|l| {
                    let mut it = l
                        .split_whitespace()
                        .map(|x| x.parse::<f64>().unwrap_or(1.0));
                    (it.next().unwrap_or(1.0), it.next().unwrap_or(1.0))
                })
                .collect(),
        )
    } else {
        let e = exposure_track(gpu, &tl, p, o, total)?;
        std::fs::write(
            &exp_file,
            e.iter()
                .map(|(w, m)| format!("{w} {m}\n"))
                .collect::<String>(),
        )?;
        Some(e)
    };

    let mut r = Renderer::new(gpu, &tl, p, o.width, o.height, o.iterations)?;
    r.frame(gpu, &tl, p, o.start, o.iterations, o.width, o.height)?; // settle particles; discarded
    let mut vr = if volume {
        Some(attractor_gpu::VolumeRender::new(
            gpu, &r.ens, o.width, o.height,
        )?)
    } else {
        None
    };
    let t0 = std::time::Instant::now();
    let seg_len = o.segment.max(1);
    let first_seg = o.start / seg_len;
    let last_seg = (end - 1) / seg_len;
    let mut rendered = 0u32;
    for seg in first_seg..=last_seg {
        let (a, b) = ((seg * seg_len).max(o.start), ((seg + 1) * seg_len).min(end));
        let seg_path = parts.join(format!("seg_{seg:05}.mp4"));
        if o.png_dir.is_none() && seg_path.exists() {
            eprintln!("segment {seg}: done earlier, skipped");
            continue;
        }
        let tmp = parts.join(format!("seg_{seg:05}.partial.mp4"));
        let mut child = if o.png_dir.is_none() {
            Some(spawn_ffmpeg(o, tl.fps, &tmp)?)
        } else {
            None
        };
        for f in a..b {
            if let Some(d) = &o.png_dir
                && d.join(format!("frame_{f:05}.png")).exists()
            {
                continue;
            }
            let (acc, mut mid) = r.frame_opt(
                gpu,
                &tl,
                p,
                f,
                o.iterations,
                o.width,
                o.height,
                vr.is_none(),
            )?;
            if let Some(e) = &exposure {
                mid.render.tone.white = Some(e[f as usize].0);
                mid.render.tone.mean = Some(e[f as usize].1);
            }
            let rgb = match &mut vr {
                Some(v) => {
                    let mut enc = gpu.device.create_command_encoder(&Default::default());
                    v.encode(
                        gpu,
                        &mut enc,
                        &view_at(&mid, r.center, r.scale, o.width, o.height),
                        &attractor_gpu::VolumeLook::from_render(&mid.render),
                        true,
                    );
                    gpu.queue.submit([enc.finish()]);
                    v.read_rgb16(gpu)?
                }
                None => modes::develop(&acc, o.width, o.height, r.layout, &mid.render),
            };
            match (&mut child, &o.png_dir) {
                (Some(c), _) => {
                    let bytes: Vec<u8> = rgb.iter().flat_map(|v| v.to_le_bytes()).collect();
                    c.stdin
                        .as_mut()
                        .ok_or_else(|| anyhow!("ffmpeg stdin closed"))?
                        .write_all(&bytes)
                        .context("writing to ffmpeg")?;
                }
                (None, Some(d)) => {
                    let img = image::ImageBuffer::<image::Rgb<u16>, Vec<u16>>::from_raw(
                        o.width, o.height, rgb,
                    )
                    .ok_or_else(|| anyhow!("size"))?;
                    img.save(d.join(format!("frame_{f:05}.png")))?;
                }
                _ => unreachable!(),
            }
            rendered += 1;
            let el = t0.elapsed().as_secs_f64();
            let left = el / rendered as f64 * (end - f - 1) as f64;
            eprint!(
                "\rframe {}/{}  {:.1} s/frame  ~{:.0} s left   ",
                f + 1,
                end,
                el / rendered as f64,
                left
            );
            let _ = std::io::stderr().flush();
        }
        if let Some(mut c) = child {
            drop(c.stdin.take());
            let st = c.wait()?;
            if !st.success() {
                bail!("ffmpeg failed on segment {seg} ({st})");
            }
            std::fs::rename(&tmp, &seg_path)?;
        }
    }
    eprintln!();
    if let Some(d) = &o.png_dir {
        eprintln!("frames written to {}", d.display());
        return Ok(());
    }
    // Join all segments of the whole timeline when they are all present.
    let all: Vec<PathBuf> = (0..=(total - 1) / seg_len)
        .map(|s| parts.join(format!("seg_{s:05}.mp4")))
        .collect();
    if all.iter().all(|s| s.exists()) {
        let list = parts.join("segments.txt");
        std::fs::write(
            &list,
            all.iter()
                .map(|s| format!("file '{}'\n", s.file_name().unwrap().to_string_lossy()))
                .collect::<String>(),
        )?;
        let st = Command::new(&o.ffmpeg)
            .args([
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
            ])
            .arg(&list)
            .args(["-c", "copy", "-movflags", "+faststart"])
            .arg(&o.output)
            .status()?;
        if !st.success() {
            bail!("ffmpeg concat failed ({st})");
        }
        eprintln!("wrote {} ({} frames)", o.output.display(), total);
    } else {
        eprintln!(
            "rendered frames {}..{}; segments kept in {}",
            o.start,
            end,
            parts.display()
        );
    }
    Ok(())
}
