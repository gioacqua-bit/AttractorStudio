//! `attractor` command-line tool: render, import, check, bench, analyze.

use anyhow::{Context, Result, anyhow, bail};
use attractor_core::camera::fit_view;
use attractor_core::csproj;
use attractor_core::families::Family;
use attractor_core::modes::{self, Setup};
use attractor_core::project::{Mode, Project};
use attractor_core::reference::{histogram, lyapunov, tv_distance};
use attractor_core::scene::{self, Scene};
use attractor_gpu::{Ensemble, EnsembleConfig, Gpu};
use clap::{Parser, Subcommand};
use std::io::Write;
use std::path::{Path, PathBuf};

mod video;

#[derive(Parser)]
#[command(name = "attractor", version, about = "Strange attractor renderer")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Render a project (.toml) or a Chaoscope project (.csproj) to PNG.
    Render {
        input: PathBuf,
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Total iterations (overrides the project), e.g. 5e8.
        #[arg(short, long)]
        iterations: Option<f64>,
        #[arg(long)]
        width: Option<u32>,
        #[arg(long)]
        height: Option<u32>,
        /// Override the render mode: gas, liquid, light, plasma.
        #[arg(long)]
        mode: Option<String>,
        /// Gradient preset for Gas/Liquid: mono, ember, ice, nebula, spectral.
        #[arg(long)]
        gradient: Option<String>,
        /// Write 8-bit PNG instead of 16-bit.
        #[arg(long)]
        png8: bool,
        /// Disable adaptive density estimation.
        #[arg(long)]
        no_de: bool,
        /// For .csproj input: reproduce Chaoscope's tone curve.
        #[arg(long)]
        chaoscope_look: bool,
    },
    /// Convert a Chaoscope .csproj to a native .toml project.
    Import {
        input: PathBuf,
        #[arg(short, long)]
        output: Option<PathBuf>,
        #[arg(long)]
        chaoscope_look: bool,
    },
    /// Compare the GPU (f32) density with the CPU (f64) reference.
    Check {
        input: PathBuf,
        /// Histogram size (square).
        #[arg(long, default_value_t = 192)]
        size: u32,
        /// CPU iterations per estimate.
        #[arg(long, default_value_t = 2e7)]
        cpu_iterations: f64,
    },
    /// Measure GPU iteration throughput.
    Bench {
        input: PathBuf,
        #[arg(long, default_value_t = 5.0)]
        seconds: f64,
        #[arg(long)]
        particles: Option<u32>,
        #[arg(long, default_value_t = 1920)]
        width: u32,
        #[arg(long, default_value_t = 1080)]
        height: u32,
        /// Override the render mode: gas, liquid, light, plasma.
        #[arg(long)]
        mode: Option<String>,
    },
    /// Render the project's timeline to a video (HEVC or AV1 via ffmpeg).
    Video {
        input: PathBuf,
        #[arg(short, long)]
        output: Option<PathBuf>,
        #[arg(long)]
        width: Option<u32>,
        #[arg(long)]
        height: Option<u32>,
        /// Iterations per frame (default: the project's render.iterations).
        #[arg(short, long)]
        iterations: Option<f64>,
        /// x265 (software HEVC), qsv (Intel Quick Sync HEVC), av1 (SVT-AV1).
        #[arg(long, default_value = "x265")]
        codec: String,
        /// Quality: CRF for x265/av1, global_quality for qsv (lower = better).
        #[arg(long)]
        quality: Option<f64>,
        /// Frames per resumable segment.
        #[arg(long, default_value_t = 60)]
        segment: u32,
        /// Disable exposure stabilisation.
        #[arg(long)]
        no_stabilize: bool,
        #[arg(long, default_value_t = 0)]
        start: u32,
        #[arg(long)]
        end: Option<u32>,
        /// Write 16-bit PNG frames to this folder instead of encoding.
        #[arg(long)]
        png_dir: Option<PathBuf>,
        #[arg(long, default_value = "ffmpeg")]
        ffmpeg: String,
        /// Override the render mode: gas, liquid, light, plasma.
        #[arg(long)]
        mode: Option<String>,
    },
    /// Check that the timeline's parameter path stays chaotic.
    Validate {
        input: PathBuf,
        #[arg(long, default_value_t = 40)]
        samples: usize,
    },
    /// Search for new attractors around the project's parameters (GPU).
    Search {
        input: PathBuf,
        /// Folder for the found projects, previews and gallery.png.
        #[arg(short, long, default_value = "found")]
        output: PathBuf,
        #[arg(long, default_value_t = 4096)]
        count: usize,
        #[arg(long, default_value_t = 12)]
        keep: usize,
        /// Relative perturbation per parameter (0.3 = 30%).
        #[arg(long, default_value_t = 0.3)]
        randomness: f64,
        #[arg(long, default_value_t = 1)]
        seed: u64,
    },
    /// Print equation source, Lyapunov exponent and extent.
    Analyze { input: PathBuf },
    /// List built-in families and their parameters.
    Families,
}

fn load(path: &Path, chaoscope_look: bool) -> Result<Project> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "csproj" || ext == "csattr" {
        let mut p = csproj::import(&text, chaoscope_look)
            .with_context(|| format!("importing {}", path.display()))?;
        if p.info.title.is_empty() {
            p.info.title = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_string();
        }
        Ok(p)
    } else {
        Project::from_toml(&text).with_context(|| format!("parsing {}", path.display()))
    }
}

fn parse_mode(s: &str) -> Result<Mode> {
    Ok(match s.to_ascii_lowercase().as_str() {
        "gas" => Mode::Gas,
        "liquid" => Mode::Liquid,
        "light" => Mode::Light,
        "plasma" => Mode::Plasma,
        "solid" => Mode::Solid,
        "volumetric" => Mode::Volumetric,
        other => bail!("unknown mode '{other}' (gas, liquid, light, plasma, solid, volumetric)"),
    })
}

fn progress_bar(label: &str) -> impl FnMut(f64) -> bool + '_ {
    let mut last = -1i32;
    move |f| {
        let pct = (f * 100.0) as i32;
        if pct / 5 != last / 5 {
            last = pct;
            eprint!("\r{label} {pct:3}%");
            let _ = std::io::stderr().flush();
            if pct >= 100 {
                eprintln!();
            }
        }
        true
    }
}

fn gpu() -> Result<Gpu> {
    let g = Gpu::new()?;
    eprintln!("GPU: {}", g.describe());
    Ok(g)
}

fn ensemble(
    gpu: &Gpu,
    sc: &Scene,
    view: &attractor_core::View,
    p: &Project,
    particles: Option<u32>,
    setup: &Setup,
) -> Result<Ensemble> {
    let cfg = EnsembleConfig {
        particles: particles.unwrap_or(p.render.particles),
        seed: p.render.seed,
        ..Default::default()
    };
    Ensemble::new(
        gpu,
        &sc.program,
        &sc.values,
        view,
        &sc.orbit.states,
        &cfg,
        setup,
    )
}

fn setup_mode(p: &Project, sc: &Scene, view: &attractor_core::View, mode: Mode) -> Setup {
    let mut q = p.clone();
    q.render.mode = mode;
    modes::setup_for(&q, sc, view)
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Render {
            input,
            output,
            iterations,
            width,
            height,
            mode,
            gradient,
            png8,
            no_de,
            chaoscope_look,
        } => {
            let mut p = load(&input, chaoscope_look)?;
            if let Some(m) = mode {
                p.render.mode = parse_mode(&m)?;
            }
            if let Some(i) = iterations {
                p.render.iterations = i;
            }
            if let Some(w) = width {
                p.render.width = w;
            }
            if let Some(h) = height {
                p.render.height = h;
            }
            if let Some(g) = gradient {
                p.render.gradient = g;
                p.render.stops = None;
            }
            if no_de {
                p.render.density_estimation.enabled = false;
            }
            let out = output.unwrap_or_else(|| input.with_extension("png"));
            let sc = scene::prepare(&p)?;
            let g = gpu()?;
            let setup =
                modes::setup_for_limit(&p, &sc, &sc.view, g.limits.max_storage_buffer_binding_size);
            if setup.layout.bins > 1
                && setup.layout.bins < modes::Layout::for_mode(p.render.mode, &p.render.volume).bins
            {
                eprintln!(
                    "note: depth bins reduced to {} to fit this GPU's buffer limit",
                    setup.layout.bins
                );
            }
            let mut ens = ensemble(&g, &sc, &sc.view, &p, None, &setup)?;
            let stats = ens.run(&g, p.render.iterations as u64, progress_bar("iterating"))?;
            eprintln!(
                "{:.3e} iterations in {:.2} s ({:.3e} it/s), {} respawns",
                stats.iterations as f64,
                stats.seconds,
                stats.rate(),
                stats.respawns
            );
            let t0 = std::time::Instant::now();
            let rgb = if modes::is_volume(p.render.mode) {
                let grid = setup.grid.expect("volume mode has a grid");
                eprintln!(
                    "density grid {}x{}x{}",
                    grid.dims[0], grid.dims[1], grid.dims[2]
                );
                let mut vr =
                    attractor_gpu::VolumeRender::new(&g, &ens, p.render.width, p.render.height)?;
                let mut enc = g.device.create_command_encoder(&Default::default());
                vr.encode(
                    &g,
                    &mut enc,
                    &sc.view,
                    &attractor_gpu::VolumeLook::from_render(&p.render),
                    true,
                );
                g.queue.submit([enc.finish()]);
                vr.read_rgb16(&g)?
            } else {
                let acc = ens.accumulated(&g)?;
                modes::develop(
                    &acc,
                    p.render.width,
                    p.render.height,
                    setup.layout,
                    &p.render,
                )
            };
            eprintln!(
                "developed ({:?}) in {:.2} s",
                p.render.mode,
                t0.elapsed().as_secs_f64()
            );
            save_png(&out, p.render.width, p.render.height, &rgb, png8)?;
            eprintln!("wrote {}", out.display());
        }
        Cmd::Import {
            input,
            output,
            chaoscope_look,
        } => {
            let p = load(&input, chaoscope_look)?;
            let out = output.unwrap_or_else(|| input.with_extension("toml"));
            std::fs::write(&out, p.to_toml())?;
            eprintln!("wrote {}", out.display());
        }
        Cmd::Check {
            input,
            size,
            cpu_iterations,
        } => {
            let p = load(&input, false)?;
            let sc = scene::prepare_sized(&p, size, size)?;
            let view = fit_view(&p.camera, &sc.orbit.points, size, size);
            let cpu_it = cpu_iterations as u64;
            eprintln!("CPU f64 reference, 2 x {cpu_it:.1e} iterations...");
            let a = histogram(
                &sc.program,
                &sc.values,
                &sc.orbit.states,
                &view,
                cpu_it,
                64,
                11,
            );
            let b = histogram(
                &sc.program,
                &sc.values,
                &sc.orbit.states,
                &view,
                cpu_it,
                64,
                12,
            );
            let g = gpu()?;
            let setup = setup_mode(&p, &sc, &view, Mode::Gas);
            let mut ens = ensemble(&g, &sc, &view, &p, Some(1 << 12), &setup)?;
            let st = ens.run(&g, cpu_it, |_| true)?;
            let gd: Vec<f64> = ens.accumulated(&g)?.iter().map(|v| *v as f64).collect();
            let noise = tv_distance(&a, &b);
            let diff = 0.5 * (tv_distance(&gd, &a) + tv_distance(&gd, &b));
            println!("CPU vs CPU (sampling noise):   TV = {noise:.4}");
            println!(
                "GPU f32 vs CPU f64:            TV = {diff:.4}  ({:.2e} GPU iterations)",
                st.iterations as f64
            );
            let verdict = if diff <= 1.5 * noise + 0.01 {
                "consistent"
            } else {
                "DIFFERENT: f32 changes the rendered measure"
            };
            println!("verdict: {verdict}");
        }
        Cmd::Bench {
            input,
            seconds,
            particles,
            width,
            height,
            mode,
        } => {
            let mut p = load(&input, false)?;
            if let Some(m) = mode {
                p.render.mode = parse_mode(&m)?;
            }
            let sc = scene::prepare_sized(&p, width, height)?;
            let g = gpu()?;
            let setup =
                modes::setup_for_limit(&p, &sc, &sc.view, g.limits.max_storage_buffer_binding_size);
            let mut ens = ensemble(&g, &sc, &sc.view, &p, particles, &setup)?;
            ens.run(&g, ens.iterations_per_dispatch(), |_| true)?; // warm-up
            let per = ens.iterations_per_dispatch();
            let t0 = std::time::Instant::now();
            let mut total = 0u64;
            let mut secs = 0.0;
            while t0.elapsed().as_secs_f64() < seconds {
                let s = ens.run(&g, per * 4, |_| true)?;
                total += s.iterations;
                secs += s.seconds;
            }
            println!(
                "{} ({:?}): {:.3e} iterations/s ({} particles, {}x{})",
                p.equation.family.label(),
                p.render.mode,
                total as f64 / secs,
                ens.particles(),
                width,
                height
            );
        }
        Cmd::Video {
            input,
            output,
            width,
            height,
            iterations,
            codec,
            quality,
            segment,
            no_stabilize,
            start,
            end,
            png_dir,
            ffmpeg,
            mode,
        } => {
            let mut p = load(&input, false)?;
            if let Some(m) = mode {
                p.render.mode = parse_mode(&m)?;
            }
            let o = video::VideoOptions {
                output: output.unwrap_or_else(|| input.with_extension("mp4")),
                width: width.unwrap_or(p.render.width),
                height: height.unwrap_or(p.render.height),
                iterations: iterations.unwrap_or(p.render.iterations),
                codec,
                quality,
                segment,
                stabilize: !no_stabilize,
                start,
                end,
                png_dir,
                ffmpeg: video::resolve_ffmpeg(&ffmpeg),
            };
            let g = gpu()?;
            video::video(&g, &p, &o)?;
        }
        Cmd::Validate { input, samples } => {
            let p = load(&input, false)?;
            if !video::validate(&p, samples.max(2))? {
                std::process::exit(2);
            }
        }
        Cmd::Search {
            input,
            output,
            count,
            keep,
            randomness,
            seed,
        } => {
            let p = load(&input, false)?;
            let g = gpu()?;
            let cfg = attractor_core::search::SearchConfig {
                count,
                keep,
                randomness,
                seed,
                ..Default::default()
            };
            search(
                &g,
                &p,
                &cfg,
                &output,
                input
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("found"),
            )?;
        }
        Cmd::Analyze { input } => {
            let p = load(&input, false)?;
            let sc = scene::prepare(&p)?;
            println!("family: {}", p.equation.family.label());
            println!("---- equation ----\n{}------------------", sc.source);
            match lyapunov(
                &sc.program,
                &sc.values,
                sc.orbit.states[sc.orbit.states.len() / 2],
                200_000,
                5,
            ) {
                Some(l) => println!(
                    "largest Lyapunov exponent: {l:.5} per iteration ({})",
                    if l > 0.0 { "chaotic" } else { "not chaotic" }
                ),
                None => println!("largest Lyapunov exponent: undefined (orbit escaped)"),
            }
            let mut lo = [f64::INFINITY; 3];
            let mut hi = [f64::NEG_INFINITY; 3];
            for q in &sc.orbit.points {
                for c in 0..3 {
                    lo[c] = lo[c].min(q[c]);
                    hi[c] = hi[c].max(q[c]);
                }
            }
            println!(
                "extent: x [{:.4}, {:.4}]  y [{:.4}, {:.4}]  z [{:.4}, {:.4}]",
                lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]
            );
        }
        Cmd::Families => {
            for f in Family::builtin() {
                let n = f.param_names();
                let shown: Vec<&str> = n.iter().take(10).map(|s| s.as_str()).collect();
                println!(
                    "{:18} {:3} params: {}{}",
                    f.label(),
                    n.len(),
                    shown.join(", "),
                    if n.len() > 10 { ", ..." } else { "" }
                );
            }
        }
    }
    Ok(())
}

fn search(
    g: &Gpu,
    p: &Project,
    cfg: &attractor_core::search::SearchConfig,
    out: &Path,
    stem: &str,
) -> Result<()> {
    use attractor_core::search::{candidates, diverse, rank, verify};
    let t0 = std::time::Instant::now();
    let (prog, init, cands) = candidates(&p.equation.family, &p.equation.params, cfg)?;
    let searcher = attractor_gpu::Searcher::new(g, &prog)?;
    let measures = searcher.measure(g, &cands, init, cfg.transient, cfg.steps, cfg.seed as u32)?;
    let t_gpu = t0.elapsed().as_secs_f64();
    let escaped = measures.iter().filter(|m| m.status == 1).count();
    let ranked = diverse(
        &rank(&cands, &measures, cfg),
        &cands,
        &p.equation.params,
        0.5 * cfg.randomness,
    );
    eprintln!(
        "{} candidates measured on the GPU in {:.2} s: {} escaped, {} passed (lambda > {}, fill > {})",
        cands.len(),
        t_gpu,
        escaped,
        ranked.len(),
        cfg.lambda_min,
        cfg.fill_min
    );
    std::fs::create_dir_all(out)?;
    let mut thumbs = attractor_gpu::Thumbnailer::new(g, p, 240, 180)?;
    let mut found = Vec::new();
    for &i in ranked.iter().take(cfg.keep * 4) {
        if found.len() >= cfg.keep {
            break;
        }
        let c = &cands[i];
        let Some(l64) = verify(&prog, &c.values, init, cfg.lambda_min) else {
            continue;
        };
        let built = p.equation.family.build(&c.params)?;
        let Ok(img) = thumbs.render(g, &built, 3_000_000) else {
            continue;
        };
        let k = found.len() + 1;
        let mut q = p.clone();
        q.equation.params = c.params.clone();
        q.timeline = None;
        q.info.title = format!("{stem} search {k}");
        std::fs::write(out.join(format!("{stem}_{k:02}.toml")), q.to_toml())?;
        image::save_buffer(
            out.join(format!("{stem}_{k:02}.png")),
            &img,
            240,
            180,
            image::ExtendedColorType::Rgb8,
        )?;
        println!(
            "{stem}_{k:02}: lambda {l64:.4} (f64), fill {:.3}",
            measures[i].fill
        );
        found.push(img);
    }
    // Gallery: 4 columns.
    if !found.is_empty() {
        let cols = 4usize.min(found.len());
        let rows = found.len().div_ceil(cols);
        let (w, h) = (240usize, 180usize);
        let mut sheet = vec![20u8; cols * w * rows * h * 3];
        for (k, img) in found.iter().enumerate() {
            let (cx, cy) = (k % cols, k / cols);
            for y in 0..h {
                let src = &img[y * w * 3..(y + 1) * w * 3];
                let dst = ((cy * h + y) * cols * w + cx * w) * 3;
                sheet[dst..dst + w * 3].copy_from_slice(src);
            }
        }
        image::save_buffer(
            out.join("gallery.png"),
            &sheet,
            (cols * w) as u32,
            (rows * h) as u32,
            image::ExtendedColorType::Rgb8,
        )?;
    }
    eprintln!(
        "{} attractors written to {} in {:.1} s",
        found.len(),
        out.display(),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn save_png(path: &Path, w: u32, h: u32, rgb16: &[u16], png8: bool) -> Result<()> {
    if png8 {
        let v: Vec<u8> = rgb16.iter().map(|x| (x >> 8) as u8).collect();
        image::save_buffer(path, &v, w, h, image::ExtendedColorType::Rgb8)?;
    } else {
        let img = image::ImageBuffer::<image::Rgb<u16>, Vec<u16>>::from_raw(w, h, rgb16.to_vec())
            .ok_or_else(|| anyhow!("image buffer size mismatch"))?;
        img.save(path)?;
    }
    Ok(())
}
