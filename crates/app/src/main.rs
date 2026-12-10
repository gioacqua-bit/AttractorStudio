//! Attractor Studio: interactive viewer.
// Release builds on Windows are GUI programs (no console window).
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]
//!
//! Two run states share one GPU ensemble:
//! - Render: progressive accumulation until the iteration budget is reached.
//! - Animate: particles advance a few steps per frame and the image decays,
//!   so the flow along the attractor is visible as trails.
//!
//! Usage: attractor-studio [project.toml | project.csproj] [--animate]
//!        [--mode gas|light|liquid|plasma] [--particles N] [--scatter]
//!        [--capture out.png --frames N]

use anyhow::{Context as _, Result, anyhow};
use attractor_core::camera::{View, fit_view};
use attractor_core::modes::{self, Attribute, Blend, Composite};
use attractor_core::project::{Mode, Project};
use attractor_core::reference::sample_orbit;
use attractor_core::scene::{self, Scene};
use attractor_core::timeline::Timeline;
use attractor_core::tonemap::{Curve, gradient_lut, gradient_preset};
use attractor_core::{csproj, families::Family};
use attractor_gpu::{
    Display, DisplayTone, Ensemble, EnsembleConfig, Gpu, VolumeLook, VolumeRender,
};
use eframe::egui;
use glam::{DMat3, DQuat, DVec3};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

const GRADIENTS: &[&str] = &[
    "ice",
    "ember",
    "nebula",
    "spectral",
    "mono",
    "chaoscope_speed",
];
const ATTRS: &[(Attribute, &str)] = &[
    (Attribute::Speed, "speed"),
    (Attribute::Angle, "angle"),
    (Attribute::Depth, "depth"),
    (Attribute::Height, "height"),
    (Attribute::Radius, "radius"),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Run {
    Render,
    Animate,
    Paused,
}

struct Live {
    scene: Scene,
    ens: Ensemble,
    disp: Option<Display>,
    vol: Option<VolumeRender>,
    /// Iterations at the last volume smoothing.
    vol_iters: u64,
    tex: egui::TextureId,
    size: (u32, u32),
}

struct Studio {
    rs: egui_wgpu::RenderState,
    gpu: Gpu,
    project: Project,
    path: String,
    params: Vec<f64>,
    live: Option<Live>,
    run: Run,
    /// Fitted view centre and scale (pixels per unit at the current height).
    base_center: Option<DVec3>,
    base_scale: f64,
    base_height: u32,
    iterations: u64,
    dispatches_per_frame: u32,
    anim_particles: u32,
    anim_steps: u32,
    persistence: f32,
    scatter_pending: bool,
    tone: DisplayTone,
    vol_white: f32,
    vol_dirty: bool,
    search_randomness: f64,
    export_log_iters: f64,
    search_log2: u32,
    gallery: Vec<(Vec<f64>, egui::TextureHandle, f64)>,
    history: Vec<Vec<f64>>,
    hist_pos: usize,
    searcher: Option<(String, attractor_gpu::Searcher)>,
    editor: String,
    editor_err: Option<String>,
    rebuild: bool,
    refit: bool,
    status: String,
    capture: Option<(PathBuf, u32)>,
    frames: u32,
    time: f64,
    playing: bool,
    validity: Vec<(f64, bool)>,
    export: Option<(std::process::Child, PathBuf)>,
    codec: String,
    last: Instant,
    frame_ms: f32,
}

fn default_project() -> Project {
    Project::from_toml(include_str!("../../../examples/aizawa_custom.toml"))
        .expect("bundled example parses")
}

/// `examples/` beside the executable (installed layout) or in the source tree.
fn examples_dir() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    exe.ancestors()
        .skip(1)
        .take(4)
        .map(|d| d.join("examples"))
        .find(|d| d.is_dir())
}

fn writable(dir: &Path) -> bool {
    let probe = dir.join(format!(".attractor-write-test-{}", std::process::id()));
    let ok = std::fs::write(&probe, b"").is_ok();
    let _ = std::fs::remove_file(&probe);
    ok
}

fn window_icon() -> Option<egui::IconData> {
    let img = image::load_from_memory(include_bytes!("../../../assets/icon-256.png"))
        .ok()?
        .to_rgba8();
    Some(egui::IconData {
        width: img.width(),
        height: img.height(),
        rgba: img.into_raw(),
    })
}

fn load_project(path: &str) -> Result<Project> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {path}"))?;
    if path.to_ascii_lowercase().ends_with(".csproj")
        || path.to_ascii_lowercase().ends_with(".csattr")
    {
        Ok(csproj::import(&text, false)?)
    } else {
        Ok(Project::from_toml(&text)?)
    }
}

fn lut_of(stops: &[[f64; 4]]) -> Vec<[f32; 4]> {
    gradient_lut(stops, 256)
        .iter()
        .map(|c| [c[0] as f32, c[1] as f32, c[2] as f32, 1.0])
        .collect()
}

impl Studio {
    fn new(
        cc: &eframe::CreationContext<'_>,
        project: Project,
        path: String,
        run: Run,
        capture: Option<(PathBuf, u32)>,
    ) -> Result<Studio> {
        let rs = cc
            .wgpu_render_state
            .clone()
            .ok_or_else(|| anyhow!("wgpu renderer unavailable"))?;
        let gpu = Gpu {
            device: rs.device.clone(),
            queue: rs.queue.clone(),
            info: rs.adapter.get_info(),
            limits: rs.device.limits(),
        };
        let params = project.equation.params.clone();
        let tone = DisplayTone {
            linear: project.render.tone.curve == Curve::Chaoscope,
            exposure: project.render.tone.exposure as f32,
            gamma: project.render.tone.gamma as f32,
            opacity: project.render.volume.opacity as f32,
            haze: project.render.volume.haze as f32,
            mean_composite: project.render.color.composite == Composite::Mean,
            ..Default::default()
        };
        Ok(Studio {
            status: format!("GPU: {}", Gpu::describe(&gpu)),
            rs,
            gpu,
            project,
            path,
            params,
            live: None,
            run,
            base_center: None,
            base_scale: 1.0,
            base_height: 1,
            iterations: 0,
            dispatches_per_frame: 1,
            anim_particles: 1 << 16,
            anim_steps: 2,
            persistence: 0.95,
            scatter_pending: false,
            vol_white: 4.0,
            vol_dirty: true,
            search_randomness: 0.3,
            export_log_iters: 8.0,
            search_log2: 12,
            gallery: Vec::new(),
            history: Vec::new(),
            hist_pos: 0,
            searcher: None,
            editor: String::new(),
            editor_err: None,
            tone,
            rebuild: true,
            refit: true,
            capture,
            frames: 0,
            time: 0.0,
            playing: false,
            validity: Vec::new(),
            export: None,
            codec: "x265".into(),
            last: Instant::now(),
            frame_ms: 16.0,
        })
    }

    fn view_for(&self, size: (u32, u32)) -> View {
        let q = self.project.camera.quat();
        View {
            rot: DMat3::from_quat(q),
            center: self.base_center.unwrap_or(DVec3::ZERO),
            scale: self.base_scale * size.1 as f64 / self.base_height.max(1) as f64
                * self.project.camera.zoom,
            perspective: self.project.camera.perspective,
            width: size.0,
            height: size.1,
        }
    }

    /// (Re)create scene, ensemble and display for the given image size.
    fn build(&mut self, size: (u32, u32)) -> Result<()> {
        self.project.equation.params = self.params.clone();
        let sc = scene::prepare_sized(&self.project, size.0, size.1)?;
        if self.refit || self.base_center.is_none() {
            let mut cam = self.project.camera.clone();
            cam.zoom = 1.0;
            let fitted = fit_view(&cam, &sc.orbit.points, size.0, size.1);
            self.base_center = Some(fitted.center);
            self.base_scale = fitted.scale;
            self.base_height = size.1;
            self.refit = false;
        }
        let view = self.view_for(size);
        let setup = modes::setup_for_limit(
            &self.project,
            &sc,
            &view,
            self.gpu.limits.max_storage_buffer_binding_size,
        );
        if setup.layout.bins > 1
            && setup.layout.bins
                < modes::Layout::for_mode(self.project.render.mode, &self.project.render.volume)
                    .bins
        {
            self.status = format!(
                "depth bins reduced to {} to fit this GPU's buffer limit",
                setup.layout.bins
            );
        }
        let animate = self.run == Run::Animate;
        let cfg = EnsembleConfig {
            particles: if animate {
                self.anim_particles
            } else {
                self.project.render.particles
            },
            steps: if animate { Some(self.anim_steps) } else { None },
            seed: self.project.render.seed,
            warm_steps: if animate { 16 } else { 64 },
            ..Default::default()
        };
        let ens = Ensemble::new(
            &self.gpu,
            &sc.program,
            &sc.values,
            &view,
            &sc.orbit.states,
            &cfg,
            &setup,
        )?;
        let (disp, vol) = if modes::is_volume(self.project.render.mode) {
            (
                None,
                Some(VolumeRender::new(&self.gpu, &ens, size.0, size.1)?),
            )
        } else {
            (
                Some(Display::new(
                    &self.gpu,
                    &ens,
                    &lut_of(&self.project.render.stops()),
                )?),
                None,
            )
        };
        let tex_view = match (&disp, &vol) {
            (Some(d), _) => d.view.clone(),
            (None, Some(v)) => v.view.clone(),
            _ => unreachable!(),
        };
        let tex = {
            let mut r = self.rs.renderer.write();
            if let Some(old) = &self.live {
                r.free_texture(&old.tex);
            }
            r.register_native_texture(&self.rs.device, &tex_view, wgpu::FilterMode::Linear)
        };
        self.live = Some(Live {
            scene: sc,
            ens,
            disp,
            vol,
            vol_iters: 0,
            tex,
            size,
        });
        self.iterations = 0;
        self.dispatches_per_frame = 1;
        Ok(())
    }

    fn view_changed(&mut self) {
        let Some(size) = self.live.as_ref().map(|l| l.size) else {
            return;
        };
        let v = self.view_for(size);
        if let Some(l) = &mut self.live {
            l.ens.update_view(&self.gpu, &v);
            if self.run != Run::Animate && !modes::is_volume(self.project.render.mode) {
                let mut enc = self.gpu.device.create_command_encoder(&Default::default());
                l.ens.encode_clear(&mut enc);
                self.gpu.queue.submit([enc.finish()]);
                self.iterations = 0;
                if self.run == Run::Paused {
                    self.run = Run::Render;
                }
            }
        }
    }

    /// Apply edited parameters: fast path when the equation source is unchanged.
    fn params_changed(&mut self) {
        let built = match self.project.equation.family.build(&self.params) {
            Ok(b) => b,
            Err(e) => {
                self.status = e.to_string();
                return;
            }
        };
        let Some(l) = &mut self.live else { return };
        if built.source != l.scene.source {
            self.rebuild = true;
            return;
        }
        match sample_orbit(
            &l.scene.program,
            &built.values,
            built.initial,
            2_000,
            8_192,
            8,
            self.project.render.seed,
        ) {
            Ok(o) => {
                l.ens.set_params(&self.gpu, &built.values);
                l.ens.set_seeds(&self.gpu, &o.states);
                l.scene.values = built.values;
                l.scene.orbit = o;
                self.status = "parameters updated".into();
            }
            Err(e) => {
                l.ens.set_params(&self.gpu, &built.values);
                l.scene.values = built.values;
                self.status = format!("{e}");
            }
        }
        if self.run != Run::Animate {
            let mut enc = self.gpu.device.create_command_encoder(&Default::default());
            l.ens.encode_clear(&mut enc);
            self.gpu.queue.submit([enc.finish()]);
            self.iterations = 0;
            if self.run == Run::Paused {
                self.run = Run::Render;
            }
        }
    }

    fn scatter(&mut self) {
        let Some(l) = &self.live else { return };
        let pts = &l.scene.orbit.points;
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for p in pts {
            for c in 0..3 {
                lo[c] = lo[c].min(p[c]);
                hi[c] = hi[c].max(p[c]);
            }
        }
        // Box 1.5x the attractor's extent (in state space for 3D maps).
        for c in 0..3 {
            let (m, h) = (0.5 * (lo[c] + hi[c]), 0.75 * (hi[c] - lo[c]));
            lo[c] = m - h;
            hi[c] = m + h;
        }
        l.ens.scatter(&self.gpu, lo, hi, self.frames as u64 + 7);
    }

    fn save_png(&mut self) -> Result<PathBuf> {
        let l = self
            .live
            .as_ref()
            .ok_or_else(|| anyhow!("nothing rendered"))?;
        // Volume modes: the accumulation is a 3D grid; the image is the
        // volume renderer's output (what is on screen).
        let rgb = match &l.vol {
            Some(v) => v.read_rgb16(&self.gpu)?,
            None => {
                let acc = l.ens.accumulated(&self.gpu)?;
                modes::develop(&acc, l.size.0, l.size.1, l.ens.layout, &self.project.render)
            }
        };
        let out = self
            .save_dialog("PNG image", "png")
            .ok_or_else(|| anyhow!("cancelled"))?;
        let img =
            image::ImageBuffer::<image::Rgb<u16>, Vec<u16>>::from_raw(l.size.0, l.size.1, rgb)
                .ok_or_else(|| anyhow!("size mismatch"))?;
        img.save(&out)?;
        Ok(out)
    }

    /// Save dialog starting next to the current project when that folder is
    /// writable (not, e.g., the examples under Program Files).
    /// `ATTRACTOR_STUDIO_SAVE_AS=<path>` (without extension) skips the dialog;
    /// used for scripted tests.
    fn save_dialog(&self, what: &str, ext: &str) -> Option<PathBuf> {
        if let Ok(p) = std::env::var("ATTRACTOR_STUDIO_SAVE_AS") {
            return Some(PathBuf::from(p).with_extension(ext));
        }
        let cur = Path::new(&self.path);
        let stem = cur
            .file_stem()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("attractor");
        let mut d = rfd::FileDialog::new()
            .add_filter(what, &[ext])
            .set_file_name(format!("{stem}.{ext}"));
        if let Some(dir) = cur.parent().filter(|d| writable(d)) {
            d = d.set_directory(dir);
        }
        d.save_file().map(|p| {
            if p.extension().is_none() {
                p.with_extension(ext)
            } else {
                p
            }
        })
    }

    fn write_project(&mut self, out: &Path) -> Result<()> {
        self.project.equation.params = self.params.clone();
        std::fs::write(out, self.project.to_toml())
            .with_context(|| format!("writing {}", out.display()))
    }

    fn save_project(&mut self) -> Result<PathBuf> {
        let out = self
            .save_dialog("Attractor Studio project", "toml")
            .ok_or_else(|| anyhow!("cancelled"))?;
        self.write_project(&out)?;
        self.path = out.display().to_string();
        Ok(out)
    }

    fn open(&mut self, path: String) {
        match load_project(&path) {
            Ok(p) => {
                self.params = p.equation.params.clone();
                self.project = p;
                self.refit = true;
                self.rebuild = true;
                self.searcher = None;
                self.gallery.clear();
                self.history.clear();
                self.hist_pos = 0;
                self.status = format!("opened {path}");
                self.path = path;
            }
            Err(e) => self.status = format!("{e:#}"),
        }
    }

    /// Show the project as it is at `self.time` (parameters, camera, tone).
    fn seek(&mut self) {
        let Some(tl) = self.project.timeline.clone() else {
            return;
        };
        let mut base = self.project.clone();
        base.equation.params = self.params.clone();
        let p = tl.apply(&base, self.time);
        let cam_changed = p.camera != self.project.camera;
        let params_changed = p.equation.params != self.params;
        self.project.camera = p.camera.clone();
        self.tone.exposure = p.render.tone.exposure as f32;
        self.tone.gamma = p.render.tone.gamma as f32;
        self.tone.opacity = p.render.volume.opacity as f32;
        self.tone.haze = p.render.volume.haze as f32;
        if params_changed {
            self.params = p.equation.params.clone();
            self.params_changed();
        }
        if cam_changed {
            self.view_changed();
        }
    }

    fn validate_path(&mut self) {
        self.validity.clear();
        let Some(tl) = self.project.timeline.clone() else {
            return;
        };
        let mut base = self.project.clone();
        base.equation.params = self.params.clone();
        for i in 0..40 {
            let t = tl.duration * i as f64 / 39.0;
            let p = tl.apply(&base, t);
            let ok = p
                .equation
                .family
                .build(&p.equation.params)
                .ok()
                .and_then(|b| {
                    let prog = b.compile().ok()?;
                    let o = sample_orbit(&prog, &b.values, b.initial, 5_000, 1_000, 4, 1).ok()?;
                    attractor_core::reference::lyapunov(
                        &prog,
                        &b.values,
                        o.states[o.states.len() / 2],
                        20_000,
                        2,
                    )
                });
            self.validity
                .push((t, ok.map(|l| l > 0.0).unwrap_or(false)));
        }
        let bad = self.validity.iter().filter(|v| !v.1).count();
        self.status = if bad == 0 {
            "path OK: chaotic at all 40 samples".into()
        } else {
            format!("{bad} of 40 samples are not chaotic (red on the strip)")
        };
    }

    /// Asks for the video file; writes the project (same name, .toml) and a
    /// log (.log) beside it and runs `attractor video` in the background.
    fn start_export(&mut self) -> Result<PathBuf> {
        let out = self
            .save_dialog("MP4 video", "mp4")
            .ok_or_else(|| anyhow!("cancelled"))?;
        let toml = out.with_extension("toml");
        self.write_project(&toml)?;
        let log = out.with_extension("log");
        let exe = std::env::current_exe()?
            .with_file_name(format!("attractor{}", std::env::consts::EXE_SUFFIX));
        let mut cmd = std::process::Command::new(&exe);
        cmd.arg("video")
            .arg(&toml)
            .arg("-o")
            .arg(&out)
            .args(["--codec", &self.codec])
            .arg("--iterations")
            .arg(format!("{:e}", 10f64.powf(self.export_log_iters)))
            .stdout(std::fs::File::create(&log)?)
            .stderr(std::fs::File::create(&log)?.try_clone()?);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        let child = cmd
            .spawn()
            .with_context(|| format!("starting {}", exe.display()))?;
        self.export = Some((child, out.clone()));
        Ok(out)
    }

    /// Last progress line of the running export's log.
    fn export_progress(&self) -> Option<String> {
        let (_, out) = self.export.as_ref()?;
        let text = std::fs::read_to_string(out.with_extension("log")).ok()?;
        text.split(['\r', '\n'])
            .rev()
            .find(|l| !l.trim().is_empty())
            .map(|l| l.trim().to_string())
    }

    fn timeline_ui(&mut self, ui: &mut egui::Ui) {
        egui::CollapsingHeader::new("Timeline")
            .default_open(self.project.timeline.is_some())
            .show(ui, |ui| {
                if self.project.timeline.is_none() {
                    ui.label(
                        egui::RichText::new(
                            "A timeline turns the current view into a video: store \"keys\" \
                             (parameter values, camera) at chosen times; the video moves \
                             smoothly between them.",
                        )
                        .small(),
                    );
                    if ui.button("Create timeline").clicked() {
                        self.project.timeline = Some(Timeline::default());
                    }
                    return;
                }
                let mut tl = self.project.timeline.take().unwrap();
                ui.label(
                    egui::RichText::new(
                        "1. Move the time slider.  2. Change parameters or drag the view.  \
                         3. Press Key parameters / Key camera.  Repeat at other times; \
                         values in between are interpolated.  Play previews, Export video \
                         renders the file.",
                    )
                    .small(),
                );
                ui.horizontal(|ui| {
                    ui.label("duration s");
                    ui.add(
                        egui::DragValue::new(&mut tl.duration)
                            .speed(0.1)
                            .range(0.1..=3600.0),
                    );
                    ui.label("fps");
                    ui.add(
                        egui::DragValue::new(&mut tl.fps)
                            .speed(1.0)
                            .range(1.0..=120.0),
                    );
                });
                ui.horizontal(|ui| {
                    ui.label("motion blur");
                    ui.add(egui::Slider::new(&mut tl.shutter, 0.0..=1.0).text("shutter"));
                });
                let mut t = self.time.min(tl.duration);
                let slider = ui.add(egui::Slider::new(&mut t, 0.0..=tl.duration).text("time s"));
                // Key marks and path validity under the slider.
                let r = slider.rect;
                let track = ui.spacing().slider_width;
                let strip = egui::Rect::from_min_size(
                    egui::pos2(r.left(), r.bottom() + 1.0),
                    egui::vec2(track, 5.0),
                );
                let painter = ui.painter();
                let x_of = |time: f64| {
                    strip.left() + (time / tl.duration.max(1e-9)) as f32 * strip.width()
                };
                for w in self.validity.windows(2) {
                    let col = if w[0].1 && w[1].1 {
                        egui::Color32::from_rgb(60, 160, 80)
                    } else {
                        egui::Color32::from_rgb(200, 60, 50)
                    };
                    painter.rect_filled(
                        egui::Rect::from_x_y_ranges(x_of(w[0].0)..=x_of(w[1].0), strip.y_range()),
                        0.0,
                        col,
                    );
                }
                for kt in tl.key_times() {
                    let x = x_of(kt);
                    painter.line_segment(
                        [
                            egui::pos2(x, strip.top() - 3.0),
                            egui::pos2(x, strip.bottom() + 2.0),
                        ],
                        egui::Stroke::new(2.0, egui::Color32::YELLOW),
                    );
                }
                ui.add_space(8.0);
                let mut scrubbed = slider.changed();
                ui.horizontal(|ui| {
                    if ui
                        .button(if self.playing { "Stop" } else { "Play" })
                        .clicked()
                    {
                        self.playing = !self.playing;
                    }
                    if ui
                        .button("Key parameters")
                        .on_hover_text("Store all equation parameters at the current time")
                        .clicked()
                    {
                        for (i, v) in self.params.iter().enumerate() {
                            let name = self
                                .project
                                .equation
                                .family
                                .param_names()
                                .get(i)
                                .cloned()
                                .unwrap_or_else(|| i.to_string());
                            tl.set_key(&format!("param:{name}"), t, vec![*v]);
                        }
                    }
                    if ui
                        .button("Key camera")
                        .on_hover_text("Store the view (rotation and zoom) at the current time")
                        .clicked()
                    {
                        let q = self.project.camera.rotation;
                        tl.set_key("camera.rotation", t, q.to_vec());
                        tl.set_key("camera.zoom", t, vec![self.project.camera.zoom]);
                    }
                });
                ui.horizontal(|ui| {
                    if ui
                        .button("Validate path")
                        .on_hover_text(
                            "Check that the attractor stays chaotic along the whole timeline \
                             (green strip under the slider) or collapses / escapes (red)",
                        )
                        .clicked()
                    {
                        self.project.timeline = Some(tl.clone());
                        self.validate_path();
                    }
                    if ui.button("Clear keys").clicked() {
                        tl.tracks.clear();
                        self.validity.clear();
                    }
                });
                ui.separator();
                ui.label("Video export");
                ui.horizontal(|ui| {
                    ui.label("size");
                    ui.add(
                        egui::DragValue::new(&mut self.project.render.width)
                            .range(64..=7680)
                            .speed(8.0),
                    );
                    ui.label("×");
                    ui.add(
                        egui::DragValue::new(&mut self.project.render.height)
                            .range(64..=4320)
                            .speed(8.0),
                    );
                    for (name, w, h) in [("720p", 1280, 720), ("1080p", 1920, 1080)] {
                        if ui.small_button(name).clicked() {
                            self.project.render.width = w;
                            self.project.render.height = h;
                        }
                    }
                });
                ui.add(
                    egui::Slider::new(&mut self.export_log_iters, 6.0..=10.0)
                        .text("iterations per frame (log10)"),
                )
                .on_hover_text(
                    "More iterations: less grain, slower export. 8 (1e8) is a good start.",
                );
                let frames = (tl.duration * tl.fps).round() as u64;
                ui.label(
                    egui::RichText::new(format!(
                        "{frames} frames, {:.1e} iterations in total",
                        frames as f64 * 10f64.powf(self.export_log_iters)
                    ))
                    .small(),
                );
                if tl.tracks.is_empty() {
                    ui.colored_label(
                        egui::Color32::from_rgb(220, 170, 60),
                        "No keys yet: the video would show a still image.",
                    );
                }
                ui.horizontal(|ui| {
                    egui::ComboBox::from_id_salt("codec")
                        .selected_text(self.codec.as_str())
                        .show_ui(ui, |ui| {
                            for c in ["x265", "qsv", "av1"] {
                                ui.selectable_value(&mut self.codec, c.to_string(), c);
                            }
                        });
                    let busy = self.export.is_some();
                    if ui
                        .add_enabled(!busy, egui::Button::new("Export video…"))
                        .on_hover_text(
                            "Choose the .mp4 file; the project (.toml) and a log (.log) are \
                             written beside it. Needs ffmpeg. x265: HEVC on the CPU; qsv: HEVC \
                             on the Intel GPU (faster); av1: smallest files, slowest.",
                        )
                        .clicked()
                    {
                        self.project.timeline = Some(tl.clone());
                        self.status = match self.start_export() {
                            Ok(p) => format!("exporting {}", p.display()),
                            Err(e) => format!("{e:#}"),
                        };
                    }
                });
                if self.playing {
                    t += self.frame_ms as f64 / 1000.0;
                    if t > tl.duration {
                        t = 0.0;
                    }
                    scrubbed = true;
                    ui.ctx().request_repaint();
                }
                self.project.timeline = Some(tl);
                if scrubbed {
                    self.time = t;
                    self.seek();
                }
            });
        if let Some((c, out)) = &mut self.export {
            match c.try_wait() {
                Ok(Some(st)) => {
                    let out = out.clone();
                    let last = self.export_progress().unwrap_or_default();
                    self.status = if st.success() {
                        format!("video written: {}", out.display())
                    } else {
                        format!(
                            "export failed: {last} (log: {})",
                            out.with_extension("log").display()
                        )
                    };
                    self.export = None;
                }
                _ => {
                    if self.frames.is_multiple_of(15)
                        && let Some(l) = self.export_progress()
                    {
                        self.status = l;
                    }
                    ui.ctx()
                        .request_repaint_after(std::time::Duration::from_millis(250));
                }
            }
        }
    }

    fn volume_ui(&mut self, ui: &mut egui::Ui, mode: Mode) {
        let light_ui = |ui: &mut egui::Ui, l: &mut [f64; 3]| {
            let (mut az, mut el) = (
                l[0].atan2(l[2]).to_degrees(),
                l[1].clamp(-1.0, 1.0).asin().to_degrees(),
            );
            let a = ui.add(egui::Slider::new(&mut az, -180.0..=180.0).text("light azimuth"));
            let e = ui.add(egui::Slider::new(&mut el, -89.0..=89.0).text("light elevation"));
            if a.changed() || e.changed() {
                let (az, el) = (az.to_radians(), el.to_radians());
                *l = [az.sin() * el.cos(), el.sin(), az.cos() * el.cos()];
            }
        };
        let rgb = |ui: &mut egui::Ui, label: &str, c: &mut [f64; 3]| {
            let mut f = [c[0] as f32, c[1] as f32, c[2] as f32];
            ui.horizontal(|ui| {
                if ui.color_edit_button_rgb(&mut f).changed() {
                    *c = [f[0] as f64, f[1] as f64, f[2] as f64];
                }
                ui.label(label);
            });
        };
        let before_smooth = (
            self.project.render.surface.smoothing,
            self.project.render.medium.smoothing,
        );
        if mode == Mode::Solid {
            egui::CollapsingHeader::new("Surface")
                .default_open(true)
                .show(ui, |ui| {
                    let s = &mut self.project.render.surface;
                    ui.add(
                        egui::Slider::new(&mut s.iso, 0.05..=20.0)
                            .logarithmic(true)
                            .text("iso level (x mean)"),
                    );
                    ui.add(
                        egui::Slider::new(&mut s.smoothing, 0.0..=4.0).text("smoothing (voxels)"),
                    );
                    ui.add(egui::Slider::new(&mut s.roughness, 0.02..=1.0).text("roughness"));
                    ui.add(egui::Slider::new(&mut s.shadow, 0.0..=2.0).text("shadow"));
                    ui.add(egui::Slider::new(&mut s.occlusion, 0.0..=2.0).text("occlusion"));
                    light_ui(ui, &mut s.light);
                    rgb(ui, "diffuse", &mut s.diffuse);
                    rgb(ui, "secondary (away from light)", &mut s.secondary);
                    rgb(ui, "specular", &mut s.specular);
                    rgb(ui, "ambient", &mut s.ambient);
                    rgb(ui, "background", &mut s.background);
                });
        } else {
            egui::CollapsingHeader::new("Medium")
                .default_open(true)
                .show(ui, |ui| {
                    let m = &mut self.project.render.medium;
                    ui.add(
                        egui::Slider::new(&mut m.density, 0.001..=2.0)
                            .logarithmic(true)
                            .text("density"),
                    );
                    ui.add(egui::Slider::new(&mut m.albedo, 0.0..=1.0).text("albedo"));
                    ui.add(egui::Slider::new(&mut m.anisotropy, -0.9..=0.9).text("anisotropy g"));
                    ui.add(
                        egui::Slider::new(&mut m.smoothing, 0.0..=4.0).text("smoothing (voxels)"),
                    );
                    ui.checkbox(&mut m.tint, "tint by density (gradient)");
                    light_ui(ui, &mut m.light);
                    rgb(ui, "ambient", &mut m.ambient);
                    rgb(ui, "background", &mut m.background);
                });
        }
        ui.add(
            egui::Slider::new(&mut self.vol_white, 0.5..=50.0)
                .logarithmic(true)
                .text("white point"),
        );
        if before_smooth
            != (
                self.project.render.surface.smoothing,
                self.project.render.medium.smoothing,
            )
        {
            self.vol_dirty = true;
        }
        ui.label("Rotating keeps the accumulated volume.");
    }

    fn apply_params(&mut self, p: Vec<f64>) {
        self.params = p;
        self.refit = true;
        self.rebuild = true;
    }

    fn run_search(&mut self, ctx: &egui::Context) -> Result<String> {
        use attractor_core::search::{SearchConfig, candidates, diverse, rank, verify};
        let t0 = Instant::now();
        let cfg = SearchConfig {
            count: 1 << self.search_log2,
            randomness: self.search_randomness,
            seed: self.frames as u64 + 1,
            ..Default::default()
        };
        let (prog, init, cands) = candidates(&self.project.equation.family, &self.params, &cfg)?;
        let src = self.project.equation.family.build(&self.params)?.source;
        if self.searcher.as_ref().map(|s| s.0 != src).unwrap_or(true) {
            self.searcher = Some((src, attractor_gpu::Searcher::new(&self.gpu, &prog)?));
        }
        let ms = self.searcher.as_ref().unwrap().1.measure(
            &self.gpu,
            &cands,
            init,
            cfg.transient,
            cfg.steps,
            cfg.seed as u32,
        )?;
        let ranked = diverse(
            &rank(&cands, &ms, &cfg),
            &cands,
            &self.params,
            0.5 * cfg.randomness,
        );
        let mut p = self.project.clone();
        p.equation.params = self.params.clone();
        let mut th = attractor_gpu::Thumbnailer::new(&self.gpu, &p, 160, 120)?;
        self.gallery.clear();
        for &i in ranked.iter().take(48) {
            if self.gallery.len() >= 12 {
                break;
            }
            let c = &cands[i];
            let Some(l) = verify(&prog, &c.values, init, cfg.lambda_min) else {
                continue;
            };
            let built = self.project.equation.family.build(&c.params)?;
            let Ok(rgb) = th.render(&self.gpu, &built, 1_000_000) else {
                continue;
            };
            let img = egui::ColorImage::from_rgb([160, 120], &rgb);
            let tex = ctx.load_texture(
                format!("found{}", self.gallery.len()),
                img,
                egui::TextureOptions::LINEAR,
            );
            self.gallery.push((c.params.clone(), tex, l));
        }
        Ok(format!(
            "{} candidates, {} passed, {} shown ({:.1} s); click one to use it",
            cands.len(),
            ranked.len(),
            self.gallery.len(),
            t0.elapsed().as_secs_f64()
        ))
    }

    fn search_ui(&mut self, ui: &mut egui::Ui) {
        if ui.input(|i| i.key_pressed(egui::Key::F3)) && !ui.ctx().egui_wants_keyboard_input() {
            let ctx = ui.ctx().clone();
            self.status = match self.run_search(&ctx) {
                Ok(m) => m,
                Err(e) => format!("search: {e:#}"),
            };
        }
        egui::CollapsingHeader::new("Search")
            .default_open(false)
            .show(ui, |ui| {
                ui.add(
                    egui::Slider::new(&mut self.search_randomness, 0.01..=1.0).text("randomness"),
                );
                ui.add(egui::Slider::new(&mut self.search_log2, 8..=16).text("candidates (log2)"));
                ui.horizontal(|ui| {
                    if ui.button("Search (F3)").clicked() {
                        let ctx = ui.ctx().clone();
                        self.status = match self.run_search(&ctx) {
                            Ok(m) => m,
                            Err(e) => format!("search: {e:#}"),
                        };
                    }
                    if ui
                        .add_enabled(self.hist_pos > 0, egui::Button::new("< Previous"))
                        .clicked()
                    {
                        self.hist_pos -= 1;
                        let p = self.history[self.hist_pos].clone();
                        self.apply_params(p);
                    }
                    if ui
                        .add_enabled(
                            self.hist_pos + 1 < self.history.len(),
                            egui::Button::new("Next >"),
                        )
                        .clicked()
                    {
                        self.hist_pos += 1;
                        let p = self.history[self.hist_pos].clone();
                        self.apply_params(p);
                    }
                });
                let mut pick = None;
                egui::Grid::new("gallery")
                    .spacing([4.0, 4.0])
                    .show(ui, |ui| {
                        for (k, (p, tex, l)) in self.gallery.iter().enumerate() {
                            let b = egui::Button::image(egui::Image::new(
                                egui::load::SizedTexture::new(tex.id(), egui::vec2(96.0, 72.0)),
                            ));
                            if ui
                                .add(b)
                                .on_hover_text(format!("Lyapunov exponent {l:.4} per iteration"))
                                .clicked()
                            {
                                pick = Some(p.clone());
                            }
                            if k % 3 == 2 {
                                ui.end_row();
                            }
                        }
                    });
                if let Some(p) = pick {
                    if self.history.is_empty() {
                        self.history.push(self.params.clone());
                    }
                    self.history.truncate(self.hist_pos + 1);
                    self.history.push(p.clone());
                    self.hist_pos = self.history.len() - 1;
                    self.apply_params(p);
                }
            });
    }

    fn editor_ui(&mut self, ui: &mut egui::Ui) {
        egui::CollapsingHeader::new("Equation editor").default_open(false).show(ui, |ui| {
            ui.horizontal(|ui| {
                if ui.button("Load current").clicked() {
                    match self.project.equation.family.build(&self.params) {
                        Ok(b) => {
                            self.editor = match &self.project.equation.family {
                                Family::Custom { source } => source.clone(),
                                _ => format!("param {}\n{}", b.param_names.join(", "), b.source),
                            };
                            self.editor_err = None;
                        }
                        Err(e) => self.editor_err = Some(e.to_string()),
                    }
                }
                if ui.button("Compile & use").clicked() {
                    match attractor_core::expr::parse(&self.editor, &[]) {
                        Err(e) => self.editor_err = Some(e.to_string()),
                        Ok(prog) => {
                            // Keep values of parameters whose names survive.
                            let old = self.project.equation.family.build(&self.params).ok();
                            let vals: Vec<f64> = prog
                                .params
                                .iter()
                                .map(|n| old.as_ref().and_then(|b| b.param_names.iter().position(|m| m == n).map(|i| b.values[i])).unwrap_or(0.0))
                                .collect();
                            self.project.equation.family = Family::Custom { source: self.editor.clone() };
                            self.editor_err = None;
                            self.searcher = None;
                            self.apply_params(vals);
                            let built = self.project.equation.family.build(&self.params);
                            let verdict = built.ok().and_then(|b| {
                                let p = b.compile().ok()?;
                                let o = attractor_core::reference::sample_orbit(&p, &b.values, b.initial, 5_000, 1_000, 4, 3).ok()?;
                                attractor_core::reference::lyapunov(&p, &b.values, o.states[o.states.len() / 2], 20_000, 4)
                            });
                            self.status = match verdict {
                                Some(l) if l > 1e-3 => format!("compiled: {} parameters; Lyapunov exponent {l:.4} (chaotic)", prog.params.len()),
                                Some(l) => format!("compiled; Lyapunov exponent {l:.4}: not chaotic at these values (fixed point or cycle)"),
                                None => "compiled; the orbit escapes from the initial point at these values".into(),
                            };
                        }
                    }
                }
            });
            ui.add(egui::TextEdit::multiline(&mut self.editor).code_editor().desired_rows(10).desired_width(f32::INFINITY));
            if let Some(e) = &self.editor_err {
                ui.colored_label(egui::Color32::from_rgb(230, 90, 80), e);
            }
            ui.label(egui::RichText::new("x' = ..., y' = ..., z' = ... ; let, param, plot = (a, b, c); u = random in [0,1)").small());
        });
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        ui.heading("Attractor Studio");
        let field = ui.add(
            egui::TextEdit::singleline(&mut self.path)
                .hint_text("project path (Enter to open)")
                .desired_width(f32::INFINITY),
        );
        if field.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
            self.open(self.path.clone());
        }
        ui.horizontal(|ui| {
            if ui.button("Open…").clicked() {
                let mut d = rfd::FileDialog::new()
                    .add_filter("Projects", &["toml", "csproj", "csattr"])
                    .add_filter("All files", &["*"]);
                if let Some(dir) = Path::new(&self.path).parent().filter(|d| d.is_dir()) {
                    d = d.set_directory(dir);
                } else if let Some(ex) = examples_dir() {
                    d = d.set_directory(ex);
                }
                if let Some(p) = d.pick_file() {
                    self.open(p.display().to_string());
                }
            }
            if ui.button("Save project…").clicked() {
                self.status = match self.save_project() {
                    Ok(p) => format!("saved {}", p.display()),
                    Err(e) => format!("{e:#}"),
                };
            }
            if ui.button("Save PNG…").clicked() {
                self.status = match self.save_png() {
                    Ok(p) => format!("saved {}", p.display()),
                    Err(e) => format!("{e:#}"),
                };
            }
        });
        ui.separator();

        // Run controls.
        ui.horizontal(|ui| {
            let was = self.run;
            ui.selectable_value(&mut self.run, Run::Render, "Render");
            ui.selectable_value(&mut self.run, Run::Animate, "Animate");
            ui.selectable_value(&mut self.run, Run::Paused, "Pause");
            if (was == Run::Animate) != (self.run == Run::Animate) && self.run != Run::Paused {
                self.rebuild = true;
            }
        });
        let mut mode = self.project.render.mode;
        egui::ComboBox::from_id_salt("mode")
            .selected_text(format!("{mode:?}"))
            .show_ui(ui, |ui| {
                for m in [
                    Mode::Gas,
                    Mode::Light,
                    Mode::Liquid,
                    Mode::Plasma,
                    Mode::Solid,
                    Mode::Volumetric,
                ] {
                    ui.selectable_value(&mut mode, m, format!("{m:?}"));
                }
            });
        if mode != self.project.render.mode {
            self.project.render.mode = mode;
            self.rebuild = true;
        }
        if self.run == Run::Animate {
            ui.add(egui::Slider::new(&mut self.persistence, 0.0..=0.995).text("trail persistence"));
            let mut steps = self.anim_steps;
            ui.add(egui::Slider::new(&mut steps, 1..=32).text("steps / frame"));
            let mut parts_log = (self.anim_particles as f32).log2() as u32;
            ui.add(egui::Slider::new(&mut parts_log, 12..=22).text("particles (log2)"));
            if steps != self.anim_steps || parts_log != (self.anim_particles as f32).log2() as u32 {
                self.anim_steps = steps;
                self.anim_particles = 1 << parts_log;
                self.rebuild = true;
            }
            if ui.button("Scatter particles (attraction)").clicked() {
                self.scatter();
            }
        } else {
            let mut budget = self.project.render.iterations.log10();
            if ui
                .add(egui::Slider::new(&mut budget, 7.0..=11.0).text("iterations (log10)"))
                .changed()
            {
                self.project.render.iterations = 10f64.powf(budget);
            }
        }
        ui.separator();

        // Equation parameters.
        egui::CollapsingHeader::new(format!(
            "Equation: {}",
            self.project.equation.family.label()
        ))
        .default_open(true)
        .show(ui, |ui| {
            let names = self.project.equation.family.param_names();
            let mut changed = false;
            egui::Grid::new("params").num_columns(2).show(ui, |ui| {
                for (i, v) in self.params.iter_mut().enumerate() {
                    ui.label(names.get(i).map(|s| s.as_str()).unwrap_or("?"));
                    let speed = 0.002 * (v.abs() + 0.05);
                    changed |= ui
                        .add(egui::DragValue::new(v).speed(speed).max_decimals(6))
                        .changed();
                    ui.end_row();
                }
            });
            if changed {
                self.params_changed();
            }
            if let Family::Custom { .. } = self.project.equation.family {
                ui.label("Custom equation: edit it in the Equation editor below.");
            }
        });

        self.search_ui(ui);
        self.editor_ui(ui);
        self.timeline_ui(ui);

        // Tone.
        egui::CollapsingHeader::new("Tone")
            .default_open(true)
            .show(ui, |ui| {
                let t = &mut self.tone;
                ui.add(
                    egui::Slider::new(&mut t.exposure, 0.01..=20.0)
                        .logarithmic(true)
                        .text("exposure"),
                );
                ui.add(egui::Slider::new(&mut t.gamma, 0.3..=4.0).text("gamma"));
                ui.add(
                    egui::Slider::new(&mut t.white, 1.0..=500.0)
                        .logarithmic(true)
                        .text("white (x mean)"),
                );
                ui.checkbox(&mut t.linear, "linear curve (Chaoscope)");
                self.project.render.tone.exposure = t.exposure as f64;
                self.project.render.tone.gamma = t.gamma as f64;
                self.project.render.tone.curve = if t.linear {
                    Curve::Chaoscope
                } else {
                    Curve::Log
                };
                let mono = matches!(
                    self.project.render.mode,
                    Mode::Gas | Mode::Liquid | Mode::Volumetric
                );
                if mono {
                    let mut g = self.project.render.gradient.clone();
                    egui::ComboBox::from_id_salt("grad")
                        .selected_text(&g)
                        .show_ui(ui, |ui| {
                            for n in GRADIENTS {
                                ui.selectable_value(&mut g, n.to_string(), *n);
                            }
                        });
                    if g != self.project.render.gradient && gradient_preset(&g).is_some() {
                        self.project.render.gradient = g;
                        self.project.render.stops = None;
                        if let Some(Live { disp: Some(d), .. }) = &self.live {
                            d.set_gradient(&self.gpu, &lut_of(&self.project.render.stops()));
                        }
                    }
                }
            });

        // Colour (Light, Plasma) and volume (Liquid, Plasma).
        let mode = self.project.render.mode;
        if matches!(mode, Mode::Light | Mode::Plasma) {
            egui::CollapsingHeader::new("Colour")
                .default_open(true)
                .show(ui, |ui| {
                    let c = &mut self.project.render.color;
                    let before = (
                        c.attr_a,
                        c.attr_b,
                        c.blend,
                        c.gradient_a.clone(),
                        c.gradient_b.clone(),
                    );
                    for (label, attr, grad) in [
                        ("A", &mut c.attr_a, &mut c.gradient_a),
                        ("B", &mut c.attr_b, &mut c.gradient_b),
                    ] {
                        ui.horizontal(|ui| {
                            egui::ComboBox::from_id_salt(format!("attr{label}"))
                                .selected_text(format!("{label}: {attr:?}"))
                                .show_ui(ui, |ui| {
                                    for (a, n) in ATTRS {
                                        ui.selectable_value(attr, *a, *n);
                                    }
                                });
                            egui::ComboBox::from_id_salt(format!("grad{label}"))
                                .selected_text(grad.as_str())
                                .show_ui(ui, |ui| {
                                    for n in GRADIENTS.iter().chain(["chaoscope_angle"].iter()) {
                                        ui.selectable_value(grad, n.to_string(), *n);
                                    }
                                });
                        });
                    }
                    egui::ComboBox::from_id_salt("blend")
                        .selected_text(format!("blend: {:?}", c.blend))
                        .show_ui(ui, |ui| {
                            for b in [Blend::Add, Blend::Multiply, Blend::Mix] {
                                ui.selectable_value(&mut c.blend, b, format!("{b:?}"));
                            }
                        });
                    ui.checkbox(&mut self.tone.mean_composite, "hue from mean colour");
                    c.composite = if self.tone.mean_composite {
                        Composite::Mean
                    } else {
                        Composite::Sum
                    };
                    if before
                        != (
                            c.attr_a,
                            c.attr_b,
                            c.blend,
                            c.gradient_a.clone(),
                            c.gradient_b.clone(),
                        )
                    {
                        c.stops_a = None;
                        c.stops_b = None;
                        self.rebuild = true;
                    }
                });
        }
        if modes::is_volume(mode) {
            self.volume_ui(ui, mode);
        }
        if matches!(mode, Mode::Liquid | Mode::Plasma) {
            egui::CollapsingHeader::new("Volume")
                .default_open(true)
                .show(ui, |ui| {
                    ui.add(
                        egui::Slider::new(&mut self.tone.opacity, 0.01..=50.0)
                            .logarithmic(true)
                            .text("opacity"),
                    );
                    ui.add(egui::Slider::new(&mut self.tone.haze, 0.0..=5.0).text("depth haze"));
                    self.project.render.volume.opacity = self.tone.opacity as f64;
                    self.project.render.volume.haze = self.tone.haze as f64;
                });
        }
    }

    fn footer(&mut self, ui: &mut egui::Ui) {
        ui.label(
            egui::RichText::new(
                "Drag: rotate · right-drag: pan · wheel: zoom · double-click: fit · F3: search",
            )
            .small(),
        );
        let rate = if self.frame_ms > 0.0 {
            self.live
                .as_ref()
                .map(|l| {
                    l.ens.iterations_per_dispatch() as f64 * self.dispatches_per_frame as f64
                        / (self.frame_ms as f64 / 1000.0)
                })
                .unwrap_or(0.0)
        } else {
            0.0
        };
        ui.label(format!(
            "{:.2e} iterations   {:.1} ms/frame   ~{:.2e} it/s",
            self.iterations as f64, self.frame_ms, rate
        ));
        ui.label(egui::RichText::new(&self.status).small());
    }

    fn viewport(&mut self, ui: &mut egui::Ui) {
        let avail = ui.available_size();
        let ppp = ui.ctx().pixels_per_point();
        let size = (
            ((avail.x * ppp) as u32).max(64) & !1,
            ((avail.y * ppp) as u32).max(64) & !1,
        );
        let resized = self.live.as_ref().map(|l| l.size != size).unwrap_or(true);
        if self.rebuild || resized {
            self.rebuild = false;
            if let Err(e) = self.build(size) {
                self.status = format!("{e:#}");
                self.live = None;
            }
        }
        if self.scatter_pending && self.live.is_some() {
            self.scatter_pending = false;
            self.scatter();
        }
        let Some(l) = &mut self.live else {
            ui.centered_and_justified(|ui| ui.label("No attractor to show"));
            return;
        };

        // GPU work for this frame.
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        match self.run {
            Run::Render => {
                if (self.iterations as f64) < self.project.render.iterations {
                    if self.frame_ms < 28.0 {
                        self.dispatches_per_frame = (self.dispatches_per_frame + 1).min(64);
                    } else if self.frame_ms > 40.0 {
                        self.dispatches_per_frame = (self.dispatches_per_frame / 2).max(1);
                    }
                    l.ens.encode(&mut enc, self.dispatches_per_frame);
                    self.iterations +=
                        l.ens.iterations_per_dispatch() * self.dispatches_per_frame as u64;
                    ui.ctx().request_repaint();
                }
            }
            Run::Animate => {
                l.ens.encode_decay(&self.gpu, &mut enc, self.persistence);
                l.ens.encode(&mut enc, 1);
                self.iterations += l.ens.iterations_per_dispatch();
                ui.ctx().request_repaint();
            }
            Run::Paused => {}
        }
        let view_now = {
            let q = self.project.camera.quat();
            View {
                rot: DMat3::from_quat(q),
                center: self.base_center.unwrap_or(DVec3::ZERO),
                scale: self.base_scale * size.1 as f64 / self.base_height.max(1) as f64
                    * self.project.camera.zoom,
                perspective: self.project.camera.perspective,
                width: size.0,
                height: size.1,
            }
        };
        if let Some(d) = &mut l.disp {
            d.encode(&self.gpu, &mut enc, &self.tone);
        }
        if let Some(v) = &mut l.vol {
            // Re-smooth when the density grew by 20% (or decays, when animating), or settings changed.
            let changed = self.vol_dirty
                || self.run == Run::Animate
                || self.iterations as f64 > l.vol_iters as f64 * 1.2 + 1.0;
            if changed {
                l.vol_iters = self.iterations;
                self.vol_dirty = false;
            }
            let mut look = VolumeLook::from_render(&self.project.render);
            look.exposure = self.tone.exposure;
            look.gamma = self.tone.gamma;
            look.white = self.vol_white;
            v.encode(&self.gpu, &mut enc, &view_now, &look, changed);
        }
        self.gpu.queue.submit([enc.finish()]);

        let tex = egui::load::SizedTexture::new(
            l.tex,
            egui::vec2(size.0 as f32 / ppp, size.1 as f32 / ppp),
        );
        let resp = ui.add(egui::Image::new(tex).sense(egui::Sense::click_and_drag()));

        let mut moved = false;
        if resp.dragged_by(egui::PointerButton::Primary) {
            let d = resp.drag_delta();
            let k = 0.008;
            let dq =
                DQuat::from_rotation_y(d.x as f64 * k) * DQuat::from_rotation_x(d.y as f64 * k);
            let q = (dq * self.project.camera.quat()).normalize();
            self.project.camera.rotation = [q.x, q.y, q.z, q.w];
            moved = true;
        }
        if resp.dragged_by(egui::PointerButton::Secondary)
            || resp.dragged_by(egui::PointerButton::Middle)
        {
            let d = resp.drag_delta();
            let scale = self.base_scale * size.1 as f64 / self.base_height.max(1) as f64
                * self.project.camera.zoom;
            let r = DMat3::from_quat(self.project.camera.quat());
            let shift = r.transpose()
                * DVec3::new(-(d.x * ppp) as f64 / scale, (d.y * ppp) as f64 / scale, 0.0);
            self.base_center = Some(self.base_center.unwrap_or(DVec3::ZERO) + shift);
            moved = true;
        }
        if resp.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll != 0.0 {
                self.project.camera.zoom *= (scroll as f64 * 0.003).exp();
                moved = true;
            }
        }
        if resp.double_clicked() {
            self.project.camera.zoom = 1.0;
            self.refit = true;
            self.rebuild = true;
        }
        if moved {
            self.view_changed();
        }
    }
}

impl eframe::App for Studio {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let now = Instant::now();
        let dt = now.duration_since(self.last).as_secs_f32() * 1000.0;
        self.last = now;
        self.frame_ms = 0.9 * self.frame_ms + 0.1 * dt.min(1000.0);
        // The footer is drawn before the controls; a status set later in the
        // frame (e.g. export finished) needs one more frame to appear.
        let status_before = self.status.clone();
        egui::Panel::left("controls")
            .resizable(true)
            .default_size(320.0)
            .show(ui, |ui| {
                egui::Panel::bottom("footer").show(ui, |ui| self.footer(ui));
                egui::ScrollArea::vertical().show(ui, |ui| self.controls(ui));
            });
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(egui::Color32::BLACK))
            .show(ui, |ui| self.viewport(ui));
        self.frames += 1;
        if let Some((path, n)) = self.capture.clone()
            && self.frames >= n
        {
            if let Some(l) = &self.live {
                let res = match (&l.disp, &l.vol) {
                    (Some(d), _) => d.read_rgba(&self.gpu),
                    (None, Some(v)) => v.read_rgb16(&self.gpu).map(|c| {
                        c.chunks(3)
                            .flat_map(|p| {
                                [(p[0] >> 8) as u8, (p[1] >> 8) as u8, (p[2] >> 8) as u8, 255]
                            })
                            .collect()
                    }),
                    _ => Err(anyhow!("no display")),
                }
                .and_then(|px| {
                    image::save_buffer(
                        &path,
                        &px,
                        l.size.0,
                        l.size.1,
                        image::ExtendedColorType::Rgba8,
                    )?;
                    Ok(())
                });
                eprintln!(
                    "capture {}: {:?} ({} frames, {:.1} ms/frame, {:.3e} iterations)",
                    path.display(),
                    res,
                    self.frames,
                    self.frame_ms,
                    self.iterations as f64
                );
            }
            self.capture = None;
            ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
        }
        if self.status != status_before {
            ui.ctx().request_repaint();
        }
    }
}

/// Release builds on Windows have no console: report panics in a dialog and
/// in `attractor-studio-crash.txt` in the temporary folder.
fn install_panic_hook() {
    let default = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        default(info);
        let bt = std::backtrace::Backtrace::force_capture();
        let report = format!(
            "Attractor Studio {} crashed.\n\n{info}\n\nBacktrace:\n{bt}",
            env!("CARGO_PKG_VERSION")
        );
        let file = std::env::temp_dir().join("attractor-studio-crash.txt");
        let saved = std::fs::write(&file, &report).is_ok();
        rfd::MessageDialog::new()
            .set_level(rfd::MessageLevel::Error)
            .set_title("Attractor Studio")
            .set_description(format!(
                "Attractor Studio stopped because of an internal error:\n\n{info}{}",
                if saved {
                    format!("\n\nA report was written to\n{}", file.display())
                } else {
                    String::new()
                }
            ))
            .show();
    }));
}

fn main() {
    install_panic_hook();
    if let Err(e) = run() {
        let msg = format!("{e:#}");
        eprintln!("error: {msg}");
        rfd::MessageDialog::new()
            .set_level(rfd::MessageLevel::Error)
            .set_title("Attractor Studio")
            .set_description(format!(
                "Attractor Studio could not start:\n\n{msg}\n\nIt needs a GPU with Vulkan, DirectX 12 or Metal support and up-to-date graphics drivers."
            ))
            .show();
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut path = String::new();
    let mut run = Run::Render;
    let mut mode: Option<String> = None;
    let mut capture: Option<PathBuf> = None;
    let mut frames = 120u32;
    let mut particles: Option<u32> = None;
    let mut scatter = false;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--animate" => run = Run::Animate,
            "--mode" => mode = it.next().cloned(),
            "--capture" => capture = it.next().map(PathBuf::from),
            "--frames" => frames = it.next().and_then(|s| s.parse().ok()).unwrap_or(120),
            "--particles" => particles = it.next().and_then(|s| s.parse().ok()),
            "--scatter" => scatter = true,
            other => path = other.to_string(),
        }
    }
    let mut project = if path.is_empty() {
        default_project()
    } else {
        load_project(&path)?
    };
    if let Some(m) = mode {
        project.render.mode = match m.as_str() {
            "light" => Mode::Light,
            "liquid" => Mode::Liquid,
            "plasma" => Mode::Plasma,
            "solid" => Mode::Solid,
            "volumetric" => Mode::Volumetric,
            _ => Mode::Gas,
        };
    }
    let wgpu_setup = egui_wgpu::WgpuSetup::CreateNew(egui_wgpu::WgpuSetupCreateNew {
        device_descriptor: Arc::new(|adapter: &wgpu::Adapter| wgpu::DeviceDescriptor {
            label: Some("attractor-studio"),
            required_limits: Gpu::wanted_limits(adapter),
            ..Default::default()
        }),
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..egui_wgpu::WgpuSetupCreateNew::without_display_handle()
    });
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1280.0, 800.0])
            .with_title("Attractor Studio")
            .with_icon(Arc::new(window_icon().unwrap_or_default())),
        wgpu_options: egui_wgpu::WgpuConfiguration {
            wgpu_setup,
            ..Default::default()
        },
        ..Default::default()
    };
    let cap = capture.map(|p| (p, frames));
    eframe::run_native(
        "Attractor Studio",
        options,
        Box::new(move |cc| {
            let mut s = Studio::new(cc, project, path, run, cap)?;
            if let Some(n) = particles {
                s.anim_particles = n.max(64);
                s.project.render.particles = n.max(64);
            }
            s.scatter_pending = scatter;
            Ok(Box::new(s))
        }),
    )
    .map_err(|e| anyhow!("{e}"))
}
