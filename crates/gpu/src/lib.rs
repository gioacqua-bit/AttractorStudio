//! GPU orbit-ensemble renderer (wgpu compute).
//!
//! [`Ensemble`] owns the particles and the accumulation buffers. Offline
//! renders call [`Ensemble::run`]; the live viewer records work into its own
//! command encoder with [`Ensemble::encode`] and reads the accumulator on the
//! GPU through [`Ensemble::accum_buffer`].

use anyhow::{Context as _, Result, anyhow};
use attractor_core::camera::View;
use attractor_core::expr::Program;
use attractor_core::modes::{Layout, Setup};
use attractor_core::reference::ESCAPE_R2;
use attractor_core::rng::Pcg32;
use attractor_core::wgsl::{self, MAX_PARAMS};
use bytemuck::{Pod, Zeroable};
use std::time::Instant;
use wgpu::util::DeviceExt;

pub mod display;
pub mod search;
pub mod thumbs;
pub mod volume;
pub use display::{Display, DisplayTone};
pub use search::Searcher;
pub use thumbs::Thumbnailer;
pub use volume::{VolumeLook, VolumeRender};

const KERNEL: &str = include_str!("ensemble.wgsl");
/// Keep (particles x steps x 256 x colour headroom) below 2^32 so one dispatch
/// cannot overflow a fixed-point accumulator.
const MAX_SAMPLES_PER_DISPATCH: u64 = (u32::MAX as u64) / 256;
/// Capacity of the seed pool (states on the attractor used for (re)spawning).
pub const MAX_SEEDS: usize = 65_536;

pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub info: wgpu::AdapterInfo,
    pub limits: wgpu::Limits,
}

impl Gpu {
    pub fn new() -> Result<Gpu> {
        pollster::block_on(Self::new_async(&wgpu::Instance::default(), None))
    }

    /// Limits this program asks for, derived from what the adapter offers.
    pub fn wanted_limits(adapter: &wgpu::Adapter) -> wgpu::Limits {
        let al = adapter.limits();
        wgpu::Limits {
            max_storage_buffer_binding_size: al.max_storage_buffer_binding_size,
            max_buffer_size: al.max_buffer_size,
            max_storage_buffers_per_shader_stage: al.max_storage_buffers_per_shader_stage.max(8),
            max_compute_workgroups_per_dimension: al.max_compute_workgroups_per_dimension,
            ..wgpu::Limits::default()
        }
    }

    /// Create a device; pass a surface when the device must present to a window.
    pub async fn new_async(
        instance: &wgpu::Instance,
        surface: Option<&wgpu::Surface<'_>>,
    ) -> Result<Gpu> {
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: surface,
                ..Default::default()
            })
            .await
            .map_err(|e| anyhow!("no GPU adapter found: {e}"))?;
        let info = adapter.get_info();
        let limits = Self::wanted_limits(&adapter);
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("attractor"),
                required_limits: limits.clone(),
                ..Default::default()
            })
            .await
            .context("requesting GPU device")?;
        Ok(Gpu {
            device,
            queue,
            info,
            limits,
        })
    }

    pub fn describe(&self) -> String {
        format!(
            "{} ({:?}, {})",
            self.info.name, self.info.backend, self.info.driver
        )
    }

    pub fn wait(&self) -> Result<()> {
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| anyhow!("GPU poll: {e}"))?;
        Ok(())
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ViewUniform {
    r0: [f32; 4],
    r1: [f32; 4],
    r2: [f32; 4],
    center: [f32; 4],
    proj: [f32; 4],
    ctl: [u32; 4],
    ctl2: [f32; 4],
    misc: [u32; 4],
    attrs: [u32; 4],
    ranges: [f32; 4],
    grid: [u32; 4],
    grid_lo: [f32; 4],
    grid_scale: [f32; 4],
}

/// Settings for one ensemble.
#[derive(Debug, Clone)]
pub struct EnsembleConfig {
    pub particles: u32,
    /// Warm-up steps after a (re)spawn before samples are drawn.
    pub warm_steps: u32,
    /// Respawn jitter as a fraction of the attractor's extent.
    pub jitter: f64,
    pub seed: u64,
    /// Steps per particle per dispatch; `None` = as many as overflow safety allows (max 256).
    pub steps: Option<u32>,
}

impl Default for EnsembleConfig {
    fn default() -> Self {
        EnsembleConfig {
            particles: 1 << 18,
            warm_steps: 64,
            jitter: 1e-4,
            seed: 1,
            steps: None,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct RenderStats {
    pub iterations: u64,
    pub seconds: f64,
    pub respawns: u64,
    pub dispatches: u32,
}

impl RenderStats {
    pub fn rate(&self) -> f64 {
        self.iterations as f64 / self.seconds.max(1e-9)
    }
}

pub struct Ensemble {
    pipe_iter: wgpu::ComputePipeline,
    pipe_fold: wgpu::ComputePipeline,
    pipe_decay: wgpu::ComputePipeline,
    bind: wgpu::BindGroup,
    params_buf: wgpu::Buffer,
    view_buf: wgpu::Buffer,
    seeds_buf: wgpu::Buffer,
    state: wgpu::Buffer,
    rngb: wgpu::Buffer,
    aux: wgpu::Buffer,
    four_d: bool,
    accum: wgpu::Buffer,
    stats: wgpu::Buffer,
    view_u: ViewUniform,
    nvals: u32,
    particles: u32,
    steps: u32,
    pub layout: Layout,
    pub grid: Option<attractor_core::modes::Grid>,
    pub width: u32,
    pub height: u32,
}

fn rot_rows(view: &View) -> [[f32; 4]; 3] {
    let r = view.rot;
    [
        [r.x_axis.x as f32, r.y_axis.x as f32, r.z_axis.x as f32, 0.0],
        [r.x_axis.y as f32, r.y_axis.y as f32, r.z_axis.y as f32, 0.0],
        [r.x_axis.z as f32, r.y_axis.z as f32, r.z_axis.z as f32, 0.0],
    ]
}

fn seeds_f32(seeds: &[[f64; 4]]) -> Vec<[f32; 4]> {
    seeds
        .iter()
        .take(MAX_SEEDS)
        .map(|s| [s[0] as f32, s[1] as f32, s[2] as f32, s[3] as f32])
        .collect()
}

impl Ensemble {
    /// Build pipelines and buffers. `seeds` are states on the attractor (from the
    /// CPU reference orbit); particles start at random seeds.
    pub fn new(
        gpu: &Gpu,
        prog: &Program,
        params: &[f64],
        view: &View,
        seeds: &[[f64; 4]],
        cfg: &EnsembleConfig,
        setup: &Setup,
    ) -> Result<Ensemble> {
        if params.len() > MAX_PARAMS {
            return Err(anyhow!(
                "{} parameters exceed the limit of {MAX_PARAMS}",
                params.len()
            ));
        }
        if seeds.is_empty() {
            return Err(anyhow!("no seed states"));
        }
        let dev = &gpu.device;
        let src = format!(
            "{KERNEL}\n// ---- generated from the equation ----\n{}",
            wgsl::generate(prog)
        );
        let scope = dev.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ensemble"),
            source: wgpu::ShaderSource::Wgsl(src.clone().into()),
        });
        let storage = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let uniform = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let bgl = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ensemble"),
            entries: &[
                uniform(0),
                uniform(1),
                storage(2, false),
                storage(3, false),
                storage(4, true),
                storage(5, false),
                storage(6, false),
                storage(7, false),
                uniform(8),
                storage(9, false),
            ],
        });
        let layout = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ensemble"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipe = |entry: &str| {
            dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let pipe_iter = pipe("iterate");
        let pipe_fold = pipe("fold");
        let pipe_decay = pipe("decay");
        if let Some(err) = pollster::block_on(scope.pop()) {
            let info = pollster::block_on(module.get_compilation_info());
            let msgs: Vec<String> = info
                .messages
                .iter()
                .map(|m| match m.location {
                    Some(l) => format!("line {}:{}: {}", l.line_number, l.line_position, m.message),
                    None => m.message.clone(),
                })
                .collect();
            return Err(anyhow!(
                "shader compilation failed: {err}\n{}",
                msgs.join("\n")
            ));
        }

        let mut pv = vec![0f32; MAX_PARAMS];
        for (i, v) in params.iter().enumerate() {
            pv[i] = *v as f32;
        }
        let params_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("params"),
            contents: bytemuck::cast_slice(&pv),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        // Particles start on random seeds (+ jitter), with a warm-up.
        let n = cfg.particles.max(64);
        let mut rng = Pcg32::new(cfg.seed, 3);
        let extent = seed_extent(seeds);
        let jitter = (cfg.jitter * extent) as f32;
        let four_d = prog.uses_w;
        let mut st = Vec::with_capacity(n as usize);
        let mut rs = Vec::with_capacity(n as usize);
        for i in 0..n {
            let s = seeds[(rng.next_u32() as usize) % seeds.len()];
            let mut v = [s[0] as f32, s[1] as f32, s[2] as f32, s[3] as f32];
            for val in v.iter_mut().take(if four_d { 4 } else { 3 }) {
                *val += (rng.next_f64() as f32 - 0.5) * jitter;
            }
            st.push(v);
            rs.push([Pcg32::new(cfg.seed, 1_000_000 + i as u64).0, cfg.warm_steps]);
        }
        let state = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("state"),
            contents: bytemuck::cast_slice(&st),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let rngb = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rng"),
            contents: bytemuck::cast_slice(&rs),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let mut sf = seeds_f32(seeds);
        let nseeds = sf.len() as u32;
        sf.resize(MAX_SEEDS, sf[0]);
        let seeds_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("seeds"),
            contents: bytemuck::cast_slice(&sf),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let npix = view.width as u64 * view.height as u64;
        let nvals64 = match &setup.grid {
            Some(g) => g.voxels(),
            None => npix * setup.layout.values_per_pixel() as u64,
        };
        let bytes = nvals64 * 4;
        if bytes > gpu.limits.max_storage_buffer_binding_size || nvals64 > u32::MAX as u64 {
            return Err(anyhow!(
                "{}x{} with {} depth bins x {} channels needs {:.0} MB per buffer, over this GPU's limit; use fewer depth bins or a smaller image",
                view.width,
                view.height,
                setup.layout.bins,
                setup.layout.channels,
                bytes as f64 / 1e6
            ));
        }
        let nvals = nvals64 as u32;
        let hist = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hist"),
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let accum = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("accum"),
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let stats = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stats"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let aux = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("aux"),
            size: n as u64 * 32,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut lut = setup.lut.clone();
        lut.resize(512, [0.0; 4]);
        let lut_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("lut"),
            contents: bytemuck::cast_slice(&lut),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        // Colour channels carry up to 4x the density weight per hit.
        let headroom = if setup.layout.channels == 4 { 4 } else { 1 };
        let max_steps = (MAX_SAMPLES_PER_DISPATCH / headroom / n as u64).clamp(1, 256) as u32;
        let steps = cfg
            .steps
            .map(|s| s.clamp(1, max_steps))
            .unwrap_or(max_steps);
        let rr = rot_rows(view);
        let view_u = ViewUniform {
            r0: rr[0],
            r1: rr[1],
            r2: rr[2],
            center: [
                view.center.x as f32,
                view.center.y as f32,
                view.center.z as f32,
                0.0,
            ],
            proj: [
                view.scale as f32,
                view.perspective as f32,
                view.width as f32,
                view.height as f32,
            ],
            ctl: [steps, n, nseeds, cfg.warm_steps],
            ctl2: [
                ESCAPE_R2 as f32,
                jitter,
                setup.depth_range[0],
                setup.depth_range[1],
            ],
            misc: [
                nvals,
                four_d as u32,
                setup.layout.bins,
                setup.layout.channels,
            ],
            attrs: [
                setup.attrs[0],
                setup.attrs[1],
                setup.blend,
                1.0f32.to_bits(),
            ],
            ranges: [
                setup.ranges[0][0],
                setup.ranges[0][1],
                setup.ranges[1][0],
                setup.ranges[1][1],
            ],
            grid: match &setup.grid {
                Some(g) => [g.dims[0], g.dims[1], g.dims[2], 1],
                None => [1, 1, 1, 0],
            },
            grid_lo: match &setup.grid {
                Some(g) => [g.lo[0], g.lo[1], g.lo[2], 0.0],
                None => [0.0; 4],
            },
            grid_scale: match &setup.grid {
                Some(g) => std::array::from_fn(|c| {
                    if c < 3 {
                        g.dims[c] as f32 / (g.hi[c] - g.lo[c]).max(1e-12)
                    } else {
                        0.0
                    }
                }),
                None => [0.0; 4],
            },
        };
        let view_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("view"),
            contents: bytemuck::bytes_of(&view_u),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bind = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ensemble"),
            layout: &bgl,
            entries: &[
                entry(0, &params_buf),
                entry(1, &view_buf),
                entry(2, &state),
                entry(3, &rngb),
                entry(4, &seeds_buf),
                entry(5, &hist),
                entry(6, &accum),
                entry(7, &stats),
                entry(8, &lut_buf),
                entry(9, &aux),
            ],
        });
        Ok(Ensemble {
            pipe_iter,
            pipe_fold,
            pipe_decay,
            bind,
            params_buf,
            view_buf,
            seeds_buf,
            state,
            rngb,
            aux,
            four_d,
            accum,
            stats,
            view_u,
            nvals,
            particles: n,
            steps,
            layout: setup.layout,
            grid: setup.grid,
            width: view.width,
            height: view.height,
        })
    }

    pub fn iterations_per_dispatch(&self) -> u64 {
        self.particles as u64 * self.steps as u64
    }

    pub fn particles(&self) -> u32 {
        self.particles
    }

    /// The f32 accumulator, layout [pixel][depth bin][channel].
    pub fn accum_buffer(&self) -> &wgpu::Buffer {
        &self.accum
    }

    fn fold_groups(&self) -> (u32, u32) {
        (
            self.nvals.div_ceil(256).min(65535),
            self.nvals.div_ceil(256 * 65535).max(1),
        )
    }

    /// Record `dispatches` iterate+fold rounds into `enc` (no submission).
    pub fn encode(&self, enc: &mut wgpu::CommandEncoder, dispatches: u32) {
        let (fx, fy) = self.fold_groups();
        for _ in 0..dispatches {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("iterate"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, &self.bind, &[]);
            pass.set_pipeline(&self.pipe_iter);
            pass.dispatch_workgroups(self.particles.div_ceil(64), 1, 1);
            pass.set_pipeline(&self.pipe_fold);
            pass.dispatch_workgroups(fx, fy, 1);
        }
    }

    /// Record a multiplication of the accumulator by `factor` (trails, fading).
    pub fn encode_decay(&mut self, gpu: &Gpu, enc: &mut wgpu::CommandEncoder, factor: f32) {
        self.view_u.attrs[3] = factor.to_bits();
        gpu.queue
            .write_buffer(&self.view_buf, 0, bytemuck::bytes_of(&self.view_u));
        let (fx, fy) = self.fold_groups();
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("decay"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, &self.bind, &[]);
        pass.set_pipeline(&self.pipe_decay);
        pass.dispatch_workgroups(fx, fy, 1);
    }

    /// Record clearing the accumulator.
    pub fn encode_clear(&self, enc: &mut wgpu::CommandEncoder) {
        enc.clear_buffer(&self.accum, 0, None);
    }

    /// Run until at least `iterations` samples are drawn. `progress` receives
    /// the fraction done and may return false to cancel.
    pub fn run(
        &mut self,
        gpu: &Gpu,
        iterations: u64,
        mut progress: impl FnMut(f64) -> bool,
    ) -> Result<RenderStats> {
        let per = self.iterations_per_dispatch();
        let total = iterations.div_ceil(per).max(1) as u32;
        let t0 = Instant::now();
        let batch = 4u32;
        let mut done = 0;
        while done < total {
            let k = batch.min(total - done);
            let mut enc = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("ensemble"),
                });
            self.encode(&mut enc, k);
            gpu.queue.submit([enc.finish()]);
            gpu.wait()?;
            done += k;
            if !progress(done as f64 / total as f64) {
                break;
            }
        }
        let seconds = t0.elapsed().as_secs_f64();
        let respawns = read_u32s(gpu, &self.stats, 4)?[0] as u64;
        Ok(RenderStats {
            iterations: done as u64 * per,
            seconds,
            respawns,
            dispatches: done,
        })
    }

    /// Accumulated values, layout [pixel][depth bin][channel] (see `modes`).
    pub fn accumulated(&self, gpu: &Gpu) -> Result<Vec<f32>> {
        let raw = read_bytes(gpu, &self.accum, self.nvals as u64 * 4)?;
        Ok(bytemuck::cast_slice(&raw).to_vec())
    }

    pub fn update_view(&mut self, gpu: &Gpu, view: &View) {
        let rr = rot_rows(view);
        self.view_u.r0 = rr[0];
        self.view_u.r1 = rr[1];
        self.view_u.r2 = rr[2];
        self.view_u.center = [
            view.center.x as f32,
            view.center.y as f32,
            view.center.z as f32,
            0.0,
        ];
        self.view_u.proj[0] = view.scale as f32;
        self.view_u.proj[1] = view.perspective as f32;
        gpu.queue
            .write_buffer(&self.view_buf, 0, bytemuck::bytes_of(&self.view_u));
    }

    /// Replace parameter values (same program); takes effect on the next dispatch.
    pub fn set_params(&self, gpu: &Gpu, params: &[f64]) {
        let mut pv = vec![0f32; MAX_PARAMS];
        for (i, v) in params.iter().take(MAX_PARAMS).enumerate() {
            pv[i] = *v as f32;
        }
        gpu.queue
            .write_buffer(&self.params_buf, 0, bytemuck::cast_slice(&pv));
    }

    /// Replace the seed pool used for respawning (e.g. after parameters changed).
    pub fn set_seeds(&mut self, gpu: &Gpu, seeds: &[[f64; 4]]) {
        if seeds.is_empty() {
            return;
        }
        let sf = seeds_f32(seeds);
        self.view_u.ctl[2] = sf.len() as u32;
        gpu.queue
            .write_buffer(&self.seeds_buf, 0, bytemuck::cast_slice(&sf));
        gpu.queue
            .write_buffer(&self.view_buf, 0, bytemuck::bytes_of(&self.view_u));
    }

    /// Scatter all particles uniformly through a box (no warm-up), to show the
    /// transient collapse onto the attractor ("attraction" animation).
    pub fn scatter(&self, gpu: &Gpu, lo: [f64; 3], hi: [f64; 3], seed: u64) {
        let mut rng = Pcg32::new(seed, 17);
        let n = self.particles as usize;
        let st: Vec<[f32; 4]> = (0..n)
            .map(|_| {
                let mut v = [0f32; 4];
                for c in 0..3 {
                    v[c] = (lo[c] + rng.next_f64() * (hi[c] - lo[c])) as f32;
                }
                if self.four_d {
                    v[3] = (rng.next_f64() - 0.5) as f32 * (hi[0] - lo[0]) as f32;
                }
                v
            })
            .collect();
        let rs: Vec<[u32; 2]> = (0..n)
            .map(|i| [Pcg32::new(seed, 2_000_000 + i as u64).0, 0])
            .collect();
        gpu.queue
            .write_buffer(&self.state, 0, bytemuck::cast_slice(&st));
        gpu.queue
            .write_buffer(&self.rngb, 0, bytemuck::cast_slice(&rs));
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        enc.clear_buffer(&self.aux, 0, None);
        gpu.queue.submit([enc.finish()]);
    }

    /// Particles that escaped and were respawned since creation.
    pub fn respawns(&self, gpu: &Gpu) -> Result<u64> {
        Ok(read_u32s(gpu, &self.stats, 4)?[0] as u64)
    }
}

pub(crate) fn entry(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: b.as_entire_binding(),
    }
}

fn seed_extent(seeds: &[[f64; 4]]) -> f64 {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for s in seeds {
        for c in 0..3 {
            lo[c] = lo[c].min(s[c]);
            hi[c] = hi[c].max(s[c]);
        }
    }
    (0..3).map(|c| hi[c] - lo[c]).fold(0.0, f64::max).max(1e-9)
}

fn read_bytes(gpu: &Gpu, src: &wgpu::Buffer, size: u64) -> Result<Vec<u8>> {
    let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("readback"),
        });
    enc.copy_buffer_to_buffer(src, 0, &staging, 0, size);
    gpu.queue.submit([enc.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    staging.map_async(wgpu::MapMode::Read, .., move |r| {
        let _ = tx.send(r);
    });
    gpu.wait()?;
    rx.recv()?.map_err(|e| anyhow!("buffer map failed: {e}"))?;
    let data = staging
        .get_mapped_range(..)
        .map_err(|e| anyhow!("map range: {e:?}"))?
        .to_vec();
    staging.unmap();
    Ok(data)
}

fn read_u32s(gpu: &Gpu, src: &wgpu::Buffer, n: usize) -> Result<Vec<u32>> {
    let b = read_bytes(gpu, src, n as u64 * 4)?;
    Ok(bytemuck::cast_slice(&b).to_vec())
}
