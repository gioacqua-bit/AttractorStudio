//! Solid and Volumetric rendering of an [`Ensemble`]'s 3D density grid.
//!
//! [`VolumeRender::encode`] records: smoothing (when the density changed),
//! statistics, the light-transmittance grid, and the per-pixel ray march.
//! The result goes to an RGBA8 sRGB texture (viewer) and to a linear f32
//! buffer (offline output, read with [`VolumeRender::read_linear`]).

use crate::{Ensemble, Gpu, entry};
use anyhow::{Result, anyhow};
use attractor_core::camera::View;
use attractor_core::modes::{Grid, MediumSettings, SurfaceSettings};
use bytemuck::{Pod, Zeroable};
use glam::{DMat3, DVec3};
use wgpu::util::DeviceExt;

const SHADER: &str = include_str!("volume.wgsl");

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct VolU {
    dims: [u32; 4],
    sdims: [u32; 4],
    lo: [f32; 4],
    inv: [f32; 4],
    img: [u32; 4],
    r0: [f32; 4],
    r1: [f32; 4],
    r2: [f32; 4],
    center: [f32; 4],
    proj: [f32; 4],
    light: [f32; 4],
    light_col: [f32; 4],
    diffuse: [f32; 4],
    secondary: [f32; 4],
    specular: [f32; 4],
    ambient: [f32; 4],
    background: [f32; 4],
    p1: [f32; 4],
    p2: [f32; 4],
    p3: [f32; 4],
}

/// Look and tone of a volume render.
#[derive(Debug, Clone, PartialEq)]
pub struct VolumeLook {
    pub volumetric: bool,
    pub surface: SurfaceSettings,
    pub medium: MediumSettings,
    pub exposure: f32,
    pub gamma: f32,
    /// Extended-Reinhard white point.
    pub white: f32,
    /// Mono gradient used to tint the medium.
    pub lut: Vec<[f32; 4]>,
}

impl VolumeLook {
    /// Look from a project's render settings.
    pub fn from_render(r: &attractor_core::project::Render) -> VolumeLook {
        VolumeLook {
            volumetric: r.mode == attractor_core::project::Mode::Volumetric,
            surface: r.surface.clone(),
            medium: r.medium.clone(),
            exposure: r.tone.exposure as f32,
            gamma: r.tone.gamma as f32,
            white: r.tone.white.unwrap_or(4.0) as f32,
            lut: attractor_core::tonemap::gradient_lut(&r.stops(), 256)
                .iter()
                .map(|c| [c[0] as f32, c[1] as f32, c[2] as f32, 1.0])
                .collect(),
        }
    }
}

pub struct VolumeRender {
    pipes: [wgpu::ComputePipeline; 7],
    bind: wgpu::BindGroup,
    uni_buf: wgpu::Buffer,
    lut_buf: wgpu::Buffer,
    out_lin: wgpu::Buffer,
    uni: VolU,
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    grid: Grid,
    width: u32,
    height: u32,
}

fn c4(v: [f64; 3]) -> [f32; 4] {
    [v[0] as f32, v[1] as f32, v[2] as f32, 0.0]
}

fn groups(n: u32, size: u32) -> (u32, u32) {
    let g = n.div_ceil(size);
    (g.min(65535), g.div_ceil(65535).max(1))
}

impl VolumeRender {
    pub fn new(gpu: &Gpu, ens: &Ensemble, width: u32, height: u32) -> Result<VolumeRender> {
        let grid = ens
            .grid
            .ok_or_else(|| anyhow!("ensemble has no density grid"))?;
        let dev = &gpu.device;
        let scope = dev.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("volume"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let nvox = grid.voxels();
        let longest = *grid.dims.iter().max().unwrap();
        let sd: [u32; 3] = std::array::from_fn(|c| (grid.dims[c] * 64 / longest).max(4));
        let ns = sd[0] * sd[1] * sd[2];
        let partials = (nvox as u32).div_ceil(256 * 64);
        let storage = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::STORAGE | usage,
                mapped_at_creation: false,
            })
        };
        let vol_a = storage("vol_a", nvox * 4, wgpu::BufferUsages::empty());
        let vol_b = storage("vol_b", nvox * 4, wgpu::BufferUsages::empty());
        let shadow = storage("shadow", ns as u64 * 4, wgpu::BufferUsages::empty());
        let part = storage(
            "partials",
            partials as u64 * 16,
            wgpu::BufferUsages::empty(),
        );
        let stats = storage("vol stats", 16, wgpu::BufferUsages::empty());
        let out_lin = storage(
            "out_lin",
            width as u64 * height as u64 * 16,
            wgpu::BufferUsages::COPY_SRC,
        );
        let texture = dev.create_texture(&wgpu::TextureDescriptor {
            label: Some("volume out"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        let inv: [f32; 4] = std::array::from_fn(|c| {
            if c < 3 {
                grid.dims[c] as f32 / (grid.hi[c] - grid.lo[c]).max(1e-12)
            } else {
                0.0
            }
        });
        let uni = VolU {
            dims: [grid.dims[0], grid.dims[1], grid.dims[2], 0],
            sdims: [sd[0], sd[1], sd[2], ns],
            lo: [grid.lo[0], grid.lo[1], grid.lo[2], 0.0],
            inv,
            img: [width, height, partials, 0],
            ..Zeroable::zeroed()
        };
        let uni_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vol uni"),
            contents: bytemuck::bytes_of(&uni),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let lut_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vol lut"),
            contents: bytemuck::cast_slice(&[[1f32; 4]; 256]),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let buf = |b: u32, ty| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let rw = wgpu::BufferBindingType::Storage { read_only: false };
        let bgl = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("volume"),
            entries: &[
                buf(0, wgpu::BufferBindingType::Uniform),
                buf(1, wgpu::BufferBindingType::Storage { read_only: true }),
                buf(2, rw),
                buf(3, rw),
                buf(4, rw),
                buf(5, rw),
                buf(6, rw),
                buf(7, wgpu::BufferBindingType::Uniform),
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                buf(9, rw),
            ],
        });
        let layout = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("volume"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipe = |e: &str| {
            dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(e),
                layout: Some(&layout),
                module: &module,
                entry_point: Some(e),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let pipes = [
            "blur_x",
            "blur_y",
            "blur_z",
            "stats_partial",
            "stats_final",
            "shadow_pass",
            "render",
        ]
        .map(pipe);
        if let Some(err) = pollster::block_on(scope.pop()) {
            let info = pollster::block_on(module.get_compilation_info());
            let msgs: Vec<String> = info
                .messages
                .iter()
                .map(|m| {
                    format!(
                        "{:?}: {}",
                        m.location.map(|l| (l.line_number, l.line_position)),
                        m.message
                    )
                })
                .collect();
            return Err(anyhow!("volume shader: {err}\n{}", msgs.join("\n")));
        }
        let bind = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("volume"),
            layout: &bgl,
            entries: &[
                entry(0, &uni_buf),
                entry(1, ens.accum_buffer()),
                entry(2, &vol_a),
                entry(3, &vol_b),
                entry(4, &shadow),
                entry(5, &part),
                entry(6, &stats),
                entry(7, &lut_buf),
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                entry(9, &out_lin),
            ],
        });
        Ok(VolumeRender {
            pipes,
            bind,
            uni_buf,
            lut_buf,
            out_lin,
            uni,
            texture,
            view,
            grid,
            width,
            height,
        })
    }

    fn set(&mut self, view: &View, look: &VolumeLook) {
        let r = view.rot;
        let rows = [
            [r.x_axis.x, r.y_axis.x, r.z_axis.x],
            [r.x_axis.y, r.y_axis.y, r.z_axis.y],
            [r.x_axis.z, r.y_axis.z, r.z_axis.z],
        ];
        self.uni.r0 = c4(rows[0]);
        self.uni.r1 = c4(rows[1]);
        self.uni.r2 = c4(rows[2]);
        self.uni.center = c4(view.center.to_array());
        self.uni.proj = [
            view.scale as f32,
            view.perspective as f32,
            view.width as f32,
            view.height as f32,
        ];
        let (light_view, light_col) = if look.volumetric {
            (look.medium.light, look.medium.light_color)
        } else {
            (look.surface.light, look.surface.light_color)
        };
        // Light: view space -> world -> grid space (direction scaled by voxels per unit).
        let lw = DMat3::from_cols_array_2d(&rows).transpose()
            * DVec3::from(light_view).normalize_or_zero();
        let inv = DVec3::new(
            self.uni.inv[0] as f64,
            self.uni.inv[1] as f64,
            self.uni.inv[2] as f64,
        );
        let lg = (lw * inv).normalize_or_zero();
        self.uni.light = [lg.x as f32, lg.y as f32, lg.z as f32, 0.0];
        self.uni.light_col = c4(light_col);
        let s = &look.surface;
        let m = &look.medium;
        self.uni.dims[3] = look.volumetric as u32;
        self.uni.diffuse = c4(s.diffuse);
        self.uni.secondary = c4(s.secondary);
        self.uni.specular = c4(s.specular);
        self.uni.ambient = c4(if look.volumetric {
            m.ambient
        } else {
            s.ambient
        });
        self.uni.background = c4(if look.volumetric {
            m.background
        } else {
            s.background
        });
        self.uni.p1 = [
            s.iso as f32,
            s.roughness as f32,
            s.shadow as f32,
            s.occlusion as f32,
        ];
        self.uni.p2 = [
            m.density as f32,
            m.albedo as f32,
            m.anisotropy as f32,
            look.exposure,
        ];
        let smoothing = if look.volumetric {
            m.smoothing
        } else {
            s.smoothing
        };
        self.uni.p3 = [
            look.gamma,
            look.white,
            smoothing as f32,
            (look.volumetric && m.tint) as u32 as f32,
        ];
    }

    /// Record a frame. `density_changed`: re-smooth and recompute statistics;
    /// the light grid is recomputed whenever density or the view changed.
    pub fn encode(
        &mut self,
        gpu: &Gpu,
        enc: &mut wgpu::CommandEncoder,
        view: &View,
        look: &VolumeLook,
        density_changed: bool,
    ) {
        self.set(view, look);
        gpu.queue
            .write_buffer(&self.uni_buf, 0, bytemuck::bytes_of(&self.uni));
        let mut lut = look.lut.clone();
        lut.resize(256, [1.0; 4]);
        gpu.queue
            .write_buffer(&self.lut_buf, 0, bytemuck::cast_slice(&lut));
        let nvox = self.grid.voxels() as u32;
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("volume"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, &self.bind, &[]);
        if density_changed {
            let (gx, gy) = groups(nvox, 64);
            for p in &self.pipes[0..3] {
                pass.set_pipeline(p);
                pass.dispatch_workgroups(gx, gy, 1);
            }
            pass.set_pipeline(&self.pipes[3]);
            pass.dispatch_workgroups(self.uni.img[2], 1, 1);
            pass.set_pipeline(&self.pipes[4]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        let (sx, sy) = groups(self.uni.sdims[3], 64);
        pass.set_pipeline(&self.pipes[5]);
        pass.dispatch_workgroups(sx, sy, 1);
        pass.set_pipeline(&self.pipes[6]);
        pass.dispatch_workgroups(self.width.div_ceil(8), self.height.div_ceil(8), 1);
    }

    /// Linear RGB (tone-mapped, display-referred) per pixel, row-major.
    pub fn read_linear(&self, gpu: &Gpu) -> Result<Vec<[f32; 4]>> {
        let size = self.width as u64 * self.height as u64 * 16;
        let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vol read"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&self.out_lin, 0, &staging, 0, size);
        gpu.queue.submit([enc.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        staging.map_async(wgpu::MapMode::Read, .., move |r| {
            let _ = tx.send(r);
        });
        gpu.wait()?;
        rx.recv()?.map_err(|e| anyhow!("map: {e}"))?;
        let out =
            bytemuck::cast_slice(&staging.get_mapped_range(..).map_err(|e| anyhow!("{e:?}"))?)
                .to_vec();
        staging.unmap();
        Ok(out)
    }

    /// 16-bit sRGB RGB from the linear output.
    pub fn read_rgb16(&self, gpu: &Gpu) -> Result<Vec<u16>> {
        let lin = self.read_linear(gpu)?;
        let enc = |c: f32| {
            let x = c.clamp(0.0, 1.0);
            let s = if x <= 0.003_130_8 {
                x * 12.92
            } else {
                1.055 * x.powf(1.0 / 2.4) - 0.055
            };
            (s * 65535.0).round() as u16
        };
        Ok(lin
            .iter()
            .flat_map(|p| [enc(p[0]), enc(p[1]), enc(p[2])])
            .collect())
    }
}
