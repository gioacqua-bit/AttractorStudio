//! GPU tone mapping of an [`Ensemble`] accumulator into an RGBA8 texture
//! (sRGB-encoded), for the live viewer. Exposure comes from GPU-side
//! statistics, so no CPU readback is needed per frame.

use crate::{Ensemble, Gpu, entry};
use anyhow::{Result, anyhow};
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

const SHADER: &str = include_str!("display.wgsl");

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DispUniform {
    size: [u32; 4],
    tone: [f32; 4],
    vol: [f32; 4],
    misc: [u32; 4],
}

/// Live tone settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DisplayTone {
    /// false = log curve, true = linear (Chaoscope-style).
    pub linear: bool,
    pub exposure: f32,
    pub gamma: f32,
    /// White level as a multiple of the mean non-zero value.
    pub white: f32,
    pub opacity: f32,
    pub haze: f32,
    /// Light/Plasma: hue from mean colour, brightness from density.
    pub mean_composite: bool,
}

impl Default for DisplayTone {
    fn default() -> Self {
        DisplayTone {
            linear: false,
            exposure: 1.0,
            gamma: 1.0,
            white: 30.0,
            opacity: 4.0,
            haze: 0.0,
            mean_composite: false,
        }
    }
}

pub struct Display {
    tiles_pipe: wgpu::ComputePipeline,
    reduce_pipe: wgpu::ComputePipeline,
    tone_pipe: wgpu::ComputePipeline,
    bind: wgpu::BindGroup,
    uni_buf: wgpu::Buffer,
    lut_buf: wgpu::Buffer,
    uni: DispUniform,
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    ntiles: u32,
}

impl Display {
    pub fn new(gpu: &Gpu, ens: &Ensemble, gradient_lut: &[[f32; 4]]) -> Result<Display> {
        let dev = &gpu.device;
        let scope = dev.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("display"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let (w, h) = (ens.width, ens.height);
        let texture = dev.create_texture(&wgpu::TextureDescriptor {
            label: Some("display"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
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
        let tiles_x = w.div_ceil(16);
        let ntiles = tiles_x * h.div_ceil(16);
        let tiles = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tiles"),
            size: ntiles as u64 * 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let stats = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("disp stats"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let uni = DispUniform {
            size: [w, h, ens.layout.bins, ens.layout.channels],
            tone: [0.0, 1.0, 1.0, 30.0],
            vol: [4.0, 0.0, 0.0, tiles_x as f32],
            misc: [ntiles, 0, 0, 0],
        };
        let uni_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("disp"),
            contents: bytemuck::bytes_of(&uni),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let mut lut = gradient_lut.to_vec();
        lut.resize(256, [1.0; 4]);
        let lut_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("disp lut"),
            contents: bytemuck::cast_slice(&lut),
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
        let bgl = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("display"),
            entries: &[
                buf(0, wgpu::BufferBindingType::Uniform),
                buf(1, wgpu::BufferBindingType::Storage { read_only: true }),
                buf(2, wgpu::BufferBindingType::Storage { read_only: false }),
                buf(3, wgpu::BufferBindingType::Storage { read_only: false }),
                buf(4, wgpu::BufferBindingType::Uniform),
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });
        let layout = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("display"),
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
        let (tiles_pipe, reduce_pipe, tone_pipe) =
            (pipe("tiles_pass"), pipe("reduce_pass"), pipe("tone_pass"));
        if let Some(err) = pollster::block_on(scope.pop()) {
            return Err(anyhow!("display shader: {err}"));
        }
        let bind = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("display"),
            layout: &bgl,
            entries: &[
                entry(0, &uni_buf),
                entry(1, ens.accum_buffer()),
                entry(2, &tiles),
                entry(3, &stats),
                entry(4, &lut_buf),
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
            ],
        });
        Ok(Display {
            tiles_pipe,
            reduce_pipe,
            tone_pipe,
            bind,
            uni_buf,
            lut_buf,
            uni,
            texture,
            view,
            ntiles,
        })
    }

    pub fn set_gradient(&self, gpu: &Gpu, lut: &[[f32; 4]]) {
        let mut l = lut.to_vec();
        l.resize(256, [1.0; 4]);
        gpu.queue
            .write_buffer(&self.lut_buf, 0, bytemuck::cast_slice(&l));
    }

    /// Record the three display passes.
    pub fn encode(&mut self, gpu: &Gpu, enc: &mut wgpu::CommandEncoder, tone: &DisplayTone) {
        self.uni.tone = [
            if tone.linear { 1.0 } else { 0.0 },
            tone.exposure,
            tone.gamma,
            tone.white,
        ];
        self.uni.vol[0] = tone.opacity;
        self.uni.vol[1] = tone.haze;
        self.uni.vol[2] = if tone.mean_composite { 1.0 } else { 0.0 };
        gpu.queue
            .write_buffer(&self.uni_buf, 0, bytemuck::bytes_of(&self.uni));
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("display"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, &self.bind, &[]);
        pass.set_pipeline(&self.tiles_pipe);
        pass.dispatch_workgroups(self.ntiles.div_ceil(64), 1, 1);
        pass.set_pipeline(&self.reduce_pipe);
        pass.dispatch_workgroups(1, 1, 1);
        pass.set_pipeline(&self.tone_pipe);
        pass.dispatch_workgroups(
            self.uni.size[0].div_ceil(16),
            self.uni.size[1].div_ceil(16),
            1,
        );
    }

    /// Read the displayed image back as RGBA8 (for screenshots and tests).
    pub fn read_rgba(&self, gpu: &Gpu) -> Result<Vec<u8>> {
        let (w, h) = (self.uni.size[0], self.uni.size[1]);
        let row = (w * 4).div_ceil(256) * 256;
        let buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shot"),
            size: (row * h) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        gpu.queue.submit([enc.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        buf.map_async(wgpu::MapMode::Read, .., move |r| {
            let _ = tx.send(r);
        });
        gpu.wait()?;
        rx.recv()?.map_err(|e| anyhow!("map: {e}"))?;
        let data = buf
            .get_mapped_range(..)
            .map_err(|e| anyhow!("map range: {e:?}"))?;
        let mut out = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            let s = (y * row) as usize;
            out.extend_from_slice(&data[s..s + (w * 4) as usize]);
        }
        drop(data);
        buf.unmap();
        Ok(out)
    }
}
