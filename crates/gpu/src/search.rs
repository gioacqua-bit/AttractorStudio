//! GPU measurement of many candidate parameter sets in one dispatch.

use crate::{Gpu, entry};
use anyhow::{Result, anyhow};
use attractor_core::expr::Program;
use attractor_core::search::{Candidate, Measure};
use attractor_core::wgsl;
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

const KERNEL: &str = include_str!("search.wgsl");

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SearchU {
    n: u32,
    np: u32,
    transient: u32,
    steps: u32,
    init: [f32; 4],
    misc: [u32; 4],
}

pub struct Searcher {
    pipe: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
    four_d: bool,
    nparams: usize,
}

impl Searcher {
    pub fn new(gpu: &Gpu, prog: &Program) -> Result<Searcher> {
        let dev = &gpu.device;
        let src = format!(
            "{KERNEL}\n{}\n{}",
            wgsl::generate(prog),
            wgsl::generate_tangent(prog)
        );
        let scope = dev.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("search"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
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
            label: Some("search"),
            entries: &[
                buf(0, wgpu::BufferBindingType::Uniform),
                buf(1, wgpu::BufferBindingType::Storage { read_only: true }),
                buf(2, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });
        let layout = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("search"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipe = dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("search"),
            layout: Some(&layout),
            module: &module,
            entry_point: Some("search"),
            compilation_options: Default::default(),
            cache: None,
        });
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
            return Err(anyhow!("search shader: {err}\n{}", msgs.join("\n")));
        }
        Ok(Searcher {
            pipe,
            bgl,
            four_d: prog.uses_w,
            nparams: prog.params.len().max(1),
        })
    }

    /// Measure all candidates (they must share the program this searcher was built for).
    pub fn measure(
        &self,
        gpu: &Gpu,
        cands: &[Candidate],
        init: [f64; 4],
        transient: u32,
        steps: u32,
        seed: u32,
    ) -> Result<Vec<Measure>> {
        if cands.is_empty() {
            return Ok(Vec::new());
        }
        let dev = &gpu.device;
        let np = self.nparams;
        let mut vals = vec![0f32; cands.len() * np];
        for (i, c) in cands.iter().enumerate() {
            for (j, v) in c.values.iter().take(np).enumerate() {
                vals[i * np + j] = *v as f32;
            }
        }
        let u = SearchU {
            n: cands.len() as u32,
            np: np as u32,
            transient,
            steps,
            init: [
                init[0] as f32,
                init[1] as f32,
                init[2] as f32,
                init[3] as f32,
            ],
            misc: [seed, self.four_d as u32, 0, 0],
        };
        let ub = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("search u"),
            contents: bytemuck::bytes_of(&u),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let cb = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cands"),
            contents: bytemuck::cast_slice(&vals),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let size = cands.len() as u64 * 16;
        let rb = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("results"),
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("results read"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("search"),
            layout: &self.bgl,
            entries: &[entry(0, &ub), entry(1, &cb), entry(2, &rb)],
        });
        let mut enc = dev.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("search"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipe);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups((cands.len() as u32).div_ceil(64), 1, 1);
        }
        enc.copy_buffer_to_buffer(&rb, 0, &staging, 0, size);
        gpu.queue.submit([enc.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        staging.map_async(wgpu::MapMode::Read, .., move |r| {
            let _ = tx.send(r);
        });
        gpu.wait()?;
        rx.recv()?.map_err(|e| anyhow!("map: {e}"))?;
        let raw: Vec<[f32; 4]> =
            bytemuck::cast_slice(&staging.get_mapped_range(..).map_err(|e| anyhow!("{e:?}"))?)
                .to_vec();
        staging.unmap();
        Ok(raw
            .into_iter()
            .map(|r| Measure {
                lambda: r[0],
                fill: r[1],
                extent: r[2],
                status: r[3] as u32,
            })
            .collect())
    }
}
