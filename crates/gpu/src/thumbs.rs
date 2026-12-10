//! Small Gas-mode previews of many parameter sets of one equation, reusing a
//! single ensemble (parameters, seeds and framing are swapped per preview).

use crate::{Ensemble, EnsembleConfig, Gpu};
use anyhow::{Result, anyhow};
use attractor_core::camera::fit_view;
use attractor_core::families::Built;
use attractor_core::modes;
use attractor_core::project::{Mode, Project};
use attractor_core::reference::sample_orbit;

pub struct Thumbnailer {
    ens: Ensemble,
    template: Project,
    w: u32,
    h: u32,
}

impl Thumbnailer {
    /// `p`: the project whose equation and look the previews use.
    pub fn new(gpu: &Gpu, p: &Project, w: u32, h: u32) -> Result<Thumbnailer> {
        let mut t = p.clone();
        t.render.mode = Mode::Gas;
        t.render.width = w;
        t.render.height = h;
        t.render.density_estimation.max_sigma = 1.5;
        let sc = attractor_core::scene::prepare_sized(&t, w, h)?;
        let setup = modes::setup_for(&t, &sc, &sc.view);
        let cfg = EnsembleConfig {
            particles: 8192,
            steps: Some(64),
            warm_steps: 32,
            ..Default::default()
        };
        let ens = Ensemble::new(
            gpu,
            &sc.program,
            &sc.values,
            &sc.view,
            &sc.orbit.states,
            &cfg,
            &setup,
        )?;
        Ok(Thumbnailer {
            ens,
            template: t,
            w,
            h,
        })
    }

    /// 8-bit RGB preview of one parameter set (same program as the template).
    pub fn render(&mut self, gpu: &Gpu, built: &Built, iterations: u64) -> Result<Vec<u8>> {
        let prog = built.compile()?;
        let o = sample_orbit(&prog, &built.values, built.initial, 2_000, 8_192, 4, 5)
            .map_err(|e| anyhow!("{e}"))?;
        let view = fit_view(&self.template.camera, &o.points, self.w, self.h);
        self.ens.set_params(gpu, &built.values);
        self.ens.set_seeds(gpu, &o.states);
        self.ens.update_view(gpu, &view);
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        self.ens.encode_clear(&mut enc);
        gpu.queue.submit([enc.finish()]);
        // One dispatch flushes particles left over from the previous preview.
        self.ens.run(gpu, 1, |_| true)?;
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        self.ens.encode_clear(&mut enc);
        gpu.queue.submit([enc.finish()]);
        self.ens.run(gpu, iterations, |_| true)?;
        let acc = self.ens.accumulated(gpu)?;
        let rgb = modes::develop(&acc, self.w, self.h, self.ens.layout, &self.template.render);
        Ok(rgb.iter().map(|v| (v >> 8) as u8).collect())
    }
}
