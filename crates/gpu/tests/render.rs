//! GPU integration tests. Skipped (pass with a note) when no adapter exists.

use attractor_core::camera::fit_view;
use attractor_core::modes;
use attractor_core::project::{Mode, Project};
use attractor_core::reference::{histogram, tv_distance};
use attractor_core::scene;
use attractor_gpu::{Ensemble, EnsembleConfig, Gpu};

fn gpu() -> Option<Gpu> {
    match Gpu::new() {
        Ok(g) => Some(g),
        Err(e) => {
            eprintln!("skipping: {e}");
            None
        }
    }
}

const PICKOVER: &str = "[equation]\nfamily = \"pickover\"\nparams = [1.0, 1.8, 0.71, 1.51]\n";

#[test]
fn gpu_density_matches_cpu_reference() {
    let Some(gpu) = gpu() else { return };
    let p = Project::from_toml(PICKOVER).unwrap();
    let sc = scene::prepare_sized(&p, 96, 96).unwrap();
    let view = fit_view(&p.camera, &sc.orbit.points, 96, 96);
    let cfg = EnsembleConfig {
        particles: 4096,
        ..Default::default()
    };
    let setup = modes::setup_for(&p, &sc, &view);
    let mut ens = Ensemble::new(
        &gpu,
        &sc.program,
        &sc.values,
        &view,
        &sc.orbit.states,
        &cfg,
        &setup,
    )
    .unwrap();
    let st = ens.run(&gpu, 4_000_000, |_| true).unwrap();
    let d: Vec<f64> = ens
        .accumulated(&gpu)
        .unwrap()
        .iter()
        .map(|v| *v as f64)
        .collect();
    // Every sample lands in the frame (fit leaves a margin), each with weight ~1.
    let total: f64 = d.iter().sum();
    let expected = st.iterations as f64 - 4096.0 * 64.0;
    assert!(
        (total / expected - 1.0).abs() < 0.03,
        "mass {total} vs {expected}"
    );
    let a = histogram(
        &sc.program,
        &sc.values,
        &sc.orbit.states,
        &view,
        2_000_000,
        32,
        5,
    );
    let b = histogram(
        &sc.program,
        &sc.values,
        &sc.orbit.states,
        &view,
        2_000_000,
        32,
        6,
    );
    let noise = tv_distance(&a, &b);
    let diff = tv_distance(&d, &a);
    assert!(
        diff < 2.0 * noise + 0.01,
        "GPU vs CPU {diff}, CPU noise {noise}"
    );
}

/// Every mode's buffers hold the same total density; colour channels are filled.
#[test]
fn modes_conserve_density() {
    let Some(gpu) = gpu() else { return };
    let mut totals = Vec::new();
    for mode in [Mode::Gas, Mode::Light, Mode::Liquid, Mode::Plasma] {
        let mut p = Project::from_toml(PICKOVER).unwrap();
        p.render.mode = mode;
        let sc = scene::prepare_sized(&p, 64, 64).unwrap();
        let view = fit_view(&p.camera, &sc.orbit.points, 64, 64);
        let setup = modes::setup_for(&p, &sc, &view);
        let cfg = EnsembleConfig {
            particles: 2048,
            steps: Some(128),
            ..Default::default()
        };
        let mut ens = Ensemble::new(
            &gpu,
            &sc.program,
            &sc.values,
            &view,
            &sc.orbit.states,
            &cfg,
            &setup,
        )
        .unwrap();
        ens.run(&gpu, 2048 * 128 * 4, |_| true).unwrap();
        let acc = ens.accumulated(&gpu).unwrap();
        let c = setup.layout.channels as usize;
        let dens: f64 = acc.chunks(c).map(|v| v[0] as f64).sum();
        if c == 4 {
            let colour: f64 = acc.chunks(4).map(|v| (v[1] + v[2] + v[3]) as f64).sum();
            assert!(colour > 0.1 * dens, "{mode:?}: colour channels empty");
        }
        totals.push(dens);
        let img = modes::develop(&acc, 64, 64, setup.layout, &p.render);
        assert_eq!(img.len(), 64 * 64 * 3);
        assert!(img.iter().any(|v| *v > 1000), "{mode:?}: black image");
    }
    for t in &totals[1..] {
        assert!(
            (t / totals[0] - 1.0).abs() < 0.01,
            "densities differ across modes: {totals:?}"
        );
    }
}

/// The live display path produces a non-black image in every mode.
#[test]
fn display_renders_every_mode() {
    use attractor_gpu::{Display, DisplayTone};
    let Some(gpu) = gpu() else { return };
    for mode in [Mode::Gas, Mode::Light, Mode::Liquid, Mode::Plasma] {
        let mut p = Project::from_toml(PICKOVER).unwrap();
        p.render.mode = mode;
        let sc = scene::prepare_sized(&p, 80, 60).unwrap();
        let view = fit_view(&p.camera, &sc.orbit.points, 80, 60);
        let setup = modes::setup_for(&p, &sc, &view);
        let cfg = EnsembleConfig {
            particles: 4096,
            steps: Some(64),
            ..Default::default()
        };
        let mut ens = Ensemble::new(
            &gpu,
            &sc.program,
            &sc.values,
            &view,
            &sc.orbit.states,
            &cfg,
            &setup,
        )
        .unwrap();
        ens.run(&gpu, 4096 * 64 * 8, |_| true).unwrap();
        let lut: Vec<[f32; 4]> = attractor_core::tonemap::gradient_lut(&p.render.stops(), 256)
            .iter()
            .map(|c| [c[0] as f32, c[1] as f32, c[2] as f32, 1.0])
            .collect();
        let mut d = Display::new(&gpu, &ens, &lut).unwrap();
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        d.encode(&gpu, &mut enc, &DisplayTone::default());
        gpu.queue.submit([enc.finish()]);
        let px = d.read_rgba(&gpu).unwrap();
        assert_eq!(px.len(), 80 * 60 * 4);
        let lit = px
            .chunks(4)
            .filter(|c| c[0] as u32 + c[1] as u32 + c[2] as u32 > 60)
            .count();
        assert!(lit > 100, "{mode:?}: only {lit} lit pixels");
        // Scatter then iterate: particles converge, image stays valid.
        ens.scatter(&gpu, [-3.0; 3], [3.0; 3], 4);
        ens.run(&gpu, 4096 * 64 * 2, |_| true).unwrap();
    }
}

/// The 3D grid holds every sample (trilinear weights sum to 1) and both volume
/// modes produce an image with lit pixels and background.
#[test]
fn volume_modes_render() {
    use attractor_gpu::{VolumeLook, VolumeRender};
    let Some(gpu) = gpu() else { return };
    for mode in [Mode::Solid, Mode::Volumetric] {
        let mut p = Project::from_toml(PICKOVER).unwrap();
        p.render.mode = mode;
        p.render.grid = 64;
        let sc = scene::prepare_sized(&p, 96, 72).unwrap();
        let view = fit_view(&p.camera, &sc.orbit.points, 96, 72);
        let setup = modes::setup_for(&p, &sc, &view);
        let g = setup.grid.expect("grid");
        assert_eq!(*g.dims.iter().max().unwrap(), 64);
        let cfg = EnsembleConfig {
            particles: 4096,
            steps: Some(64),
            ..Default::default()
        };
        let mut ens = Ensemble::new(
            &gpu,
            &sc.program,
            &sc.values,
            &view,
            &sc.orbit.states,
            &cfg,
            &setup,
        )
        .unwrap();
        let st = ens.run(&gpu, 4096 * 64 * 16, |_| true).unwrap();
        let acc = ens.accumulated(&gpu).unwrap();
        assert_eq!(acc.len() as u64, g.voxels());
        let total: f64 = acc.iter().map(|v| *v as f64).sum();
        let expected = st.iterations as f64 - 4096.0 * 64.0;
        // The grid keeps 99.9% of the extent: allow a small loss at the box edges.
        assert!(
            total / expected > 0.97 && total / expected < 1.01,
            "{mode:?}: grid mass {total} vs {expected}"
        );
        let mut vr = VolumeRender::new(&gpu, &ens, 96, 72).unwrap();
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        vr.encode(
            &gpu,
            &mut enc,
            &view,
            &VolumeLook::from_render(&p.render),
            true,
        );
        gpu.queue.submit([enc.finish()]);
        let img = vr.read_rgb16(&gpu).unwrap();
        let lum: Vec<u32> = img
            .chunks(3)
            .map(|c| c[0] as u32 + c[1] as u32 + c[2] as u32)
            .collect();
        let lit = lum.iter().filter(|v| **v > 3 * 12000).count();
        let dark = lum.iter().filter(|v| **v < 3 * 6000).count();
        assert!(lit > 300, "{mode:?}: only {lit} lit pixels");
        assert!(dark > 300, "{mode:?}: no background ({dark})");
    }
}

/// GPU forward-mode Lyapunov exponents agree with the CPU f64 reference
/// (validates the generated tangent code across operators).
#[test]
fn search_lyapunov_matches_cpu() {
    use attractor_core::families::Family;
    use attractor_core::reference::{lyapunov, sample_orbit};
    use attractor_core::search::Candidate;
    use attractor_gpu::Searcher;
    let Some(gpu) = gpu() else { return };
    let henon = "param a, b\nlet q = min(x, 5) + max(x, -5) - x\nx' = 1 + y - a*q*q\ny' = b*x\nz' = 0.1*sqrt(abs(x) + 1) + if(x < 0, 0.01*floor(x), 0) + 0.2*tanh(z)";
    let cases: Vec<(Family, Vec<f64>)> = vec![
        (Family::Lorenz, vec![10.0, 28.0, 8.0 / 3.0, 0.005]),
        (Family::Pickover, vec![1.0, 1.8, 0.71, 1.51]),
        (Family::Icon, vec![7.0, 1.0, -0.1, -2.08, 0.167, 0.0]),
        (
            Family::Custom {
                source: henon.into(),
            },
            vec![1.4, 0.3],
        ),
    ];
    for (fam, params) in cases {
        let b = fam.build(&params).unwrap();
        let prog = b.compile().unwrap();
        let o = sample_orbit(&prog, &b.values, b.initial, 5000, 10, 1, 1).unwrap();
        let cpu = lyapunov(&prog, &b.values, o.states[5], 200_000, 1).unwrap();
        let s = Searcher::new(&gpu, &prog).unwrap();
        let cands: Vec<Candidate> = (0..8)
            .map(|_| Candidate {
                params: params.clone(),
                values: b.values.clone(),
            })
            .collect();
        let m = s
            .measure(&gpu, &cands, o.states[5], 1000, 40_000, 7)
            .unwrap();
        let gpu_l: f64 = m.iter().map(|x| x.lambda as f64).sum::<f64>() / m.len() as f64;
        assert!(m.iter().all(|x| x.status == 0), "{}: {m:?}", fam.label());
        let tol = 0.15 * cpu.abs() + 2e-3;
        assert!(
            (gpu_l - cpu).abs() < tol,
            "{}: GPU {gpu_l} vs CPU {cpu}",
            fam.label()
        );
        if fam.label() == "custom" {
            assert!((cpu - 0.419).abs() < 0.01, "Henon exponent {cpu}");
        }
        assert!(m[0].fill > 0.02, "{}: fill {}", fam.label(), m[0].fill);
    }
}
