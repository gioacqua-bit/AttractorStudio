//! Turn a project into what a renderer needs: compiled program, parameter
//! values, seed states on the attractor and a fitted view.

use crate::camera::{View, fit_view};
use crate::expr::Program;
use crate::project::Project;
use crate::reference::{OrbitError, OrbitSample, sample_orbit};

#[derive(Debug, thiserror::Error)]
pub enum SceneError {
    #[error(transparent)]
    Build(#[from] crate::families::BuildError),
    #[error("equation: {0}")]
    Parse(#[from] crate::expr::ParseError),
    #[error(transparent)]
    Orbit(#[from] OrbitError),
}

pub struct Scene {
    pub program: Program,
    pub values: Vec<f64>,
    pub source: String,
    pub orbit: OrbitSample,
    pub view: View,
}

/// Reference-orbit settings: transient, kept samples, stride.
pub const TRANSIENT: usize = 20_000;
pub const SAMPLES: usize = 65_536;
pub const STRIDE: usize = 32;

pub fn prepare(p: &Project) -> Result<Scene, SceneError> {
    prepare_sized(p, p.render.width, p.render.height)
}

pub fn prepare_sized(p: &Project, width: u32, height: u32) -> Result<Scene, SceneError> {
    let built = p.equation.family.build(&p.equation.params)?;
    let program = built.compile()?;
    let orbit = sample_orbit(
        &program,
        &built.values,
        built.initial,
        TRANSIENT,
        SAMPLES,
        STRIDE,
        p.render.seed,
    )?;
    let view = fit_view(&p.camera, &orbit.points, width, height);
    Ok(Scene {
        program,
        values: built.values,
        source: built.source,
        orbit,
        view,
    })
}
