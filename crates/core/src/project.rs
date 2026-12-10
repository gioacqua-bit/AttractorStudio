//! Project file (TOML): equation, parameters, camera and render settings.

use crate::camera::Camera;
use crate::families::Family;
use crate::modes::{ColorSettings, MediumSettings, SurfaceSettings, VolumeSettings};
use crate::tonemap::{DensityEstimation, Stop, Tone, gradient_preset};
use serde::{Deserialize, Serialize};

pub const FORMAT_VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Project {
    #[serde(default = "format_version")]
    pub format: u32,
    #[serde(default)]
    pub info: Info,
    pub equation: Equation,
    #[serde(default)]
    pub camera: Camera,
    #[serde(default)]
    pub render: Render,
    /// Keyframes for animation (video export).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeline: Option<crate::timeline::Timeline>,
}

fn format_version() -> u32 {
    FORMAT_VERSION
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct Info {
    pub title: String,
    pub author: String,
    pub imported_from: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Equation {
    #[serde(flatten)]
    pub family: Family,
    pub params: Vec<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    #[default]
    Gas,
    Liquid,
    Light,
    Plasma,
    /// Iso-surface of the 3D density, lit and shadowed.
    Solid,
    /// The 3D density as a light-scattering medium.
    Volumetric,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Render {
    pub mode: Mode,
    pub width: u32,
    pub height: u32,
    /// Total iterations (all particles together).
    pub iterations: f64,
    /// Parallel orbits on the GPU.
    pub particles: u32,
    pub seed: u64,
    /// Named preset (mono, ember, ice, nebula, spectral); ignored when `stops` is set.
    pub gradient: String,
    pub stops: Option<Vec<Stop>>,
    pub tone: Tone,
    pub density_estimation: DensityEstimation,
    /// Sample colouring for Light and Plasma.
    pub color: ColorSettings,
    /// Transparency for Liquid and Plasma.
    pub volume: VolumeSettings,
    /// Solid mode: surface and lighting.
    pub surface: SurfaceSettings,
    /// Volumetric mode: scattering medium.
    pub medium: MediumSettings,
    /// Resolution of the 3D density grid along its longest side (Solid, Volumetric).
    pub grid: u32,
}

impl Default for Render {
    fn default() -> Self {
        Render {
            mode: Mode::Gas,
            width: 1920,
            height: 1080,
            iterations: 2e8,
            particles: 1 << 18,
            seed: 1,
            gradient: "ice".into(),
            stops: None,
            tone: Tone::default(),
            density_estimation: DensityEstimation::default(),
            color: ColorSettings::default(),
            volume: VolumeSettings::default(),
            surface: SurfaceSettings::default(),
            medium: MediumSettings::default(),
            grid: 256,
        }
    }
}

impl Render {
    pub fn stops(&self) -> Vec<Stop> {
        self.stops
            .clone()
            .or_else(|| gradient_preset(&self.gradient))
            .unwrap_or_else(|| gradient_preset("mono").unwrap())
    }
}

impl Project {
    pub fn from_toml(s: &str) -> Result<Project, toml::de::Error> {
        toml::from_str(s)
    }
    pub fn to_toml(&self) -> String {
        toml::to_string_pretty(self).expect("project serialises")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        let p = Project {
            format: 1,
            info: Info::default(),
            equation: Equation {
                family: Family::PolynomialSprott { order: 2 },
                params: vec![0.1; 30],
            },
            camera: Camera::default(),
            render: Render::default(),
            timeline: None,
        };
        let s = p.to_toml();
        let q = Project::from_toml(&s).unwrap();
        assert_eq!(p, q, "{s}");
    }

    #[test]
    fn minimal_file() {
        let s = "[equation]\nfamily = \"lorenz\"\nparams = [16.29, 11.426, 4.669, 0.058]\n";
        let p = Project::from_toml(s).unwrap();
        assert_eq!(p.equation.family, Family::Lorenz);
        assert_eq!(p.render.width, 1920);
    }
}
