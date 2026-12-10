//! Core of the attractor renderer: equation language, built-in families,
//! CPU double-precision reference, camera, tone mapping, project files and
//! Chaoscope import. No GPU code lives here.

pub mod camera;
pub mod csproj;
pub mod eval;
pub mod expr;
pub mod families;
pub mod modes;
pub mod project;
pub mod reference;
pub mod rng;
pub mod scene;
pub mod search;
pub mod timeline;
pub mod tonemap;
pub mod wgsl;

pub use camera::{Camera, View};
pub use expr::Program;
pub use families::Family;
pub use project::Project;
