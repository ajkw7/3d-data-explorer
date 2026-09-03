//! Windowing, camera, GPU rendering, and the interactive overlay for
//! displaying an [`ItemMap`](crate::model::ItemMap) as a 3D compass map.

pub mod app;
pub mod camera;
pub mod config;
pub mod geometry;
pub mod pipeline;
pub mod state;
mod ui;

pub use app::run;
pub use camera::Camera;
pub use config::{Antialiasing, RenderConfig};
pub use state::State;
