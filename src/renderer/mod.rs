//! The `iced` application, camera, GPU rendering, and the panels for
//! displaying an [`ItemMap`](crate::model::ItemMap) as a 3D compass map.

pub mod app;
pub mod camera;
pub mod config;
pub mod geometry;
mod message;
mod overlay;
pub mod pipeline;
mod scene;
pub mod state;
mod ui;
mod view_settings;

pub use app::run;
pub use camera::Camera;
pub use config::{Antialiasing, RenderConfig};
pub use state::State;
pub use view_settings::view_settings_path_for;
