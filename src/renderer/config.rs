//! Renderer configuration: antialiasing level, clear color, the initial
//! (still runtime-editable) region/axis display names, and where "Save"
//! writes live edits back to.

use std::path::PathBuf;

use crate::model::{AxisLabels, LoadReport, RegionLabels};

/// Antialiasing level. An enum, not a raw sample count, because `wgpu`
/// only guarantees a handful of sample counts across backends — this
/// makes an unsupported count unrepresentable instead of a runtime
/// draw-time failure.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Antialiasing {
    /// No antialiasing; one sample per pixel.
    #[default]
    None,
    /// 4x multisample antialiasing.
    Msaa4x,
}

impl Antialiasing {
    pub(super) fn sample_count(self) -> u32 {
        match self {
            Antialiasing::None => 1,
            Antialiasing::Msaa4x => 4,
        }
    }
}

/// Configuration for [`State`](super::State) construction. Defaults to
/// a dark slate clear color, no antialiasing, and generic region/axis
/// names — override only what you need. The label fields are just the
/// *starting* names: both stay editable at runtime through their
/// respective panels (see [`AxisLabels`], [`RegionLabels`]).
#[derive(Clone, Debug)]
pub struct RenderConfig {
    /// Background color the viewport is cleared to before each frame.
    pub clear_color: wgpu::Color,
    /// Antialiasing level to render with.
    pub antialiasing: Antialiasing,
    /// Starting display names for the 3D compass rose's 6 directions.
    pub axis_labels: AxisLabels,
    /// Starting display names for [`crate::model::RegionFilter`]'s 6 regions.
    pub region_labels: RegionLabels,
    /// Where the "Save" button and `Ctrl+S` write the current items
    /// back to, as JSON (see [`crate::model::ItemMap::save_to_file`]).
    /// `None` (the default) leaves live edits in-memory only — no Save
    /// affordance is shown at all — since not every embedding app wants
    /// file-based persistence, or necessarily has a sensible path to
    /// write to (e.g. synthetic/demo data with no source file). Set this
    /// only when `items` was actually loaded from `path`; the final,
    /// possibly-edited map is also handed back from
    /// [`crate::renderer::run`] on exit regardless, for a caller that
    /// wants to persist it some other way. Closing the window with
    /// unsaved changes asks whether to save them here first.
    pub save_path: Option<PathBuf>,
    /// Where bookmarks, filter presets, custom colors and labels are kept
    /// between sessions, usually
    /// [`view_settings_path_for`](super::view_settings_path_for) the file
    /// `items` came from. Read on start and written as they change.
    /// `None` (the default) forgets them on exit.
    pub view_settings_path: Option<PathBuf>,
    /// What went wrong while loading `items`, if anything (see
    /// [`crate::model::ItemMap::load_from_file_with_report`]). Shown to
    /// the user, who then has to confirm the first save to `save_path`.
    pub load_report: LoadReport,
    /// The window's starting `(width, height)`, in logical pixels.
    /// `None` (the default) keeps the original hardcoded 1280x800 — the
    /// window is still ordinarily resizable by the user regardless, this
    /// just controls where it starts out.
    pub initial_window_size: Option<(u32, u32)>,
}

impl Default for RenderConfig {
    fn default() -> Self {
        Self {
            clear_color: wgpu::Color {
                r: 0.05,
                g: 0.06,
                b: 0.09,
                a: 1.0,
            },
            antialiasing: Antialiasing::Msaa4x,
            axis_labels: AxisLabels::default(),
            region_labels: RegionLabels::default(),
            save_path: None,
            view_settings_path: None,
            load_report: LoadReport::default(),
            initial_window_size: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_uses_msaa_4x() {
        assert_eq!(RenderConfig::default().antialiasing, Antialiasing::Msaa4x);
        assert_eq!(RenderConfig::default().antialiasing.sample_count(), 4);
    }

    #[test]
    fn none_antialiasing_reports_one_sample() {
        assert_eq!(Antialiasing::None.sample_count(), 1);
    }
}
