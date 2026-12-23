//! Bookmarks, filter presets, custom colors and labels, kept between
//! sessions in a small JSON file per dataset. The file lives in the
//! platform's settings directory, never next to the items themselves.

use std::collections::HashMap;
#[cfg(not(target_arch = "wasm32"))]
use std::ffi::OsStr;
use std::ffi::OsString;
use std::fs::OpenOptions;
use std::io::{ErrorKind, Write as _};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::ItemMapError;
#[cfg(any(not(target_arch = "wasm32"), test))]
use crate::model::fnv1a;
use crate::model::{AxisLabels, RegionLabels, write_atomically};

use super::state::{
    CameraBookmark, FilterPreset, GRADIENT_CONTRAST_RANGE, GradientStyle,
    NUMERIC_BUCKET_COUNT_RANGE,
};

/// The file format this build writes. Raise it for any change to
/// [`ViewSettings`], added fields included: an older build then keeps a
/// copy of the file instead of dropping what it doesn't know.
const VERSION: u64 = 1;

/// Everything that is remembered for one dataset.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub(super) struct ViewSettings {
    pub(super) bookmarks: Vec<CameraBookmark>,
    pub(super) filter_presets: Vec<FilterPreset>,
    pub(super) tag_colors: HashMap<String, [f32; 3]>,
    pub(super) property_value_colors: HashMap<String, HashMap<String, [f32; 3]>>,
    pub(super) gradient_styles: HashMap<String, GradientStyle>,
    /// `None` while they are still the ones from the
    /// [`RenderConfig`](super::RenderConfig).
    pub(super) axis_labels: Option<AxisLabels>,
    pub(super) region_labels: Option<RegionLabels>,
}

#[derive(Serialize)]
struct FileRef<'a> {
    version: u64,
    #[serde(flatten)]
    settings: &'a ViewSettings,
}

impl ViewSettings {
    fn parse(bytes: &[u8]) -> Result<Self, String> {
        let value: serde_json::Value =
            serde_json::from_slice(bytes).map_err(|err| format!("it is damaged: {err}"))?;
        match value.get("version").and_then(serde_json::Value::as_u64) {
            Some(VERSION) => {}
            Some(version) if version > VERSION => {
                return Err("it was written by a newer version of this program".to_owned());
            }
            _ => return Err("it is damaged: no valid version number".to_owned()),
        }
        let mut settings: Self =
            serde_json::from_value(value).map_err(|err| format!("it is damaged: {err}"))?;
        settings.sanitize()?;
        Ok(settings)
    }

    /// Brings hand-edited numbers back into the ranges the panels allow.
    fn sanitize(&mut self) -> Result<(), String> {
        if !self.bookmarks.iter().all(CameraBookmark::is_finite) {
            return Err("it is damaged: a bookmark position is out of range".to_owned());
        }
        let clamp = |color: &mut [f32; 3]| {
            for channel in color {
                *channel = channel.clamp(0.0, 1.0);
            }
        };
        self.tag_colors.values_mut().for_each(clamp);
        for colors in self.property_value_colors.values_mut() {
            colors.values_mut().for_each(clamp);
        }
        for style in self.gradient_styles.values_mut() {
            clamp(&mut style.low);
            clamp(&mut style.high);
            style.contrast = style.contrast.clamp(
                *GRADIENT_CONTRAST_RANGE.start(),
                *GRADIENT_CONTRAST_RANGE.end(),
            );
        }
        for preset in &mut self.filter_presets {
            for count in preset.numeric_bucket_counts.values_mut() {
                *count = (*count).clamp(
                    *NUMERIC_BUCKET_COUNT_RANGE.start(),
                    *NUMERIC_BUCKET_COUNT_RANGE.end(),
                );
            }
        }
        Ok(())
    }
}

/// The settings file of the open dataset, and what it last held.
pub(super) struct ViewStore {
    path: PathBuf,
    /// Whether the file's contents are in `current`. If not, it is copied
    /// before being replaced.
    loaded: bool,
    saved: ViewSettings,
    current: ViewSettings,
    /// A change is waiting to be written.
    pending: bool,
    /// What the user should know about the file, if anything.
    pub(super) notice: Option<String>,
    pub(super) error: Option<String>,
}

impl ViewStore {
    /// Reads `path`. A missing file is an empty one; an unusable one is
    /// left as it is and explained in `notice`.
    pub(super) fn open(path: PathBuf) -> Self {
        let result = match std::fs::read(&path) {
            Ok(bytes) => ViewSettings::parse(&bytes),
            Err(err) if err.kind() == ErrorKind::NotFound => Ok(ViewSettings::default()),
            Err(err) => Err(err.to_string()),
        };
        let loaded = result.is_ok();
        let (settings, notice) = match result {
            Ok(settings) => (settings, None),
            Err(reason) => {
                log::warn!("view settings {} not loaded: {reason}", path.display());
                let notice = format!(
                    "Saved bookmarks, presets, colors and labels were not loaded from {}: \
                     {reason}. The file is copied before anything new is saved.",
                    path.display()
                );
                (ViewSettings::default(), Some(notice))
            }
        };
        Self {
            path,
            loaded,
            saved: settings.clone(),
            current: settings,
            pending: false,
            notice,
            error: None,
        }
    }

    pub(super) fn settings(&self) -> &ViewSettings {
        &self.current
    }

    /// Takes `settings` as what the file already amounts to: applying it
    /// may have dropped entries that no longer fit the items.
    pub(super) fn set_baseline(&mut self, settings: ViewSettings) {
        self.saved = settings.clone();
        self.current = settings;
    }

    pub(super) fn update(&mut self, settings: ViewSettings) {
        if settings != self.current {
            self.pending = settings != self.saved;
            self.current = settings;
        }
    }

    pub(super) fn is_pending(&self) -> bool {
        self.pending
    }

    /// Writes any unsaved change. After a failure the next change, or
    /// closing the window, tries again.
    pub(super) fn save(&mut self) {
        self.pending = false;
        if self.current == self.saved {
            return;
        }
        match self.write() {
            Ok(copy) => {
                self.saved = self.current.clone();
                self.loaded = true;
                self.error = None;
                if let Some(copy) = copy {
                    self.notice = Some(format!(
                        "The previous view settings file was kept as {}",
                        copy.display()
                    ));
                }
            }
            Err(err) => {
                log::warn!("view settings {} not saved: {err}", self.path.display());
                self.error = Some(format!(
                    "Bookmarks, presets, colors and labels were not saved: {err}"
                ));
            }
        }
    }

    /// Replaces the file, and returns where its old contents went if they
    /// weren't ones this build can read.
    fn write(&self) -> Result<Option<PathBuf>, ItemMapError> {
        if let Some(dir) = self.path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        // Checked again here, as another copy of the program may have
        // written the file since it was opened.
        let copy = match std::fs::read(&self.path) {
            Ok(bytes) if !self.loaded || ViewSettings::parse(&bytes).is_err() => {
                Some(keep_copy(&self.path, &bytes)?)
            }
            Ok(_) => None,
            Err(err) if err.kind() == ErrorKind::NotFound => None,
            Err(err) => return Err(err.into()),
        };
        let file = FileRef {
            version: VERSION,
            settings: &self.current,
        };
        write_atomically(&self.path, |writer| {
            serde_json::to_writer_pretty(writer, &file).map_err(ItemMapError::Encode)
        })?;
        Ok(copy)
    }
}

/// Writes `bytes` to the first free `<path>.bak`, `<path>.bak2`, ...
fn keep_copy(path: &Path, bytes: &[u8]) -> std::io::Result<PathBuf> {
    let mut number = 1;
    loop {
        let mut name = OsString::from(path);
        name.push(".bak");
        if number > 1 {
            name.push(number.to_string());
        }
        let copy = PathBuf::from(name);
        match OpenOptions::new().write(true).create_new(true).open(&copy) {
            Ok(mut file) => {
                let written = file.write_all(bytes).and_then(|()| file.sync_all());
                if let Err(err) = written {
                    drop(file);
                    let _ = std::fs::remove_file(&copy);
                    return Err(err);
                }
                return Ok(copy);
            }
            Err(err) if err.kind() == ErrorKind::AlreadyExists => number += 1,
            Err(err) => return Err(err),
        }
    }
}

/// The usual [`RenderConfig::view_settings_path`](super::RenderConfig::view_settings_path)
/// for the items in `dataset`: a file of its own in the user's settings
/// directory, named after the dataset's full path. Moving or renaming the
/// dataset therefore starts afresh. `None` if there is no such directory.
pub fn view_settings_path_for(dataset: &Path) -> Option<PathBuf> {
    #[cfg(target_arch = "wasm32")]
    {
        let _ = dataset;
        None
    }
    #[cfg(not(target_arch = "wasm32"))]
    Some(view_file_in(&settings_dir()?, dataset))
}

#[cfg(any(not(target_arch = "wasm32"), test))]
fn view_file_in(settings_dir: &Path, dataset: &Path) -> PathBuf {
    let full = dataset
        .canonicalize()
        .or_else(|_| std::path::absolute(dataset))
        .unwrap_or_else(|_| dataset.to_owned());
    let hash = fnv1a(full.as_os_str().as_encoded_bytes());
    // The readable part is only for people looking through the directory.
    let stem: String = full
        .file_stem()
        .unwrap_or_default()
        .to_string_lossy()
        .chars()
        .filter(|c| c.is_alphanumeric() || matches!(c, '-' | '_'))
        .take(40)
        .collect();
    settings_dir
        .join("3d-data-explorer")
        .join("views")
        .join(format!("{stem}-{hash:016x}.json"))
}

#[cfg(not(target_arch = "wasm32"))]
fn settings_dir() -> Option<PathBuf> {
    let dir = |name: &str| {
        std::env::var_os(name)
            .map(PathBuf::from)
            .filter(|path| path.is_absolute())
    };
    if cfg!(windows) {
        // Local, not roaming: datasets are found by their path on this PC.
        dir("LOCALAPPDATA")
    } else if cfg!(target_os = "macos") {
        Some(dir("HOME")?.join(OsStr::new("Library/Application Support")))
    } else {
        dir("XDG_CONFIG_HOME").or_else(|| Some(dir("HOME")?.join(".config")))
    }
}

/// Stores a [`glam::Vec3`] as `[x, y, z]`.
pub(super) mod vec3 {
    use glam::Vec3;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub(crate) fn serialize<S: Serializer>(vec: &Vec3, serializer: S) -> Result<S::Ok, S::Error> {
        vec.to_array().serialize(serializer)
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec3, D::Error> {
        <[f32; 3]>::deserialize(deserializer).map(Vec3::from_array)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("dcv_view_{name}_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn red_rust() -> ViewSettings {
        ViewSettings {
            tag_colors: HashMap::from([("Rust".to_owned(), [1.0, 0.1, 0.0])]),
            ..ViewSettings::default()
        }
    }

    fn save(store: &mut ViewStore, settings: ViewSettings) {
        store.update(settings);
        assert!(store.is_pending());
        store.save();
    }

    #[test]
    fn an_unusable_file_is_kept_as_a_copy_before_it_is_replaced() {
        let dir = temp_dir("unusable");
        let path = dir.join("view.json");
        let copies = ["view.json.bak", "view.json.bak2", "view.json.bak3"];
        let unusable = [
            r#"{"version":1,"tag_colors":{"#,
            r#"{"version":2,"tag_colors":{"Go":[0,0,1]},"new":1}"#,
            r#"{"tag_colors":{"Go":[0,0,1]}}"#,
        ];
        for (contents, copy) in unusable.iter().zip(copies) {
            std::fs::write(&path, contents).unwrap();
            let mut store = ViewStore::open(path.clone());
            assert_eq!(store.settings(), &ViewSettings::default());
            assert!(store.notice.is_some());
            // Nothing changed, so nothing is written.
            store.save();
            assert_eq!(std::fs::read_to_string(&path).unwrap(), *contents);

            save(&mut store, red_rust());
            assert_eq!(store.error, None);
            assert_eq!(std::fs::read_to_string(dir.join(copy)).unwrap(), *contents);
            assert!(store.notice.as_ref().unwrap().contains(copy));
            assert_eq!(ViewStore::open(path.clone()).settings(), &red_rust());
        }
        // Further saves need no copy, and leave no temporary file.
        let mut store = ViewStore::open(path.clone());
        save(&mut store, ViewSettings::default());
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 4);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_file_replaced_by_a_newer_version_meanwhile_is_also_copied() {
        let dir = temp_dir("meanwhile");
        let path = dir.join("view.json");
        let mut store = ViewStore::open(path.clone());
        std::fs::write(&path, r#"{"version":9}"#).unwrap();
        save(&mut store, red_rust());
        let copy = std::fs::read_to_string(dir.join("view.json.bak")).unwrap();
        assert_eq!(copy, r#"{"version":9}"#);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_failed_save_is_reported_and_retried() {
        let dir = temp_dir("retry");
        let path = dir.join("view.json");
        std::fs::create_dir(&path).unwrap();
        let mut store = ViewStore::open(path.clone());
        save(&mut store, red_rust());
        assert!(store.error.is_some() && !store.is_pending());

        std::fs::remove_dir(&path).unwrap();
        store.save();
        assert_eq!(store.error, None);
        assert_eq!(ViewStore::open(path).settings(), &red_rust());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn hand_edited_numbers_are_brought_into_range() {
        let settings = ViewSettings::parse(
            br#"{"version":1,"tag_colors":{"a":[7,-1,0.5]},
                "gradient_styles":{"p":{"low":[0,0,0],"high":[1,1,9],"contrast":1e30}}}"#,
        )
        .unwrap();
        assert_eq!(settings.tag_colors["a"], [1.0, 0.0, 0.5]);
        let style = settings.gradient_styles["p"];
        assert_eq!(style.high, [1.0; 3]);
        assert_eq!(style.contrast, *GRADIENT_CONTRAST_RANGE.end());

        let far =
            br#"{"version":1,"bookmarks":[{"name":"a","position":[1e99,0,0],"target":[0,0,0]}]}"#;
        assert!(ViewSettings::parse(far).is_err());
    }

    #[test]
    fn each_dataset_has_its_own_file_however_its_path_is_written() {
        let dir = temp_dir("key");
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        for file in ["items.json", "items.csv", "sub/items.json"] {
            std::fs::write(dir.join(file), "").unwrap();
        }
        let key = |file: &str| view_file_in(Path::new("settings"), &dir.join(file));

        assert_eq!(key("items.json"), key("sub/../items.json"));
        assert_ne!(key("items.json"), key("sub/items.json"));
        assert_ne!(key("items.json"), key("items.csv"));
        assert!(key("items.json").starts_with("settings/3d-data-explorer/views"));
        std::fs::remove_dir_all(&dir).ok();
    }
}
