//! Application state: the item data, every filter/selection/draft the
//! panels edit, the camera, and the derived data (counts, buckets,
//! colors) plus scene geometry the view and the GPU draw from.
//! Adapted from `net_rf_mapper`'s `State` — the orbit/free-fly camera
//! passthroughs are structurally the same; GPU resources now live in
//! the `scene` module, owned by the `iced` renderer, and every change goes
//! through `State::begin_change`/`State::finish_change`, which
//! rebuild what's derived and record the undo history.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
#[cfg(not(target_arch = "wasm32"))]
use std::future::Future;
#[cfg(not(target_arch = "wasm32"))]
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::time::Instant;

use glam::Vec3;
use iced::widget::text_editor;
use iced::{Task, window};
use serde::{Deserialize, Serialize};

#[cfg(not(target_arch = "wasm32"))]
use crate::model::write_atomically;
use crate::model::{
    AxisLabels, Item, ItemId, ItemMap, LoadReport, MAX_ITEMS, Position, Quadrant, RegionFilter,
    RegionLabels, Vertical, bounding_box_of, quadrant_of, tag_color, vertical_of,
};
use crate::ollama::{self, GeneratedGraph, GeneratedItem};

use super::{
    camera::{AspectRatio, Camera, CameraConfig},
    config::RenderConfig,
    geometry::{
        DEFAULT_GRADIENT_HIGH, DEFAULT_GRADIENT_LOW, LineVertex, MAX_SIZE_SCALE, MIN_SIZE_SCALE,
        apply_contrast, build_compass_lines, build_connection_lines, build_ground_grid_lines,
        build_group_boxes_with_padding, build_visible_instances, cube_wireframe,
        effective_tag_color, gradient_color, item_is_visible,
    },
    message::Message,
    scene::{SceneGeometry, Versioned},
    ui,
    view_settings::{self, ViewSettings, ViewStore},
};

/// World-space radius (cube half-extent doubled) used for the ray-sphere
/// pick test — generous enough to make small cubes easy to click.
const PICK_RADIUS: f32 = 0.6;

/// A click this many pixels from an item's center still picks it if it hits
/// nothing else, so that items too far away to aim at can be clicked.
const PICK_DISTANCE_PX: f32 = 3.0;

/// Why nothing can be saved, exported or imported in the browser build.
pub(super) const NO_FILES_MESSAGE: &str =
    "Files need the desktop version. Changes made here are lost when the page closes.";

/// Wireframe half-extent for the selection-highlight box, slightly
/// larger than an item's own unit cube (half-extent 0.5) so it reads as
/// an outline rather than an exact overlap.
const HIGHLIGHT_HALF_EXTENT: f32 = 0.62;

/// World-space eye-to-target distance [`State::focus_on_selected`]
/// settles the camera at — close enough to clearly read one item's own
/// cube/wireframe (both well under 1 unit across), with enough padding
/// past the near plane and the camera's ~45° field of view that the cube
/// doesn't get clipped or overflow the frame.
const FOCUS_DISTANCE: f32 = 3.0;

/// The "Cube size" slider's range — `1.0` (the default) matches every
/// item cube's original unit size (half-extent 0.5, same as
/// [`CUBE_VERTICES`]); [`PICK_RADIUS`] and [`HIGHLIGHT_HALF_EXTENT`]
/// scale by the same factor wherever they're used, so the clickable
/// radius and the selection wireframe always track the cube's actual
/// rendered size. `pub(super)` so `ui::draw_search`'s slider can use the
/// exact same bounds instead of duplicating them.
pub(super) const MIN_CUBE_SCALE: f32 = 0.2;
pub(super) const MAX_CUBE_SCALE: f32 = 3.0;

/// Builds an id of the form `"{prefix}-{n}"`, trying successive ordinals
/// starting at `*next_ordinal` (and leaving it one past whichever is
/// returned) until landing on one not already used by `items`, neither by an
/// item nor by a link: a link to a deleted item stays in place (see
/// [`Item::links`]), and must not end up at an unrelated new one. A loaded
/// `ItemMap` is caller-supplied and may already contain ids in this
/// exact `prefix-N` shape (e.g. a file this same app previously saved
/// items into under a different session), so a purely monotonic counter
/// seeded from `items.len()` isn't guaranteed collision-free on its own
/// — colliding would silently produce two items sharing one id in
/// `self.items` (a plain `Vec`, unlike `ItemMap`, so nothing else
/// enforces uniqueness), breaking every id-keyed lookup (selection,
/// picking, deletion) between them.
fn fresh_item_id(items: &[Item], next_ordinal: &mut u64, prefix: &str) -> String {
    let existing: HashSet<&str> = items
        .iter()
        .flat_map(|item| std::iter::once(item.id()).chain(item.links()))
        .map(ItemId::as_str)
        .collect();
    loop {
        let candidate = format!("{prefix}-{next_ordinal}");
        *next_ordinal += 1;
        if !existing.contains(candidate.as_str()) {
            return candidate;
        }
    }
}

/// World-space offset (on both `x` and `z`) applied to a duplicated
/// item's position, so its cube doesn't render exactly on top of the
/// original — small enough to stay obviously related, large enough to
/// clearly read as two separate cubes rather than z-fighting geometry.
const DUPLICATE_OFFSET: f32 = 1.0;

/// Builds a copy of `item` under a fresh `id`: same tag, position
/// (nudged by [`DUPLICATE_OFFSET`]), properties, and connections (a link
/// to the original is left pointing at the original, not retargeted to
/// the copy — a duplicate stands in the original's *place*, it doesn't
/// take over its relationships to other items), with `" (copy)"`
/// appended to the name so it's clearly distinguishable in the item
/// list even before it's been repositioned or renamed.
fn duplicate_of(item: &Item, id: String) -> Item {
    let mut position = item.position();
    position.x += DUPLICATE_OFFSET;
    position.z += DUPLICATE_OFFSET;

    let mut copy = item.properties().iter().fold(
        Item::new(id, format!("{} (copy)", item.name()), item.tag(), position),
        |copy, (key, value)| copy.with_property(key.clone(), value.clone()),
    );
    copy.links_mut().extend(item.links().iter().cloned());
    copy
}

/// Merges `loaded` into `items`, in place: an item whose id matches one
/// already in `items` overwrites it (same collision rule as
/// [`ItemMap::push`]); anything new is appended. A free function so this
/// — the only real behavior in [`State::import_from`] — is testable
/// without a running `State`.
fn merge_items(items: &mut Vec<Item>, loaded: &ItemMap) {
    let mut replaced = HashSet::new();
    for existing in items.iter_mut() {
        if let Some(item) = loaded.get(existing.id())
            && replaced.insert(item.id())
        {
            *existing = item.clone();
        }
    }
    let new = loaded.iter().filter(|item| !replaced.contains(item.id()));
    items.extend(new.cloned());
}

/// Whether `path`'s extension is `.csv`, case-insensitively — the switch
/// [`State::save_to_disk`]/[`State::export_visible`]/[`State::import_from`]
/// use to pick CSV over the default JSON, so typing a `.csv` path into
/// the same text field that otherwise writes/reads JSON is all it takes
/// to change format, with no separate picker needed. Anything else
/// (including no extension at all) is treated as JSON, matching every
/// format-less path already in use before CSV support existed.
fn is_csv_path(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("csv"))
}

/// Gives every item an empty value for any property key *some other*
/// item already has — properties are a schema shared by every item, not
/// private to whichever one a key was first added to (see `State::
/// render`'s use of this). Idempotent, so calling it more than once in
/// the same frame (see `render`'s two call sites) costs nothing beyond
/// the redundant pass itself. Returns the full key set observed, so a
/// caller that already needs it (e.g. for the "Properties" panel) isn't
/// forced to recompute it separately.
fn backfill_property_keys(items: &mut [Item]) -> BTreeSet<String> {
    let all_keys: BTreeSet<String> = items
        .iter()
        .flat_map(|item| item.properties().keys().cloned())
        .collect();
    for item in items {
        for key in &all_keys {
            item.properties_mut().entry(key.clone()).or_default();
        }
    }
    all_keys
}

/// Every `(item, key)` whose value is blank. Taken from loaded items
/// before [`backfill_property_keys`] runs, it tells blanks that are really
/// in the data from the ones that only exist for the panels.
fn blank_properties<'a>(
    items: impl IntoIterator<Item = &'a Item>,
) -> impl Iterator<Item = (ItemId, String)> {
    items.into_iter().flat_map(|item| {
        item.properties()
            .iter()
            .filter(|(_, value)| value.is_empty())
            .map(|(key, _)| (item.id().clone(), key.clone()))
    })
}

/// Whether both paths name the same existing file.
fn is_same_file(a: &Path, b: &Path) -> bool {
    matches!((a.canonicalize(), b.canonicalize()), (Ok(a), Ok(b)) if a == b)
}

/// The id to select next when cycling with `Tab`/`Shift+Tab` through
/// `visible` (assumed already in a stable order): the entry after
/// `current` (or before it, if `forward` is `false`), wrapping around;
/// the first entry (or, going backward, the last) if `current` is `None`
/// or isn't actually in `visible` (e.g. the previously-selected item
/// just got filtered out or deleted). `None` only when `visible` itself
/// is empty — there's nothing to select.
fn next_selection<'a>(
    visible: &'a [ItemId],
    current: Option<&ItemId>,
    forward: bool,
) -> Option<&'a ItemId> {
    if visible.is_empty() {
        return None;
    }

    let current_index = current.and_then(|id| visible.iter().position(|candidate| candidate == id));

    let next_index = match current_index {
        Some(index) if forward => (index + 1) % visible.len(),
        Some(index) => (index + visible.len() - 1) % visible.len(),
        None if forward => 0,
        None => visible.len() - 1,
    };

    Some(&visible[next_index])
}

/// The ids to add to a multi-select range from `anchor` to `target`
/// (inclusive of both ends, regardless of which comes first in `order`)
/// — Ctrl+Shift+click on an "Items" row. Falls back to just `target`
/// alone if either id isn't present in `order` (e.g. the anchor item has
/// since scrolled out of the current region/tag/search filter), so
/// a stale anchor degrades to a single toggle rather than selecting
/// nothing or panicking.
fn select_range(order: &[ItemId], anchor: &ItemId, target: &ItemId) -> Vec<ItemId> {
    let anchor_index = order.iter().position(|id| id == anchor);
    let target_index = order.iter().position(|id| id == target);

    match (anchor_index, target_index) {
        (Some(a), Some(t)) => {
            let (start, end) = if a <= t { (a, t) } else { (t, a) };
            order[start..=end].to_vec()
        }
        _ => vec![target.clone()],
    }
}

/// The ids of every `(id, position)` pair whose `project`-ed screen
/// position falls inside the `min`..=`max` rectangle — the pure "what
/// does this Ctrl+drag rectangle contain" logic behind
/// [`State::finish_box_select`], factored out (and taking `project` as a
/// closure rather than a `&Camera`) so it's testable without a
/// GPU-backed camera. A position that fails to project (behind the
/// camera) is simply excluded, same as [`State::pick_item_at`] excludes
/// items behind the camera from picking.
fn items_in_screen_rect(
    project: impl Fn(Vec3) -> Option<(f32, f32)>,
    items: impl Iterator<Item = (ItemId, Vec3)>,
    min: (f32, f32),
    max: (f32, f32),
) -> Vec<ItemId> {
    items
        .filter_map(|(id, position)| {
            let (x, y) = project(position)?;
            (x >= min.0 && x <= max.0 && y >= min.1 && y <= max.1).then_some(id)
        })
        .collect()
}

/// Undo/redo history depth — bounds memory over a long editing session
/// without meaningfully limiting how far back a user can actually undo
/// (50 steps is generous for interactive editing of a "modest" item map).
const MAX_UNDO_STEPS: usize = 50;

/// Pushes `value` onto `stack`, then drops the oldest (front) entry if
/// that pushed it over `cap` — bounds an undo/redo history's memory use
/// without ever refusing a new step. `Vec::remove(0)` is O(n), but this
/// only runs on an actual discrete edit (not every frame) against a
/// small, capped stack, so the cost is negligible.
fn push_capped<T>(stack: &mut Vec<T>, value: T, cap: usize) {
    stack.push(value);
    if stack.len() > cap {
        stack.remove(0);
    }
}

/// The stack-manipulation shared by [`State::undo`]/[`State::redo`]: pops
/// `from`, and if there was something there, pushes `current` onto `to`
/// (capped, see [`push_capped`]) and returns the popped value to become
/// the new current state. `None` (`to` left untouched) when `from` was
/// empty — nothing to undo/redo.
fn step_history<T>(from: &mut Vec<T>, to: &mut Vec<T>, current: T) -> Option<T> {
    let popped = from.pop()?;
    push_capped(to, current, MAX_UNDO_STEPS);
    Some(popped)
}

/// If `before` differs from `current`, pushes it onto `undo_stack`
/// (capped) and clears `redo_stack` — a new edit invalidates whatever
/// used to be redo-able, the usual undo/redo convention. A no-op
/// (`redo_stack` untouched) when nothing actually changed, so a frame
/// where a UI pass ran but nothing was really edited — the overwhelming
/// majority of them — doesn't pollute the undo history with a no-op step.
fn record_undo_step<T: AsRef<[Item]>>(
    undo_stack: &mut Vec<T>,
    redo_stack: &mut Vec<T>,
    before: T,
    current: &[Item],
) {
    if before.as_ref() != current {
        push_capped(undo_stack, before, MAX_UNDO_STEPS);
        redo_stack.clear();
    }
}

/// One undo or redo step: a state to return to. Colors, hidden values and
/// the like aren't undone themselves, but follow the items when a rename or
/// removal that also changed them is.
#[derive(Clone, Debug, Default)]
struct Step {
    items: Vec<Item>,
    explicit_blanks: HashSet<(ItemId, String)>,
    /// What the edit between this state and the later one next to it did to
    /// the view settings.
    edit: ViewEdit,
    /// The settings of property keys that were gone after leaving this state.
    dropped: Vec<KeySettings>,
}

impl AsRef<[Item]> for Step {
    fn as_ref(&self) -> &[Item] {
        &self.items
    }
}

/// An edit that changes view settings along with the items.
// Large, but there is only one per undo step, next to a copy of every item.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug, Default)]
enum ViewEdit {
    #[default]
    None,
    RenameTag {
        old: String,
        new: String,
        hidden: Moved<()>,
        color: Moved<[f32; 3]>,
    },
    RenameValue {
        key: String,
        old: String,
        new: String,
        hidden: Moved<()>,
        color: Moved<[f32; 3]>,
    },
    RenameKey {
        old: String,
        new: String,
        hidden_values: Moved<HashSet<String>>,
        value_colors: Moved<HashMap<String, [f32; 3]>>,
        hidden_buckets: Moved<HashSet<(u64, u64)>>,
        bucket_count: Moved<usize>,
        gradient: Moved<GradientStyle>,
    },
    RemoveKey(String),
}

/// What one edit, undo or redo did to the view settings.
struct ViewChange {
    edit: ViewEdit,
    /// Whether `edit` was taken back rather than made.
    undone: bool,
    dropped: Vec<KeySettings>,
    /// The keys whose settings an undo or redo put back.
    restored: Vec<String>,
}

/// What a setting's old and new name held before [`move_setting`].
#[derive(Clone, Debug)]
struct Moved<V> {
    old: Option<V>,
    new: Option<V>,
}

/// A setting per name: a map to values, or just a set of names.
trait SettingsByName {
    type Value: Clone + PartialEq;
    fn take(&mut self, name: &str) -> Option<Self::Value>;
    fn put(&mut self, name: &str, value: Self::Value);
}

impl<V: Clone + PartialEq> SettingsByName for HashMap<String, V> {
    type Value = V;
    fn take(&mut self, name: &str) -> Option<V> {
        self.remove(name)
    }
    fn put(&mut self, name: &str, value: V) {
        self.insert(name.to_owned(), value);
    }
}

impl SettingsByName for HashSet<String> {
    type Value = ();
    fn take(&mut self, name: &str) -> Option<()> {
        self.remove(name).then_some(())
    }
    fn put(&mut self, name: &str, (): ()) {
        self.insert(name.to_owned());
    }
}

/// Makes the setting of `old`, if it has one, that of `new`.
fn move_setting<S: SettingsByName>(settings: &mut S, old: &str, new: &str) -> Moved<S::Value> {
    let moved = Moved {
        old: settings.take(old),
        new: settings.take(new),
    };
    if let Some(value) = moved.old.as_ref().or(moved.new.as_ref()) {
        settings.put(new, value.clone());
    }
    moved
}

/// Undoes [`move_setting`]. A setting that was changed since goes back to
/// the old name as it is now.
fn move_setting_back<S: SettingsByName>(
    settings: &mut S,
    old: &str,
    new: &str,
    moved: Moved<S::Value>,
) {
    let current = settings.take(new);
    let unchanged = current.as_ref() == moved.old.as_ref().or(moved.new.as_ref());
    settings.take(old);
    if let Some(value) = if unchanged { moved.old } else { current } {
        settings.put(old, value);
    }
    if let Some(value) = moved.new {
        settings.put(new, value);
    }
}

/// The view settings of a property key that is gone, to put back if an undo
/// or redo brings it back.
#[derive(Clone, Debug)]
struct KeySettings {
    key: String,
    hidden_values: Option<HashSet<String>>,
    value_colors: Option<HashMap<String, [f32; 3]>>,
    hidden_buckets: Option<HashSet<(u64, u64)>>,
    bucket_count: Option<usize>,
    gradient: Option<GradientStyle>,
    colored_by: bool,
    sized_by: bool,
    grouped_by: bool,
}

/// The property keys of `items`, which all have the same ones after
/// [`backfill_property_keys`].
fn shared_property_keys(items: &[Item]) -> BTreeSet<String> {
    items
        .first()
        .map(|item| item.properties().keys().cloned().collect())
        .unwrap_or_default()
}

/// A short, human-readable summary of what changed between `before` and
/// `after` — one "History" panel entry's label (see
/// [`undo_history_labels`]/[`redo_history_labels`]). Derived purely from
/// the diff, the same way an undo step itself is recorded (see
/// [`record_undo_step`]'s doc comment), so every kind of edit — however
/// many different `*_requested` branches [`State::render`] funnels
/// through it — gets a sensible label without any of them needing to
/// describe itself.
fn describe_change(before: &[Item], after: &[Item]) -> String {
    let before_by_id: HashMap<&ItemId, &Item> =
        before.iter().map(|item| (item.id(), item)).collect();
    let after_by_id: HashMap<&ItemId, &Item> = after.iter().map(|item| (item.id(), item)).collect();

    let added = after_by_id
        .keys()
        .filter(|id| !before_by_id.contains_key(*id))
        .count();
    let removed = before_by_id
        .keys()
        .filter(|id| !after_by_id.contains_key(*id))
        .count();
    let changed = before_by_id
        .iter()
        .filter_map(|(id, item)| after_by_id.get(*id).map(|other| (*item, *other)))
        .filter(|(a, b)| a != b)
        .count();

    let mut parts = Vec::new();
    if added > 0 {
        parts.push(format!("+{added} added"));
    }
    if removed > 0 {
        parts.push(format!("-{removed} removed"));
    }
    if changed > 0 {
        parts.push(format!("{changed} edited"));
    }

    if parts.is_empty() {
        // Shouldn't happen in practice — `record_undo_step` only ever
        // pushes a snapshot when `before != current` — but a clean
        // fallback is cheap insurance against a confusing blank label.
        "edited".to_owned()
    } else {
        parts.join(", ")
    }
}

/// Builds "History" panel labels for `undo_stack`, most recent first —
/// each describes the edit that a single `Ctrl+Z` at that point in the
/// stack would undo (see [`describe_change`]), so row `i` (0-indexed)
/// corresponds to calling [`State::undo_to`] with `i + 1`.
fn undo_history_labels<T: AsRef<[Item]>>(undo_stack: &[T], current: &[Item]) -> Vec<String> {
    let mut labels = Vec::with_capacity(undo_stack.len());
    let mut next = current;
    for step in undo_stack.iter().rev() {
        labels.push(describe_change(step.as_ref(), next));
        next = step.as_ref();
    }
    labels
}

/// The "Redo" counterpart to [`undo_history_labels`] — `redo_stack` is
/// already ordered next-redo-first (`Vec::pop`, used by [`step_history`],
/// takes from the back), so no reversal of the *pairing* is needed, only
/// of the iteration order to walk from the back. Row `i` corresponds to
/// [`State::redo_to`] with `i + 1`.
fn redo_history_labels<T: AsRef<[Item]>>(redo_stack: &[T], current: &[Item]) -> Vec<String> {
    let mut labels = Vec::with_capacity(redo_stack.len());
    let mut previous = current;
    for step in redo_stack.iter().rev() {
        labels.push(describe_change(previous, step.as_ref()));
        previous = step.as_ref();
    }
    labels
}

/// A sane default compass-arm reach for an empty or single-point map.
const DEFAULT_COMPASS_REACH: f32 = 6.0;

/// How far the compass and the minimap have to reach from the origin, which
/// is where both have their center, to include every item.
fn compass_reach_for(items: &[Item]) -> f32 {
    bounding_box_of(items.iter().map(Item::position))
        .map(|bbox| bbox.reach().max(DEFAULT_COMPASS_REACH))
        .unwrap_or(DEFAULT_COMPASS_REACH)
}

fn frame_camera(viewport: (f32, f32), items: &[Item]) -> Camera {
    let aspect = AspectRatio::new(viewport.0, viewport.1);
    match bounding_box_of(items.iter().map(Item::position)) {
        Some(bbox) => Camera::framing(aspect, bbox),
        None => Camera::new(aspect),
    }
}

/// Runs `f` on its own thread and resolves once it finishes — for the
/// blocking work (Ollama's HTTP requests, file I/O) behind the "Settings"
/// panel's buttons, so none of it stalls the UI thread. Resolves to `None`
/// if the thread panicked before producing a value.
#[cfg(not(target_arch = "wasm32"))]
fn run_blocking<T: Send + 'static>(
    f: impl FnOnce() -> T + Send + 'static,
) -> impl Future<Output = Option<T>> + Send + 'static {
    let (tx, rx) = iced::futures::channel::oneshot::channel();
    std::thread::spawn(move || {
        let _ = tx.send(f());
    });
    async move { rx.await.ok() }
}

#[cfg(target_arch = "wasm32")]
async fn run_blocking<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> Option<T> {
    Some(f())
}

/// Writes `screenshot` to `path`, replacing it only once complete.
#[cfg(not(target_arch = "wasm32"))]
fn write_png(path: &Path, screenshot: &window::Screenshot) -> Result<usize, String> {
    let mut png = std::io::Cursor::new(Vec::new());
    image::write_buffer_with_format(
        &mut png,
        &screenshot.rgba,
        screenshot.size.width,
        screenshot.size.height,
        image::ColorType::Rgba8,
        image::ImageFormat::Png,
    )
    .map_err(|err| format!("screenshot failed: {err}"))?;
    write_atomically(path, |file| Ok(file.write_all(png.get_ref())?))
        .map_err(|err| format!("screenshot failed: {err}"))?;
    Ok(screenshot.rgba.len())
}

/// Owns the item data and every piece of interactive state (filters,
/// selection, drafts, background-job status) that drives what's drawn.
///
/// Field docs live with the panels that edit them (see `ui.rs`); the
/// non-obvious invariants are noted here.
pub struct State {
    pub(super) camera: Camera,
    /// The 3D viewport's logical size — picking, panning, box-select and
    /// label projection all work in this one coordinate space.
    pub(super) viewport: (f32, f32),
    pub(super) compass_reach: f32,
    pub(super) dark_clear_color: wgpu::Color,
    pub(super) sample_count: u32,
    /// Buffers for the GPU, rebuilt by [`State::refresh`] (and, for just
    /// the highlight wireframes, by [`State::update_hover`]).
    pub(super) geometry: SceneGeometry,
    /// Aggregates the panels read — see [`Derived`].
    pub(super) derived: Derived,

    pub(super) items: Vec<Item>,
    pub(super) filter: RegionFilter,
    pub(super) hidden_tags: HashSet<String>,
    /// Live search text — an item must match it (see
    /// `geometry::item_matches_search`), as well as every other filter,
    /// to be drawn, pickable, or labeled.
    pub(super) search_query: String,
    /// Per-tag color overrides. Sticky like `hidden_tags`: not pruned
    /// when a tag temporarily has no items.
    pub(super) custom_colors: HashMap<String, [f32; 3]>,
    /// Hidden values, keyed by property key — an item is hidden if *any*
    /// of its values is hidden under its own key.
    pub(super) hidden_property_values: HashMap<String, HashSet<String>>,
    pub(super) property_value_colors: HashMap<String, HashMap<String, [f32; 3]>>,
    /// "Color boxes by" — `None` colors cubes by tag.
    pub(super) color_by_property: Option<String>,
    /// "Scale boxes by" — numeric properties only.
    pub(super) size_by_property: Option<String>,
    /// "Group boxes by" — any property.
    pub(super) group_by_property: Option<String>,
    pub(super) property_value_drafts: HashMap<String, HashMap<String, String>>,
    pub(super) property_key_drafts: HashMap<String, String>,
    /// The settings of numeric properties stay while the property exists, even
    /// if a value isn't a number for the moment: it may be half-typed.
    ///
    /// Hidden numeric buckets, identified by the bit patterns of their
    /// own `(low, high)` bounds rather than their index: buckets are
    /// recomputed from the data on every refresh, so an index would
    /// silently point at a different range as soon as the data or the
    /// bucket count changed. [`State::refresh`] expands these into
    /// `hidden_property_values`, so nothing downstream needs to know
    /// buckets exist.
    pub(super) hidden_numeric_buckets: HashMap<String, HashSet<(u64, u64)>>,
    pub(super) numeric_bucket_counts: HashMap<String, usize>,
    pub(super) gradient_styles: HashMap<String, GradientStyle>,
    pub(super) show_item_labels: bool,
    pub(super) show_compass: bool,
    pub(super) show_connections: bool,
    /// Item cube size multiplier — the "Cube size" slider. [`PICK_RADIUS`]
    /// and `HIGHLIGHT_HALF_EXTENT` scale with it so picking and outlines
    /// keep matching the rendered cubes.
    pub(super) cube_scale: f32,
    pub(super) show_help: bool,
    /// Panel theme only; the viewport's clear color follows it too.
    pub(super) dark_mode: bool,
    pub(super) tag_name_drafts: HashMap<String, String>,
    pub(super) selected_id: Option<ItemId>,
    pub(super) compare_id: Option<ItemId>,
    pub(super) hovered_id: Option<ItemId>,
    cached_size_by_scales: Option<(String, HashMap<String, f32>)>,
    pub(super) free_fly_hud: Option<f32>,
    /// What `save_path` holds, as of the load or the last finished save.
    saved_items_snapshot: Option<ItemMap>,
    /// What the running save is writing, to become `saved_items_snapshot`.
    /// An edit made meanwhile isn't in it, so it still counts as unsaved.
    saving_items: Option<ItemMap>,
    /// Same, for a running export that is overwriting `save_path`.
    source_export: Option<ItemMap>,
    /// What happened to the view settings along with the items since
    /// `saved_items_snapshot`, for a "Discard" to take back. Only what
    /// changed something is in it.
    unsaved_view_changes: Vec<ViewChange>,
    /// How many of those `saving_items` or `source_export` include.
    view_changes_in_save: usize,
    /// Blank properties that are real data — see [`blank_properties`].
    explicit_blanks: HashSet<(ItemId, String)>,
    /// Problems found while loading the initial items.
    pub(super) load_report: LoadReport,
    /// Whether `save_path` still holds data that `load_report` says was
    /// lost on load. The next save asks first.
    lossy_source: bool,
    /// The question currently blocking the window, if any.
    pub(super) prompt: Option<Prompt>,
    /// A close waiting for a running save or export to finish.
    pending_close: Option<window::Id>,
    /// Set by "Discard", so [`State::exit_items`] leaves the edits out.
    discarded: bool,
    pub(super) window_base_title: String,
    /// The bulk-edit selection (Ctrl+click, Ctrl+drag) — separate from
    /// `selected_id`/`compare_id`, and like them not part of undo history.
    pub(super) multi_selected: HashSet<ItemId>,
    multi_select_anchor: Option<ItemId>,
    /// An in-progress Ctrl+drag box-select, as viewport-space
    /// `(start, current)` corners.
    pub(super) box_select_drag: Option<((f32, f32), (f32, f32))>,
    undo_stack: Vec<Step>,
    redo_stack: Vec<Step>,
    /// What the message being handled did to the view settings along with
    /// the items, for [`State::finish_change`] to add to its undo step.
    view_edit: ViewEdit,
    dropped_settings: Vec<KeySettings>,
    /// Set by undo/redo so [`State::finish_change`] doesn't record their
    /// own item-list swap as a fresh edit (which would push the pre-undo
    /// state straight back and wipe the redo stack).
    history_jumped: bool,
    /// The field the latest undo step belongs to, while typing in it
    /// continues that step instead of adding one per keystroke.
    field_edit: Option<FieldEdit>,

    pub(super) axis_labels: AxisLabels,
    pub(super) region_labels: RegionLabels,
    /// The labels this session was configured with. Only changed ones are
    /// remembered.
    configured_labels: (AxisLabels, RegionLabels),
    /// What is remembered between sessions; `None` if nothing is.
    pub(super) view_store: Option<ViewStore>,
    pub(super) show_axis_labels_panel: bool,
    /// Whether the Inspector shows the editor rather than the read-only
    /// summary — only ever set by its "Edit" button, and reset whenever
    /// the primary selection changes.
    pub(super) editing_selected: bool,
    pub(super) new_item_form: NewItemForm,
    pub(super) new_property_form: NewPropertyForm,
    pub(super) bulk_edit_form: BulkEditForm,
    /// Source of ids for items added at runtime — monotonic rather than
    /// `items.len()`, which a delete would let collide.
    next_item_ordinal: u64,

    pub(super) settings: SettingsForm,
    pub(super) generation_status: GenerationStatus,
    /// How many items the last generation returned in an unusable shape.
    pub(super) generation_skipped: usize,
    /// Id of the in-flight generation request, if any. "Cancel" can't
    /// stop the blocking request already running; it clears this, so the
    /// result is dropped when it eventually arrives.
    pub(super) generation_request: Option<u64>,
    /// Whether that request's result replaces the items: the checkbox as it
    /// was when "Generate" was pressed.
    generation_replaces: bool,
    pub(super) suggest_property_key: String,
    pub(super) suggestion_status: GenerationStatus,
    /// Same as `generation_request`, for "Suggest values". The property
    /// key travels with the result itself, since the draft may have
    /// changed by the time it arrives.
    pub(super) suggestion_request: Option<u64>,
    next_request_id: u64,

    /// Where "Save"/`Ctrl+S` write — see [`RenderConfig::save_path`].
    pub(super) save_path: Option<PathBuf>,
    pub(super) save_status: SaveStatus,
    pub(super) export_path_draft: String,
    pub(super) export_status: SaveStatus,
    pub(super) import_path_draft: String,
    pub(super) import_status: SaveStatus,
    /// Problems found in the last imported file.
    pub(super) import_report: LoadReport,
    pub(super) screenshot_path_draft: String,
    pub(super) screenshot_status: SaveStatus,
    /// Whether a screenshot is being written, which closing waits for.
    writing_screenshot: bool,
    /// Whether there is a disk to save to, export to and import from. Not in
    /// a browser.
    pub(super) files_available: bool,

    pub(super) bookmarks: Vec<CameraBookmark>,
    pub(super) bookmark_name_draft: String,
    pub(super) filter_presets: Vec<FilterPreset>,
    pub(super) filter_preset_name_draft: String,
    /// `Some` while a smooth camera move is interpolating. Direct manual
    /// camera input cancels it; another discrete jump restarts it from
    /// wherever the camera currently is.
    camera_transition: Option<CameraTransition>,
}

/// Everything the panels display that's computed from the items and
/// filters rather than stored — rebuilt by [`State::refresh`] after every
/// change, so `view` only ever reads it.
#[derive(Default)]
pub(super) struct Derived {
    /// Every item's tag and how many items have it (not just visible ones).
    pub(super) tag_counts: BTreeMap<String, usize>,
    pub(super) region_counts: RegionCounts,
    pub(super) undo_labels: Vec<String>,
    pub(super) redo_labels: Vec<String>,
    /// `(id, name, tag)` of every item passing every filter, sorted by
    /// name — the "Items" list, and the order a Ctrl+Shift+click range
    /// selects across.
    pub(super) visible_items: Vec<(ItemId, String, String)>,
    pub(super) visible_order: Vec<ItemId>,
    /// How many items lack the drafted "Suggest" key; `None` while blank.
    pub(super) suggest_missing_count: Option<usize>,
    /// Every item's id and name, sorted by name — the "Connections" picker.
    pub(super) all_items_for_links: Vec<(ItemId, String)>,
    pub(super) all_property_keys: BTreeSet<String>,
    /// Every property key, its distinct values, and how many items hold each.
    pub(super) property_value_counts: BTreeMap<String, BTreeMap<String, usize>>,
    /// The subset of properties whose values are all numeric, bucketed.
    pub(super) numeric_property_buckets: BTreeMap<String, Vec<NumericBucket>>,
    pub(super) numeric_averages: BTreeMap<String, f64>,
    pub(super) is_dirty: bool,
    /// Every item's rendered cube color.
    pub(super) item_colors: HashMap<ItemId, [f32; 3]>,
    /// Per-value size multipliers for `size_by_property`.
    pub(super) size_by_scales: Option<HashMap<String, f32>>,
}

/// One text or number field of one item, as edited in the Inspector.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct FieldEdit {
    pub(super) item: ItemId,
    pub(super) field: ItemField,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum ItemField {
    Name,
    Tag,
    Property(String),
    Position(usize),
}

/// A question that has to be answered before anything else is edited.
pub(super) enum Prompt {
    /// The initial file didn't load as written (information only).
    LoadIssues,
    /// Saving would replace a file that didn't load as written.
    LossySave,
    /// The window is closing with unsaved changes.
    UnsavedChanges(window::Id),
    /// "Export visible" would replace an existing file.
    OverwriteExport { path: PathBuf, is_source: bool },
    /// "Save Screenshot" would replace an existing file. The picture is
    /// already taken, so this question isn't in it.
    OverwriteScreenshot {
        path: PathBuf,
        screenshot: window::Screenshot,
    },
}

/// What [`State::finish_change`] compares against to decide whether the
/// handled message edited the items (an undo step) or hid a region (a
/// camera reframe).
pub(super) struct ChangeBaseline {
    items: Vec<Item>,
    explicit_blanks: HashSet<(ItemId, String)>,
    filter: RegionFilter,
}

fn ray_sphere_hit(origin: Vec3, direction: Vec3, center: Vec3, radius: f32) -> Option<f32> {
    // From the closest point on the ray rather than the usual quadratic
    // formula, and in f64: far away, the radius is lost in rounding otherwise.
    let offset = origin.as_dvec3() - center.as_dvec3();
    let direction = direction.as_dvec3().normalize_or_zero();
    let closest = -offset.dot(direction);
    let miss_squared = (offset + direction * closest).length_squared();
    let discriminant = f64::from(radius).powi(2) - miss_squared;

    if discriminant < 0.0 {
        return None;
    }

    let t = closest - discriminant.sqrt();
    if t >= 0.0 {
        return Some(t as f32);
    }
    let t_far = closest + discriminant.sqrt();
    (t_far >= 0.0).then_some(t_far as f32)
}

/// Draft values for the "Settings" panel's graph-generation form,
/// persisted for the same reason every other draft in this module is.
pub(super) struct SettingsForm {
    pub(super) ollama_host: String,
    pub(super) ollama_model: String,
    pub(super) graph_prompt: text_editor::Content,
    pub(super) replace_existing: bool,
}

impl Default for SettingsForm {
    fn default() -> Self {
        Self {
            // Ollama's own default listen address.
            ollama_host: "http://localhost:11434".to_owned(),
            ollama_model: "llama3.2".to_owned(),
            graph_prompt: text_editor::Content::new(),
            replace_existing: false,
        }
    }
}

/// Feedback shown in the "Settings" panel for the most recent (or
/// in-progress) graph generation.
pub(super) enum GenerationStatus {
    Idle,
    InProgress,
    Error(String),
    Success(usize),
}

/// Feedback shown in the "Settings" panel for the most recent save
/// attempt (see [`State::save_to_disk`]).
pub(super) enum SaveStatus {
    Idle,
    /// A save/export/import is running on a background thread (see
    /// `State::save_rx`/`export_rx`/`import_rx`) — screenshots don't use
    /// this variant, since [`State::capture_screenshot`] stays
    /// synchronous (see its own doc comment for why).
    InProgress,
    Error(String),
    Success(usize),
}

/// The most bookmarks [`State::save_bookmark`] will hold at once — one
/// per number key (`1`-`9`) so every bookmark stays reachable by a
/// single keypress, with no need for a "which slot" UI beyond the list
/// itself. `pub(super)` (not private) since `ui::draw_bookmarks` shows
/// it in the panel's own cap message and disables "Save" ahead of a
/// click that would otherwise be silently ignored.
pub(super) const MAX_BOOKMARKS: usize = 9;

/// One saved camera viewpoint. Only position + look-at target are kept
/// — other camera parameters (aspect ratio, field of view, clip planes)
/// describe the *viewport*, not "a place worth looking at again", so
/// jumping to a bookmark leaves them at whatever the camera already has.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(super) struct CameraBookmark {
    pub(super) name: String,
    #[serde(with = "view_settings::vec3")]
    position: Vec3,
    #[serde(with = "view_settings::vec3")]
    target: Vec3,
}

impl CameraBookmark {
    pub(super) fn is_finite(&self) -> bool {
        self.position.is_finite() && self.target.is_finite()
    }
}

/// The most filter presets [`State::save_filter_preset`] will hold at
/// once — generous relative to [`MAX_BOOKMARKS`] since, unlike a camera
/// bookmark, a preset has no number-key binding forcing a hard 9-slot
/// ceiling; this is purely a sanity cap against unbounded growth from
/// repeated clicking.
pub(super) const MAX_FILTER_PRESETS: usize = 20;

/// One saved combination of every filter that decides what's currently
/// shown/pickable (see `geometry::item_is_visible`), plus which field
/// colors and sizes the 3D view (`State::color_by_property`/
/// `size_by_property`), and which one groups it into bounding boxes
/// (`State::group_by_property`) — everything [`State::save_filter_preset`]
/// snapshots and [`State::apply_filter_preset`] restores in one shot,
/// the same "save a view, jump back to it later" idea [`CameraBookmark`]
/// gives the camera, applied to *what's visible* instead of *where
/// you're looking from*.
///
/// `hidden_numeric_buckets`/`numeric_bucket_counts` are included (not
/// just `hidden_property_values`, which is what actually gates
/// visibility) because `State::render` unconditionally rebuilds
/// `hidden_property_values` for every numeric property from those two
/// every frame (see its own doc comment) — restoring
/// `hidden_property_values` alone for a numeric property would just get
/// silently overwritten the next frame. Restoring the bucket count
/// alongside the hidden bounds keeps them meaningful even if the
/// property's own bucketing had drifted since this preset was saved
/// (see `hidden_numeric_buckets`'s own doc comment on why a bucket's
/// bounds, not its position, are its stable identity).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(super) struct FilterPreset {
    pub(super) name: String,
    filter: RegionFilter,
    hidden_tags: HashSet<String>,
    hidden_property_values: HashMap<String, HashSet<String>>,
    hidden_numeric_buckets: HashMap<String, HashSet<(u64, u64)>>,
    pub(super) numeric_bucket_counts: HashMap<String, usize>,
    search_query: String,
    color_by_property: Option<String>,
    size_by_property: Option<String>,
    group_by_property: Option<String>,
}

/// How long a smooth camera move (see [`State::start_camera_transition`])
/// takes to settle — long enough to read as a deliberate, smooth move
/// between two
/// viewpoints rather than a flicker, short enough not to feel sluggish
/// waiting for it. Fixed regardless of how far apart the two viewpoints
/// are, for the same reason a UI transition usually is: a predictable
/// duration is easier to read as "a move just happened" than one that
/// varies with distance.
const CAMERA_TRANSITION_DURATION: Duration = Duration::from_millis(500);

/// Ease-in-out interpolation factor for `elapsed` of `total` —
/// smoothstep (`3t² - 2t³`), which starts and ends at zero velocity so a
/// camera transition doesn't visibly jerk into or out of motion the way
/// plain linear interpolation would. Clamped to `[0, 1]` regardless of
/// `elapsed`, so a caller never needs to clamp `elapsed` itself first
/// (including `elapsed > total`, once a transition has actually finished).
fn ease_transition(elapsed: Duration, total: Duration) -> f32 {
    if total.is_zero() {
        return 1.0;
    }
    let t = (elapsed.as_secs_f32() / total.as_secs_f32()).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// An in-progress smooth camera move — started by [`State::
/// start_camera_transition`], the shared mechanism behind every discrete
/// "jump the camera somewhere" action ([`State::goto_bookmark`],
/// [`State::reset_camera`]/the region-filter reframe, [`State::
/// focus_on_selected`], multi-select's "Focus"). Interpolates linearly
/// between `start_*`/`end_*` (eased via [`ease_transition`]), not
/// re-derived from `Camera`'s own current state each frame — so
/// retargeting mid-transition (any of the above firing again before the
/// current move finishes) can smoothly continue from wherever the
/// camera actually is right now, rather than snapping back to where the
/// previous transition started.
struct CameraTransition {
    start_position: Vec3,
    start_target: Vec3,
    end_position: Vec3,
    end_target: Vec3,
    started_at: Instant,
}

impl CameraTransition {
    fn new(start_position: Vec3, start_target: Vec3, end_position: Vec3, end_target: Vec3) -> Self {
        Self {
            start_position,
            start_target,
            end_position,
            end_target,
            started_at: Instant::now(),
        }
    }

    /// The interpolated `(position, target)` at `elapsed` time into the
    /// transition, and whether it has finished — a pure function of
    /// `elapsed` (not reading `Instant::now()` itself) so it's testable
    /// without real wall-clock delays.
    fn sample(&self, elapsed: Duration) -> (Vec3, Vec3, bool) {
        let eased = ease_transition(elapsed, CAMERA_TRANSITION_DURATION);
        let position = self.start_position.lerp(self.end_position, eased);
        let target = self.start_target.lerp(self.end_target, eased);
        (position, target, elapsed >= CAMERA_TRANSITION_DURATION)
    }
}

/// How many items fall in each of the "Regions" panel's 6 regions —
/// mirrors [`RegionFilter`]'s own field shape so `ui::draw_region_filter`
/// can show a count next to each checkbox/row. Counts every item
/// (`self.items`), not just the currently-visible ones — like the
/// region set itself, this describes the data's overall composition, not
/// what other filters currently happen to be hiding.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct RegionCounts {
    pub(super) north_east: usize,
    pub(super) north_west: usize,
    pub(super) south_east: usize,
    pub(super) south_west: usize,
    pub(super) up: usize,
    pub(super) down: usize,
}

fn region_counts_for(items: &[Item]) -> RegionCounts {
    let mut counts = RegionCounts::default();

    for item in items {
        match quadrant_of(item.position()) {
            Quadrant::NorthEast => counts.north_east += 1,
            Quadrant::NorthWest => counts.north_west += 1,
            Quadrant::SouthEast => counts.south_east += 1,
            Quadrant::SouthWest => counts.south_west += 1,
        }
        match vertical_of(item.position()) {
            Vertical::Up => counts.up += 1,
            Vertical::Down => counts.down += 1,
        }
    }

    counts
}

/// Whether going from `before` to `after` hides at least one region that
/// used to be visible — the condition under which a region-filter change
/// should reframe the camera (see `render`'s handling of `filter_before`).
/// Deliberately *not* triggered by unhiding alone: a region regaining
/// visibility, with nothing newly hidden alongside it, is adding more of
/// the map to the current view, not navigating to a different one — the
/// same "decluttering vs. navigating" distinction already drawn between
/// hiding a *region* (reframes) and hiding a *tag* (never does). A
/// change that both hides one region and unhides another (e.g.
/// isolating a different quadrant with "only") still reframes, since
/// something previously visible did just become hidden.
fn filter_hides_something_new(before: RegionFilter, after: RegionFilter) -> bool {
    let newly_hidden = |was_visible: bool, still_visible: bool| was_visible && !still_visible;

    newly_hidden(before.north_east, after.north_east)
        || newly_hidden(before.north_west, after.north_west)
        || newly_hidden(before.south_east, after.south_east)
        || newly_hidden(before.south_west, after.south_west)
        || newly_hidden(before.up, after.up)
        || newly_hidden(before.down, after.down)
}

/// The default value for [`State::numeric_bucket_counts`] when a numeric
/// property hasn't had its bucket count adjusted from the "Properties"
/// panel's own slider — enough to show the range's shape without
/// needing, like a categorical property, one row per exact value (which
/// for something like `loc` would mean one row per item).
pub(super) const DEFAULT_NUMERIC_BUCKET_COUNT: usize = 5;

/// The "Properties" panel's slider range for adjusting a numeric
/// property's bucket count — floored at 2 (a single bucket wouldn't
/// filter anything) and capped well short of "may as well be one row per
/// value" territory.
pub(super) const NUMERIC_BUCKET_COUNT_RANGE: std::ops::RangeInclusive<usize> = 2..=12;

/// The "Properties" panel's slider range for a numeric property's
/// gradient "Contrast" control (see [`GradientStyle::contrast`]) — `0.0`
/// (every position reads as the same midpoint color) through `1.0` (the
/// original even spread) up to `3.0` (a fairly small difference in value
/// already reads as close to the full low/high difference in color).
pub(super) const GRADIENT_CONTRAST_RANGE: std::ops::RangeInclusive<f32> = 0.0..=3.0;

/// A numeric property's gradient position (`0.0` = lowest, `1.0` =
/// highest) is passed through this before [`GradientStyle::contrast`] —
/// the original, unadjusted spread.
const DEFAULT_GRADIENT_CONTRAST: f32 = 1.0;

/// A numeric property's customization of its own low-to-high gradient
/// (see `geometry::gradient_color`/`geometry::apply_contrast`) — the
/// "Properties" panel's "Low color"/"High color"/"Contrast" controls,
/// kept in `State::gradient_styles` keyed by property key. Shared by
/// that panel's own bucket-row swatches and, when this property is also
/// `State::color_by_property`, the 3D view's cubes (see `render`'s
/// `color_by_colors`) — the same reason `property_value_colors` reaches
/// the 3D view for a categorical property, so the two never disagree
/// about what color a given value is.
///
/// An absent entry in `gradient_styles` (rather than every numeric
/// property getting an explicit default one) is what [`Default`] here
/// represents — the original hardcoded blue-to-red, unadjusted spread —
/// so a property nobody's customized costs nothing beyond its key not
/// being in the map, the same sparse-entries convention `custom_colors`
/// and `numeric_bucket_counts` already use.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub(super) struct GradientStyle {
    pub(super) low: [f32; 3],
    pub(super) high: [f32; 3],
    /// See [`GRADIENT_CONTRAST_RANGE`]'s doc comment.
    pub(super) contrast: f32,
}

impl Default for GradientStyle {
    fn default() -> Self {
        Self {
            low: DEFAULT_GRADIENT_LOW,
            high: DEFAULT_GRADIENT_HIGH,
            contrast: DEFAULT_GRADIENT_CONTRAST,
        }
    }
}

/// One bucket of a numeric property's "Properties" panel section — see
/// `numeric_buckets_for`.
pub(super) struct NumericBucket {
    /// This bucket's inclusive low end.
    pub(super) low: f64,
    /// This bucket's inclusive high end — the last bucket's high end
    /// always covers the observed maximum, so the largest value always
    /// lands somewhere.
    pub(super) high: f64,
    /// Items whose value falls in `[low, high]`.
    pub(super) count: usize,
    /// Every exact value string that falls in this range — a bucket's
    /// show/hide toggle hides all of them at once (see
    /// `State::render`'s numeric-bucket sync), via the same per-exact-
    /// value mechanism (`hidden_property_values`) a categorical
    /// property's rows hide one value at a time.
    pub(super) values: Vec<String>,
}

/// A human-friendly bucket width for a numeric range: the "nice number"
/// (1, 2, or 5 times a power of ten) closest to `range /
/// target_bucket_count` — the standard trick behind readable chart-axis
/// tick spacing (see e.g. Paul Heckbert's "Nice Numbers for Graph
/// Labels"), applied here so a range reads "0 – 1000", "1000 – 2000",
/// not a raw-division artifact like "1280 – 2560".
fn nice_step(range: f64, target_bucket_count: usize) -> f64 {
    let rough_step = range / target_bucket_count.max(1) as f64;
    if rough_step.is_nan() || rough_step <= 0.0 {
        return 1.0;
    }
    let magnitude = 10f64.powf(rough_step.log10().floor());
    let normalized = rough_step / magnitude;
    let nice = if normalized <= 1.0 {
        1.0
    } else if normalized <= 2.0 {
        2.0
    } else if normalized <= 5.0 {
        5.0
    } else {
        10.0
    };
    nice * magnitude
}

/// Groups a property's distinct values into human-friendly range buckets
/// (see [`nice_step`]) spanning their observed min/max, aiming for
/// roughly `target_bucket_count` of them — the "Properties" panel's
/// alternative to one row per exact value (see
/// `ui::draw_property_filters`), used only for a property where every
/// non-empty value parses as a plain finite number (`loc`, say):
/// grouping into a handful of ranges is actually browsable, where one
/// row per (typically near-unique) exact number wouldn't be.
///
/// Returns `None` if any non-empty value *doesn't* parse as a plain
/// finite number — the property stays on the regular per-exact-value UI
/// instead — or if there's nothing to bucket at all (every value empty).
/// An empty-string value (the per-frame backfill's placeholder for "this
/// item doesn't set this property" — see `State::render`) is skipped
/// rather than treated as unparseable or given its own bucket: "no
/// value" isn't a number to place on the range. A single-point range
/// (every value identical, or just one distinct value) collapses to one
/// bucket, same as `nice_step`'s zero-range fallback naturally produces.
/// Buckets with no values landing in them are dropped, so a sparse or
/// clustered range doesn't show dead rows.
pub(super) fn numeric_buckets_for(
    values: &BTreeMap<String, usize>,
    target_bucket_count: usize,
) -> Option<Vec<NumericBucket>> {
    let mut parsed: Vec<(f64, &String, usize)> = Vec::new();
    for (value, count) in values {
        if value.is_empty() {
            continue;
        }
        let number: f64 = value
            .trim()
            .parse()
            .ok()
            .filter(|number: &f64| number.is_finite())?;
        parsed.push((number, value, *count));
    }
    if parsed.is_empty() {
        return None;
    }

    let min = parsed
        .iter()
        .map(|(n, ..)| *n)
        .fold(f64::INFINITY, f64::min);
    let max = parsed
        .iter()
        .map(|(n, ..)| *n)
        .fold(f64::NEG_INFINITY, f64::max);

    let range = max - min;
    if !range.is_finite() {
        return None;
    }

    let step = nice_step(range, target_bucket_count);
    let low_start = (min / step).floor() * step;
    let bucket_count = (((max - low_start) / step).ceil() as usize).max(1);

    let mut buckets: Vec<NumericBucket> = (0..bucket_count)
        .map(|i| NumericBucket {
            low: low_start + step * i as f64,
            high: low_start + step * (i + 1) as f64,
            count: 0,
            values: Vec::new(),
        })
        .collect();

    for (number, value, count) in parsed {
        let index = (((number - low_start) / step) as usize).min(bucket_count - 1);
        buckets[index].count += count;
        buckets[index].values.push(value.clone());
    }

    buckets.retain(|bucket| bucket.count > 0);
    Some(buckets)
}

/// The exact (not bucket-approximated) mean of a numeric property's
/// values, weighted by how many items hold each — for the "Stats"
/// panel's per-property summary. `None` if there's nothing to average
/// (every value empty, or the map itself empty). Tolerates the same
/// input `numeric_buckets_for` does (skips an empty value, bails on one
/// that isn't a plain finite number) rather than assuming its caller
/// already confirmed the property numeric, so it stays correct as a
/// standalone function instead of relying on that invariant silently
/// holding.
pub(super) fn numeric_average(values: &BTreeMap<String, usize>) -> Option<f64> {
    let mut sum = 0.0;
    let mut count = 0usize;
    for (value, item_count) in values {
        if value.is_empty() {
            continue;
        }
        let number: f64 = value.trim().parse().ok().filter(|n: &f64| n.is_finite())?;
        sum += number * *item_count as f64;
        count += item_count;
    }
    (count > 0).then_some(sum / count as f64)
}

/// Draft values for the "Add Item" form, persisted here (not a frame-
/// local variable) so text typed into it survives across frames until
/// submitted — every widget value must live somewhere between the
/// keystroke that changes it and the redraw that shows it.
pub(super) struct NewItemForm {
    pub(super) name: String,
    pub(super) tag: String,
    pub(super) x: f32,
    pub(super) y: f32,
    pub(super) z: f32,
}

impl Default for NewItemForm {
    fn default() -> Self {
        Self {
            name: String::new(),
            tag: String::new(),
            x: 0.0,
            y: 0.0,
            z: 0.0,
        }
    }
}

/// Draft key/value for adding one new property to the selected item —
/// same persistence rationale as [`NewItemForm`].
#[derive(Default)]
pub(super) struct NewPropertyForm {
    pub(super) key: String,
    pub(super) value: String,
}

/// Draft values for the "Items" panel's bulk-edit section (shown once
/// anything is multi-selected): a position offset applied to every
/// multi-selected item at once (`State::bulk_move_selected`, "Move"), a
/// tag every one of them gets reassigned to
/// (`State::bulk_set_tag`, "Set tag") — distinct from the
/// "Tags" panel's rename, which relabels *every* item currently
/// carrying some tag rather than reassigning a chosen subset —
/// or a property key/value every one of them gets set to
/// (`State::bulk_set_property`, "Set property"), the same distinction
/// applied to an arbitrary property instead of the built-in tag
/// field. Persisted here for the same reason every other draft in this
/// module is.
pub(super) struct BulkEditForm {
    pub(super) dx: f32,
    pub(super) dy: f32,
    pub(super) dz: f32,
    pub(super) tag: String,
    pub(super) property_key: String,
    pub(super) property_value: String,
    /// Why the last "Move" didn't move anything, if it didn't.
    pub(super) move_error: Option<&'static str>,
}

impl Default for BulkEditForm {
    fn default() -> Self {
        Self {
            dx: 0.0,
            dy: 0.0,
            dz: 0.0,
            tag: String::new(),
            property_key: String::new(),
            property_value: String::new(),
            move_error: None,
        }
    }
}

impl State {
    /// Builds the state for `items`, with the camera framed on them for a
    /// `viewport`-sized (logical pixels) view.
    pub fn new(
        items: &ItemMap,
        render_config: RenderConfig,
        window_title: &str,
        viewport: (f32, f32),
    ) -> Self {
        let saved_items_snapshot = render_config.save_path.is_some().then(|| items.clone());
        let explicit_blanks = blank_properties(items.iter()).collect();
        let mut items: Vec<Item> = items.iter().cloned().collect();
        backfill_property_keys(&mut items);
        let load_report = render_config.load_report;
        let configured_labels = (
            render_config.axis_labels.clone(),
            render_config.region_labels.clone(),
        );
        let camera = frame_camera(viewport, &items);
        let compass_reach = compass_reach_for(&items);

        let mut state = Self {
            camera,
            viewport,
            compass_reach,
            dark_clear_color: render_config.clear_color,
            sample_count: render_config.antialiasing.sample_count(),
            geometry: SceneGeometry::default(),
            derived: Derived::default(),
            next_item_ordinal: items.len() as u64,
            items,
            filter: RegionFilter::default(),
            hidden_tags: HashSet::new(),
            search_query: String::new(),
            custom_colors: HashMap::new(),
            hidden_property_values: HashMap::new(),
            property_value_colors: HashMap::new(),
            color_by_property: None,
            size_by_property: None,
            group_by_property: None,
            property_value_drafts: HashMap::new(),
            property_key_drafts: HashMap::new(),
            hidden_numeric_buckets: HashMap::new(),
            numeric_bucket_counts: HashMap::new(),
            gradient_styles: HashMap::new(),
            show_item_labels: true,
            show_compass: true,
            show_connections: true,
            cube_scale: 1.0,
            show_help: false,
            dark_mode: true,
            tag_name_drafts: HashMap::new(),
            selected_id: None,
            compare_id: None,
            hovered_id: None,
            cached_size_by_scales: None,
            free_fly_hud: None,
            saved_items_snapshot,
            saving_items: None,
            source_export: None,
            explicit_blanks,
            lossy_source: !load_report.is_empty(),
            prompt: (!load_report.is_empty()).then_some(Prompt::LoadIssues),
            load_report,
            pending_close: None,
            discarded: false,
            window_base_title: window_title.to_owned(),
            multi_selected: HashSet::new(),
            multi_select_anchor: None,
            box_select_drag: None,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            view_edit: ViewEdit::None,
            dropped_settings: Vec::new(),
            unsaved_view_changes: Vec::new(),
            view_changes_in_save: 0,
            history_jumped: false,
            field_edit: None,
            axis_labels: render_config.axis_labels,
            region_labels: render_config.region_labels,
            configured_labels,
            view_store: render_config.view_settings_path.map(ViewStore::open),
            show_axis_labels_panel: false,
            editing_selected: false,
            new_item_form: NewItemForm::default(),
            new_property_form: NewPropertyForm::default(),
            bulk_edit_form: BulkEditForm::default(),
            settings: SettingsForm::default(),
            generation_status: GenerationStatus::Idle,
            generation_skipped: 0,
            generation_request: None,
            generation_replaces: false,
            suggest_property_key: String::new(),
            suggestion_status: GenerationStatus::Idle,
            suggestion_request: None,
            next_request_id: 0,
            save_path: render_config.save_path,
            save_status: SaveStatus::Idle,
            export_path_draft: String::new(),
            export_status: SaveStatus::Idle,
            import_path_draft: String::new(),
            import_status: SaveStatus::Idle,
            import_report: LoadReport::default(),
            screenshot_path_draft: String::new(),
            screenshot_status: SaveStatus::Idle,
            writing_screenshot: false,
            files_available: cfg!(not(target_arch = "wasm32")),
            bookmarks: Vec::new(),
            bookmark_name_draft: String::new(),
            filter_presets: Vec::new(),
            filter_preset_name_draft: String::new(),
            camera_transition: None,
        };
        state.apply_view_settings();
        state.refresh();
        let settings = state.view_settings();
        if let Some(store) = &mut state.view_store {
            store.set_baseline(settings);
        }
        state
    }

    /// Puts what was remembered from earlier sessions into effect.
    fn apply_view_settings(&mut self) {
        let Some(store) = &self.view_store else {
            return;
        };
        let settings = store.settings().clone();
        self.bookmarks = settings.bookmarks;
        self.filter_presets = settings.filter_presets;
        self.custom_colors = settings.tag_colors;
        self.property_value_colors = settings.property_value_colors;
        self.gradient_styles = settings.gradient_styles;
        if let Some(labels) = settings.axis_labels {
            self.axis_labels = labels;
        }
        if let Some(labels) = settings.region_labels {
            self.region_labels = labels;
        }
    }

    /// Everything to remember for the next session, as it is now.
    fn view_settings(&self) -> ViewSettings {
        let (axis_labels, region_labels) = &self.configured_labels;
        ViewSettings {
            bookmarks: self.bookmarks.clone(),
            filter_presets: self.filter_presets.clone(),
            tag_colors: self.custom_colors.clone(),
            property_value_colors: self
                .property_value_colors
                .iter()
                .filter(|(_, colors)| !colors.is_empty())
                .map(|(key, colors)| (key.clone(), colors.clone()))
                .collect(),
            gradient_styles: self.gradient_styles.clone(),
            axis_labels: (self.axis_labels != *axis_labels).then(|| self.axis_labels.clone()),
            region_labels: (self.region_labels != *region_labels)
                .then(|| self.region_labels.clone()),
        }
    }

    /// Notes any change to what is remembered between sessions.
    pub(super) fn track_view_settings(&mut self) {
        if self.view_store.is_some() {
            let settings = self.view_settings();
            if let Some(store) = &mut self.view_store {
                store.update(settings);
            }
        }
    }

    pub(super) fn save_view_settings(&mut self) {
        if let Some(store) = &mut self.view_store {
            store.save();
        }
    }

    /// Tracks a new viewport size (logical pixels), keeping the camera's
    /// aspect ratio in step. Ignored while minimized (`0x0`).
    pub(super) fn set_viewport(&mut self, width: f32, height: f32) {
        if width <= 0.0 || height <= 0.0 || (width, height) == self.viewport {
            return;
        }
        self.viewport = (width, height);
        self.camera.resize(AspectRatio::new(width, height));
    }

    /// A fresh, independent snapshot of the current items as an
    /// [`ItemMap`], without the blank properties that only
    /// `backfill_property_keys` added.
    pub fn item_map(&self) -> ItemMap {
        self.without_backfill(self.items.iter())
    }

    fn without_backfill<'a>(&self, items: impl Iterator<Item = &'a Item>) -> ItemMap {
        items
            .cloned()
            .map(|mut item| {
                let id = item.id().clone();
                item.properties_mut().retain(|key, value| {
                    !value.is_empty() || self.explicit_blanks.contains(&(id.clone(), key.clone()))
                });
                item
            })
            .collect()
    }

    /// What [`crate::renderer::run`] returns: the current items, or the
    /// last saved ones if the user chose to discard the changes since.
    pub(super) fn exit_items(&self) -> ItemMap {
        match &self.saved_items_snapshot {
            Some(saved) if self.discarded => saved.clone(),
            _ => self.item_map(),
        }
    }

    fn has_unsaved_changes(&self) -> bool {
        self.saved_items_snapshot
            .as_ref()
            .is_some_and(|saved| *saved != self.item_map())
    }

    /// Handles a request to close window `id`: returns it if it can close
    /// now. Otherwise the close waits for a running save, export or
    /// screenshot (see [`State::resume_close`]), or for the user to answer a
    /// prompt.
    pub(super) fn request_close(&mut self, id: window::Id) -> Option<window::Id> {
        if matches!(self.save_status, SaveStatus::InProgress)
            || matches!(self.export_status, SaveStatus::InProgress)
            || self.writing_screenshot
        {
            self.pending_close = Some(id);
            return None;
        }
        if !self.discarded && self.has_unsaved_changes() {
            self.prompt = Some(Prompt::UnsavedChanges(id));
            return None;
        }
        Some(id)
    }

    /// Retries a close that was waiting for a save, export or screenshot.
    pub(super) fn resume_close(&mut self) -> Option<window::Id> {
        let id = self.pending_close.take()?;
        self.request_close(id)
    }

    /// The prompt's "go ahead" button.
    pub(super) fn confirm_prompt(&mut self) -> Task<Message> {
        match self.prompt.take() {
            Some(Prompt::LossySave) => self.start_save(),
            Some(Prompt::UnsavedChanges(id)) => {
                self.pending_close = Some(id);
                self.start_save()
            }
            Some(Prompt::OverwriteExport { path, is_source }) => self.start_export(path, is_source),
            Some(Prompt::OverwriteScreenshot { path, screenshot }) => {
                self.write_screenshot(path, screenshot)
            }
            Some(Prompt::LoadIssues) | None => Task::none(),
        }
    }

    /// The unsaved-changes prompt's "Discard": the window to close, if it
    /// doesn't have to wait for a screenshot.
    pub(super) fn discard_changes(&mut self) -> Option<window::Id> {
        match self.prompt.take() {
            Some(Prompt::UnsavedChanges(id)) => {
                self.discarded = true;
                self.request_close(id)
            }
            _ => None,
        }
    }

    fn forget_saved_view_changes(&mut self) {
        let saved = std::mem::take(&mut self.view_changes_in_save);
        self.unsaved_view_changes.drain(..saved);
    }

    fn note_view_change(&mut self, change: ViewChange) {
        let changed_something = !matches!(change.edit, ViewEdit::None)
            || !change.dropped.is_empty()
            || !change.restored.is_empty();
        if self.saved_items_snapshot.is_some() && changed_something {
            self.unsaved_view_changes.push(change);
        }
    }

    /// If the user chose to discard the unsaved edits, gives the names in
    /// the saved items their view settings back. Settings that were changed
    /// on their own stay as they are.
    pub(super) fn discard_view_changes(&mut self) {
        if !self.discarded {
            return;
        }
        while let Some(change) = self.unsaved_view_changes.pop() {
            for key in change.restored {
                let removed =
                    matches!(&change.edit, ViewEdit::RemoveKey(removed) if *removed == key);
                self.take_key_settings(&key, removed);
            }
            if change.undone {
                self.redo_view_edit(change.edit);
            } else {
                self.undo_view_edit(change.edit);
            }
            for settings in change.dropped {
                self.restore_key_settings(settings);
            }
        }
        self.track_view_settings();
    }

    /// Whether saving would replace a file that didn't load as written.
    pub(super) fn is_source_lossy(&self) -> bool {
        self.lossy_source
    }

    /// The window title: the configured base title, with a trailing "•"
    /// while there are unsaved changes to a configured save path.
    pub(super) fn title(&self) -> String {
        if self.save_path.is_some() && self.derived.is_dirty {
            format!("{} •", self.window_base_title)
        } else {
            self.window_base_title.clone()
        }
    }

    fn next_request_id(&mut self) -> u64 {
        self.next_request_id += 1;
        self.next_request_id
    }

    /// Writes the current items back to `save_path` in the background
    /// (CSV if it ends in `.csv`, otherwise JSON) — "Save"/`Ctrl+S`. A
    /// no-op without a configured save path or while a save is running.
    /// Asks first if the file didn't load as written.
    pub(super) fn save_to_disk(&mut self) -> Task<Message> {
        if self.save_path.is_some()
            && self.lossy_source
            && !matches!(self.save_status, SaveStatus::InProgress)
        {
            self.prompt = Some(Prompt::LossySave);
            return Task::none();
        }
        self.start_save()
    }

    fn start_save(&mut self) -> Task<Message> {
        let Some(path) = self.save_path.clone() else {
            return Task::none();
        };
        if !self.files_available {
            self.save_status = SaveStatus::Error(NO_FILES_MESSAGE.to_owned());
            return Task::none();
        }
        if matches!(self.save_status, SaveStatus::InProgress) {
            return Task::none();
        }
        if self.source_export.is_some() {
            self.save_status =
                SaveStatus::Error("an export to this file is still running".to_owned());
            return Task::none();
        }

        self.end_field_edit();
        let map = self.item_map();
        self.saving_items = Some(map.clone());
        self.view_changes_in_save = self.unsaved_view_changes.len();
        log::debug!("saving {} items to {}", map.len(), path.display());
        self.save_status = SaveStatus::InProgress;
        Task::perform(
            run_blocking(move || {
                if is_csv_path(&path) {
                    map.save_to_csv_file(&path)
                } else {
                    map.save_to_file(&path)
                }
                .map(|()| map.len())
                .map_err(|err| err.to_string())
            }),
            |result| {
                Message::SaveFinished(
                    result.unwrap_or_else(|| Err("save thread ended unexpectedly".to_owned())),
                )
            },
        )
    }

    pub(super) fn finish_save(&mut self, result: Result<usize, String>) {
        match result {
            Ok(count) => {
                log::debug!("saved {count} items");
                self.save_status = SaveStatus::Success(count);
                self.saved_items_snapshot = self.saving_items.take();
                self.forget_saved_view_changes();
                self.lossy_source = false;
            }
            Err(err) => {
                log::warn!("save failed: {err}");
                self.saving_items = None;
                self.save_status = SaveStatus::Error(err);
            }
        }
    }

    /// Writes only the currently-visible items to `export_path_draft` in
    /// the background — "Export visible items...". Asks first if that
    /// would replace an existing file.
    pub(super) fn export_visible(&mut self) -> Task<Message> {
        if !self.files_available {
            self.export_status = SaveStatus::Error(NO_FILES_MESSAGE.to_owned());
            return Task::none();
        }
        let path = self.export_path_draft.trim().to_owned();
        if path.is_empty() {
            self.export_status = SaveStatus::Error("enter a file path first".to_owned());
            return Task::none();
        }
        if matches!(self.export_status, SaveStatus::InProgress) {
            return Task::none();
        }

        let path = PathBuf::from(path);
        // An error here means "can't tell", so ask in that case too.
        if path.try_exists().unwrap_or(true) {
            let is_source = self
                .save_path
                .as_deref()
                .is_some_and(|source| is_same_file(source, &path));
            self.prompt = Some(Prompt::OverwriteExport { path, is_source });
            return Task::none();
        }
        self.start_export(path, false)
    }

    fn start_export(&mut self, path: PathBuf, is_source: bool) -> Task<Message> {
        if is_source && matches!(self.save_status, SaveStatus::InProgress) {
            self.export_status =
                SaveStatus::Error("a save to this file is still running".to_owned());
            return Task::none();
        }

        let visible = self.without_backfill(self.items.iter().filter(|item| self.is_visible(item)));
        self.source_export = is_source.then(|| visible.clone());
        if is_source {
            self.view_changes_in_save = self.unsaved_view_changes.len();
        }

        log::debug!(
            "exporting {} visible items to {}",
            visible.len(),
            path.display()
        );
        self.export_status = SaveStatus::InProgress;
        Task::perform(
            run_blocking(move || {
                if is_csv_path(&path) {
                    visible.save_to_csv_file(&path)
                } else {
                    visible.save_to_file(&path)
                }
                .map(|()| visible.len())
                .map_err(|err| err.to_string())
            }),
            |result| {
                Message::ExportFinished(
                    result.unwrap_or_else(|| Err("export thread ended unexpectedly".to_owned())),
                )
            },
        )
    }

    pub(super) fn finish_export(&mut self, result: Result<usize, String>) {
        // The source now holds just the exported items, so everything
        // else counts as unsaved.
        if let Some(exported) = self.source_export.take()
            && result.is_ok()
        {
            self.saved_items_snapshot = Some(exported);
            self.forget_saved_view_changes();
            self.lossy_source = false;
        }
        self.export_status = match result {
            Ok(count) => {
                log::debug!("exported {count} items");
                SaveStatus::Success(count)
            }
            Err(err) => {
                log::warn!("export failed: {err}");
                SaveStatus::Error(err)
            }
        };
    }

    /// Loads `import_path_draft` in the background — "Import from...".
    /// Only the load runs off-thread; [`State::finish_import`] merges the
    /// result by id, as one undoable edit. Nothing is imported if that would
    /// make more items than a file can hold.
    pub(super) fn import_from(&mut self) -> Task<Message> {
        if !self.files_available {
            self.import_status = SaveStatus::Error(NO_FILES_MESSAGE.to_owned());
            return Task::none();
        }
        let path = self.import_path_draft.trim().to_owned();
        if path.is_empty() {
            self.import_status = SaveStatus::Error("enter a file path first".to_owned());
            return Task::none();
        }
        if matches!(self.import_status, SaveStatus::InProgress) {
            return Task::none();
        }

        log::debug!("importing from {path}");
        self.import_status = SaveStatus::InProgress;
        Task::perform(
            run_blocking(move || {
                if is_csv_path(Path::new(&path)) {
                    ItemMap::load_from_csv_file_with_report(&path)
                } else {
                    ItemMap::load_from_file_with_report(&path)
                }
                .map_err(|err| err.to_string())
            }),
            |result| {
                Message::ImportFinished(
                    result.unwrap_or_else(|| Err("import thread ended unexpectedly".to_owned())),
                )
            },
        )
    }

    pub(super) fn finish_import(&mut self, result: Result<(ItemMap, LoadReport), String>) {
        self.import_report = LoadReport::default();
        match result {
            Ok((loaded, report)) => {
                let count = loaded.len();
                let existing: HashSet<&ItemId> = self.items.iter().map(Item::id).collect();
                let added = loaded
                    .iter()
                    .filter(|item| !existing.contains(item.id()))
                    .count();
                let total = self.items.len() + added;
                if added > 0 && total > MAX_ITEMS {
                    self.import_status = SaveStatus::Error(format!(
                        "nothing imported: that would make {total} items, the limit is {MAX_ITEMS}"
                    ));
                    return;
                }
                self.import_report = report;
                self.explicit_blanks.extend(blank_properties(loaded.iter()));
                merge_items(&mut self.items, &loaded);
                log::debug!("imported {count} items");
                self.import_status = SaveStatus::Success(count);
            }
            Err(err) => {
                log::warn!("import failed: {err}");
                self.import_status = SaveStatus::Error(err);
            }
        }
    }

    /// Asks Ollama for a whole new graph in the background — "Generate 3D
    /// Graph".
    pub(super) fn start_generation(&mut self) -> Task<Message> {
        if self.generation_request.is_some() {
            return Task::none();
        }
        let host = self.settings.ollama_host.trim().to_owned();
        let model = self.settings.ollama_model.trim().to_owned();
        let prompt = self.settings.graph_prompt.text().trim().to_owned();

        log::debug!("starting generation: host={host:?} model={model:?}");
        let id = self.next_request_id();
        self.generation_request = Some(id);
        self.generation_replaces = self.settings.replace_existing;
        self.generation_status = GenerationStatus::InProgress;
        Task::perform(
            run_blocking(move || {
                ollama::generate_graph(&host, &model, &prompt).map_err(|err| err.to_string())
            }),
            move |result| {
                Message::GenerationFinished(
                    id,
                    result
                        .unwrap_or_else(|| Err("generation thread ended unexpectedly".to_owned())),
                )
            },
        )
    }

    pub(super) fn cancel_generation(&mut self) {
        log::debug!("generation cancelled");
        self.generation_request = None;
        self.generation_status = GenerationStatus::Idle;
    }

    /// Applies a finished generation, unless it was cancelled (or
    /// superseded) while running. Generated `links` name other items in
    /// the same batch; every item's id is assigned first so they can be
    /// resolved, and a name that matches nothing is dropped.
    pub(super) fn finish_generation(&mut self, id: u64, result: Result<GeneratedGraph, String>) {
        if self.generation_request != Some(id) {
            return;
        }
        self.generation_request = None;

        let GeneratedGraph {
            items: generated,
            skipped,
        } = match result {
            Ok(graph) => graph,
            Err(err) => {
                log::warn!("generation failed: {err}");
                self.generation_status = GenerationStatus::Error(err);
                return;
            }
        };

        let count = generated.len();
        if self.generation_replaces {
            self.items.clear();
            self.selected_id = None;
            self.compare_id = None;
            self.clear_multi_selection();
        }

        let assigned: Vec<(ItemId, GeneratedItem)> = generated
            .into_iter()
            .map(|generated_item| {
                let id = ItemId::from(fresh_item_id(
                    &self.items,
                    &mut self.next_item_ordinal,
                    "generated",
                ));
                (id, generated_item)
            })
            .collect();
        let id_by_name: HashMap<&str, &ItemId> = assigned
            .iter()
            .map(|(id, generated_item)| (generated_item.name.as_str(), id))
            .collect();

        let mut new_items = Vec::with_capacity(assigned.len());
        for (id, generated_item) in &assigned {
            let mut item = generated_item.properties.iter().fold(
                Item::new(
                    id.clone(),
                    generated_item.name.clone(),
                    generated_item.tag.clone(),
                    generated_item.position,
                ),
                |item, (key, value)| item.with_property(key.clone(), value.clone()),
            );
            for link_name in &generated_item.links {
                if let Some(&target_id) = id_by_name.get(link_name.as_str())
                    && target_id != id
                {
                    item.links_mut().push(target_id.clone());
                }
            }
            new_items.push(item);
        }
        self.items.extend(new_items);

        log::debug!("generation finished: {count} items, {skipped} skipped");
        self.generation_skipped = skipped;
        self.generation_status = GenerationStatus::Success(count);
    }

    /// Asks Ollama to fill in `suggest_property_key` on every item missing
    /// it, in the background — "Suggest values".
    pub(super) fn start_suggestion(&mut self) -> Task<Message> {
        if self.suggestion_request.is_some() {
            return Task::none();
        }
        let key = self.suggest_property_key.trim().to_owned();
        let host = self.settings.ollama_host.trim().to_owned();
        let model = self.settings.ollama_model.trim().to_owned();
        let contexts: Vec<ollama::ItemContext> = self
            .items
            .iter()
            .filter(|item| {
                item.properties()
                    .get(&key)
                    .is_none_or(|value| value.is_empty())
            })
            .map(|item| ollama::ItemContext {
                name: item.name().to_owned(),
                tag: item.tag().to_owned(),
                properties: item.properties().clone(),
            })
            .collect();

        if contexts.is_empty() {
            self.suggestion_status =
                GenerationStatus::Error(format!("every item already has {key:?} set"));
            return Task::none();
        }

        log::debug!(
            "starting property suggestion: key={key:?} host={host:?} model={model:?} items={}",
            contexts.len()
        );
        let id = self.next_request_id();
        self.suggestion_request = Some(id);
        self.suggestion_status = GenerationStatus::InProgress;
        Task::perform(
            run_blocking(move || {
                ollama::suggest_property(&host, &model, &key, &contexts)
                    .map(|suggestions| (key, suggestions))
                    .map_err(|err| err.to_string())
            }),
            move |result| {
                Message::SuggestionFinished(
                    id,
                    result
                        .unwrap_or_else(|| Err("suggestion thread ended unexpectedly".to_owned())),
                )
            },
        )
    }

    pub(super) fn cancel_suggestion(&mut self) {
        log::debug!("property suggestion cancelled");
        self.suggestion_request = None;
        self.suggestion_status = GenerationStatus::Idle;
    }

    /// Applies a finished suggestion to every item *still* missing the
    /// key — one filled in by hand while the request ran is left alone.
    pub(super) fn finish_suggestion(
        &mut self,
        id: u64,
        result: Result<(String, Vec<ollama::PropertySuggestion>), String>,
    ) {
        if self.suggestion_request != Some(id) {
            return;
        }
        self.suggestion_request = None;

        let (key, suggestions) = match result {
            Ok(result) => result,
            Err(err) => {
                log::warn!("property suggestion failed: {err}");
                self.suggestion_status = GenerationStatus::Error(err);
                return;
            }
        };

        let requested = suggestions.len();
        let mut applied = 0usize;
        for suggestion in &suggestions {
            for item in &mut self.items {
                if item.name() == suggestion.item_name
                    && item
                        .properties()
                        .get(&key)
                        .is_none_or(|value| value.is_empty())
                {
                    item.properties_mut()
                        .insert(key.clone(), suggestion.value.clone());
                    applied += 1;
                }
            }
        }
        log::debug!("property suggestion finished: applied {applied} of {requested} for {key:?}");
        self.suggestion_status = GenerationStatus::Success(applied);
    }

    /// Captures the window (panels included, as on screen) for "Save
    /// Screenshot"; [`State::save_screenshot`] writes it once it arrives.
    pub(super) fn request_screenshot(&mut self) -> Task<Message> {
        if !self.files_available {
            self.screenshot_status = SaveStatus::Error(NO_FILES_MESSAGE.to_owned());
            return Task::none();
        }
        if self.screenshot_path_draft.trim().is_empty() {
            self.screenshot_status = SaveStatus::Error("enter a file path first".to_owned());
            return Task::none();
        }
        if matches!(self.screenshot_status, SaveStatus::InProgress) {
            return Task::none();
        }
        self.screenshot_status = SaveStatus::InProgress;
        window::latest()
            .and_then(window::screenshot)
            .map(Message::ScreenshotCaptured)
    }

    /// Saves `screenshot` to `screenshot_path_draft`. Asks first if that
    /// would replace an existing file.
    pub(super) fn save_screenshot(&mut self, screenshot: window::Screenshot) -> Task<Message> {
        let path = PathBuf::from(self.screenshot_path_draft.trim());
        // An error here means "can't tell", so ask in that case too.
        if path.try_exists().unwrap_or(true) {
            if self.prompt.is_some() {
                // Something else, such as closing the window, asked meanwhile.
                self.screenshot_status =
                    SaveStatus::Error("not saved: the file already exists".to_owned());
            } else {
                self.screenshot_status = SaveStatus::Idle;
                self.prompt = Some(Prompt::OverwriteScreenshot { path, screenshot });
            }
            return Task::none();
        }
        self.write_screenshot(path, screenshot)
    }

    /// Encodes `screenshot` as a PNG at `path`, in the background.
    #[cfg(not(target_arch = "wasm32"))]
    fn write_screenshot(&mut self, path: PathBuf, screenshot: window::Screenshot) -> Task<Message> {
        self.screenshot_status = SaveStatus::InProgress;
        self.writing_screenshot = true;
        Task::perform(
            run_blocking(move || write_png(&path, &screenshot)),
            |result| {
                Message::ScreenshotSaved(
                    result
                        .unwrap_or_else(|| Err("screenshot thread ended unexpectedly".to_owned())),
                )
            },
        )
    }

    #[cfg(target_arch = "wasm32")]
    fn write_screenshot(
        &mut self,
        _path: PathBuf,
        _screenshot: window::Screenshot,
    ) -> Task<Message> {
        Task::done(Message::ScreenshotSaved(Err(
            "saving screenshots to disk is not available in the browser build".to_owned(),
        )))
    }

    pub(super) fn finish_screenshot(&mut self, result: Result<usize, String>) {
        self.writing_screenshot = false;
        self.screenshot_status = match result {
            Ok(bytes) => {
                log::debug!("saved screenshot ({bytes} bytes)");
                SaveStatus::Success(bytes)
            }
            Err(err) => {
                log::warn!("{err}");
                SaveStatus::Error(err)
            }
        };
    }

    /// Toggles the "Help" panel — the `H` key.
    pub fn toggle_help(&mut self) {
        self.show_help = !self.show_help;
    }

    /// Whether a smooth camera transition is still in progress — the app
    /// keeps subscribing to animation frames while this is true.
    pub fn is_transitioning_camera(&self) -> bool {
        self.camera_transition.is_some()
    }

    /// Moves an in-progress camera transition forward to "now".
    pub(super) fn advance_camera_transition(&mut self) {
        if let Some(transition) = &self.camera_transition {
            let (position, target, finished) = transition.sample(transition.started_at.elapsed());
            self.camera.set_position(position);
            self.camera.set_target(target);
            if finished {
                self.camera_transition = None;
            }
        }
    }

    /// Whether `item` passes every filter — the set that's drawn,
    /// pickable, labeled, and listed.
    pub(super) fn is_visible(&self, item: &Item) -> bool {
        item_is_visible(
            item,
            self.filter,
            &self.hidden_tags,
            &self.hidden_property_values,
            &self.search_query,
        )
    }

    /// Starts a smooth camera move from wherever the camera currently is
    /// to `(end_position, end_target)` — the shared mechanism behind
    /// every discrete "jump the camera somewhere" action ([`State::
    /// goto_bookmark`], [`State::reset_camera`] and the region-filter-
    /// triggered reframe that reuses it, [`State::focus_on_selected`],
    /// and multi-select's "Focus"), so all of them read as the same kind
    /// of deliberate, eased move rather than some snapping instantly and
    /// others not. Reads the camera's *current* position/target as the
    /// start, not any earlier transition's, so calling this again before
    /// a previous move finishes smoothly redirects instead of restarting
    /// from scratch.
    fn start_camera_transition(&mut self, end_position: Vec3, end_target: Vec3) {
        self.camera_transition = Some(CameraTransition::new(
            self.camera.position(),
            self.camera.target(),
            end_position,
            end_target,
        ));
    }

    /// Rotates the camera around its current look-at target.
    pub fn orbit_camera(&mut self, delta_yaw_deg: f32, delta_pitch_deg: f32) {
        // Manual input always wins over an in-progress bookmark
        // transition — otherwise the next frame's interpolation step
        // would immediately overwrite whatever the user just did.
        self.camera_transition = None;
        self.camera.orbit(delta_yaw_deg, delta_pitch_deg);
    }

    /// Zooms the camera toward/away from its target.
    pub fn zoom_camera(&mut self, factor: f32) {
        self.camera_transition = None;
        self.camera.zoom(factor);
    }

    /// Rotates the free-fly view direction in place.
    pub fn look_camera(&mut self, delta_yaw_deg: f32, delta_pitch_deg: f32) {
        self.camera_transition = None;
        self.camera.look(delta_yaw_deg, delta_pitch_deg);
    }

    /// Pans the orbit camera parallel to the view plane, scaled to the
    /// current target distance so scene geometry tracks the cursor 1:1.
    pub fn pan_camera(&mut self, dx_px: f32, dy_px: f32) {
        self.camera_transition = None;
        let distance = (self.camera.position() - self.camera.target())
            .length()
            .max(0.5);
        let viewport_height = self.viewport.1.max(1.0);
        let half_fov = (self.camera.fovy_deg() * 0.5).to_radians();
        let world_per_px = (2.0 * distance * half_fov.tan()) / viewport_height;
        self.camera.pan(-dx_px * world_per_px, dy_px * world_per_px);
    }

    /// Updates the Free-Fly mode HUD badge speed (`None` when in Orbit mode).
    pub fn set_free_fly_hud(&mut self, fly_speed: Option<f32>) {
        self.free_fly_hud = fly_speed;
    }

    /// Updates which visible item is under viewport-space `cursor`.
    pub fn update_hover(&mut self, cursor: Option<(f32, f32)>) {
        let hovered = cursor
            .and_then(|(x, y)| self.pick_item_at(x, y))
            .map(|item| item.id().clone());
        if hovered != self.hovered_id {
            self.hovered_id = hovered;
            self.rebuild_highlight();
        }
    }

    /// Clears selection/multi-selection, or closes Help if nothing is selected.
    pub fn handle_escape(&mut self) {
        if self.selected_id.is_some()
            || self.compare_id.is_some()
            || !self.multi_selected.is_empty()
        {
            self.selected_id = None;
            self.compare_id = None;
            self.clear_multi_selection();
        } else if self.show_help {
            self.show_help = false;
        }
    }

    /// Moves the free-fly eye along its current facing.
    pub fn fly_camera(&mut self, forward: f32, right: f32, up: f32) {
        self.camera_transition = None;
        self.camera.fly(forward, right, up);
    }

    /// Saves the current camera position/target as a new bookmark named
    /// `name` (falling back to `"View {n}"` if blank) — the "Save
    /// current view" button. A no-op past `MAX_BOOKMARKS`, rather than
    /// evicting an older one, so a bookmark is never silently lost
    /// without the user explicitly removing it first.
    pub fn save_bookmark(&mut self, name: &str) {
        if self.bookmarks.len() >= MAX_BOOKMARKS {
            log::debug!("save_bookmark: already at the {MAX_BOOKMARKS}-bookmark cap");
            return;
        }

        let name = name.trim();
        let name = if name.is_empty() {
            format!("View {}", self.bookmarks.len() + 1)
        } else {
            name.to_owned()
        };

        log::debug!("saved bookmark {name:?}");
        self.bookmarks.push(CameraBookmark {
            name,
            position: self.camera.position(),
            target: self.camera.target(),
        });
    }

    /// Starts a smooth `CAMERA_TRANSITION_DURATION`-long camera move to
    /// bookmark `index`, if present — clicking "Go" in the panel, or
    /// (bound in `app.rs`) pressing its number key. A no-op (not a
    /// panic) out of range, since a number-key press doesn't know in
    /// advance whether that slot is occupied. Starts from the camera's
    /// *current* position/target, not its pre-transition one — jumping
    /// to a new bookmark before a previous move finishes smoothly
    /// redirects from wherever the camera actually is, rather than
    /// snapping back first.
    pub fn goto_bookmark(&mut self, index: usize) {
        let Some(bookmark) = self.bookmarks.get(index) else {
            return;
        };
        log::debug!("jumping to bookmark {:?}", bookmark.name);
        self.start_camera_transition(bookmark.position, bookmark.target);
    }

    /// Removes bookmark `index`, if present — the "x" next to it in the
    /// panel.
    pub fn remove_bookmark(&mut self, index: usize) {
        if index < self.bookmarks.len() {
            log::debug!("removed bookmark {:?}", self.bookmarks[index].name);
            self.bookmarks.remove(index);
        }
    }

    /// Saves every current filter (see `FilterPreset`) as a new preset
    /// named `name` (falling back to `"Preset {n}"` if blank) — the
    /// "Search" panel's "Save current filters" button. A no-op past
    /// `MAX_FILTER_PRESETS`, same rationale as [`State::save_bookmark`].
    /// Not itself an undoable edit — like the filters it captures, a
    /// preset is view state, not item data.
    pub fn save_filter_preset(&mut self, name: &str) {
        if self.filter_presets.len() >= MAX_FILTER_PRESETS {
            log::debug!("save_filter_preset: already at the {MAX_FILTER_PRESETS}-preset cap");
            return;
        }

        let name = name.trim();
        let name = if name.is_empty() {
            format!("Preset {}", self.filter_presets.len() + 1)
        } else {
            name.to_owned()
        };

        log::debug!("saved filter preset {name:?}");
        self.filter_presets.push(FilterPreset {
            name,
            filter: self.filter,
            hidden_tags: self.hidden_tags.clone(),
            hidden_property_values: self.hidden_property_values.clone(),
            hidden_numeric_buckets: self.hidden_numeric_buckets.clone(),
            numeric_bucket_counts: self.numeric_bucket_counts.clone(),
            search_query: self.search_query.clone(),
            color_by_property: self.color_by_property.clone(),
            size_by_property: self.size_by_property.clone(),
            group_by_property: self.group_by_property.clone(),
        });
    }

    /// Restores every filter captured in preset `index`, if present — the
    /// "Apply" button next to it in the "Search" panel. A no-op (not a
    /// panic) out of range. Composes with the same region-filter reframe
    /// `State::refresh` already does for a manual filter change (see
    /// `filter_hides_something_new`), since this just assigns `self.filter`
    /// like any other path there — applying a preset that hides something
    /// currently visible reframes the same way toggling it by hand would.
    pub fn apply_filter_preset(&mut self, index: usize) {
        let Some(preset) = self.filter_presets.get(index) else {
            return;
        };
        log::debug!("applying filter preset {:?}", preset.name);
        self.filter = preset.filter;
        self.hidden_tags = preset.hidden_tags.clone();
        self.hidden_property_values = preset.hidden_property_values.clone();
        self.hidden_numeric_buckets = preset.hidden_numeric_buckets.clone();
        self.numeric_bucket_counts = preset.numeric_bucket_counts.clone();
        self.search_query = preset.search_query.clone();
        self.color_by_property = preset.color_by_property.clone();
        self.size_by_property = preset.size_by_property.clone();
        self.group_by_property = preset.group_by_property.clone();
    }

    /// Removes filter preset `index`, if present — the "x" next to it in
    /// the panel.
    pub fn remove_filter_preset(&mut self, index: usize) {
        if index < self.filter_presets.len() {
            log::debug!(
                "removed filter preset {:?}",
                self.filter_presets[index].name
            );
            self.filter_presets.remove(index);
        }
    }

    /// Smoothly reframes the camera on the currently-visible items (those
    /// passing the region filter and tag visibility toggles), at
    /// the current viewport aspect ratio — the `R` key, and also called
    /// automatically whenever the region filter changes (see `render`),
    /// so hiding/isolating a region eases the camera onto it rather than
    /// leaving the same wide view or snapping instantly. Falls back to
    /// framing every item if the filter currently hides everything, so
    /// it's never a no-op dead end.
    pub fn reset_camera(&mut self) {
        // Collected into an owned `Vec` first: the iterator would
        // otherwise borrow `self.items`/`self.filter` for as long as
        // `frame_camera_on` needs `&mut self`, which the borrow checker
        // won't allow at the same time.
        let visible: Vec<_> = self
            .items
            .iter()
            .filter(|item| {
                item_is_visible(
                    item,
                    self.filter,
                    &self.hidden_tags,
                    &self.hidden_property_values,
                    &self.search_query,
                )
            })
            .map(Item::position)
            .collect();

        if self.frame_camera_on(visible.into_iter()).is_none() {
            let all: Vec<_> = self.items.iter().map(Item::position).collect();
            self.frame_camera_on(all.into_iter());
        }
    }

    /// Smoothly reframes the camera on `positions`' bounding box; returns
    /// `None` (leaving the camera untouched) if `positions` is empty, so
    /// callers can fall back to a wider set instead of framing nothing.
    /// Only `position`/`target` are eased in; the near clip plane changes at
    /// once, which isn't visible, and the far one follows the whole scene
    /// anyway (see [`Camera::set_scene`]).
    fn frame_camera_on(&mut self, positions: impl Iterator<Item = Position>) -> Option<()> {
        let aspect = self.camera.aspect();
        let bbox = bounding_box_of(positions)?;
        let destination = Camera::framing(aspect, bbox);
        self.camera
            .set_clip_planes(destination.znear(), CameraConfig::default().zfar);
        self.start_camera_transition(destination.position(), destination.target());
        Some(())
    }

    /// The item nearest the camera along the ray through pixel `(x, y)`,
    /// restricted to items currently passing the region filter and
    /// tag visibility toggles — picking never selects something
    /// that isn't actually drawn. If the ray hits none, the item closest to
    /// the pixel, within [`PICK_DISTANCE_PX`].
    fn pick_item_at(&self, x: f32, y: f32) -> Option<&Item> {
        let viewport = self.viewport;
        let (origin, direction) = self.camera.screen_ray(x, y, viewport);

        let mut hit: Option<(f32, &Item)> = None;
        let mut near: Option<(f32, &Item)> = None;
        for item in self.items.iter().filter(|item| self.is_visible(item)) {
            let center = Vec3::from(item.position().as_array());
            let size_scale = self
                .cached_size_by_scales
                .as_ref()
                .and_then(|(key, scales)| item.properties().get(key).and_then(|v| scales.get(v)))
                .copied()
                .unwrap_or(1.0);
            let radius = PICK_RADIUS * self.cube_scale * size_scale;
            if let Some(t) = ray_sphere_hit(origin, direction, center, radius) {
                if hit.is_none_or(|(best, _)| t < best) {
                    hit = Some((t, item));
                }
            } else if hit.is_none()
                && let Some(point) = self.camera.project_to_screen(center, viewport)
            {
                let distance = (point.0 - x).hypot(point.1 - y);
                if distance <= PICK_DISTANCE_PX && near.is_none_or(|(best, _)| distance < best) {
                    near = Some((distance, item));
                }
            }
        }
        hit.or(near).map(|(_, item)| item)
    }

    /// Handles a click at `(x, y)`: `as_compare` picks the second
    /// (comparison) item, keeping the current primary selection; a plain
    /// click replaces the primary selection and always clears the
    /// comparison, so a stale compare item never survives a fresh pick.
    pub fn pick_and_select(&mut self, x: f32, y: f32, as_compare: bool) {
        let picked = self.pick_item_at(x, y).map(|item| item.id().clone());
        log::debug!("pick_and_select({x}, {y}, as_compare={as_compare}) -> {picked:?}");
        self.select_item(picked, as_compare);
    }

    /// The actual selection update shared by every way of picking an
    /// item — 3D click/Shift-click ([`State::pick_and_select`]), a row
    /// in the "Items" list panel, and `Tab`/`Shift+Tab` cycling
    /// ([`State::cycle_selection`]) — so all three apply exactly the
    /// same rules regardless of how `id` was arrived at.
    fn select_item(&mut self, id: Option<ItemId>, as_compare: bool) {
        if as_compare {
            self.compare_id = id.filter(|id| Some(id) != self.selected_id.as_ref());
        } else {
            self.selected_id = id;
            self.compare_id = None;
            // Otherwise a draft key/value typed for the previous
            // selection would silently get added to whatever item is
            // selected next.
            self.new_property_form = NewPropertyForm::default();
            // A fresh selection always starts read-only — only "Edit"
            // opens the editor, never picking the item itself.
            self.editing_selected = false;
        }
    }

    /// Clears both the primary selection and the comparison item — the
    /// "Clear selection" button, and (bound in `app.rs`) the `Escape`
    /// key.
    pub fn clear_selection(&mut self) {
        self.selected_id = None;
        self.compare_id = None;
    }

    /// Deletes the primary selection, if any — the "Delete item" button,
    /// and (bound in `app.rs`) the `Delete`/`Backspace` key. Recoverable
    /// via `Ctrl+Z`/"Undo" like any other edit (see `render`'s per-frame
    /// undo-history diff), so this doesn't need to stash the removed
    /// item itself. A no-op with nothing selected.
    pub fn delete_selected(&mut self) {
        let Some(id) = self.selected_id.take() else {
            if !self.multi_selected.is_empty() {
                self.delete_multi_selected();
            }
            return;
        };
        let Some(index) = self.items.iter().position(|item| item.id() == &id) else {
            return;
        };

        let removed = self.items.remove(index);
        if self.compare_id.as_ref() == Some(&id) {
            self.compare_id = None;
        }
        self.multi_selected.remove(&id);
        if self.multi_select_anchor.as_ref() == Some(&id) {
            self.multi_select_anchor = None;
        }
        log::debug!(
            "deleted item {:?}, {} remain",
            removed.id(),
            self.items.len()
        );
    }

    /// Toggles `id`'s membership in the multi-select set (Ctrl+click on
    /// an "Items" row) and remembers it as the range-select anchor for a
    /// following Ctrl+Shift+click.
    fn multi_select_toggle(&mut self, id: ItemId) {
        if !self.multi_selected.remove(&id) {
            self.multi_selected.insert(id.clone());
        }
        self.multi_select_anchor = Some(id);
    }

    /// Adds every item between the current anchor and `target` (see
    /// [`select_range`]) to the multi-select set — Ctrl+Shift+click on an
    /// "Items" row. `order` is this frame's "Items" list order (already
    /// sorted by name); falls back to just `target` if there's no anchor
    /// yet. Updates the anchor to `target` either way, so a further
    /// Ctrl+Shift+click extends from here rather than the original spot.
    fn multi_select_range(&mut self, target: ItemId, order: &[ItemId]) {
        let anchor = self
            .multi_select_anchor
            .clone()
            .unwrap_or_else(|| target.clone());

        for id in select_range(order, &anchor, &target) {
            self.multi_selected.insert(id);
        }
        self.multi_select_anchor = Some(target);
    }

    /// Adds every currently-visible item (passing the region/tag/
    /// search filters — same set as the "Items" list) to the multi-select
    /// set at once — `Ctrl+A`. Extends rather than replaces, same as
    /// every other way of building up `multi_selected`, so it composes
    /// with a Ctrl+click/Ctrl+drag already in progress instead of
    /// discarding it.
    fn select_all_visible(&mut self, visible: &[ItemId]) {
        self.multi_selected.extend(visible.iter().cloned());
    }

    /// Empties the multi-select set without deleting anything — "Clear"
    /// next to the bulk-delete button in "Items", for backing out of a
    /// bulk selection.
    fn clear_multi_selection(&mut self) {
        self.multi_selected.clear();
        self.multi_select_anchor = None;
    }

    /// Tightly frames the camera on every multi-selected item's bounding
    /// box at once — the "Focus" button next to "Delete N selected" in
    /// "Items". Unlike [`State::focus_on_selected`] (one item, keeps the
    /// current viewing angle, since a single small cube has an obviously
    /// "natural" close distance), an arbitrary multi-selection's extent
    /// doesn't have one — so this reframes with [`State::frame_camera_on`]
    /// instead, the same fixed-angle, size-proportional framing `R`/
    /// [`State::reset_camera`] uses for the whole visible set. A no-op
    /// with nothing multi-selected.
    fn focus_on_multi_selected(&mut self) {
        let positions: Vec<Position> = self
            .items
            .iter()
            .filter(|item| self.multi_selected.contains(item.id()))
            .map(Item::position)
            .collect();
        self.frame_camera_on(positions.into_iter());
    }

    /// Deletes every multi-selected item at once — "Delete N selected"
    /// in "Items". Also clears the primary/comparison selection if
    /// either pointed at one of the deleted items, so the Inspector
    /// doesn't keep showing something that no longer exists. A no-op
    /// with nothing multi-selected.
    fn delete_multi_selected(&mut self) {
        if self.multi_selected.is_empty() {
            return;
        }

        let ids = std::mem::take(&mut self.multi_selected);
        self.multi_select_anchor = None;
        self.items.retain(|item| !ids.contains(item.id()));

        if self.selected_id.as_ref().is_some_and(|id| ids.contains(id)) {
            self.selected_id = None;
        }
        if self.compare_id.as_ref().is_some_and(|id| ids.contains(id)) {
            self.compare_id = None;
        }

        log::debug!(
            "bulk-deleted {} items, {} remain",
            ids.len(),
            self.items.len()
        );
    }

    /// Translates every multi-selected item's position by `(dx, dy, dz)`
    /// at once — "Move" in the "Items" panel's bulk-edit section. A
    /// no-op with nothing multi-selected. Returns `false`, having moved
    /// nothing, if that would take an item out of the range of an `f32`.
    fn bulk_move_selected(&mut self, dx: f32, dy: f32, dz: f32) -> bool {
        let moved = |item: &Item| {
            let Position { x, y, z } = item.position();
            [x + dx, y + dy, z + dz]
        };
        let ids = &self.multi_selected;
        let mut selected = self.items.iter().filter(|item| ids.contains(item.id()));
        if !selected.all(|item| moved(item).iter().all(|value| value.is_finite())) {
            return false;
        }

        for item in &mut self.items {
            if ids.contains(item.id()) {
                let [x, y, z] = moved(item);
                *item.position_mut() = Position::new(x, y, z);
            }
        }

        log::debug!("bulk-moved {} item(s) by ({dx}, {dy}, {dz})", ids.len());
        true
    }

    /// Reassigns every multi-selected item's tag to `tag` at
    /// once — "Set tag" in the "Items" panel's bulk-edit section.
    /// Unlike the "Tags" panel's rename (which relabels *every*
    /// item currently carrying some tag), this only touches the
    /// chosen subset — the two are complementary, not the same
    /// operation. A no-op with nothing multi-selected.
    fn bulk_set_tag(&mut self, tag: &str) {
        if self.multi_selected.is_empty() {
            return;
        }

        let ids = self.multi_selected.clone();
        for item in &mut self.items {
            if ids.contains(item.id()) {
                *item.tag_mut() = tag.to_owned();
            }
        }

        log::debug!("bulk-set tag to {tag:?} on {} item(s)", ids.len());
    }

    /// Sets property `key` to `value` on every multi-selected item at
    /// once — "Set property" in the "Items" panel's bulk-edit section,
    /// the same idea as `bulk_set_tag` generalized to an arbitrary
    /// property key rather than just the built-in tag field. `key`
    /// need not already exist — properties are a schema shared by every
    /// item (see `backfill_property_keys`), so introducing one here
    /// backfills it onto every other item as an empty value the same way
    /// adding one through the Inspector does. A no-op with nothing
    /// multi-selected or a blank key.
    fn bulk_set_property(&mut self, key: &str, value: &str) {
        if self.multi_selected.is_empty() || key.is_empty() {
            return;
        }

        let ids = self.multi_selected.clone();
        if value.is_empty() && !self.derived.all_property_keys.contains(key) {
            self.explicit_blanks
                .extend(ids.iter().map(|id| (id.clone(), key.to_owned())));
        }
        for item in &mut self.items {
            if ids.contains(item.id()) {
                item.properties_mut()
                    .insert(key.to_owned(), value.to_owned());
            }
        }

        log::debug!(
            "bulk-set property {key:?} to {value:?} on {} item(s)",
            ids.len()
        );
    }

    /// Starts tracking a Ctrl+drag box-select rectangle at `(x, y)`
    /// (physical pixels) — a left-press with Ctrl held, in Orbit mode
    /// (bound in `app.rs`), instead of starting an orbit drag.
    pub fn start_box_select(&mut self, x: f32, y: f32) {
        self.box_select_drag = Some(((x, y), (x, y)));
    }

    /// Updates the in-progress box-select rectangle's far corner —
    /// every `CursorMoved` while dragging. A no-op if no drag is
    /// currently in progress.
    pub fn update_box_select(&mut self, x: f32, y: f32) {
        if let Some((start, _)) = self.box_select_drag {
            self.box_select_drag = Some((start, (x, y)));
        }
    }

    /// Cancels an in-progress box-select without selecting anything —
    /// window focus lost or the cursor left the window mid-drag.
    pub fn cancel_box_select(&mut self) {
        self.box_select_drag = None;
    }

    /// Finishes a box-select: every currently-visible item (passing the
    /// region/tag/search filters, same as picking and the "Items"
    /// list — see `geometry::item_is_visible`) whose position projects
    /// inside the drag rectangle is *added* to the multi-select set —
    /// like Ctrl+click, never replacing it, so dragging a second box
    /// extends the selection rather than starting over. A no-op if no
    /// drag was in progress, the rectangle is degenerate (a plain
    /// Ctrl+click with no real drag), or nothing visible falls inside it.
    pub fn finish_box_select(&mut self) {
        let Some((start, end)) = self.box_select_drag.take() else {
            return;
        };

        if (start.0 - end.0).hypot(start.1 - end.1) < 4.0 {
            return;
        }

        let min = (start.0.min(end.0), start.1.min(end.1));
        let max = (start.0.max(end.0), start.1.max(end.1));
        let viewport = self.viewport;

        let candidates = self
            .items
            .iter()
            .filter(|item| {
                item_is_visible(
                    item,
                    self.filter,
                    &self.hidden_tags,
                    &self.hidden_property_values,
                    &self.search_query,
                )
            })
            .map(|item| (item.id().clone(), Vec3::from(item.position().as_array())));

        let ids = items_in_screen_rect(
            |world| self.camera.project_to_screen(world, viewport),
            candidates,
            min,
            max,
        );

        let added = ids
            .into_iter()
            .filter(|id| self.multi_selected.insert(id.clone()))
            .count();
        log::debug!("box-select added {added} item(s) to the multi-selection");
    }

    /// Removes every item from the map at once — "Clear all items" in
    /// "Settings". No confirmation dialog: like every other edit, it's a
    /// plain `Ctrl+Z` away from undone, so one isn't needed.
    fn clear_all_items(&mut self) {
        log::debug!("cleared all {} items", self.items.len());
        self.items.clear();
        self.selected_id = None;
        self.compare_id = None;
        self.clear_multi_selection();
    }

    /// Steps the items back to how they were before the most recent
    /// change — `Ctrl+Z`, or the "Undo" button in "Settings". Covers
    /// every kind of edit (see [`State::delete_selected`]'s doc comment),
    /// not just deletion. A no-op with nothing to undo.
    pub fn undo(&mut self) {
        self.step_through_history(true);
    }

    /// One undo (`back`) or redo.
    fn step_through_history(&mut self, back: bool) {
        let stack = if back {
            &mut self.undo_stack
        } else {
            &mut self.redo_stack
        };
        let Some(next) = stack.last_mut() else {
            return;
        };
        let edit = std::mem::take(&mut next.edit);
        let keys = shared_property_keys(&next.items);

        let edit = if back {
            self.undo_view_edit(edit)
        } else {
            self.redo_view_edit(edit)
        };
        let dropped = self.drop_missing_keys(&shared_property_keys(&self.items), &keys, &edit);
        let current = Step {
            items: std::mem::take(&mut self.items),
            explicit_blanks: std::mem::take(&mut self.explicit_blanks),
            edit: edit.clone(),
            dropped: dropped.clone(),
        };
        let (from, to) = if back {
            (&mut self.undo_stack, &mut self.redo_stack)
        } else {
            (&mut self.redo_stack, &mut self.undo_stack)
        };
        if let Some(step) = step_history(from, to, current) {
            log::debug!(
                "{}: now {} items",
                if back { "undo" } else { "redo" },
                step.items.len()
            );
            self.items = step.items;
            self.explicit_blanks = step.explicit_blanks;
            self.note_view_change(ViewChange {
                edit,
                undone: back,
                dropped,
                restored: step.dropped.iter().map(|s| s.key.clone()).collect(),
            });
            for settings in step.dropped {
                self.restore_key_settings(settings);
            }
            self.history_jumped = true;
        }
    }

    fn rename_tag_settings(&mut self, old: String, new: String) -> ViewEdit {
        ViewEdit::RenameTag {
            hidden: move_setting(&mut self.hidden_tags, &old, &new),
            color: move_setting(&mut self.custom_colors, &old, &new),
            old,
            new,
        }
    }

    fn rename_value_settings(&mut self, key: String, old: String, new: String) -> ViewEdit {
        let hidden = self.hidden_property_values.entry(key.clone()).or_default();
        let colors = self.property_value_colors.entry(key.clone()).or_default();
        ViewEdit::RenameValue {
            hidden: move_setting(hidden, &old, &new),
            color: move_setting(colors, &old, &new),
            key,
            old,
            new,
        }
    }

    fn rename_key_settings(&mut self, old: String, new: String) -> ViewEdit {
        self.rename_selected_key(&old, &new);
        ViewEdit::RenameKey {
            hidden_values: move_setting(&mut self.hidden_property_values, &old, &new),
            value_colors: move_setting(&mut self.property_value_colors, &old, &new),
            hidden_buckets: move_setting(&mut self.hidden_numeric_buckets, &old, &new),
            bucket_count: move_setting(&mut self.numeric_bucket_counts, &old, &new),
            gradient: move_setting(&mut self.gradient_styles, &old, &new),
            old,
            new,
        }
    }

    /// Makes everything that names property `old` name `new` instead.
    fn rename_selected_key(&mut self, old: &str, new: &str) {
        for selector in [
            &mut self.color_by_property,
            &mut self.size_by_property,
            &mut self.group_by_property,
        ] {
            if selector.as_deref() == Some(old) {
                *selector = Some(new.to_owned());
            }
        }
        if self.suggest_property_key == old {
            self.suggest_property_key = new.to_owned();
        }
    }

    /// Takes back what `edit` did to the view settings. Returns it for
    /// [`State::redo_view_edit`].
    fn undo_view_edit(&mut self, edit: ViewEdit) -> ViewEdit {
        match edit.clone() {
            // A removed key's settings are in `Step::dropped`.
            ViewEdit::None | ViewEdit::RemoveKey(_) => {}
            ViewEdit::RenameTag {
                old,
                new,
                hidden,
                color,
            } => {
                move_setting_back(&mut self.hidden_tags, &old, &new, hidden);
                move_setting_back(&mut self.custom_colors, &old, &new, color);
            }
            ViewEdit::RenameValue {
                key,
                old,
                new,
                hidden,
                color,
            } => {
                let hidden_values = self.hidden_property_values.entry(key.clone()).or_default();
                move_setting_back(hidden_values, &old, &new, hidden);
                let colors = self.property_value_colors.entry(key).or_default();
                move_setting_back(colors, &old, &new, color);
            }
            ViewEdit::RenameKey {
                old,
                new,
                hidden_values,
                value_colors,
                hidden_buckets,
                bucket_count,
                gradient,
            } => {
                self.rename_selected_key(&new, &old);
                let (old, new) = (old.as_str(), new.as_str());
                move_setting_back(&mut self.hidden_property_values, old, new, hidden_values);
                move_setting_back(&mut self.property_value_colors, old, new, value_colors);
                move_setting_back(&mut self.hidden_numeric_buckets, old, new, hidden_buckets);
                move_setting_back(&mut self.numeric_bucket_counts, old, new, bucket_count);
                move_setting_back(&mut self.gradient_styles, old, new, gradient);
            }
        }
        edit
    }

    /// Does to the view settings, as they are now, what `edit` did.
    fn redo_view_edit(&mut self, edit: ViewEdit) -> ViewEdit {
        match edit {
            ViewEdit::None | ViewEdit::RemoveKey(_) => edit,
            ViewEdit::RenameTag { old, new, .. } => self.rename_tag_settings(old, new),
            ViewEdit::RenameValue { key, old, new, .. } => {
                self.rename_value_settings(key, old, new)
            }
            ViewEdit::RenameKey { old, new, .. } => self.rename_key_settings(old, new),
        }
    }

    /// Takes the settings of every key in `before` that isn't in `after`.
    /// Hidden values and value colors only go if `edit` removes the key, as
    /// they also outlast the items that have a value.
    fn drop_missing_keys(
        &mut self,
        before: &BTreeSet<String>,
        after: &BTreeSet<String>,
        edit: &ViewEdit,
    ) -> Vec<KeySettings> {
        before
            .difference(after)
            .map(|key| {
                let removed = matches!(edit, ViewEdit::RemoveKey(removed) if removed == key);
                self.take_key_settings(key, removed)
            })
            .collect()
    }

    fn take_key_settings(&mut self, key: &str, value_settings: bool) -> KeySettings {
        let mut deselect = |selector: fn(&mut Self) -> &mut Option<String>| {
            let selector = selector(self);
            let selected = selector.as_deref() == Some(key);
            if selected {
                *selector = None;
            }
            selected
        };
        let colored_by = deselect(|state| &mut state.color_by_property);
        let sized_by = deselect(|state| &mut state.size_by_property);
        let grouped_by = deselect(|state| &mut state.group_by_property);
        KeySettings {
            key: key.to_owned(),
            hidden_values: value_settings
                .then(|| self.hidden_property_values.remove(key))
                .flatten(),
            value_colors: value_settings
                .then(|| self.property_value_colors.remove(key))
                .flatten(),
            hidden_buckets: self.hidden_numeric_buckets.remove(key),
            bucket_count: self.numeric_bucket_counts.remove(key),
            gradient: self.gradient_styles.remove(key),
            colored_by,
            sized_by,
            grouped_by,
        }
    }

    /// Puts back what [`State::take_key_settings`] took, except over
    /// anything set since.
    fn restore_key_settings(&mut self, settings: KeySettings) {
        fn restore<V>(map: &mut HashMap<String, V>, key: &str, value: Option<V>) {
            if let Some(value) = value {
                map.entry(key.to_owned()).or_insert(value);
            }
        }
        let key = settings.key;
        restore(
            &mut self.hidden_property_values,
            &key,
            settings.hidden_values,
        );
        restore(&mut self.property_value_colors, &key, settings.value_colors);
        restore(
            &mut self.hidden_numeric_buckets,
            &key,
            settings.hidden_buckets,
        );
        restore(&mut self.numeric_bucket_counts, &key, settings.bucket_count);
        restore(&mut self.gradient_styles, &key, settings.gradient);
        for (selector, selected) in [
            (&mut self.color_by_property, settings.colored_by),
            (&mut self.size_by_property, settings.sized_by),
            (&mut self.group_by_property, settings.grouped_by),
        ] {
            if selected && selector.is_none() {
                *selector = Some(key.clone());
            }
        }
    }

    /// The inverse of [`State::undo`] — `Ctrl+Shift+Z`, or the "Redo"
    /// button. A no-op with nothing to redo (including whenever a fresh
    /// edit has happened since the last undo — see `record_undo_step`).
    pub fn redo(&mut self) {
        self.step_through_history(false);
    }

    /// Steps [`State::undo`] `count` times in a row — clicking an entry
    /// in the "History" panel's undo list, letting one click land
    /// several steps back instead of only one at a time. Built directly
    /// on `undo` (rather than re-deriving stack-splicing logic) so
    /// jumping multiple steps is exactly as correct as stepping one at a
    /// time, repeated. A no-op past however many steps are actually
    /// available — each `undo()` call is itself already a no-op once the
    /// stack empties.
    pub fn undo_to(&mut self, count: usize) {
        for _ in 0..count {
            self.undo();
        }
    }

    /// The `Redo` counterpart to [`State::undo_to`].
    pub fn redo_to(&mut self, count: usize) {
        for _ in 0..count {
            self.redo();
        }
    }

    /// Selects the next (or, with `forward = false`, previous)
    /// currently-visible item after the current selection, wrapping
    /// around — `Tab`/`Shift+Tab` (bound in `app.rs`), for moving
    /// through items without needing a precise click. Selects the first
    /// (or, going backward, last) visible item if nothing is selected
    /// yet; a no-op if nothing is currently visible.
    pub fn cycle_selection(&mut self, forward: bool) {
        // Sorted for a stable, predictable cycling order — `self.items`'
        // own order isn't meaningful (it starts out populated from a
        // `HashMap`; see `ItemMap`'s doc comments).
        let mut visible: Vec<(String, ItemId)> = self
            .items
            .iter()
            .filter(|item| {
                item_is_visible(
                    item,
                    self.filter,
                    &self.hidden_tags,
                    &self.hidden_property_values,
                    &self.search_query,
                )
            })
            .map(|item| (item.name().to_owned(), item.id().clone()))
            .collect();
        visible.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.as_str().cmp(b.1.as_str())));
        let visible: Vec<ItemId> = visible.into_iter().map(|(_, id)| id).collect();

        if let Some(next_id) = next_selection(&visible, self.selected_id.as_ref(), forward) {
            let next_id = next_id.clone();
            self.select_item(Some(next_id), false);
        }
    }

    /// Tightly, smoothly frames the camera on the primary selection
    /// alone — unlike [`State::reset_camera`]/`R`, which frames the
    /// whole currently-visible set. Keeps the camera's current *viewing
    /// direction* (yaw/pitch) rather than resetting to a fixed angle
    /// like [`Camera::framing`] would, so focusing on several items in a
    /// row feels like a controlled zoom rather than repeatedly snapping
    /// to some arbitrary default diagonal. The "Focus" button, and
    /// (bound in `app.rs`) a plain double-click. A no-op with nothing
    /// selected, or if the selected id no longer resolves to an item.
    pub fn focus_on_selected(&mut self) {
        let Some(id) = self.selected_id.as_ref() else {
            return;
        };
        let Some(item) = self.items.iter().find(|item| item.id() == id) else {
            return;
        };
        let target = Vec3::from(item.position().as_array());

        let direction = (self.camera.position() - self.camera.target()).normalize_or_zero();
        let direction = if direction == Vec3::ZERO {
            Vec3::new(1.0, 1.0, 1.0).normalize()
        } else {
            direction
        };

        let item_scale = self
            .cached_size_by_scales
            .as_ref()
            .and_then(|(key, scales)| item.properties().get(key).and_then(|v| scales.get(v)))
            .copied()
            .unwrap_or(1.0);
        let focus_dist = (FOCUS_DISTANCE * (self.cube_scale * item_scale).max(0.6))
            .max(Camera::min_view_distance(target));

        log::debug!("focusing camera on {id:?}");
        self.start_camera_transition(target + direction * focus_dist, target);
    }

    fn build_highlight_lines(
        &self,
        size_by: Option<(&str, &HashMap<String, f32>)>,
    ) -> Vec<LineVertex> {
        let mut lines = Vec::new();
        let base_half_extent = HIGHLIGHT_HALF_EXTENT * self.cube_scale;

        let visible_by_id: HashMap<&ItemId, &Item> = self
            .items
            .iter()
            .filter(|item| {
                item_is_visible(
                    item,
                    self.filter,
                    &self.hidden_tags,
                    &self.hidden_property_values,
                    &self.search_query,
                )
            })
            .map(|item| (item.id(), item))
            .collect();

        let half_extent_for = |item: &Item| -> f32 {
            let scale = size_by
                .and_then(|(key, scales)| item.properties().get(key).and_then(|v| scales.get(v)))
                .copied()
                .unwrap_or(1.0);
            base_half_extent * scale
        };

        let mut seen: HashSet<&ItemId> = HashSet::new();
        let primary_color = if self.dark_mode {
            [0.98, 0.98, 1.0]
        } else {
            [0.12, 0.14, 0.18]
        };
        let compare_color = if self.dark_mode {
            [1.0, 0.85, 0.2]
        } else {
            [0.85, 0.55, 0.05]
        };
        let multi_color = if self.dark_mode {
            [0.25, 0.65, 1.0]
        } else {
            [0.15, 0.45, 0.85]
        };
        let hover_color = if self.dark_mode {
            [0.65, 0.72, 0.82]
        } else {
            [0.38, 0.44, 0.52]
        };

        if let Some(id) = self.selected_id.as_ref()
            && let Some(&item) = visible_by_id.get(id)
        {
            seen.insert(item.id());
            lines.extend(cube_wireframe(
                item.position().as_array(),
                half_extent_for(item),
                primary_color,
            ));
        }
        if let Some(id) = self.compare_id.as_ref()
            && !seen.contains(id)
            && let Some(&item) = visible_by_id.get(id)
        {
            seen.insert(item.id());
            lines.extend(cube_wireframe(
                item.position().as_array(),
                half_extent_for(item),
                compare_color,
            ));
        }
        for id in &self.multi_selected {
            if !seen.contains(id)
                && let Some(&item) = visible_by_id.get(id)
            {
                seen.insert(item.id());
                lines.extend(cube_wireframe(
                    item.position().as_array(),
                    half_extent_for(item),
                    multi_color,
                ));
            }
        }
        if let Some(id) = self.hovered_id.as_ref()
            && !seen.contains(id)
            && let Some(&item) = visible_by_id.get(id)
        {
            lines.extend(cube_wireframe(
                item.position().as_array(),
                half_extent_for(item) * 0.96,
                hover_color,
            ));
        }

        lines
    }

    /// Makes the next edit start a new undo step, even in the same field.
    pub(super) fn end_field_edit(&mut self) {
        self.field_edit = None;
    }

    /// Snapshot to take before handling a message that may edit items or
    /// filters; hand it back to [`State::finish_change`] afterwards.
    pub(super) fn begin_change(&self) -> ChangeBaseline {
        ChangeBaseline {
            items: self.items.clone(),
            explicit_blanks: self.explicit_blanks.clone(),
            filter: self.filter,
        }
    }

    /// Finishes one handled message: backfills shared property keys,
    /// records an undo step if the items changed (unless undo/redo itself
    /// did the changing), reframes the camera if a region was newly
    /// hidden, then rebuilds everything derived. `edit` names the field
    /// the message typed into, if any: consecutive edits to one field
    /// share an undo step.
    pub(super) fn finish_change(&mut self, baseline: ChangeBaseline, edit: Option<FieldEdit>) {
        // Property keys are a schema shared by every item: an edit that
        // introduced one (the Inspector's "Add property", an import) is
        // propagated here, inside the same undo step as the edit itself.
        backfill_property_keys(&mut self.items);

        let changed = self.items != baseline.items;
        if changed {
            self.compass_reach = compass_reach_for(&self.items);
            self.camera
                .set_scene(bounding_box_of(self.items.iter().map(Item::position)));
        }
        let view_edit = std::mem::take(&mut self.view_edit);
        let mut dropped = std::mem::take(&mut self.dropped_settings);
        if std::mem::take(&mut self.history_jumped) {
            self.field_edit = None;
        } else if changed && edit.is_some() && edit == self.field_edit {
            // Typed back to the original value: nothing left to undo.
            if self.undo_stack.last().map(|step| &step.items) == Some(&self.items) {
                self.undo_stack.pop();
                self.field_edit = None;
            }
        } else if changed {
            self.field_edit = edit;
            let keys_before = shared_property_keys(&baseline.items);
            let keys = shared_property_keys(&self.items);
            dropped.extend(self.drop_missing_keys(&keys_before, &keys, &view_edit));
            self.note_view_change(ViewChange {
                edit: view_edit.clone(),
                undone: false,
                dropped: dropped.clone(),
                restored: Vec::new(),
            });
            let step = Step {
                items: baseline.items,
                explicit_blanks: baseline.explicit_blanks,
                edit: view_edit,
                dropped,
            };
            record_undo_step(
                &mut self.undo_stack,
                &mut self.redo_stack,
                step,
                &self.items,
            );
        }

        // Filtering *down* to a region should feel like zooming into it;
        // unhiding alone deliberately doesn't (see
        // `filter_hides_something_new`).
        if filter_hides_something_new(baseline.filter, self.filter) {
            log::debug!(
                "region filter hid something: {:?} -> reframing",
                self.filter
            );
            self.reset_camera();
        }

        self.refresh();
    }

    /// Recomputes [`Derived`] and the scene geometry from the current
    /// items and filters, pruning per-key state that no longer applies.
    pub(super) fn refresh(&mut self) {
        let all_property_keys = backfill_property_keys(&mut self.items);

        let mut property_value_counts: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();
        for item in &self.items {
            for (key, value) in item.properties() {
                *property_value_counts
                    .entry(key.clone())
                    .or_default()
                    .entry(value.clone())
                    .or_default() += 1;
            }
        }

        // Numeric properties (every non-empty value a plain number) get
        // range buckets instead of one row per value.
        let numeric_property_buckets: BTreeMap<String, Vec<NumericBucket>> = property_value_counts
            .iter()
            .filter_map(|(key, values)| {
                let target_bucket_count = self
                    .numeric_bucket_counts
                    .get(key)
                    .copied()
                    .unwrap_or(DEFAULT_NUMERIC_BUCKET_COUNT);
                numeric_buckets_for(values, target_bucket_count)
                    .map(|buckets| (key.clone(), buckets))
            })
            .collect();
        let numeric_averages: BTreeMap<String, f64> = numeric_property_buckets
            .keys()
            .filter_map(|key| {
                let average = numeric_average(property_value_counts.get(key)?)?;
                Some((key.clone(), average))
            })
            .collect();

        // Bucket state for a property that's gone would otherwise silently
        // reattach to an unrelated one with the same name later. One that
        // only isn't numeric keeps it: typing "-5" passes through "-".
        self.hidden_numeric_buckets
            .retain(|key, _| property_value_counts.contains_key(key));
        self.numeric_bucket_counts
            .retain(|key, _| property_value_counts.contains_key(key));
        self.gradient_styles
            .retain(|key, _| property_value_counts.contains_key(key));

        // Expands hidden buckets into the per-value hiding every
        // visibility check already reads.
        for (key, buckets) in &numeric_property_buckets {
            let hidden_bounds = self.hidden_numeric_buckets.get(key);
            let hidden_values = self.hidden_property_values.entry(key.clone()).or_default();
            hidden_values.clear();
            for bucket in buckets {
                let bounds = (bucket.low.to_bits(), bucket.high.to_bits());
                if hidden_bounds.is_some_and(|hidden| hidden.contains(&bounds)) {
                    hidden_values.extend(bucket.values.iter().cloned());
                }
            }
        }

        // A selector naming a key that's gone falls back to its default
        // rather than showing a choice that no longer means anything.
        for selector in [
            &mut self.color_by_property,
            &mut self.size_by_property,
            &mut self.group_by_property,
        ] {
            if selector
                .as_ref()
                .is_some_and(|key| !property_value_counts.contains_key(key))
            {
                *selector = None;
            }
        }

        let mut tag_counts: BTreeMap<String, usize> = BTreeMap::new();
        for item in &self.items {
            *tag_counts.entry(item.tag().to_owned()).or_insert(0) += 1;
        }

        // Drafts for a tag/key/value that's gone are dropped, so stale
        // text can't silently reattach if the same name reappears later.
        self.tag_name_drafts
            .retain(|tag, _| tag_counts.contains_key(tag));
        self.property_key_drafts
            .retain(|key, _| property_value_counts.contains_key(key));
        self.property_value_drafts.retain(|key, drafts| {
            let Some(values) = property_value_counts.get(key) else {
                return false;
            };
            drafts.retain(|value, _| values.contains_key(value));
            true
        });

        // Undoing an item's creation, say, leaves nothing to have selected.
        if self.selected_id.is_some()
            || self.compare_id.is_some()
            || self.multi_select_anchor.is_some()
            || !self.multi_selected.is_empty()
        {
            let ids: HashSet<&ItemId> = self.items.iter().map(Item::id).collect();
            for selected in [
                &mut self.selected_id,
                &mut self.compare_id,
                &mut self.multi_select_anchor,
            ] {
                if selected.as_ref().is_some_and(|id| !ids.contains(id)) {
                    *selected = None;
                }
            }
            self.multi_selected.retain(|id| ids.contains(id));
        }

        if self.hovered_id.as_ref().is_some_and(|id| {
            !self
                .items
                .iter()
                .any(|item| item.id() == id && self.is_visible(item))
        }) {
            self.hovered_id = None;
        }

        let mut visible_items: Vec<(ItemId, String, String)> = self
            .items
            .iter()
            .filter(|item| self.is_visible(item))
            .map(|item| {
                (
                    item.id().clone(),
                    item.name().to_owned(),
                    item.tag().to_owned(),
                )
            })
            .collect();
        visible_items.sort_by(|a, b| a.1.cmp(&b.1));
        let visible_order = visible_items.iter().map(|(id, _, _)| id.clone()).collect();

        let suggest_missing_count = (!self.suggest_property_key.trim().is_empty()).then(|| {
            let key = self.suggest_property_key.trim();
            self.items
                .iter()
                .filter(|item| {
                    item.properties()
                        .get(key)
                        .is_none_or(|value| value.is_empty())
                })
                .count()
        });

        let mut all_items_for_links: Vec<(ItemId, String)> = self
            .items
            .iter()
            .map(|item| (item.id().clone(), item.name().to_owned()))
            .collect();
        all_items_for_links.sort_by(|a, b| a.1.cmp(&b.1));

        let is_dirty = self.has_unsaved_changes();

        let color_by_colors = compute_color_by_colors(
            self.color_by_property.as_deref(),
            &property_value_counts,
            &numeric_property_buckets,
            &self.gradient_styles,
            &self.property_value_colors,
        );

        let size_by_scales: Option<HashMap<String, f32>> =
            self.size_by_property.as_ref().and_then(|key| {
                let buckets = numeric_property_buckets.get(key)?;
                let overall_low = buckets.first().map_or(0.0, |bucket| bucket.low);
                let overall_high = buckets.last().map_or(0.0, |bucket| bucket.high);
                let overall_span = overall_high - overall_low;
                Some(
                    property_value_counts
                        .get(key)
                        .into_iter()
                        .flat_map(|values| values.keys())
                        .filter_map(|value| {
                            let number: f64 = value.trim().parse().ok()?;
                            let t = if overall_span <= 0.0 {
                                0.5
                            } else {
                                (((number - overall_low) / overall_span) as f32).clamp(0.0, 1.0)
                            };
                            Some((
                                value.clone(),
                                MIN_SIZE_SCALE + (MAX_SIZE_SCALE - MIN_SIZE_SCALE) * t,
                            ))
                        })
                        .collect(),
                )
            });
        self.cached_size_by_scales = self.size_by_property.clone().zip(size_by_scales.clone());

        let item_colors: HashMap<ItemId, [f32; 3]> = self
            .items
            .iter()
            .map(|item| {
                let color = self
                    .color_by_property
                    .as_deref()
                    .zip(color_by_colors.as_ref())
                    .and_then(|(key, colors)| {
                        item.properties().get(key).and_then(|v| colors.get(v))
                    })
                    .copied()
                    .unwrap_or_else(|| effective_tag_color(item.tag(), &self.custom_colors));
                (item.id().clone(), color)
            })
            .collect();

        // "Group boxes by": a numeric property groups by bucket (each
        // value mapped to its bucket's index, as labels needn't be unique,
        // colored along the same gradient its bucket rows use); a
        // categorical one by exact
        // value, in the same color "Color boxes by" would give it.
        let group_by_value_buckets: Option<HashMap<String, String>> =
            self.group_by_property.as_ref().and_then(|key| {
                let buckets = numeric_property_buckets.get(key)?;
                Some(
                    buckets
                        .iter()
                        .enumerate()
                        .flat_map(|(index, bucket)| {
                            bucket
                                .values
                                .iter()
                                .map(move |value| (value.clone(), index.to_string()))
                        })
                        .collect(),
                )
            });
        let group_by_colors: Option<HashMap<String, [f32; 3]>> =
            self.group_by_property.as_ref().map(|key| {
                if let Some(buckets) = numeric_property_buckets.get(key) {
                    let style = self.gradient_styles.get(key).copied().unwrap_or_default();
                    buckets
                        .iter()
                        .enumerate()
                        .map(|(index, bucket)| {
                            let t = bucket_gradient_position(buckets, bucket);
                            let color = gradient_color(
                                apply_contrast(t, style.contrast),
                                style.low,
                                style.high,
                            );
                            (index.to_string(), color)
                        })
                        .collect()
                } else {
                    let overrides = self.property_value_colors.get(key);
                    property_value_counts
                        .get(key)
                        .into_iter()
                        .flat_map(|values| values.keys())
                        .map(|value| {
                            let color = overrides
                                .and_then(|colors| colors.get(value))
                                .copied()
                                .unwrap_or_else(|| tag_color(value));
                            (value.clone(), color)
                        })
                        .collect()
                }
            });

        let instances = build_visible_instances(
            &self.items,
            self.filter,
            &self.hidden_tags,
            &self.hidden_property_values,
            &self.search_query,
            &self.custom_colors,
            self.color_by_property
                .as_deref()
                .zip(color_by_colors.as_ref()),
            self.size_by_property
                .as_deref()
                .zip(size_by_scales.as_ref()),
        );

        let compass = if self.show_compass {
            let mut lines = build_compass_lines(self.compass_reach, self.filter);
            lines.extend(build_ground_grid_lines(
                self.compass_reach,
                self.filter,
                self.dark_mode,
            ));
            lines
        } else {
            Vec::new()
        };

        let connections = if self.show_connections {
            build_connection_lines(
                &self.items,
                self.filter,
                &self.hidden_tags,
                &self.hidden_property_values,
                &self.search_query,
            )
        } else {
            Vec::new()
        };

        let groups = build_group_boxes_with_padding(
            &self.items,
            self.filter,
            &self.hidden_tags,
            &self.hidden_property_values,
            &self.search_query,
            self.group_by_property
                .as_deref()
                .zip(group_by_colors.as_ref())
                .map(|(key, colors)| (key, colors, group_by_value_buckets.as_ref())),
            0.6 * self.cube_scale.max(1.0),
        );

        self.derived = Derived {
            tag_counts,
            region_counts: region_counts_for(&self.items),
            undo_labels: undo_history_labels(&self.undo_stack, &self.items),
            redo_labels: redo_history_labels(&self.redo_stack, &self.items),
            visible_items,
            visible_order,
            suggest_missing_count,
            all_items_for_links,
            all_property_keys,
            property_value_counts,
            numeric_property_buckets,
            numeric_averages,
            is_dirty,
            item_colors,
            size_by_scales,
        };

        self.geometry.instances = Versioned::new(instances);
        self.geometry.compass = Versioned::new(compass);
        self.geometry.connections = Versioned::new(connections);
        self.geometry.groups = Versioned::new(groups);
        self.rebuild_highlight();
    }

    /// Rebuilds just the selection/hover wireframes.
    fn rebuild_highlight(&mut self) {
        let highlight = self.build_highlight_lines(
            self.size_by_property
                .as_deref()
                .zip(self.derived.size_by_scales.as_ref()),
        );
        self.geometry.highlight = Versioned::new(highlight);
    }

    /// The "Reset all filters" button.
    pub(super) fn reset_all_filters(&mut self) {
        self.filter = RegionFilter::default();
        self.hidden_tags.clear();
        self.hidden_property_values.clear();
        self.hidden_numeric_buckets.clear();
        self.search_query.clear();
    }

    /// Removes property `key` from every item, along with every piece of
    /// per-key panel state — otherwise it would silently reattach if a
    /// key with the same name were added again later.
    pub(super) fn remove_property_key(&mut self, key: &str) {
        log::debug!(
            "removing property {key:?} from all {} items",
            self.items.len()
        );
        for item in &mut self.items {
            item.properties_mut().remove(key);
        }
        self.explicit_blanks.retain(|(_, blank)| blank != key);
        self.property_value_drafts.remove(key);
        self.property_key_drafts.remove(key);
        let settings = self.take_key_settings(key, true);
        self.dropped_settings.push(settings);
        self.view_edit = ViewEdit::RemoveKey(key.to_owned());
    }

    /// Renames tag `old_name` on every item; its visibility and custom
    /// color follow it. Rejected (the draft just resets) if the new name
    /// is blank, unchanged, or already another tag — that would silently
    /// merge two tag groups.
    pub(super) fn rename_tag(&mut self, old_name: &str) {
        let new_name = self
            .tag_name_drafts
            .remove(old_name)
            .map(|draft| draft.trim().to_owned())
            .unwrap_or_default();
        if new_name.is_empty()
            || new_name == old_name
            || self.derived.tag_counts.contains_key(&new_name)
        {
            return;
        }

        log::debug!(
            "renaming tag {old_name:?} -> {new_name:?} on all {} items",
            self.items.len()
        );
        for item in &mut self.items {
            if item.tag() == old_name {
                *item.tag_mut() = new_name.clone();
            }
        }
        self.view_edit = self.rename_tag_settings(old_name.to_owned(), new_name);
    }

    /// Renames one value of property `key` on every item holding it, same
    /// rules as [`State::rename_tag`].
    pub(super) fn rename_property_value(&mut self, key: &str, old_value: &str) {
        let new_value = self
            .property_value_drafts
            .get_mut(key)
            .and_then(|drafts| drafts.remove(old_value))
            .map(|draft| draft.trim().to_owned())
            .unwrap_or_default();
        let taken = self
            .derived
            .property_value_counts
            .get(key)
            .is_some_and(|values| values.contains_key(&new_value));
        if new_value.is_empty() || new_value == old_value || taken {
            return;
        }

        log::debug!(
            "renaming property {key:?} value {old_value:?} -> {new_value:?} on all {} items",
            self.items.len()
        );
        for item in &mut self.items {
            if item.properties().get(key).map(String::as_str) == Some(old_value) {
                item.properties_mut()
                    .insert(key.to_owned(), new_value.clone());
            }
        }
        self.view_edit =
            self.rename_value_settings(key.to_owned(), old_value.to_owned(), new_value);
    }

    /// Renames property key `old_key` on every item (values kept), moving
    /// every piece of per-key state along with it. Rejected if the new
    /// key is blank, unchanged, the reserved "Tag", or already in use.
    pub(super) fn rename_property_key(&mut self, old_key: &str) {
        let new_key = self
            .property_key_drafts
            .remove(old_key)
            .map(|draft| draft.trim().to_owned())
            .unwrap_or_default();
        if new_key.is_empty()
            || new_key == old_key
            || new_key == "Tag"
            || self.derived.property_value_counts.contains_key(&new_key)
        {
            return;
        }

        log::debug!(
            "renaming property key {old_key:?} -> {new_key:?} on all {} items",
            self.items.len()
        );
        for item in &mut self.items {
            if let Some(value) = item.properties_mut().remove(old_key) {
                item.properties_mut().insert(new_key.clone(), value);
            }
        }
        self.explicit_blanks = std::mem::take(&mut self.explicit_blanks)
            .into_iter()
            .map(|(id, key)| {
                let key = if key == old_key { new_key.clone() } else { key };
                (id, key)
            })
            .collect();
        if let Some(drafts) = self.property_value_drafts.remove(old_key) {
            self.property_value_drafts.insert(new_key.clone(), drafts);
        }
        self.view_edit = self.rename_key_settings(old_key.to_owned(), new_key);
    }

    /// Shows or hides one numeric bucket of `key`.
    pub(super) fn toggle_bucket(&mut self, key: &str, (low, high): (f64, f64)) {
        let bits = (low.to_bits(), high.to_bits());
        let bounds = self
            .hidden_numeric_buckets
            .entry(key.to_owned())
            .or_default();
        if !bounds.remove(&bits) {
            bounds.insert(bits);
        }
    }

    /// Steps `key`'s target bucket count by `delta`, within
    /// [`NUMERIC_BUCKET_COUNT_RANGE`].
    pub(super) fn step_bucket_count(&mut self, key: &str, delta: i32) {
        let current = self
            .numeric_bucket_counts
            .get(key)
            .copied()
            .unwrap_or(DEFAULT_NUMERIC_BUCKET_COUNT);
        let count = current.saturating_add_signed(delta as isize).clamp(
            *NUMERIC_BUCKET_COUNT_RANGE.start(),
            *NUMERIC_BUCKET_COUNT_RANGE.end(),
        );
        if count == DEFAULT_NUMERIC_BUCKET_COUNT {
            self.numeric_bucket_counts.remove(key);
        } else {
            self.numeric_bucket_counts.insert(key.to_owned(), count);
        }
    }

    /// Stores `key`'s gradient style, dropping the entry when it's back
    /// to the default (the same sparse-entries convention as everywhere
    /// else per-key state is kept).
    pub(super) fn set_gradient_style(&mut self, key: &str, style: GradientStyle) {
        if style == GradientStyle::default() {
            self.gradient_styles.remove(key);
        } else {
            self.gradient_styles.insert(key.to_owned(), style);
        }
    }

    /// Duplicates the primary selection and selects the copy — the
    /// Inspector's "Duplicate" and `Ctrl+D`.
    pub(super) fn duplicate_selected(&mut self) {
        let Some(id) = self.selected_id.clone() else {
            return;
        };
        let Some(original) = self.items.iter().find(|item| item.id() == &id).cloned() else {
            return;
        };
        let new_id = fresh_item_id(&self.items, &mut self.next_item_ordinal, "duplicate");
        let duplicate = duplicate_of(&original, new_id);
        let dup_id = duplicate.id().clone();
        log::debug!("duplicated item {id:?} as {dup_id:?}");
        self.items.push(duplicate);
        self.select_item(Some(dup_id), false);
    }

    /// Adds an item from the "Add item" form, then clears the form. Not
    /// auto-reframed: adding populates the current view rather than
    /// navigating somewhere new.
    pub(super) fn add_item_from_form(&mut self) {
        let form = &self.new_item_form;
        if form.name.trim().is_empty() || form.tag.trim().is_empty() {
            return;
        }
        let id = fresh_item_id(&self.items, &mut self.next_item_ordinal, "added");
        let position = Position::new(form.x, form.y, form.z);
        let item = Item::new(id, form.name.trim(), form.tag.trim(), position);
        log::debug!("added item {:?} at {:?}", item.name(), position);
        self.items.push(item);
        self.new_item_form = NewItemForm::default();
    }

    /// The selected item, for the Inspector's editor to change in place.
    pub(super) fn selected_item_mut(&mut self) -> Option<&mut Item> {
        let id = self.selected_id.as_ref()?;
        self.items.iter_mut().find(|item| item.id() == id)
    }

    /// The bulk-edit "Move" button: offsets every multi-selected item,
    /// then resets the offset so a stray second click doesn't move them
    /// again. Returns whether it did; if not, `move_error` says why.
    pub(super) fn apply_bulk_move(&mut self) -> bool {
        let BulkEditForm { dx, dy, dz, .. } = self.bulk_edit_form;
        if !self.bulk_move_selected(dx, dy, dz) {
            self.bulk_edit_form.move_error = Some("Not moved: a coordinate would be too large");
            return false;
        }
        self.bulk_edit_form.move_error = None;
        self.bulk_edit_form.dx = 0.0;
        self.bulk_edit_form.dy = 0.0;
        self.bulk_edit_form.dz = 0.0;
        true
    }

    pub(super) fn apply_bulk_tag(&mut self) {
        let tag = self.bulk_edit_form.tag.trim().to_owned();
        if !tag.is_empty() {
            self.bulk_set_tag(&tag);
        }
        self.bulk_edit_form.tag.clear();
    }

    pub(super) fn apply_bulk_property(&mut self) {
        let key = self.bulk_edit_form.property_key.trim().to_owned();
        let value = self.bulk_edit_form.property_value.trim().to_owned();
        if !key.is_empty() {
            self.bulk_set_property(&key, &value);
        }
        self.bulk_edit_form.property_key.clear();
        self.bulk_edit_form.property_value.clear();
    }

    /// The Inspector's "Add property" row: adds the drafted key (with its
    /// value) to the selected item, unless it's blank, the reserved "Tag",
    /// or already a key. The next [`State::finish_change`] backfills it
    /// onto every other item.
    pub(super) fn add_property_from_form(&mut self) {
        let key = self.new_property_form.key.trim().to_owned();
        let value = self.new_property_form.value.trim().to_owned();
        if key.is_empty() || key == "Tag" || self.derived.all_property_keys.contains(&key) {
            return;
        }
        if let Some(item) = self.selected_item_mut() {
            let id = item.id().clone();
            item.properties_mut().insert(key.clone(), value.clone());
            if value.is_empty() {
                self.explicit_blanks.insert((id, key));
            }
            self.new_property_form = NewPropertyForm::default();
        }
    }

    /// Selects the item clicked in the "Items" list: Ctrl+Shift extends
    /// the multi-selection as a range, Ctrl toggles one row in it, Shift
    /// picks the comparison item, and a plain click selects.
    pub(super) fn click_item_row(&mut self, id: ItemId, ctrl: bool, shift: bool) {
        if ctrl && shift {
            let order = self.derived.visible_order.clone();
            self.multi_select_range(id, &order);
        } else if ctrl {
            self.multi_select_toggle(id);
        } else {
            self.select_item(Some(id), shift);
        }
    }

    /// `Ctrl+A`: adds every visible item to the multi-selection.
    pub(super) fn select_all_visible_items(&mut self) {
        let order = self.derived.visible_order.clone();
        self.select_all_visible(&order);
    }

    pub(super) fn focus_multi(&mut self) {
        self.focus_on_multi_selected();
    }

    pub(super) fn delete_multi(&mut self) {
        self.delete_multi_selected();
    }

    pub(super) fn clear_multi(&mut self) {
        self.clear_multi_selection();
    }

    pub(super) fn clear_all(&mut self) {
        self.clear_all_items();
    }
}

/// A numeric bucket's display label, e.g. "900 – 1800".
pub(super) fn bucket_label(bucket: &NumericBucket) -> String {
    let decimals = ui::decimals_for_step(bucket.high - bucket.low);
    format!(
        "{} – {}",
        ui::format_range_bound(bucket.low, decimals),
        ui::format_range_bound(bucket.high, decimals)
    )
}

/// Where `bucket`'s midpoint falls across the whole observed range
/// (`0.0` = lowest), by value rather than by rank — so a dropped empty
/// bucket between two survivors doesn't squeeze their colors together.
pub(super) fn bucket_gradient_position(buckets: &[NumericBucket], bucket: &NumericBucket) -> f32 {
    let overall_low = buckets.first().map_or(0.0, |bucket| bucket.low);
    let overall_high = buckets.last().map_or(0.0, |bucket| bucket.high);
    let overall_span = overall_high - overall_low;
    if overall_span <= 0.0 {
        0.0
    } else {
        let midpoint = f64::midpoint(bucket.low, bucket.high);
        ((midpoint - overall_low) / overall_span) as f32
    }
}

fn compute_color_by_colors(
    color_by_property: Option<&str>,
    property_value_counts: &BTreeMap<String, BTreeMap<String, usize>>,
    numeric_property_buckets: &BTreeMap<String, Vec<NumericBucket>>,
    gradient_styles: &HashMap<String, GradientStyle>,
    property_value_colors: &HashMap<String, HashMap<String, [f32; 3]>>,
) -> Option<HashMap<String, [f32; 3]>> {
    let key = color_by_property?;
    if let Some(buckets) = numeric_property_buckets.get(key) {
        let overall_low = buckets.first().map_or(0.0, |bucket| bucket.low);
        let overall_high = buckets.last().map_or(0.0, |bucket| bucket.high);
        let overall_span = overall_high - overall_low;
        let style = gradient_styles.get(key).copied().unwrap_or_default();
        Some(
            property_value_counts
                .get(key)
                .into_iter()
                .flat_map(|values| values.keys())
                .filter_map(|value| {
                    let number: f64 = value.trim().parse().ok()?;
                    let t = if overall_span <= 0.0 {
                        0.0
                    } else {
                        ((number - overall_low) / overall_span) as f32
                    };
                    Some((
                        value.clone(),
                        gradient_color(apply_contrast(t, style.contrast), style.low, style.high),
                    ))
                })
                .collect(),
        )
    } else {
        let overrides = property_value_colors.get(key);
        Some(
            property_value_counts
                .get(key)
                .into_iter()
                .flat_map(|values| values.keys())
                .map(|value| {
                    let color = overrides
                        .and_then(|colors| colors.get(value))
                        .copied()
                        .unwrap_or_else(|| tag_color(value));
                    (value.clone(), color)
                })
                .collect(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ray_sphere_hit_finds_a_sphere_straight_ahead() {
        let origin = Vec3::new(0.0, 0.0, 5.0);
        let direction = Vec3::new(0.0, 0.0, -1.0);
        let hit = ray_sphere_hit(origin, direction, Vec3::ZERO, 1.0);
        assert!(hit.is_some());
        assert!((hit.unwrap() - 4.0).abs() < 1e-4);
    }

    #[test]
    fn ray_sphere_hit_misses_a_sphere_off_axis() {
        let origin = Vec3::new(0.0, 5.0, 5.0);
        let direction = Vec3::new(0.0, 0.0, -1.0);
        assert!(ray_sphere_hit(origin, direction, Vec3::ZERO, 1.0).is_none());
    }

    #[test]
    fn ray_sphere_hit_ignores_a_sphere_entirely_behind_the_ray() {
        let origin = Vec3::new(0.0, 0.0, -5.0);
        let direction = Vec3::new(0.0, 0.0, -1.0);
        assert!(ray_sphere_hit(origin, direction, Vec3::ZERO, 1.0).is_none());
    }

    #[test]
    fn compass_reach_for_empty_items_falls_back_to_the_default() {
        assert_eq!(compass_reach_for(&[]), DEFAULT_COMPASS_REACH);
    }

    #[test]
    fn ease_transition_starts_at_zero_and_ends_at_one() {
        let total = Duration::from_millis(500);
        assert_eq!(ease_transition(Duration::ZERO, total), 0.0);
        assert_eq!(ease_transition(total, total), 1.0);
    }

    #[test]
    fn ease_transition_is_exactly_halfway_at_the_midpoint() {
        let total = Duration::from_millis(500);
        let half = ease_transition(total / 2, total);
        assert!((half - 0.5).abs() < 1e-4);
    }

    #[test]
    fn ease_transition_clamps_past_the_end() {
        let total = Duration::from_millis(500);
        assert_eq!(ease_transition(Duration::from_secs(10), total), 1.0);
    }

    #[test]
    fn ease_transition_is_monotonically_increasing() {
        let total = Duration::from_millis(500);
        let mut previous = 0.0;
        for ms in [0, 50, 100, 150, 200, 250, 300, 350, 400, 450, 500] {
            let value = ease_transition(Duration::from_millis(ms), total);
            assert!(value >= previous, "eased value went backward at {ms}ms");
            previous = value;
        }
    }

    #[test]
    fn camera_transition_sample_interpolates_and_reports_when_finished() {
        let start_position = Vec3::new(0.0, 0.0, 10.0);
        let start_target = Vec3::ZERO;
        let end_position = Vec3::new(10.0, 0.0, 0.0);
        let end_target = Vec3::new(1.0, 1.0, 1.0);
        let transition =
            CameraTransition::new(start_position, start_target, end_position, end_target);

        let (position, target, finished) = transition.sample(Duration::ZERO);
        assert_eq!(position, start_position);
        assert_eq!(target, start_target);
        assert!(!finished);

        let (position, target, finished) = transition.sample(CAMERA_TRANSITION_DURATION);
        assert_eq!(position, end_position);
        assert_eq!(target, end_target);
        assert!(finished);
    }

    #[test]
    fn fresh_item_id_starts_at_the_given_ordinal_when_theres_no_collision() {
        let mut ordinal = 3;
        let id = fresh_item_id(&[], &mut ordinal, "added");
        assert_eq!(id, "added-3");
        assert_eq!(ordinal, 4);
    }

    #[test]
    fn fresh_item_id_skips_ordinals_already_used_by_a_loaded_item() {
        let items = vec![
            Item::new(
                "generated-0",
                "existing",
                "Rust",
                Position::new(0.0, 0.0, 0.0),
            ),
            Item::new(
                "generated-1",
                "existing2",
                "Rust",
                Position::new(0.0, 0.0, 0.0),
            ),
        ];
        let mut ordinal = 0;
        let id = fresh_item_id(&items, &mut ordinal, "generated");
        assert_eq!(id, "generated-2");
        assert_eq!(ordinal, 3);
    }

    #[test]
    fn duplicate_of_offsets_the_position_and_appends_a_copy_suffix() {
        let mut original = Item::new("a", "Alpha", "Rust", Position::new(1.0, 2.0, 3.0))
            .with_property("role", "scanner");
        original.links_mut().push(ItemId::from("other"));

        let copy = duplicate_of(&original, "a-copy".to_owned());

        assert_eq!(copy.id(), &ItemId::from("a-copy"));
        assert_eq!(copy.name(), "Alpha (copy)");
        assert_eq!(copy.tag(), "Rust");
        assert_eq!(
            copy.position(),
            Position::new(1.0 + DUPLICATE_OFFSET, 2.0, 3.0 + DUPLICATE_OFFSET)
        );
        assert_eq!(
            copy.properties().get("role").map(String::as_str),
            Some("scanner")
        );
        assert_eq!(copy.links(), &[ItemId::from("other")]);
    }

    fn ids(values: &[&str]) -> Vec<ItemId> {
        values.iter().map(|&v| ItemId::from(v)).collect()
    }

    #[test]
    fn next_selection_is_none_when_nothing_is_visible() {
        assert_eq!(next_selection(&[], None, true), None);
    }

    #[test]
    fn next_selection_picks_the_first_visible_item_when_nothing_is_selected() {
        let visible = ids(&["a", "b", "c"]);
        assert_eq!(next_selection(&visible, None, true), Some(&visible[0]));
    }

    #[test]
    fn next_selection_picks_the_last_visible_item_going_backward_from_nothing_selected() {
        let visible = ids(&["a", "b", "c"]);
        assert_eq!(next_selection(&visible, None, false), Some(&visible[2]));
    }

    #[test]
    fn next_selection_advances_forward_and_wraps_around() {
        let visible = ids(&["a", "b", "c"]);
        assert_eq!(
            next_selection(&visible, Some(&visible[0]), true),
            Some(&visible[1])
        );
        assert_eq!(
            next_selection(&visible, Some(&visible[2]), true),
            Some(&visible[0])
        );
    }

    #[test]
    fn next_selection_goes_backward_and_wraps_around() {
        let visible = ids(&["a", "b", "c"]);
        assert_eq!(
            next_selection(&visible, Some(&visible[1]), false),
            Some(&visible[0])
        );
        assert_eq!(
            next_selection(&visible, Some(&visible[0]), false),
            Some(&visible[2])
        );
    }

    #[test]
    fn next_selection_falls_back_to_the_first_item_when_current_is_no_longer_visible() {
        // e.g. the previously-selected item was just filtered out or
        // deleted — cycling shouldn't get stuck or panic, it should just
        // start over from the beginning of what's actually visible now.
        let visible = ids(&["a", "b", "c"]);
        let vanished = ItemId::from("z");
        assert_eq!(
            next_selection(&visible, Some(&vanished), true),
            Some(&visible[0])
        );
    }

    #[test]
    fn select_range_covers_both_ends_regardless_of_order() {
        let order = ids(&["a", "b", "c", "d", "e"]);
        assert_eq!(
            select_range(&order, &order[1], &order[3]),
            order[1..=3].to_vec()
        );
        // Reversed: anchor after target — same result either way.
        assert_eq!(
            select_range(&order, &order[3], &order[1]),
            order[1..=3].to_vec()
        );
    }

    #[test]
    fn select_range_is_a_single_item_when_anchor_and_target_match() {
        let order = ids(&["a", "b", "c"]);
        assert_eq!(
            select_range(&order, &order[1], &order[1]),
            vec![order[1].clone()]
        );
    }

    #[test]
    fn select_range_falls_back_to_just_the_target_when_the_anchor_is_gone() {
        let order = ids(&["a", "b", "c"]);
        let stale_anchor = ItemId::from("z");
        assert_eq!(
            select_range(&order, &stale_anchor, &order[1]),
            vec![order[1].clone()]
        );
    }

    #[test]
    fn push_capped_keeps_everything_under_the_cap() {
        let mut stack = vec![1, 2];
        push_capped(&mut stack, 3, 5);
        assert_eq!(stack, vec![1, 2, 3]);
    }

    #[test]
    fn push_capped_drops_the_oldest_entry_once_over_the_cap() {
        let mut stack = vec![1, 2, 3];
        push_capped(&mut stack, 4, 3);
        assert_eq!(stack, vec![2, 3, 4]);
    }

    fn one_item(id: &str) -> Vec<Item> {
        vec![Item::new(id, id, "Rust", Position::new(0.0, 0.0, 0.0))]
    }

    #[test]
    fn step_history_pops_from_and_pushes_current_onto_to() {
        let mut from = vec![one_item("a")];
        let mut to: Vec<Vec<Item>> = Vec::new();
        let current = one_item("b");

        let result = step_history(&mut from, &mut to, current.clone());

        assert!(from.is_empty());
        assert_eq!(to, vec![current]);
        assert_eq!(result.unwrap()[0].id(), &ItemId::from("a"));
    }

    #[test]
    fn step_history_is_none_and_leaves_to_untouched_when_from_is_empty() {
        let mut from: Vec<Vec<Item>> = Vec::new();
        let mut to: Vec<Vec<Item>> = Vec::new();

        let result = step_history(&mut from, &mut to, one_item("b"));

        assert!(result.is_none());
        assert!(to.is_empty());
    }

    #[test]
    fn record_undo_step_pushes_before_and_clears_redo_when_items_changed() {
        let mut undo_stack: Vec<Vec<Item>> = Vec::new();
        let mut redo_stack: Vec<Vec<Item>> = vec![one_item("stale")];
        let before = one_item("a");
        let current = {
            let mut items = one_item("a");
            items.push(Item::new("b", "B", "Go", Position::new(1.0, 1.0, 1.0)));
            items
        };

        record_undo_step(&mut undo_stack, &mut redo_stack, before.clone(), &current);

        assert_eq!(undo_stack, vec![before]);
        assert!(redo_stack.is_empty());
    }

    #[test]
    fn record_undo_step_is_a_noop_when_nothing_changed() {
        let mut undo_stack: Vec<Vec<Item>> = Vec::new();
        let mut redo_stack: Vec<Vec<Item>> = vec![one_item("stale")];
        let items = one_item("a");

        record_undo_step(&mut undo_stack, &mut redo_stack, items.clone(), &items);

        assert!(undo_stack.is_empty());
        assert_eq!(redo_stack.len(), 1);
    }

    #[test]
    fn describe_change_reports_additions() {
        let before = one_item("a");
        let mut after = one_item("a");
        after.push(Item::new("b", "B", "Go", Position::new(0.0, 0.0, 0.0)));

        assert_eq!(describe_change(&before, &after), "+1 added");
    }

    #[test]
    fn describe_change_reports_removals() {
        let mut before = one_item("a");
        before.push(Item::new("b", "B", "Go", Position::new(0.0, 0.0, 0.0)));
        let after = one_item("a");

        assert_eq!(describe_change(&before, &after), "-1 removed");
    }

    #[test]
    fn describe_change_reports_edits() {
        let before = one_item("a");
        let after = vec![Item::new(
            "a",
            "renamed",
            "Rust",
            Position::new(0.0, 0.0, 0.0),
        )];

        assert_eq!(describe_change(&before, &after), "1 edited");
    }

    #[test]
    fn describe_change_combines_every_kind_of_difference() {
        let mut before = one_item("a");
        before.push(Item::new("b", "B", "Go", Position::new(0.0, 0.0, 0.0)));

        let mut after = vec![Item::new(
            "a",
            "renamed",
            "Rust",
            Position::new(0.0, 0.0, 0.0),
        )];
        after.push(Item::new("c", "C", "Python", Position::new(0.0, 0.0, 0.0)));

        // "a" edited, "b" removed, "c" added.
        assert_eq!(
            describe_change(&before, &after),
            "+1 added, -1 removed, 1 edited"
        );
    }

    #[test]
    fn undo_history_labels_pair_each_snapshot_with_the_next_more_recent_state() {
        let mut oldest = one_item("a");
        oldest.push(Item::new("b", "B", "Go", Position::new(0.0, 0.0, 0.0)));
        let middle = one_item("a"); // "b" removed relative to `oldest`
        let mut current = one_item("a");
        current.push(Item::new("c", "C", "Python", Position::new(0.0, 0.0, 0.0))); // "c" added relative to `middle`

        let undo_stack = vec![oldest, middle];

        let labels = undo_history_labels(&undo_stack, &current);

        assert_eq!(labels, vec!["+1 added".to_owned(), "-1 removed".to_owned()]);
    }

    #[test]
    fn undo_history_labels_is_empty_for_an_empty_stack() {
        assert!(undo_history_labels::<Vec<Item>>(&[], &one_item("a")).is_empty());
    }

    #[test]
    fn redo_history_labels_pair_each_snapshot_with_the_previous_more_recent_state() {
        let current = one_item("a");
        let mut next_redo = one_item("a"); // next redo target: "b" added
        next_redo.push(Item::new("b", "B", "Go", Position::new(0.0, 0.0, 0.0)));
        let mut furthest_redo = one_item("a"); // "b" edited relative to `next_redo`
        furthest_redo.push(Item::new("b", "B2", "Go", Position::new(0.0, 0.0, 0.0)));

        // Push order: `furthest_redo` first, `next_redo` last — `Vec::pop`
        // (used by `State::redo`) takes from the back, so the back must be
        // the *next* redo target.
        let redo_stack = vec![furthest_redo, next_redo];

        let labels = redo_history_labels(&redo_stack, &current);

        assert_eq!(labels, vec!["+1 added".to_owned(), "1 edited".to_owned()]);
    }

    #[test]
    fn redo_history_labels_is_empty_for_an_empty_stack() {
        assert!(redo_history_labels::<Vec<Item>>(&[], &one_item("a")).is_empty());
    }

    #[test]
    fn items_in_screen_rect_keeps_only_points_inside_the_rectangle() {
        let item_ids = ids(&["a", "b", "c"]);
        let points = vec![
            (item_ids[0].clone(), Vec3::new(5.0, 5.0, 0.0)), // inside
            (item_ids[1].clone(), Vec3::new(50.0, 50.0, 0.0)), // outside
            (item_ids[2].clone(), Vec3::new(0.0, 0.0, 0.0)), // on the corner: inside
        ];
        let project = |v: Vec3| Some((v.x, v.y));

        let selected = items_in_screen_rect(project, points.into_iter(), (0.0, 0.0), (10.0, 10.0));

        assert_eq!(selected, vec![item_ids[0].clone(), item_ids[2].clone()]);
    }

    #[test]
    fn items_in_screen_rect_skips_points_that_fail_to_project() {
        let item_ids = ids(&["a"]);
        let points = vec![(item_ids[0].clone(), Vec3::new(5.0, 5.0, 0.0))];
        let project = |_: Vec3| None;

        let selected = items_in_screen_rect(project, points.into_iter(), (0.0, 0.0), (10.0, 10.0));

        assert!(selected.is_empty());
    }

    #[test]
    fn region_counts_for_tallies_every_item_by_quadrant_and_vertical() {
        let items = vec![
            Item::new("a", "A", "Rust", Position::new(1.0, 1.0, 1.0)), // NE, Up
            Item::new("b", "B", "Rust", Position::new(1.0, -1.0, 1.0)), // NE, Down
            Item::new("c", "C", "Rust", Position::new(-1.0, 1.0, 1.0)), // NW, Up
            Item::new("d", "D", "Rust", Position::new(1.0, 1.0, -1.0)), // SE, Up
        ];

        let counts = region_counts_for(&items);

        assert_eq!(counts.north_east, 2);
        assert_eq!(counts.north_west, 1);
        assert_eq!(counts.south_east, 1);
        assert_eq!(counts.south_west, 0);
        assert_eq!(counts.up, 3);
        assert_eq!(counts.down, 1);
    }

    #[test]
    fn filter_hides_something_new_is_false_when_nothing_changed() {
        let filter = RegionFilter::default();
        assert!(!filter_hides_something_new(filter, filter));
    }

    #[test]
    fn filter_hides_something_new_is_true_when_hiding_a_region() {
        let before = RegionFilter::default();
        let after = RegionFilter {
            north_east: false,
            ..before
        };
        assert!(filter_hides_something_new(before, after));
    }

    #[test]
    fn filter_hides_something_new_is_false_when_only_unhiding() {
        let before = RegionFilter {
            north_east: false,
            north_west: false,
            ..RegionFilter::default()
        };
        // Both quadrants regain visibility, nothing newly hidden.
        let after = RegionFilter::default();
        assert!(!filter_hides_something_new(before, after));
    }

    #[test]
    fn filter_hides_something_new_is_true_when_isolating_a_different_quadrant() {
        // "only" on North-West after North-East was previously isolated:
        // North-West is unhidden, but North-East just became hidden too.
        let before = RegionFilter {
            north_east: true,
            north_west: false,
            south_east: false,
            south_west: false,
            ..RegionFilter::default()
        };
        let after = RegionFilter {
            north_east: false,
            north_west: true,
            south_east: false,
            south_west: false,
            ..RegionFilter::default()
        };
        assert!(filter_hides_something_new(before, after));
    }

    #[test]
    fn numeric_buckets_for_returns_none_for_a_non_numeric_property() {
        let mut values = BTreeMap::new();
        values.insert("backend".to_owned(), 3);
        values.insert("frontend".to_owned(), 2);
        assert!(numeric_buckets_for(&values, DEFAULT_NUMERIC_BUCKET_COUNT).is_none());
    }

    #[test]
    fn numeric_buckets_for_returns_none_when_every_value_is_empty() {
        let mut values = BTreeMap::new();
        values.insert(String::new(), 5);
        assert!(numeric_buckets_for(&values, DEFAULT_NUMERIC_BUCKET_COUNT).is_none());
    }

    #[test]
    fn numeric_buckets_for_skips_empty_values_without_disqualifying() {
        let mut values = BTreeMap::new();
        values.insert(String::new(), 2);
        values.insert("10".to_owned(), 1);
        assert!(numeric_buckets_for(&values, DEFAULT_NUMERIC_BUCKET_COUNT).is_some());
    }

    #[test]
    fn numeric_buckets_for_collapses_to_one_bucket_when_every_value_matches() {
        let mut values = BTreeMap::new();
        values.insert("2200".to_owned(), 4);
        let buckets = numeric_buckets_for(&values, DEFAULT_NUMERIC_BUCKET_COUNT).unwrap();
        assert_eq!(buckets.len(), 1);
        assert!(buckets[0].low <= 2200.0 && buckets[0].high >= 2200.0);
        assert_eq!(buckets[0].count, 4);
    }

    #[test]
    fn numeric_buckets_for_uses_round_boundaries_not_raw_division() {
        // 0..=1000 split ~5 ways by raw division gives ugly steps of 200
        // (fine, already round) — use a range where naive division would
        // produce an obviously non-round step, and check the boundaries
        // actually land on multiples of a "nice" step instead.
        let mut values = BTreeMap::new();
        values.insert("0".to_owned(), 1);
        values.insert("640".to_owned(), 1);
        let buckets = numeric_buckets_for(&values, DEFAULT_NUMERIC_BUCKET_COUNT).unwrap();
        // 640 / 5 = 128 raw; the nice step should snap to 100 or 200, not
        // 128.
        let step = buckets[0].high - buckets[0].low;
        assert!(step == 100.0 || step == 200.0, "unexpected step: {step}");
    }

    #[test]
    fn numeric_buckets_for_respects_a_smaller_requested_bucket_count() {
        let mut values = BTreeMap::new();
        values.insert("0".to_owned(), 1);
        values.insert("1000".to_owned(), 1);
        let many = numeric_buckets_for(&values, 10).unwrap();
        let few = numeric_buckets_for(&values, 2).unwrap();
        assert!(few.len() <= many.len());
    }

    #[test]
    fn numeric_buckets_for_spreads_values_across_the_observed_range() {
        let mut values = BTreeMap::new();
        values.insert("0".to_owned(), 1);
        values.insert("100".to_owned(), 1);
        let buckets = numeric_buckets_for(&values, DEFAULT_NUMERIC_BUCKET_COUNT).unwrap();
        // Lowest and highest values land in the first and last bucket.
        assert_eq!(buckets.first().unwrap().values, vec!["0".to_owned()]);
        assert_eq!(buckets.last().unwrap().values, vec!["100".to_owned()]);
        let total: usize = buckets.iter().map(|bucket| bucket.count).sum();
        assert_eq!(total, 2);
    }

    #[test]
    fn numeric_buckets_for_drops_empty_buckets() {
        let mut values = BTreeMap::new();
        // Two tight clusters far apart — the middle buckets should have
        // nothing land in them and not show up at all.
        values.insert("0".to_owned(), 1);
        values.insert("1".to_owned(), 1);
        values.insert("1000".to_owned(), 1);
        let buckets = numeric_buckets_for(&values, DEFAULT_NUMERIC_BUCKET_COUNT).unwrap();
        assert!(buckets.iter().all(|bucket| bucket.count > 0));
    }

    #[test]
    fn numeric_average_weights_by_item_count() {
        let mut values = BTreeMap::new();
        values.insert("0".to_owned(), 3);
        values.insert("100".to_owned(), 1);
        // (0*3 + 100*1) / 4 = 25, not the unweighted (0+100)/2 = 50.
        assert_eq!(numeric_average(&values), Some(25.0));
    }

    #[test]
    fn numeric_average_skips_empty_values() {
        let mut values = BTreeMap::new();
        values.insert(String::new(), 5);
        values.insert("10".to_owned(), 1);
        assert_eq!(numeric_average(&values), Some(10.0));
    }

    #[test]
    fn numeric_average_is_none_for_a_non_numeric_property() {
        let mut values = BTreeMap::new();
        values.insert("backend".to_owned(), 3);
        assert_eq!(numeric_average(&values), None);
    }

    #[test]
    fn numeric_average_is_none_when_every_value_is_empty() {
        let mut values = BTreeMap::new();
        values.insert(String::new(), 4);
        assert_eq!(numeric_average(&values), None);
    }

    #[test]
    fn hidden_numeric_bucket_identity_does_not_leak_across_a_bucket_count_change() {
        // Dense enough that every bucket below actually gets at least
        // one value (so none get dropped by `numeric_buckets_for`'s
        // empty-bucket pruning), for both bucket counts exercised here.
        let mut values = BTreeMap::new();
        let mut v = 0;
        while v <= 300 {
            values.insert(v.to_string(), 1);
            v += 25;
        }

        // Six 50-wide buckets: [0,50) [50,100) [100,150) [150,200)
        // [200,250) [250,300].
        let finer = numeric_buckets_for(&values, 10).unwrap();
        // Three 100-wide buckets: [0,100) [100,200) [200,300].
        let coarser = numeric_buckets_for(&values, 3).unwrap();
        assert_eq!(finer.len(), 6);
        assert_eq!(coarser.len(), 3);

        // `finer[2]` is `[100, 150)` and `coarser[1]` is `[100, 200)` —
        // sharing the same `low` (100.0) while covering different spans,
        // exactly the case that makes `low` alone an unsafe identity:
        // hiding `finer[2]` must not also hide `coarser[1]` just because
        // their starting bounds happen to coincide.
        assert_eq!(finer[2].low, coarser[1].low);
        assert_ne!(finer[2].high, coarser[1].high);

        let hidden_bound = (finer[2].low.to_bits(), finer[2].high.to_bits());

        // A hidden-bucket entry keyed by *position* (`2`, as
        // `State::hidden_numeric_buckets` used to store it) would wrongly
        // keep matching whatever range landed at index 2 after the
        // bucket count changed (here, `[200, 300]`) — and one keyed by
        // `low` alone would wrongly match `coarser[1]` too. Keyed by the
        // full `(low, high)` bounds instead (what it actually stores
        // now — see its doc comment), the stale entry correctly stops
        // matching anything in the new layout.
        assert!(
            coarser
                .iter()
                .all(|bucket| (bucket.low.to_bits(), bucket.high.to_bits()) != hidden_bound)
        );
    }

    /// A state for two items, one of which lacks the other's `role`, saving
    /// to `path`. Tests finish saves by hand with the result they want, so
    /// most pass a path where the real write can only fail.
    fn saving_state(path: &Path, load_report: LoadReport) -> State {
        let items: ItemMap = [
            Item::new("a", "Alpha", "Rust", Position::new(0.0, 0.0, 0.0))
                .with_property("role", "scanner")
                .with_property("note", ""),
            Item::new("b", "Beta", "Go", Position::new(1.0, 1.0, 1.0)),
        ]
        .into_iter()
        .collect();
        let config = RenderConfig {
            save_path: Some(path.to_owned()),
            load_report,
            ..RenderConfig::default()
        };
        State::new(&items, config, "test", (800.0, 600.0))
    }

    /// A report with one problem, from actually loading a damaged file.
    fn lossy_report() -> LoadReport {
        let path = std::env::temp_dir().join(format!("dcv_lossy_{}.csv", std::process::id()));
        std::fs::write(&path, "id,x\na,oops\n").unwrap();
        let (_, report) = ItemMap::load_from_csv_file_with_report(&path).unwrap();
        std::fs::remove_file(&path).ok();
        report
    }

    #[test]
    fn backfilled_blanks_are_neither_changes_nor_written_out() {
        let mut state = saving_state(Path::new("no-such-dir/items.json"), LoadReport::default());
        // The panels do see the shared key on every item...
        let b = |map: &ItemMap| map.get(&ItemId::from("b")).unwrap().properties().clone();
        assert!(
            state
                .items
                .iter()
                .all(|item| item.properties().contains_key("role"))
        );
        // ...but the data doesn't, while a blank from the file is kept.
        assert!(!state.has_unsaved_changes());
        assert!(b(&state.item_map()).is_empty());
        let a = state.item_map().get(&ItemId::from("a")).unwrap().clone();
        assert_eq!(a.properties().get("note").map(String::as_str), Some(""));

        *state.items[0].name_mut() = "Renamed".to_owned();
        assert!(state.has_unsaved_changes());
    }

    #[test]
    fn an_edit_made_during_a_save_still_counts_as_unsaved() {
        let mut state = saving_state(Path::new("no-such-dir/items.json"), LoadReport::default());
        *state.items[0].name_mut() = "First".to_owned();
        let _ = state.save_to_disk();
        *state.items[0].name_mut() = "Second".to_owned();
        state.finish_save(Ok(2));
        assert!(state.has_unsaved_changes());

        let _ = state.save_to_disk();
        state.finish_save(Ok(2));
        assert!(!state.has_unsaved_changes());
    }

    #[test]
    fn closing_waits_for_a_running_save_and_asks_about_later_edits() {
        let id = window::Id::unique();
        let mut state = saving_state(Path::new("no-such-dir/items.json"), LoadReport::default());
        assert_eq!(state.request_close(id), Some(id));

        *state.items[0].name_mut() = "First".to_owned();
        let _ = state.save_to_disk();
        assert_eq!(state.request_close(id), None);
        assert!(state.prompt.is_none(), "waiting, not asking");
        *state.items[0].name_mut() = "Second".to_owned();
        state.finish_save(Ok(2));
        assert_eq!(state.resume_close(), None);
        assert!(matches!(state.prompt, Some(Prompt::UnsavedChanges(_))));

        // A failed save doesn't close the window; a finished one does.
        let _ = state.confirm_prompt();
        state.finish_save(Err("disk full".to_owned()));
        assert_eq!(state.resume_close(), None);
        assert!(matches!(state.prompt, Some(Prompt::UnsavedChanges(_))));
        let _ = state.confirm_prompt();
        state.finish_save(Ok(2));
        assert_eq!(state.resume_close(), Some(id));
    }

    #[test]
    fn discarding_returns_the_last_saved_items() {
        let id = window::Id::unique();
        let mut state = saving_state(Path::new("no-such-dir/items.json"), LoadReport::default());
        *state.items[0].name_mut() = "Renamed".to_owned();
        assert_eq!(state.request_close(id), None);
        assert_eq!(state.discard_changes(), Some(id));
        assert_eq!(Some(state.exit_items()), state.saved_items_snapshot);
    }

    #[test]
    fn discarding_also_takes_back_what_the_edits_did_to_the_view_settings() {
        const RED: [f32; 3] = [1.0, 0.0, 0.0];
        const BLUE: [f32; 3] = [0.0, 0.0, 1.0];
        fn edit(state: &mut State, change: impl FnOnce(&mut State)) {
            let baseline = state.begin_change();
            change(state);
            state.finish_change(baseline, None);
        }
        fn rename_tag(state: &mut State, old: &str, new: &str) {
            edit(state, |state| {
                state.tag_name_drafts.insert(old.to_owned(), new.to_owned());
                state.rename_tag(old);
            });
        }
        let start = || {
            let items = [("a", "Rust", "1"), ("b", "Go", "9")].map(|(id, tag, loc)| {
                Item::new(id, id, tag, Position::new(0.0, 0.0, 0.0)).with_property("loc", loc)
            });
            let config = RenderConfig {
                save_path: Some(PathBuf::from("no-such-dir/items.json")),
                ..RenderConfig::default()
            };
            let items = items.into_iter().collect();
            let mut state = State::new(&items, config, "t", (800.0, 600.0));
            state.custom_colors.insert("Rust".to_owned(), RED);
            let colors = HashMap::from([("1".to_owned(), RED)]);
            state.property_value_colors.insert("loc".to_owned(), colors);
            state.set_gradient_style("loc", GradientStyle::default());
            state
        };
        let discard = |state: &mut State| {
            let id = window::Id::unique();
            assert_eq!(state.request_close(id), None);
            assert_eq!(state.discard_changes(), Some(id));
            state.discard_view_changes();
        };
        let original = start().view_settings();

        // Renames and removals, some undone and redone on the way.
        let mut state = start();
        rename_tag(&mut state, "Rust", "Rs");
        edit(&mut state, |state| state.remove_property_key("loc"));
        edit(&mut state, State::undo);
        edit(&mut state, State::undo);
        edit(&mut state, State::redo);
        edit(&mut state, State::redo);
        assert!(state.view_settings() != original);
        discard(&mut state);
        assert!(state.view_settings() == original);

        // Clearing the items takes the gradient along.
        let mut state = start();
        edit(&mut state, |state| state.items.clear());
        assert!(state.gradient_styles.is_empty());
        discard(&mut state);
        assert!(state.view_settings() == original);

        // What was saved stays, also when it is undone after the save, and
        // so does a color picked since.
        let mut state = start();
        rename_tag(&mut state, "Rust", "Rs");
        let _ = state.save_to_disk();
        rename_tag(&mut state, "Go", "Golang");
        state.finish_save(Ok(2));
        edit(&mut state, State::undo);
        edit(&mut state, State::undo);
        assert_eq!(state.custom_colors.get("Rust"), Some(&RED));
        state.custom_colors.insert("Go".to_owned(), BLUE);
        discard(&mut state);
        let colors = [("Rs".to_owned(), RED), ("Go".to_owned(), BLUE)];
        assert_eq!(state.custom_colors, HashMap::from(colors));
    }

    #[test]
    fn focusing_works_at_very_large_coordinates() {
        for at in [1e6, 1e8, 1.7e9] {
            for (y, z) in [(at, at), (5.0, at), (0.0, 0.0)] {
                let items = [Item::new("a", "a", "T", Position::new(at, y, z))];
                let items = items.into_iter().collect();
                let mut state = State::new(&items, RenderConfig::default(), "t", (800.0, 600.0));
                state.selected_id = Some(ItemId::from("a"));
                state.focus_on_selected();
                let end = state.camera_transition.take().unwrap();
                state.camera.set_target(end.end_target);
                state.camera.set_position(end.end_position);
                let center = state
                    .camera
                    .project_to_screen(end.end_target, (800.0, 600.0));
                let (x, y) = center.unwrap();
                assert!(
                    (x - 400.0).abs() < 20.0 && (y - 300.0).abs() < 20.0,
                    "{at}: {x} {y}"
                );
            }
        }
    }

    #[test]
    fn a_lossy_load_is_only_saved_over_after_confirming() {
        let mut state = saving_state(Path::new("no-such-dir/items.csv"), lossy_report());
        assert!(matches!(state.prompt, Some(Prompt::LoadIssues)));
        let _ = state.confirm_prompt();

        let _ = state.save_to_disk();
        assert!(matches!(state.prompt, Some(Prompt::LossySave)));
        assert!(matches!(state.save_status, SaveStatus::Idle));

        let _ = state.confirm_prompt();
        assert!(matches!(state.save_status, SaveStatus::InProgress));
        state.finish_save(Ok(2));
        assert!(!state.is_source_lossy());
    }

    #[test]
    fn export_asks_before_replacing_a_file_and_knows_the_source() {
        let dir = std::env::temp_dir().join(format!("dcv_export_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let source = dir.join("items.json");
        let other = dir.join("other.json");
        std::fs::write(&source, "[]").unwrap();
        std::fs::write(&other, "[]").unwrap();
        let mut state = saving_state(&source, LoadReport::default());

        state.export_path_draft = "no-such-dir/new.json".to_owned();
        let _ = state.export_visible();
        assert!(state.prompt.is_none());
        state.finish_export(Ok(2));

        state.export_path_draft = other.display().to_string();
        let _ = state.export_visible();
        assert!(matches!(
            state.prompt,
            Some(Prompt::OverwriteExport {
                is_source: false,
                ..
            })
        ));

        // The source under another spelling, with one item filtered out.
        state.hidden_tags.insert("Go".to_owned());
        state.export_path_draft = dir.join(".").join("items.json").display().to_string();
        let _ = state.export_visible();
        assert!(matches!(
            state.prompt,
            Some(Prompt::OverwriteExport {
                is_source: true,
                ..
            })
        ));
        let _ = state.confirm_prompt();
        state.finish_export(Ok(1));
        for _ in 0..500 {
            if ItemMap::load_from_file(&source).is_ok_and(|map| map.len() == 1) {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(ItemMap::load_from_file(&source).unwrap().len(), 1);
        std::fs::remove_dir_all(&dir).ok();
        assert!(
            state.has_unsaved_changes(),
            "the hidden item is no longer in the source"
        );
    }

    #[test]
    fn a_screenshot_asks_before_replacing_a_file() {
        let dir = std::env::temp_dir().join(format!("dcv_screenshot_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let existing = dir.join("shot.png");
        std::fs::write(&existing, "original").unwrap();
        let picture = || window::Screenshot::new(vec![0u8; 4], iced::Size::new(1, 1), 1.0);
        let mut state = saving_state(Path::new("no-such-dir/items.json"), LoadReport::default());

        state.screenshot_path_draft = "no-such-dir/new.png".to_owned();
        let _ = state.save_screenshot(picture());
        assert!(state.prompt.is_none());
        assert!(matches!(state.screenshot_status, SaveStatus::InProgress));

        state.screenshot_path_draft = existing.display().to_string();
        let _ = state.save_screenshot(picture());
        assert!(matches!(
            &state.prompt,
            Some(Prompt::OverwriteScreenshot { path, .. }) if *path == existing
        ));
        // Cancelling only clears the prompt, so nothing may look busy.
        assert!(matches!(state.screenshot_status, SaveStatus::Idle));
        assert_eq!(std::fs::read(&existing).unwrap(), b"original");

        let _ = state.confirm_prompt();
        assert!(state.prompt.is_none());
        assert!(matches!(state.screenshot_status, SaveStatus::InProgress));

        // A question that is already open isn't replaced by this one.
        state.prompt = Some(Prompt::UnsavedChanges(window::Id::unique()));
        let _ = state.save_screenshot(picture());
        assert!(matches!(state.prompt, Some(Prompt::UnsavedChanges(_))));
        assert!(matches!(state.screenshot_status, SaveStatus::Error(_)));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn merge_items_overwrites_an_existing_id_in_place() {
        let mut items = vec![
            Item::new("a", "Alpha", "Rust", Position::new(0.0, 0.0, 0.0)),
            Item::new("b", "Beta", "Go", Position::new(1.0, 1.0, 1.0)),
        ];
        let mut loaded = ItemMap::new();
        loaded.push(Item::new(
            "a",
            "Alpha v2",
            "Python",
            Position::new(9.0, 9.0, 9.0),
        ));

        merge_items(&mut items, &loaded);

        assert_eq!(items.len(), 2);
        let a = items.iter().find(|item| item.id() == &ItemId::from("a"));
        assert_eq!(a.unwrap().name(), "Alpha v2");
    }

    #[test]
    fn merge_items_appends_a_new_id() {
        let mut items = vec![Item::new(
            "a",
            "Alpha",
            "Rust",
            Position::new(0.0, 0.0, 0.0),
        )];
        let mut loaded = ItemMap::new();
        loaded.push(Item::new("c", "Gamma", "Go", Position::new(2.0, 2.0, 2.0)));

        merge_items(&mut items, &loaded);

        assert_eq!(items.len(), 2);
        assert!(items.iter().any(|item| item.id() == &ItemId::from("c")));
    }

    /// The plain way to merge, whose results `merge_items` must keep.
    fn merge_items_one_by_one(items: &mut Vec<Item>, loaded: &ItemMap) {
        for item in loaded.iter() {
            match items.iter_mut().find(|existing| existing.id() == item.id()) {
                Some(existing) => *existing = item.clone(),
                None => items.push(item.clone()),
            }
        }
    }

    #[test]
    fn merge_items_equals_merging_one_by_one() {
        // xorshift, so that a failure is repeatable.
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut random = move |below: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % below
        };
        for round in 0..500 {
            let ids = 1 + random(40);
            let mut item = |name: String| {
                let id = random(ids).to_string();
                Item::new(id, name, "T", Position::new(random(9) as f32, 0.0, 0.0))
            };
            // Ids repeat within `items` too: only the first one is overwritten.
            let mut items: Vec<Item> = (0..round % 30).map(|n| item(format!("old {n}"))).collect();
            let mut loaded = ItemMap::new();
            for n in 0..round % 23 {
                loaded.push(item(format!("new {n}")));
            }
            let mut expected = items.clone();
            merge_items_one_by_one(&mut expected, &loaded);
            merge_items(&mut items, &loaded);
            assert_eq!(items, expected, "round {round}");
        }
    }

    #[test]
    fn merging_the_largest_map_is_quick() {
        let item = |n: u32| Item::new(format!("item-{n}"), "", "T", Position::new(0.0, 0.0, 0.0));
        let mut items: Vec<Item> = (0..100_000).map(item).collect();
        let mut loaded = ItemMap::new();
        for n in 50_000..150_000 {
            loaded.push(item(n));
        }

        // Takes a fraction of a second, but minutes if every pair is compared.
        let started = Instant::now();
        merge_items(&mut items, &loaded);
        assert!(started.elapsed() < Duration::from_secs(10));
        assert_eq!(items.len(), 150_000);
    }

    #[test]
    fn is_csv_path_recognizes_the_csv_extension_case_insensitively() {
        assert!(is_csv_path(Path::new("export.csv")));
        assert!(is_csv_path(Path::new("export.CSV")));
        assert!(is_csv_path(Path::new("nested/dir/export.Csv")));
    }

    #[test]
    fn is_csv_path_treats_anything_else_as_json() {
        assert!(!is_csv_path(Path::new("items.json")));
        assert!(!is_csv_path(Path::new("no_extension")));
        assert!(!is_csv_path(Path::new("items.csv.json")));
    }

    #[test]
    fn backfill_property_keys_gives_every_item_every_key_seen_anywhere() {
        let mut items = vec![
            Item::new("a", "A", "Rust", Position::new(0.0, 0.0, 0.0)).with_property("role", "x"),
            Item::new("b", "B", "Go", Position::new(0.0, 0.0, 0.0)).with_property("team", "y"),
        ];

        let keys = backfill_property_keys(&mut items);

        assert_eq!(keys, BTreeSet::from(["role".to_owned(), "team".to_owned()]));
        assert_eq!(
            items[0].properties().get("team").map(String::as_str),
            Some("")
        );
        assert_eq!(
            items[1].properties().get("role").map(String::as_str),
            Some("")
        );
    }

    #[test]
    fn backfill_property_keys_does_not_overwrite_an_existing_value() {
        let mut items = vec![
            Item::new("a", "A", "Rust", Position::new(0.0, 0.0, 0.0)).with_property("role", "x"),
            Item::new("b", "B", "Go", Position::new(0.0, 0.0, 0.0)).with_property("role", "y"),
        ];

        backfill_property_keys(&mut items);

        assert_eq!(
            items[0].properties().get("role").map(String::as_str),
            Some("x")
        );
        assert_eq!(
            items[1].properties().get("role").map(String::as_str),
            Some("y")
        );
    }

    #[test]
    fn backfill_property_keys_is_a_noop_the_second_time() {
        let mut items = vec![
            Item::new("a", "A", "Rust", Position::new(0.0, 0.0, 0.0)).with_property("role", "x"),
            Item::new("b", "B", "Go", Position::new(0.0, 0.0, 0.0)),
        ];

        backfill_property_keys(&mut items);
        let after_first = items.clone();
        backfill_property_keys(&mut items);

        assert_eq!(items, after_first);
    }

    #[test]
    fn numeric_buckets_for_returns_none_when_range_overflows_f64() {
        let values = BTreeMap::from([("-1e308".to_owned(), 1), ("1e308".to_owned(), 1)]);
        assert!(numeric_buckets_for(&values, 5).is_none());
    }

    #[test]
    fn ray_sphere_hit_is_exact_far_away() {
        for distance in [1e2, 1e4, 1e6, 1e7] {
            let origin = Vec3::new(0.0, 0.0, distance);
            let hit = |x: f32| ray_sphere_hit(origin, -Vec3::Z, Vec3::new(x, 0.0, 0.0), 0.6);
            assert!(hit(0.5).is_some(), "missed at {distance}");
            assert!(hit(0.7).is_none(), "hit at {distance}");
        }
    }

    #[test]
    fn compass_reach_covers_data_away_from_the_origin() {
        let items = [100.0, 109.0].map(|x| Item::new("i", "i", "T", Position::new(x, 0.0, 50.0)));
        assert!(compass_reach_for(&items) >= Vec3::new(109.0, 0.0, 50.0).length());
    }

    #[test]
    fn fresh_item_id_skips_ids_that_only_a_link_still_names() {
        let mut item = Item::new("a", "a", "T", Position::new(0.0, 0.0, 0.0));
        item.links_mut().push(ItemId::from("added-1"));
        let mut ordinal = 1;
        assert_eq!(fresh_item_id(&[item], &mut ordinal, "added"), "added-2");
    }

    #[test]
    fn moving_a_setting_back_keeps_what_changed_since() {
        let mut colors: HashMap<String, u8> = [("a".to_owned(), 1), ("b".to_owned(), 2)].into();
        let before = colors.clone();
        let moved = move_setting(&mut colors, "a", "b");
        assert_eq!(colors, [("b".to_owned(), 1)].into());
        let mut unchanged = colors.clone();
        move_setting_back(&mut unchanged, "a", "b", moved.clone());
        assert_eq!(unchanged, before);
        colors.insert("b".to_owned(), 9);
        move_setting_back(&mut colors, "a", "b", moved);
        assert_eq!(colors, [("a".to_owned(), 9), ("b".to_owned(), 2)].into());
    }

    #[test]
    fn a_screenshot_is_written_whole() {
        let path = std::env::temp_dir().join(format!("dcv_shot_{}.png", std::process::id()));
        let pixels: Vec<u8> = (0..4 * 3 * 2).collect();
        let screenshot = window::Screenshot::new(pixels.clone(), iced::Size::new(3, 2), 1.0);
        std::fs::write(&path, "previous").unwrap();
        write_png(&path, &screenshot).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        std::fs::remove_file(&path).ok();
        let image = image::load_from_memory(&bytes).unwrap().into_rgba8();
        assert_eq!((image.width(), image.height()), (3, 2));
        assert_eq!(image.into_raw(), pixels);
    }
}
