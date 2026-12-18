//! Application state: the item data, every filter/selection/draft the
//! panels edit, the camera, and the derived data (counts, buckets,
//! colors) plus scene geometry the view and the GPU draw from.
//! Adapted from `net_rf_mapper`'s `State` — the orbit/free-fly camera
//! passthroughs are structurally the same; GPU resources now live in
//! the `scene` module, owned by the `iced` renderer, and every change goes
//! through `State::begin_change`/`State::finish_change`, which
//! rebuild what's derived and record the undo history.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use glam::Vec3;
use iced::widget::text_editor;
use iced::{Task, window};

use crate::model::{
    AxisLabels, Item, ItemId, ItemMap, Position, Quadrant, RegionFilter, RegionLabels, Vertical,
    bounding_box_of, quadrant_of, tag_color, vertical_of,
};
use crate::ollama::{self, GeneratedItem};

use super::{
    camera::{AspectRatio, Camera},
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
};

/// World-space radius (cube half-extent doubled) used for the ray-sphere
/// pick test — generous enough to make small cubes easy to click.
const PICK_RADIUS: f32 = 0.6;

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
/// returned) until landing on one not already used by `items`. A loaded
/// `ItemMap` is caller-supplied and may already contain ids in this
/// exact `prefix-N` shape (e.g. a file this same app previously saved
/// items into under a different session), so a purely monotonic counter
/// seeded from `items.len()` isn't guaranteed collision-free on its own
/// — colliding would silently produce two items sharing one id in
/// `self.items` (a plain `Vec`, unlike `ItemMap`, so nothing else
/// enforces uniqueness), breaking every id-keyed lookup (selection,
/// picking, deletion) between them.
fn fresh_item_id(items: &[Item], next_ordinal: &mut u64, prefix: &str) -> String {
    let existing: HashSet<&str> = items.iter().map(|item| item.id().as_str()).collect();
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
    for item in loaded.iter() {
        match items.iter_mut().find(|existing| existing.id() == item.id()) {
            Some(existing) => *existing = item.clone(),
            None => items.push(item.clone()),
        }
    }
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
fn step_history(
    from: &mut Vec<Vec<Item>>,
    to: &mut Vec<Vec<Item>>,
    current: Vec<Item>,
) -> Option<Vec<Item>> {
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
fn record_undo_step(
    undo_stack: &mut Vec<Vec<Item>>,
    redo_stack: &mut Vec<Vec<Item>>,
    before: Vec<Item>,
    current: &[Item],
) {
    if before.as_slice() != current {
        push_capped(undo_stack, before, MAX_UNDO_STEPS);
        redo_stack.clear();
    }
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
fn undo_history_labels(undo_stack: &[Vec<Item>], current: &[Item]) -> Vec<String> {
    let mut labels = Vec::with_capacity(undo_stack.len());
    let mut next = current;
    for step in undo_stack.iter().rev() {
        labels.push(describe_change(step, next));
        next = step;
    }
    labels
}

/// The "Redo" counterpart to [`undo_history_labels`] — `redo_stack` is
/// already ordered next-redo-first (`Vec::pop`, used by [`step_history`],
/// takes from the back), so no reversal of the *pairing* is needed, only
/// of the iteration order to walk from the back. Row `i` corresponds to
/// [`State::redo_to`] with `i + 1`.
fn redo_history_labels(redo_stack: &[Vec<Item>], current: &[Item]) -> Vec<String> {
    let mut labels = Vec::with_capacity(redo_stack.len());
    let mut previous = current;
    for step in redo_stack.iter().rev() {
        labels.push(describe_change(previous, step));
        previous = step;
    }
    labels
}

/// A sane default compass-arm reach for an empty or single-point map.
const DEFAULT_COMPASS_REACH: f32 = 6.0;

fn compass_reach_for(items: &[Item]) -> f32 {
    bounding_box_of(items.iter().map(Item::position))
        .map(|bbox| bbox.radius().max(DEFAULT_COMPASS_REACH))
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
fn run_blocking<T: Send + 'static>(
    f: impl FnOnce() -> T + Send + 'static,
) -> impl Future<Output = Option<T>> + Send + 'static {
    let (tx, rx) = iced::futures::channel::oneshot::channel();
    std::thread::spawn(move || {
        let _ = tx.send(f());
    });
    async move { rx.await.ok() }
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
    saved_items_snapshot: Option<Vec<Item>>,
    pub(super) window_base_title: String,
    /// The bulk-edit selection (Ctrl+click, Ctrl+drag) — separate from
    /// `selected_id`/`compare_id`, and like them not part of undo history.
    pub(super) multi_selected: HashSet<ItemId>,
    multi_select_anchor: Option<ItemId>,
    /// An in-progress Ctrl+drag box-select, as viewport-space
    /// `(start, current)` corners.
    pub(super) box_select_drag: Option<((f32, f32), (f32, f32))>,
    undo_stack: Vec<Vec<Item>>,
    redo_stack: Vec<Vec<Item>>,
    /// Set by undo/redo so [`State::finish_change`] doesn't record their
    /// own item-list swap as a fresh edit (which would push the pre-undo
    /// state straight back and wipe the redo stack).
    history_jumped: bool,

    pub(super) axis_labels: AxisLabels,
    pub(super) region_labels: RegionLabels,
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
    /// Id of the in-flight generation request, if any. "Cancel" can't
    /// stop the blocking request already running; it clears this, so the
    /// result is dropped when it eventually arrives.
    pub(super) generation_request: Option<u64>,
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
    pub(super) screenshot_path_draft: String,
    pub(super) screenshot_status: SaveStatus,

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

/// What [`State::finish_change`] compares against to decide whether the
/// handled message edited the items (an undo step) or hid a region (a
/// camera reframe).
pub(super) struct ChangeBaseline {
    items: Vec<Item>,
    filter: RegionFilter,
}

fn ray_sphere_hit(origin: Vec3, direction: Vec3, center: Vec3, radius: f32) -> Option<f32> {
    let offset = origin - center;
    let b = offset.dot(direction);
    let c = offset.length_squared() - radius * radius;
    let discriminant = b * b - c;

    if discriminant < 0.0 {
        return None;
    }

    let t = -b - discriminant.sqrt();
    if t >= 0.0 {
        return Some(t);
    }
    let t_far = -b + discriminant.sqrt();
    (t_far >= 0.0).then_some(t_far)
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
pub(super) struct CameraBookmark {
    pub(super) name: String,
    position: Vec3,
    target: Vec3,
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
pub(super) struct FilterPreset {
    pub(super) name: String,
    filter: RegionFilter,
    hidden_tags: HashSet<String>,
    hidden_property_values: HashMap<String, HashSet<String>>,
    hidden_numeric_buckets: HashMap<String, HashSet<(u64, u64)>>,
    numeric_bucket_counts: HashMap<String, usize>,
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
#[derive(Clone, Copy, PartialEq)]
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
        let mut items: Vec<Item> = items.iter().cloned().collect();
        backfill_property_keys(&mut items);
        let saved_items_snapshot = render_config.save_path.is_some().then(|| items.clone());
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
            window_base_title: window_title.to_owned(),
            multi_selected: HashSet::new(),
            multi_select_anchor: None,
            box_select_drag: None,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            history_jumped: false,
            axis_labels: render_config.axis_labels,
            region_labels: render_config.region_labels,
            show_axis_labels_panel: false,
            editing_selected: false,
            new_item_form: NewItemForm::default(),
            new_property_form: NewPropertyForm::default(),
            bulk_edit_form: BulkEditForm::default(),
            settings: SettingsForm::default(),
            generation_status: GenerationStatus::Idle,
            generation_request: None,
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
            screenshot_path_draft: String::new(),
            screenshot_status: SaveStatus::Idle,
            bookmarks: Vec::new(),
            bookmark_name_draft: String::new(),
            filter_presets: Vec::new(),
            filter_preset_name_draft: String::new(),
            camera_transition: None,
        };
        state.refresh();
        state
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
    /// [`ItemMap`] — what [`crate::renderer::run`] returns on exit.
    pub fn item_map(&self) -> ItemMap {
        self.items.iter().cloned().collect()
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
    pub(super) fn save_to_disk(&mut self) -> Task<Message> {
        let Some(path) = self.save_path.clone() else {
            return Task::none();
        };
        if matches!(self.save_status, SaveStatus::InProgress) {
            return Task::none();
        }

        let map = self.item_map();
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
                // The snapshot is of the items as they are *now*, not as
                // they were when the save started; an edit made while it
                // ran would show as saved. Same window the original had.
                self.saved_items_snapshot = Some(self.items.clone());
            }
            Err(err) => {
                log::warn!("save failed: {err}");
                self.save_status = SaveStatus::Error(err);
            }
        }
    }

    /// Writes only the currently-visible items to `export_path_draft` in
    /// the background — "Export visible items...".
    pub(super) fn export_visible(&mut self) -> Task<Message> {
        let path = self.export_path_draft.trim().to_owned();
        if path.is_empty() {
            self.export_status = SaveStatus::Error("enter a file path first".to_owned());
            return Task::none();
        }
        if matches!(self.export_status, SaveStatus::InProgress) {
            return Task::none();
        }

        let visible: ItemMap = self
            .items
            .iter()
            .filter(|item| self.is_visible(item))
            .cloned()
            .collect();

        log::debug!("exporting {} visible items to {path}", visible.len());
        self.export_status = SaveStatus::InProgress;
        Task::perform(
            run_blocking(move || {
                if is_csv_path(Path::new(&path)) {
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
    /// result by id, as one undoable edit.
    pub(super) fn import_from(&mut self) -> Task<Message> {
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
                    ItemMap::load_from_csv_file(&path)
                } else {
                    ItemMap::load_from_file(&path)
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

    pub(super) fn finish_import(&mut self, result: Result<ItemMap, String>) {
        match result {
            Ok(loaded) => {
                let count = loaded.len();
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
    pub(super) fn finish_generation(
        &mut self,
        id: u64,
        result: Result<Vec<GeneratedItem>, String>,
    ) {
        if self.generation_request != Some(id) {
            return;
        }
        self.generation_request = None;

        let generated = match result {
            Ok(generated) => generated,
            Err(err) => {
                log::warn!("generation failed: {err}");
                self.generation_status = GenerationStatus::Error(err);
                return;
            }
        };

        let count = generated.len();
        if self.settings.replace_existing {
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

        log::debug!("generation finished: {count} items");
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

    /// Encodes `screenshot` as a PNG at `screenshot_path_draft`, in the
    /// background.
    pub(super) fn save_screenshot(&mut self, screenshot: window::Screenshot) -> Task<Message> {
        let path = self.screenshot_path_draft.trim().to_owned();
        Task::perform(
            run_blocking(move || {
                image::save_buffer_with_format(
                    &path,
                    &screenshot.rgba,
                    screenshot.size.width,
                    screenshot.size.height,
                    image::ColorType::Rgba8,
                    image::ImageFormat::Png,
                )
                .map(|()| screenshot.rgba.len())
                .map_err(|err| format!("screenshot failed: {err}"))
            }),
            |result| {
                Message::ScreenshotSaved(
                    result
                        .unwrap_or_else(|| Err("screenshot thread ended unexpectedly".to_owned())),
                )
            },
        )
    }

    pub(super) fn finish_screenshot(&mut self, result: Result<usize, String>) {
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
    /// Only `position`/`target` are eased in — [`Camera::framing`]'s
    /// `znear`/`zfar` are computed generously enough (`zfar` in
    /// particular never shrinks below a fixed, large floor) that leaving
    /// them at whatever the *current* camera already has for the
    /// duration of the move, only picking up the destination's exact
    /// values once it lands, isn't visibly different from animating them
    /// too — and skips having to interpolate a clip-plane pair that's
    /// otherwise meaningless to blend between two very differently-sized
    /// framings.
    fn frame_camera_on(&mut self, positions: impl Iterator<Item = Position>) -> Option<()> {
        let aspect = self.camera.aspect();
        let bbox = bounding_box_of(positions)?;
        let destination = Camera::framing(aspect, bbox);
        let radius = bbox.radius();
        let dist = (destination.position() - destination.target()).length();
        let zfar = (((f64::from(dist) + f64::from(radius) * 2.0).max(10_000.0)) * 1.1)
            .min(f64::from(f32::MAX)) as f32;
        let znear = (dist * 1e-4).clamp(1e-3, 0.1);
        self.camera.set_clip_planes(znear, zfar);
        self.start_camera_transition(destination.position(), destination.target());
        Some(())
    }

    /// The item nearest the camera along the ray through pixel `(x, y)`,
    /// restricted to items currently passing the region filter and
    /// tag visibility toggles — picking never selects something
    /// that isn't actually drawn.
    fn pick_item_at(&self, x: f32, y: f32) -> Option<&Item> {
        let viewport = self.viewport;
        let (origin, direction) = self.camera.screen_ray(x, y, viewport);

        self.items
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
            .filter_map(|item| {
                let center = Vec3::from(item.position().as_array());
                let size_scale = self
                    .cached_size_by_scales
                    .as_ref()
                    .and_then(|(key, scales)| {
                        item.properties().get(key).and_then(|v| scales.get(v))
                    })
                    .copied()
                    .unwrap_or(1.0);
                ray_sphere_hit(
                    origin,
                    direction,
                    center,
                    PICK_RADIUS * self.cube_scale * size_scale,
                )
                .map(|t| (t, item))
            })
            .min_by(|(a, _), (b, _)| a.total_cmp(b))
            .map(|(_, item)| item)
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
    /// no-op with nothing multi-selected.
    fn bulk_move_selected(&mut self, dx: f32, dy: f32, dz: f32) {
        if self.multi_selected.is_empty() {
            return;
        }

        let ids = self.multi_selected.clone();
        for item in &mut self.items {
            if ids.contains(item.id()) {
                let position = item.position_mut();
                position.x += dx;
                position.y += dy;
                position.z += dz;
            }
        }

        log::debug!("bulk-moved {} item(s) by ({dx}, {dy}, {dz})", ids.len());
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
        if let Some(previous) = step_history(
            &mut self.undo_stack,
            &mut self.redo_stack,
            self.items.clone(),
        ) {
            log::debug!("undo: {} -> {} items", self.items.len(), previous.len());
            self.items = previous;
            self.history_jumped = true;
        }
    }

    /// The inverse of [`State::undo`] — `Ctrl+Shift+Z`, or the "Redo"
    /// button. A no-op with nothing to redo (including whenever a fresh
    /// edit has happened since the last undo — see `record_undo_step`).
    pub fn redo(&mut self) {
        if let Some(next) = step_history(
            &mut self.redo_stack,
            &mut self.undo_stack,
            self.items.clone(),
        ) {
            log::debug!("redo: {} -> {} items", self.items.len(), next.len());
            self.items = next;
            self.history_jumped = true;
        }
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
        let focus_dist = FOCUS_DISTANCE * (self.cube_scale * item_scale).max(0.6);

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

    /// Snapshot to take before handling a message that may edit items or
    /// filters; hand it back to [`State::finish_change`] afterwards.
    pub(super) fn begin_change(&self) -> ChangeBaseline {
        ChangeBaseline {
            items: self.items.clone(),
            filter: self.filter,
        }
    }

    /// Finishes one handled message: backfills shared property keys,
    /// records an undo step if the items changed (unless undo/redo itself
    /// did the changing), reframes the camera if a region was newly
    /// hidden, then rebuilds everything derived.
    pub(super) fn finish_change(&mut self, baseline: ChangeBaseline) {
        // Property keys are a schema shared by every item: an edit that
        // introduced one (the Inspector's "Add property", an import) is
        // propagated here, inside the same undo step as the edit itself.
        backfill_property_keys(&mut self.items);

        if self.items != baseline.items {
            self.compass_reach = compass_reach_for(&self.items);
        }
        if !std::mem::take(&mut self.history_jumped) {
            record_undo_step(
                &mut self.undo_stack,
                &mut self.redo_stack,
                baseline.items,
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

        // Bucket state for a property that's no longer numeric would
        // otherwise silently reattach if it became numeric again later.
        self.hidden_numeric_buckets
            .retain(|key, _| numeric_property_buckets.contains_key(key));
        self.numeric_bucket_counts
            .retain(|key, _| numeric_property_buckets.contains_key(key));
        self.gradient_styles
            .retain(|key, _| numeric_property_buckets.contains_key(key));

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

        // A selector naming a key that's gone (or, for "Scale boxes by",
        // stopped being numeric) falls back to its default rather than
        // showing a choice that no longer means anything.
        if self
            .color_by_property
            .as_ref()
            .is_some_and(|key| !property_value_counts.contains_key(key))
        {
            self.color_by_property = None;
        }
        if self
            .size_by_property
            .as_ref()
            .is_some_and(|key| !numeric_property_buckets.contains_key(key))
        {
            self.size_by_property = None;
        }
        if self
            .group_by_property
            .as_ref()
            .is_some_and(|key| !property_value_counts.contains_key(key))
        {
            self.group_by_property = None;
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

        let is_dirty = self
            .saved_items_snapshot
            .as_ref()
            .is_some_and(|saved| saved != &self.items);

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
        // value mapped to its bucket's range label, colored along the
        // same gradient its bucket rows use); a categorical one by exact
        // value, in the same color "Color boxes by" would give it.
        let group_by_value_buckets: Option<HashMap<String, String>> =
            self.group_by_property.as_ref().and_then(|key| {
                let buckets = numeric_property_buckets.get(key)?;
                Some(
                    buckets
                        .iter()
                        .flat_map(|bucket| {
                            let label = bucket_label(bucket);
                            bucket
                                .values
                                .iter()
                                .map(move |value| (value.clone(), label.clone()))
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
                        .map(|bucket| {
                            let t = bucket_gradient_position(buckets, bucket);
                            let color = gradient_color(
                                apply_contrast(t, style.contrast),
                                style.low,
                                style.high,
                            );
                            (bucket_label(bucket), color)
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
        self.hidden_property_values.remove(key);
        self.property_value_colors.remove(key);
        self.property_value_drafts.remove(key);
        self.property_key_drafts.remove(key);
        self.hidden_numeric_buckets.remove(key);
        self.numeric_bucket_counts.remove(key);
        self.gradient_styles.remove(key);
        for selector in [
            &mut self.color_by_property,
            &mut self.size_by_property,
            &mut self.group_by_property,
        ] {
            if selector.as_deref() == Some(key) {
                *selector = None;
            }
        }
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
        if self.hidden_tags.remove(old_name) {
            self.hidden_tags.insert(new_name.clone());
        }
        if let Some(color) = self.custom_colors.remove(old_name) {
            self.custom_colors.insert(new_name, color);
        }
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
        if let Some(hidden) = self.hidden_property_values.get_mut(key)
            && hidden.remove(old_value)
        {
            hidden.insert(new_value.clone());
        }
        if let Some(colors) = self.property_value_colors.get_mut(key)
            && let Some(color) = colors.remove(old_value)
        {
            colors.insert(new_value, color);
        }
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
        fn move_key<V>(map: &mut HashMap<String, V>, old_key: &str, new_key: &str) {
            if let Some(value) = map.remove(old_key) {
                map.insert(new_key.to_owned(), value);
            }
        }
        move_key(&mut self.hidden_property_values, old_key, &new_key);
        move_key(&mut self.property_value_colors, old_key, &new_key);
        move_key(&mut self.property_value_drafts, old_key, &new_key);
        move_key(&mut self.hidden_numeric_buckets, old_key, &new_key);
        move_key(&mut self.numeric_bucket_counts, old_key, &new_key);
        move_key(&mut self.gradient_styles, old_key, &new_key);
        for selector in [
            &mut self.color_by_property,
            &mut self.size_by_property,
            &mut self.group_by_property,
        ] {
            if selector.as_deref() == Some(old_key) {
                *selector = Some(new_key.clone());
            }
        }
        if self.suggest_property_key == old_key {
            self.suggest_property_key = new_key;
        }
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
    /// again.
    pub(super) fn apply_bulk_move(&mut self) {
        let BulkEditForm { dx, dy, dz, .. } = self.bulk_edit_form;
        self.bulk_move_selected(dx, dy, dz);
        self.bulk_edit_form.dx = 0.0;
        self.bulk_edit_form.dy = 0.0;
        self.bulk_edit_form.dz = 0.0;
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
            item.properties_mut().insert(key, value);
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
    format!(
        "{} – {}",
        ui::format_range_bound(bucket.low),
        ui::format_range_bound(bucket.high)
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
        assert!(undo_history_labels(&[], &one_item("a")).is_empty());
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
        assert!(redo_history_labels(&[], &one_item("a")).is_empty());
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
}
