//! GPU state: device, surface, buffers, and the per-frame render loop.
//! Adapted from `net_rf_mapper`'s `State` — GPU setup, resize, and the
//! orbit/free-fly camera passthroughs are structurally the same; the
//! single voxel instance buffer is replaced with an item instance
//! buffer (filtered by region/tag) plus two line buffers (a static
//! compass rose, a dynamic selection-highlight wireframe), and mouse
//! picking + an interactive egui overlay are added.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use anyhow::Context;
use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use wgpu::util::DeviceExt;
use winit::{dpi::PhysicalSize, event::WindowEvent, window::Window};

use crate::error::{ItemMapError, RendererError};
use crate::model::{
    AxisLabels, Item, ItemId, ItemMap, Position, Quadrant, RegionFilter, RegionLabels, Vertical,
    bounding_box_of, quadrant_of, tag_color, vertical_of,
};
use crate::ollama::{self, GeneratedItem};

use super::{
    camera::{AspectRatio, Camera},
    config::RenderConfig,
    geometry::{
        CUBE_INDICES, CUBE_VERTICES, DEFAULT_GRADIENT_HIGH, DEFAULT_GRADIENT_LOW, LineVertex,
        MAX_SIZE_SCALE, MIN_SIZE_SCALE, Vertex, apply_contrast, build_compass_lines,
        build_connection_lines, build_group_boxes, build_visible_instances, cube_wireframe,
        gradient_color, item_is_visible,
    },
    pipeline::{self, DepthTexture, MsaaTarget},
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

fn create_buffer<T: Pod + Zeroable>(
    device: &wgpu::Device,
    data: &[T],
    label: &str,
    usage: wgpu::BufferUsages,
) -> (wgpu::Buffer, usize) {
    let dummy = T::zeroed();
    let contents: &[T] = if data.is_empty() {
        std::slice::from_ref(&dummy)
    } else {
        data
    };

    let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(contents),
        usage,
    });

    (buffer, contents.len())
}

/// Re-uploads `data` into `*buffer`, reusing it via `write_buffer` when
/// already big enough, reallocating only when `data` has grown past
/// `*capacity`.
fn upload<T: Pod + Zeroable>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    buffer: &mut wgpu::Buffer,
    capacity: &mut usize,
    data: &[T],
    label: &str,
) {
    if data.len() <= *capacity {
        if !data.is_empty() {
            queue.write_buffer(buffer, 0, bytemuck::cast_slice(data));
        }
    } else {
        let (new_buffer, new_capacity) = create_buffer(
            device,
            data,
            label,
            wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        );
        *buffer = new_buffer;
        *capacity = new_capacity;
    }
}

/// Picks a present mode by preference rather than trusting the driver's
/// enumeration order, which carries no "best first" guarantee.
fn select_present_mode(supported: &[wgpu::PresentMode]) -> Option<wgpu::PresentMode> {
    const PREFERENCE: [wgpu::PresentMode; 4] = [
        wgpu::PresentMode::Fifo,
        wgpu::PresentMode::FifoRelaxed,
        wgpu::PresentMode::Mailbox,
        wgpu::PresentMode::Immediate,
    ];

    PREFERENCE
        .into_iter()
        .find(|mode| supported.contains(mode))
        .or_else(|| supported.first().copied())
}

fn gpu_step<T>(
    result: anyhow::Result<T>,
    variant: impl FnOnce(String) -> RendererError,
) -> Result<T, RendererError> {
    result.map_err(|err| variant(format!("{err:#}")))
}

async fn create_gpu(
    window: &Arc<Window>,
) -> Result<
    (
        wgpu::Surface<'static>,
        wgpu::Adapter,
        wgpu::Device,
        wgpu::Queue,
    ),
    RendererError,
> {
    let instance = wgpu::Instance::default();

    let surface = gpu_step(
        instance
            .create_surface(window.clone())
            .context("failed to create surface for window"),
        RendererError::SurfaceCreation,
    )?;

    let adapter = gpu_step(
        instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                compatible_surface: Some(&surface),
                ..Default::default()
            })
            .await
            .context("no compatible GPU adapter found"),
        RendererError::AdapterNotFound,
    )?;

    let (device, queue) = gpu_step(
        adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("dcv Device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
            })
            .await
            .context("failed to acquire GPU device"),
        RendererError::DeviceRequestFailed,
    )?;

    Ok((surface, adapter, device, queue))
}

fn configure_surface(
    surface: &wgpu::Surface<'_>,
    adapter: &wgpu::Adapter,
    device: &wgpu::Device,
    size: PhysicalSize<u32>,
) -> Result<wgpu::SurfaceConfiguration, RendererError> {
    let caps = surface.get_capabilities(adapter);

    let format = *gpu_step(
        caps.formats
            .first()
            .context("surface reported no supported texture formats"),
        RendererError::SurfaceCapabilitiesUnavailable,
    )?;

    let present_mode = gpu_step(
        select_present_mode(&caps.present_modes)
            .context("surface reported no supported present modes"),
        RendererError::SurfaceCapabilitiesUnavailable,
    )?;

    let alpha_mode = *gpu_step(
        caps.alpha_modes
            .first()
            .context("surface reported no supported alpha modes"),
        RendererError::SurfaceCapabilitiesUnavailable,
    )?;

    // `COPY_SRC` in addition to the required `RENDER_ATTACHMENT`, only
    // when the surface actually supports it — lets `State::
    // save_screenshot` copy the just-rendered frame straight off the
    // swapchain texture instead of re-rendering to an offscreen one.
    // Not universally guaranteed across backends, so `save_screenshot`
    // checks `self.config.usage` itself and reports a clear error rather
    // than assuming this succeeded.
    let mut usage = wgpu::TextureUsages::RENDER_ATTACHMENT;
    if caps.usages.contains(wgpu::TextureUsages::COPY_SRC) {
        usage |= wgpu::TextureUsages::COPY_SRC;
    }

    let config = wgpu::SurfaceConfiguration {
        usage,
        format,
        width: size.width.max(1),
        height: size.height.max(1),
        present_mode,
        alpha_mode,
        view_formats: vec![],
        desired_maximum_frame_latency: 2,
        color_space: wgpu::SurfaceColorSpace::Srgb,
    };

    surface.configure(device, &config);

    Ok(config)
}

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

fn frame_camera(config: &wgpu::SurfaceConfiguration, items: &[Item]) -> Camera {
    let aspect = AspectRatio::new(config.width as f32, config.height as f32);
    match bounding_box_of(items.iter().map(Item::position)) {
        Some(bbox) => Camera::framing(aspect, bbox),
        None => Camera::new(aspect),
    }
}

fn create_camera_binding(
    device: &wgpu::Device,
    camera: &Camera,
) -> (wgpu::Buffer, wgpu::BindGroupLayout, wgpu::BindGroup) {
    let camera_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Camera Buffer"),
        contents: bytemuck::bytes_of(&camera.uniform()),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });

    let camera_layout = pipeline::create_camera_layout(device);

    let camera_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Camera Bind Group"),
        layout: &camera_layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: camera_buffer.as_entire_binding(),
        }],
    });

    (camera_buffer, camera_layout, camera_bind_group)
}

fn create_geometry_buffers(device: &wgpu::Device) -> (wgpu::Buffer, wgpu::Buffer) {
    // `COPY_DST` (not just `VERTEX`): the "Cube size" slider rewrites
    // this buffer's contents in place (see `render`'s handling of a
    // changed `cube_scale`) rather than needing a whole new buffer for
    // every size the user drags to.
    let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Item Vertex Buffer"),
        contents: bytemuck::cast_slice(&CUBE_VERTICES),
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
    });

    let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Item Index Buffer"),
        contents: bytemuck::cast_slice(&CUBE_INDICES),
        usage: wgpu::BufferUsages::INDEX,
    });

    (vertex_buffer, index_buffer)
}

fn create_egui(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    window: &Window,
) -> (egui::Context, egui_winit::State, egui_wgpu::Renderer) {
    let egui_ctx = egui::Context::default();
    // egui defaults every plain `Label` (window titles, hint text,
    // "Items" rows, counts, checkbox captions — practically everything
    // that isn't a `TextEdit`) to drag-selectable, exactly like a text
    // field: click-dragging across ordinary UI text highlights it for
    // copying. Nothing in this app's own text is meant to be copied that
    // way, and it's what was actually behind clicking around the UI
    // seeming to "highlight" things unpredictably — an editable field
    // (`TextEdit`) already has its own, deliberate selection handling
    // (see `suppress_click_jitter_selection`); plain labels don't need
    // this at all.
    egui_ctx.all_styles_mut(|style| style.interaction.selectable_labels = false);
    let egui_winit = egui_winit::State::new(
        egui_ctx.clone(),
        egui::ViewportId::ROOT,
        window,
        Some(window.scale_factor() as f32),
        None,
        None,
    );
    let egui_renderer =
        egui_wgpu::Renderer::new(device, format, egui_wgpu::RendererOptions::default());

    (egui_ctx, egui_winit, egui_renderer)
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
    (t >= 0.0).then_some(t)
}

/// A finished background property-suggestion request's outcome: the
/// property key it was actually for, paired with what the model
/// suggested, or an error message — see `State::suggestion_rx`'s own doc
/// comment for why the key travels in here rather than being read back
/// from the draft field later. A named alias since the nested `Result`/
/// `Vec`/tuple shape otherwise trips `clippy::type_complexity`.
type SuggestionResult = Result<(String, Vec<ollama::PropertySuggestion>), ollama::OllamaError>;

/// Owns the GPU device, surface, buffers, and pipelines for one
/// rendering window, plus the item data and interactive UI state
/// (region filter, hidden tags, selection) that drive what's drawn.
pub struct State {
    window: Arc<Window>,

    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    size: PhysicalSize<u32>,

    camera: Camera,
    camera_buffer: wgpu::Buffer,
    camera_bind_group: wgpu::BindGroup,

    item_vertex_buffer: wgpu::Buffer,
    item_index_buffer: wgpu::Buffer,
    index_count: u32,

    instance_buffer: wgpu::Buffer,
    instance_capacity: usize,
    instance_count: u32,

    compass_buffer: wgpu::Buffer,
    compass_capacity: usize,
    compass_count: u32,
    compass_reach: f32,

    highlight_buffer: wgpu::Buffer,
    highlight_capacity: usize,
    highlight_count: u32,

    /// Lines for the "Item connections" feature (see `Item::links`'s doc
    /// comment) — rebuilt every frame from the current items and
    /// filters, same as `compass_buffer`/`highlight_buffer` above.
    connection_buffer: wgpu::Buffer,
    connection_capacity: usize,
    connection_count: u32,

    /// Wireframe boxes for the "Group boxes by" feature (see
    /// `group_by_property`) — rebuilt every frame the same way
    /// `connection_buffer` is.
    group_buffer: wgpu::Buffer,
    group_capacity: usize,
    group_count: u32,

    item_pipeline: wgpu::RenderPipeline,
    line_pipeline: wgpu::RenderPipeline,

    depth: DepthTexture,
    msaa: MsaaTarget,
    clear_color: wgpu::Color,

    egui_ctx: egui::Context,
    egui_winit: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,

    items: Vec<Item>,
    filter: RegionFilter,
    hidden_tags: HashSet<String>,
    /// Live search draft — an item must match this (see
    /// `geometry::item_matches_search`), in addition to `filter` and
    /// `hidden_tags`, to be drawn, pickable, or labeled. Empty
    /// matches everything.
    search_query: String,
    /// Per-tag color overrides from the "Tags" panel's color
    /// picker — sticky like `hidden_tags` (not pruned when a
    /// tag temporarily has no items), so a customized color still
    /// applies if that tag's name is used again later.
    custom_colors: HashMap<String, [f32; 3]>,
    /// The "Properties" panel's generalization of `hidden_tags` to
    /// every other property key items carry (`role`, `team`, `loc`,
    /// ...) — keyed by property key, then holding the hidden *values* of
    /// that key, so `role` and `team` (say) filter independently of each
    /// other, the same way each region-filter flag does. An item is
    /// hidden if *any* of its property values is hidden under its own
    /// key (see `geometry::item_is_visible`).
    hidden_property_values: HashMap<String, HashSet<String>>,
    /// The "Properties" panel's per-value color, one level deeper than
    /// `custom_colors` (keyed by property key, then value) — a purely
    /// local visual aid for scanning that panel *unless* its key is also
    /// `color_by_property`, in which case these are exactly the colors
    /// `render` looks up per item for the 3D view too (see
    /// `color_by_colors` in `render`), the same way `custom_colors`
    /// already does for Tag.
    property_value_colors: HashMap<String, HashMap<String, [f32; 3]>>,
    /// Which property's values decide each cube's color in the 3D view
    /// this frame — `None` (the default) keeps the original behavior of
    /// always coloring by `Item::tag`; `Some(key)` switches to
    /// `key`'s own per-value colors instead (a low-to-high gradient for a
    /// numeric property like `loc`, or the same per-value colors as
    /// `property_value_colors`/the deterministic hash default for a
    /// categorical one — see `render`'s `color_by_colors`). Set from the
    /// "Properties" panel's "Color boxes by" selector
    /// (`ui::draw_property_filters`); pruned back to `None` in `render`
    /// if the chosen key stops existing, the same staleness handling
    /// `hidden_numeric_buckets` gets.
    color_by_property: Option<String>,
    /// Which *numeric* property's values decide each cube's size in the
    /// 3D view this frame, on top of `cube_scale` — the "Properties"
    /// panel's "Scale boxes by" selector, the same idea as
    /// `color_by_property` but restricted to numeric properties (see
    /// `render`'s `size_by_scales`) since there's no meaningful "small
    /// vs. large" ordering for a plain category. `None` (the default)
    /// renders every cube at its unscaled size, same as before this
    /// selector existed; pruned back to `None` in `render` if the chosen
    /// key stops being numeric (or stops existing), the same staleness
    /// handling `color_by_property` gets.
    size_by_property: Option<String>,
    /// Which property's values get an enclosing wireframe box drawn
    /// around every *currently-visible* group of 2+ items sharing one —
    /// the "Properties" panel's "Group boxes by" selector (see `render`'s
    /// `group_by_colors` and `geometry::build_group_boxes`). Unlike
    /// `size_by_property`, not restricted to numeric properties —
    /// grouping doesn't need an ordering, just a partition, so a
    /// category like `team` groups exactly as well as a number does.
    /// `None` (the default) draws no boxes at all; pruned back to `None`
    /// in `render` if the chosen key stops existing, the same staleness
    /// handling `color_by_property` gets.
    group_by_property: Option<String>,
    /// Live rename drafts for the "Properties" panel, one level deeper
    /// than `tag_name_drafts` for the same reason `hidden_property_values`
    /// is one level deeper than `hidden_tags` — a draft belongs to
    /// one specific value of one specific property key.
    property_value_drafts: HashMap<String, HashMap<String, String>>,
    /// Live rename drafts for a property *key* itself (e.g. turning
    /// `loc` into `volume_ml` while every item keeps its existing
    /// value) — same shape and persistence rationale as
    /// `tag_name_drafts`, just for the key rather than a value.
    property_key_drafts: HashMap<String, String>,
    /// Which buckets are hidden for a *numeric* property (see
    /// `numeric_buckets_for`) — keyed by property key, then holding the
    /// bit pattern (`f64::to_bits`) of each hidden bucket's own
    /// `(low, high)` bounds, *not* its position in the current bucket
    /// list (and not `low` alone — two different bucket counts can
    /// "nicely" round to boundaries that share a `low` while covering
    /// different spans, e.g. a `low: 100.0` bucket that's `[100, 150)`
    /// under one bucket count and `[100, 200)` under another; only the
    /// full range identifies "the same bucket"). Buckets are recomputed
    /// from scratch every frame from the property's observed value range
    /// and target bucket count (`numeric_bucket_counts`), so a plain
    /// index would silently point at a *different* range the moment
    /// either one changes (e.g. an edit shifts the observed min/max, or
    /// the "Buckets" slider moves) — same failure `hidden_numeric_buckets`'s
    /// sibling `retain` calls below already guard against for a property
    /// that stops being numeric entirely, just for the layout shifting
    /// underneath an unchanged key instead. Keying by the bounds
    /// themselves means a layout change simply makes a stale entry stop
    /// matching anything (the bucket quietly becomes visible again)
    /// rather than silently hiding whatever unrelated range now happens
    /// to land at that old index. `State::render` syncs this into
    /// `hidden_property_values` every frame (every value in a hidden
    /// bucket, hidden the normal way) rather than every filtering call
    /// site needing to know numeric buckets exist at all.
    hidden_numeric_buckets: HashMap<String, HashSet<(u64, u64)>>,
    /// How many buckets each numeric property's "Properties" panel
    /// section aims for — the slider next to that section's rows, one
    /// entry per property key that's been adjusted away from
    /// `DEFAULT_NUMERIC_BUCKET_COUNT` (an absent key just uses that
    /// default, same as `custom_colors` only holds entries for
    /// tags actually recolored).
    numeric_bucket_counts: HashMap<String, usize>,
    /// Per-numeric-property gradient customization — see
    /// [`GradientStyle`]'s doc comment. One entry per property key
    /// that's had its "Contrast"/"Low color"/"High color" adjusted away
    /// from `GradientStyle::default()`, same sparse-entries convention
    /// as `numeric_bucket_counts`.
    gradient_styles: HashMap<String, GradientStyle>,
    /// Whether the floating name bubble above every visible item is
    /// drawn — the "Search" panel's "Show item name labels" checkbox,
    /// for decluttering a dense map's text overlay without hiding the
    /// cubes/legend themselves.
    show_item_labels: bool,
    /// Whether the compass rose (arms + boundary + its floating axis
    /// labels) is drawn — the "Search" panel's "Show compass rose"
    /// checkbox, for a pure item-cloud view. The item cubes and their own
    /// labels are unaffected either way.
    show_compass: bool,
    /// Whether "Item connections" lines (see `Item::links`'s doc comment)
    /// are drawn — the "Search" panel's "Show connections" checkbox,
    /// same declutter rationale as `show_compass`/`show_item_labels`.
    /// The connections themselves (and the Inspector's editor for them)
    /// are unaffected either way — this only gates whether the lines are
    /// drawn.
    show_connections: bool,
    /// How large item cubes render, as a multiple of their original unit
    /// size — the "Search" panel's "Cube size" slider. Applied by
    /// rewriting `item_vertex_buffer`'s contents when it changes (see
    /// `render`'s handling of `cube_scale_before`); [`PICK_RADIUS`] and
    /// `HIGHLIGHT_HALF_EXTENT` are scaled by the same factor at their own
    /// use sites so picking and the selection wireframe keep matching
    /// the cube's actual rendered size.
    cube_scale: f32,
    /// Whether the "Help" panel (keyboard shortcut reference) is shown —
    /// toggled by the `H` key (bound in `app.rs`), off by default so it
    /// doesn't crowd the screen unasked; a small hint in "Search" ("Press
    /// H for keyboard shortcuts") is what makes it discoverable at all.
    show_help: bool,
    /// Whether the floating panels use egui's built-in dark or light
    /// visual style — the "Settings" panel's "Dark mode" checkbox.
    /// Doesn't touch the 3D viewport itself (its clear color, item name
    /// labels, compass/minimap text, and connection lines are all
    /// painted with their own fixed colors, independent of egui's theme,
    /// since they need to stay legible against the rendered scene rather
    /// than against whatever the panel chrome happens to be) — only the
    /// windows/buttons/text fields change. Applied via `egui::Context::
    /// set_visuals` in `render`, which only actually takes effect
    /// starting the *next* frame's painting, same as any other toggle
    /// read fresh each frame rather than reacted to instantly mid-frame.
    dark_mode: bool,
    /// One name-edit draft per distinct tag, seeded from its
    /// current name — see `ui::draw_tag_rows`'s doc comment.
    tag_name_drafts: HashMap<String, String>,
    selected_id: Option<ItemId>,
    compare_id: Option<ItemId>,
    /// A separate, independent selection from `selected_id`/`compare_id`
    /// — built up in the "Items" panel with Ctrl+click (toggle one) and
    /// Ctrl+Shift+click (add a range), for bulk operations (currently
    /// just "Delete N selected") rather than Inspector's single-item
    /// view/edit/compare. Deliberately not part of the undo-history diff
    /// (see `record_undo_step`) — it's UI selection state, not item
    /// data, same as `selected_id`/`compare_id`.
    multi_selected: HashSet<ItemId>,
    /// The last item added to `multi_selected` via a plain Ctrl+click —
    /// the reference point a following Ctrl+Shift+click range-selects
    /// from. `None` clears it back to "no anchor yet".
    multi_select_anchor: Option<ItemId>,
    /// Screen-space (physical-pixel) drag rectangle for an in-progress
    /// Ctrl+drag box-select, as `(start, current)` — `Some` while
    /// dragging (a left-press with Ctrl held, in Orbit mode; bound in
    /// `app.rs`), drawn each frame as a translucent rectangle (see
    /// `render`) so it's visible what's about to be added to
    /// `multi_selected`. `None` the rest of the time.
    box_select_drag: Option<((f32, f32), (f32, f32))>,
    /// Item-list snapshots to step back to on `Ctrl+Z`/"Undo" — covers
    /// every kind of edit (add/delete/duplicate/property/position/name/
    /// tag changes, a rename, a finished generation), built by
    /// diffing before/after each frame's edits (see `render`). Bounded
    /// by [`MAX_UNDO_STEPS`]; a fresh edit clears `redo_stack`.
    undo_stack: Vec<Vec<Item>>,
    /// Snapshots to step forward to on `Ctrl+Shift+Z`/"Redo" — populated
    /// only by [`State::undo`] itself, so it's always exactly "what
    /// undo just moved away from", in order.
    redo_stack: Vec<Vec<Item>>,

    axis_labels: AxisLabels,
    region_labels: RegionLabels,
    /// Whether the "Axis Labels" editor panel is shown at all — the
    /// "Regions" panel's "Show axis label editor" checkbox. Off by
    /// default: renaming the compass directions is a rare, one-off
    /// cosmetic tweak, not something worth a permanent panel (even a
    /// collapsed one) most sessions never touch.
    show_axis_labels_panel: bool,
    /// Whether the selected item's Inspector panel shows the live editor
    /// rather than the read-only summary — never set by selection alone
    /// (only by pressing "Edit"), so clicking around to look at items
    /// can't accidentally start changing one. Reset to `false` whenever
    /// the primary selection changes (see `pick_and_select`).
    editing_selected: bool,
    new_item_form: NewItemForm,
    /// Draft key/value for the selected item's "Add property" row —
    /// reset whenever the primary selection changes (see
    /// `pick_and_select`), so leftover draft text can't get attributed
    /// to a newly selected, unrelated item.
    new_property_form: NewPropertyForm,
    /// Draft offset/tag for the "Items" panel's bulk-edit section —
    /// see [`BulkEditForm`].
    bulk_edit_form: BulkEditForm,
    /// Source of unique ids for items added at runtime — a monotonic
    /// counter rather than `self.items.len()`, since items can now be
    /// deleted, which would otherwise let a fresh item collide with an
    /// earlier one's id.
    next_item_ordinal: u64,

    settings: SettingsForm,
    generation_status: GenerationStatus,
    /// `Some` while a background generation thread is running — polled
    /// non-blockingly each frame in `render`. `ollama::generate_graph`
    /// blocks on network I/O, so it runs on a spawned thread rather than
    /// here, to avoid freezing the whole renderer for however long
    /// Ollama takes to respond.
    generation_rx: Option<mpsc::Receiver<Result<Vec<GeneratedItem>, ollama::OllamaError>>>,

    /// Draft property key for "Suggest a property with Ollama" — persisted
    /// for the same reason every other draft in this module is.
    suggest_property_key: String,
    suggestion_status: GenerationStatus,
    /// `Some` while a background property-suggestion thread is running —
    /// same non-blocking-poll rationale as `generation_rx`. The property
    /// key the in-flight request was actually made for travels inside the
    /// channel's own success payload, alongside the suggestions
    /// themselves, rather than being re-read from `suggest_property_key`
    /// on completion — that draft can (and, given how long a request may
    /// take, plausibly will) hold different text by the time a response
    /// arrives, and applying a stale request's results under whatever key
    /// happens to be typed *now* would silently mislabel them.
    suggestion_rx: Option<mpsc::Receiver<SuggestionResult>>,

    /// Where "Save"/`Ctrl+S` write items back to — `None` (no save
    /// affordance shown at all) unless the embedding app configured one
    /// via [`RenderConfig::save_path`].
    save_path: Option<PathBuf>,
    save_status: SaveStatus,
    /// `Some` while a background save thread is running — same non-
    /// blocking-poll rationale as `generation_rx`: writing a large item
    /// map (up to `model::MAX_ITEMS`) to disk shouldn't stall rendering.
    save_rx: Option<mpsc::Receiver<Result<usize, ItemMapError>>>,
    /// Draft path for "Export visible items..." — persisted for the same
    /// reason every other draft in this module is. Independent of
    /// `save_path`: exporting works with no `RenderConfig::save_path`
    /// configured at all, since the user types the destination directly.
    export_path_draft: String,
    export_status: SaveStatus,
    /// Same rationale as `save_rx`, for [`State::export_visible`].
    export_rx: Option<mpsc::Receiver<Result<usize, ItemMapError>>>,
    /// Draft path for "Import from...", the counterpart to
    /// `export_path_draft` — loads another JSON file and merges its
    /// items into the current map (see [`State::import_from`]).
    import_path_draft: String,
    import_status: SaveStatus,
    /// `Some` while a background import *load* is running — same non-
    /// blocking-poll rationale as `generation_rx`. Only the (I/O-bound)
    /// load itself happens on the thread; the `merge_items` mutation is
    /// applied on the main thread once it finishes (see `State::render`'s
    /// handling, folded into the same undo step as a finished Ollama
    /// generation/suggestion), so the per-frame undo diff stays exact.
    import_rx: Option<mpsc::Receiver<Result<ItemMap, ItemMapError>>>,
    /// Draft path for "Screenshot" — same persistence rationale as every
    /// other draft in this module.
    screenshot_path_draft: String,
    screenshot_status: SaveStatus,
    /// `true` for exactly the one frame after "Save Screenshot" is
    /// clicked — the capture (see [`State::capture_screenshot`]) needs
    /// the frame already rendered but not yet presented, so it can only
    /// happen from inside `render` itself, not from the button-click
    /// handling that requests it.
    screenshot_requested: bool,

    /// Saved camera viewpoints — up to [`MAX_BOOKMARKS`], jumpable by
    /// clicking "Go" in the "Bookmarks" panel or pressing the matching
    /// number key (`1`-`9`, bound in `app.rs`).
    bookmarks: Vec<CameraBookmark>,
    /// Draft name for the next "Save current view" — persisted for the
    /// same reason every other draft in this module is; cleared once the
    /// save actually happens (see `render`'s handling of
    /// `bookmark_save_clicked`).
    bookmark_name_draft: String,
    /// Saved filter combinations — up to [`MAX_FILTER_PRESETS`], applied
    /// via the "Search" panel's "Filter presets" section. See
    /// [`FilterPreset`]'s own doc comment for exactly what's captured.
    filter_presets: Vec<FilterPreset>,
    /// Draft name for the next "Save current filters" — same persistence
    /// rationale as `bookmark_name_draft`.
    filter_preset_name_draft: String,
    /// `Some` while a smooth camera move (see [`State::
    /// start_camera_transition`]) is interpolating rather than having
    /// already landed — advanced (and cleared once finished) once per
    /// frame in `render`. Direct manual camera input (orbit/zoom/
    /// free-fly) cancels it outright rather than letting the
    /// interpolation keep fighting the user for control; a *different*
    /// discrete jump (another bookmark, a reframe, a focus) instead
    /// starts a fresh transition from wherever the camera currently is,
    /// smoothly redirecting rather than restarting from scratch.
    camera_transition: Option<CameraTransition>,

    /// Each floating panel's actual screen rect (egui points) as of the
    /// last completed frame — see [`State::point_is_over_ui`].
    ui_panel_rects: Vec<egui::Rect>,
}

/// Draft values for the "Settings" panel's graph-generation form,
/// persisted for the same reason every other draft in this module is.
pub(super) struct SettingsForm {
    pub(super) ollama_host: String,
    pub(super) ollama_model: String,
    pub(super) graph_prompt: String,
    pub(super) replace_existing: bool,
}

impl Default for SettingsForm {
    fn default() -> Self {
        Self {
            // Ollama's own default listen address.
            ollama_host: "http://localhost:11434".to_owned(),
            ollama_model: "llama3.2".to_owned(),
            graph_prompt: String::new(),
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

    let step = nice_step(max - min, target_bucket_count);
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
    /// Initializes GPU resources with default rendering settings.
    pub async fn new(window: Arc<Window>, items: &ItemMap) -> Result<Self, RendererError> {
        Self::with_config(window, items, RenderConfig::default()).await
    }

    /// Initializes GPU resources. Returns an error rather than panicking
    /// on adapter/device acquisition failure, since "no compatible GPU"
    /// is expected and recoverable, not a violated invariant.
    pub async fn with_config(
        window: Arc<Window>,
        items: &ItemMap,
        render_config: RenderConfig,
    ) -> Result<Self, RendererError> {
        let size = window.inner_size();

        let (surface, adapter, device, queue) = create_gpu(&window).await?;
        let config = configure_surface(&surface, &adapter, &device, size)?;

        let items: Vec<Item> = items.iter().cloned().collect();

        let camera = frame_camera(&config, &items);
        let (camera_buffer, camera_layout, camera_bind_group) =
            create_camera_binding(&device, &camera);

        let item_shader =
            device.create_shader_module(wgpu::include_wgsl!("../../shaders/item.wgsl"));
        let line_shader =
            device.create_shader_module(wgpu::include_wgsl!("../../shaders/compass.wgsl"));

        let (item_vertex_buffer, item_index_buffer) = create_geometry_buffers(&device);

        let filter = RegionFilter::default();
        let hidden_tags = HashSet::new();
        let custom_colors = HashMap::new();
        let hidden_property_values: HashMap<String, HashSet<String>> = HashMap::new();

        let instances = build_visible_instances(
            &items,
            filter,
            &hidden_tags,
            &hidden_property_values,
            "",
            &custom_colors,
            None,
            None,
        );
        let (instance_buffer, instance_capacity) = create_buffer(
            &device,
            &instances,
            "Item Instance Buffer",
            wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        );

        let compass_reach = compass_reach_for(&items);
        let compass_lines = build_compass_lines(compass_reach, filter);
        let (compass_buffer, compass_capacity) = create_buffer(
            &device,
            &compass_lines,
            "Compass Line Buffer",
            wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        );

        let (highlight_buffer, highlight_capacity) = create_buffer::<LineVertex>(
            &device,
            &[],
            "Highlight Line Buffer",
            wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        );

        let (connection_buffer, connection_capacity) = create_buffer::<LineVertex>(
            &device,
            &[],
            "Connection Line Buffer",
            wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        );

        let (group_buffer, group_capacity) = create_buffer::<LineVertex>(
            &device,
            &[],
            "Group Box Line Buffer",
            wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        );

        let sample_count = render_config.antialiasing.sample_count();

        let item_pipeline = pipeline::create_item_pipeline(
            &device,
            &item_shader,
            &camera_layout,
            config.format,
            sample_count,
        );
        let line_pipeline = pipeline::create_line_pipeline(
            &device,
            &line_shader,
            &camera_layout,
            config.format,
            sample_count,
        );

        let depth = DepthTexture::new(&device, &config, sample_count);
        let msaa = MsaaTarget::new(&device, &config, sample_count);

        let (egui_ctx, egui_winit, egui_renderer) = create_egui(&device, config.format, &window);

        Ok(Self {
            window,
            surface,
            device,
            queue,
            config,
            size,
            camera,
            camera_buffer,
            camera_bind_group,
            item_vertex_buffer,
            item_index_buffer,
            index_count: CUBE_INDICES.len() as u32,
            instance_buffer,
            instance_capacity,
            instance_count: instances.len() as u32,
            compass_buffer,
            compass_capacity,
            compass_count: compass_lines.len() as u32,
            compass_reach,
            highlight_buffer,
            highlight_capacity,
            highlight_count: 0,
            connection_buffer,
            connection_capacity,
            connection_count: 0,
            group_buffer,
            group_capacity,
            group_count: 0,
            item_pipeline,
            line_pipeline,
            depth,
            msaa,
            clear_color: render_config.clear_color,
            egui_ctx,
            egui_winit,
            egui_renderer,
            axis_labels: render_config.axis_labels,
            region_labels: render_config.region_labels,
            show_axis_labels_panel: false,
            editing_selected: false,
            new_item_form: NewItemForm::default(),
            new_property_form: NewPropertyForm::default(),
            bulk_edit_form: BulkEditForm::default(),
            next_item_ordinal: items.len() as u64,
            settings: SettingsForm::default(),
            generation_status: GenerationStatus::Idle,
            generation_rx: None,
            suggest_property_key: String::new(),
            suggestion_status: GenerationStatus::Idle,
            suggestion_rx: None,
            save_path: render_config.save_path,
            save_status: SaveStatus::Idle,
            save_rx: None,
            export_path_draft: String::new(),
            export_status: SaveStatus::Idle,
            export_rx: None,
            import_path_draft: String::new(),
            import_status: SaveStatus::Idle,
            import_rx: None,
            screenshot_path_draft: String::new(),
            screenshot_status: SaveStatus::Idle,
            screenshot_requested: false,
            bookmarks: Vec::new(),
            bookmark_name_draft: String::new(),
            filter_presets: Vec::new(),
            filter_preset_name_draft: String::new(),
            camera_transition: None,
            items,
            filter,
            hidden_tags,
            search_query: String::new(),
            custom_colors,
            hidden_property_values,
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
            multi_selected: HashSet::new(),
            multi_select_anchor: None,
            box_select_drag: None,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            ui_panel_rects: Vec::new(),
        })
    }

    /// Reconfigures the surface and camera aspect ratio for a new
    /// window size; ignored while minimized (`0x0`).
    pub fn resize(&mut self, size: PhysicalSize<u32>) {
        if size.width == 0 || size.height == 0 {
            return;
        }

        self.size = size;
        self.config.width = size.width;
        self.config.height = size.height;
        self.surface.configure(&self.device, &self.config);
        self.depth.resize(&self.device, &self.config);
        self.msaa.resize(&self.device, &self.config);
        self.camera.resize(AspectRatio::new(
            self.config.width as f32,
            self.config.height as f32,
        ));
    }

    /// Re-uploads the camera's view-projection matrix to the GPU.
    /// [`State::render`] already calls this itself at the right point
    /// (after any filter-triggered reframe), so callers using it don't
    /// need to call this separately — kept public for anyone driving the
    /// camera without going through `render`.
    pub fn update(&mut self) {
        self.queue.write_buffer(
            &self.camera_buffer,
            0,
            bytemuck::bytes_of(&self.camera.uniform()),
        );
    }

    /// The OS window this state is rendering into.
    pub fn window(&self) -> &Window {
        &self.window
    }

    /// A fresh, independent snapshot of the current items as an
    /// [`ItemMap`] — e.g. so an embedding app can persist live edits
    /// itself, beyond whatever [`RenderConfig::save_path`] already
    /// covers. `render`'s own `Vec<Item>` isn't itself an `ItemMap` (see
    /// `fresh_item_id`'s doc comment for why), so this rebuilds one.
    pub fn item_map(&self) -> ItemMap {
        self.items.iter().cloned().collect()
    }

    /// Writes the current items back to `save_path` (see
    /// [`RenderConfig::save_path`]) on a spawned thread — polled non-
    /// blockingly in `render` via `save_rx`, same rationale as
    /// `generation_rx` — and records the outcome in `save_status` once it
    /// finishes. A silent no-op when no save path was configured (the
    /// only callers of this — the "Save" button, the `Ctrl+S` shortcut —
    /// are themselves only shown/wired up when one is) or while a save is
    /// already in flight. Writes CSV instead of the default JSON if
    /// `save_path` itself ends in `.csv` (see [`is_csv_path`]) — whatever
    /// format the embedding app configured is what every save keeps
    /// writing back to.
    fn save_to_disk(&mut self) {
        let Some(path) = self.save_path.clone() else {
            return;
        };
        if self.save_rx.is_some() {
            return;
        }

        let map = self.item_map();
        log::debug!("saving {} items to {}", map.len(), path.display());
        let (tx, rx) = mpsc::channel();
        self.save_rx = Some(rx);
        self.save_status = SaveStatus::InProgress;

        std::thread::spawn(move || {
            let result = if is_csv_path(&path) {
                map.save_to_csv_file(&path)
            } else {
                map.save_to_file(&path)
            }
            .map(|()| map.len());
            let _ = tx.send(result);
        });
    }

    /// Writes only the items currently passing the region/tag/
    /// search filters (the same set that's drawn/pickable — see
    /// `geometry::item_is_visible`) to `path`, as its own independent
    /// JSON (or, if `path` ends in `.csv` — see [`is_csv_path`] — CSV)
    /// file — "Export visible items..." in "Settings". Unlike
    /// [`State::save_to_disk`], `path` is caller-supplied on the spot
    /// (a text field, not [`RenderConfig::save_path`]) and always
    /// available, since exporting a slice doesn't require the embedding
    /// app to have configured anything up front. Backgrounded the same
    /// way `save_to_disk` is, via `export_rx`.
    fn export_visible(&mut self, path: &str) {
        let path = path.trim();
        if path.is_empty() {
            self.export_status = SaveStatus::Error("enter a file path first".to_owned());
            return;
        }
        if self.export_rx.is_some() {
            return;
        }
        let path = path.to_owned();

        let visible: ItemMap = self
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
            .cloned()
            .collect();

        log::debug!("exporting {} visible items to {path}", visible.len());
        let (tx, rx) = mpsc::channel();
        self.export_rx = Some(rx);
        self.export_status = SaveStatus::InProgress;

        std::thread::spawn(move || {
            let result = if is_csv_path(Path::new(&path)) {
                visible.save_to_csv_file(&path)
            } else {
                visible.save_to_file(&path)
            }
            .map(|()| visible.len());
            let _ = tx.send(result);
        });
    }

    /// Starts loading `path` as an [`ItemMap`] — JSON, or, if `path` ends
    /// in `.csv` (see [`is_csv_path`]), CSV — on a spawned thread; "Import
    /// from..." in "Settings", the counterpart to
    /// [`State::export_visible`]. Only the load itself runs here — see
    /// `import_rx`'s doc comment for why the merge is applied elsewhere,
    /// in `render`. Merges rather than replaces: an imported item whose
    /// id matches an existing one overwrites it in place (same collision
    /// rule as [`ItemMap::push`]); anything new is appended. Goes through
    /// the normal per-frame undo-history diff like any other edit, so an
    /// unwanted import is a plain `Ctrl+Z` away.
    fn import_from(&mut self, path: &str) {
        let path = path.trim();
        if path.is_empty() {
            self.import_status = SaveStatus::Error("enter a file path first".to_owned());
            return;
        }
        if self.import_rx.is_some() {
            return;
        }
        let path = path.to_owned();

        log::debug!("importing from {path}");
        let (tx, rx) = mpsc::channel();
        self.import_rx = Some(rx);
        self.import_status = SaveStatus::InProgress;

        std::thread::spawn(move || {
            let result = if is_csv_path(Path::new(&path)) {
                ItemMap::load_from_csv_file(&path)
            } else {
                ItemMap::load_from_file(&path)
            };
            let _ = tx.send(result);
        });
    }

    /// Copies `texture` (this frame's just-rendered, not-yet-presented
    /// surface texture) off the GPU and writes it to `path` as a PNG —
    /// "Save Screenshot" in the "Settings" panel. Must be called after
    /// this frame's own render passes are submitted (so the copy sees
    /// what was actually drawn) but before `render` presents `texture`'s
    /// owning frame. Blocks (`Device::poll`) until the copy completes
    /// and the buffer is mapped — a deliberate, one-off action, unlike
    /// something run unconditionally every frame, so a brief stall here
    /// is an acceptable trade for not needing a background-thread/
    /// channel round trip the way the Ollama requests do.
    fn capture_screenshot(
        &mut self,
        texture: &wgpu::Texture,
        path: &str,
    ) -> Result<usize, RendererError> {
        if !self.config.usage.contains(wgpu::TextureUsages::COPY_SRC) {
            return Err(RendererError::Screenshot(
                "this GPU/surface doesn't support reading back the rendered frame".to_owned(),
            ));
        }

        // wgpu only knows how to interpret plain 8-bit-per-channel RGBA/
        // BGRA as pixels for a buffer copy like this; a wide-gamut or
        // HDR surface format (unusual, but not impossible depending on
        // the adapter/OS) would need a different, format-aware readback
        // path this doesn't attempt.
        let swap_red_and_blue = match self.config.format {
            wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Rgba8UnormSrgb => false,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb => true,
            other => {
                return Err(RendererError::Screenshot(format!(
                    "screenshots aren't supported for the surface's current format ({other:?})"
                )));
            }
        };

        let (width, height) = (self.config.width, self.config.height);
        let unpadded_bytes_per_row = width * 4;
        let padding = unpadded_bytes_per_row.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            - unpadded_bytes_per_row;
        let padded_bytes_per_row = unpadded_bytes_per_row + padding;

        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Screenshot Readback Buffer"),
            size: u64::from(padded_bytes_per_row) * u64::from(height),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Screenshot Encoder"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        // wgpu queues submissions on one device in order, so this copy
        // is guaranteed to see this same frame's just-submitted render
        // passes even though it's a separate submission from theirs.
        self.queue.submit(Some(encoder.finish()));

        let slice = buffer.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|err| RendererError::Screenshot(err.to_string()))?;
        rx.recv()
            .map_err(|_| {
                RendererError::Screenshot("screenshot buffer mapping never completed".to_owned())
            })?
            .map_err(|err| RendererError::Screenshot(err.to_string()))?;

        let padded = slice
            .get_mapped_range()
            .map_err(|err| RendererError::Screenshot(err.to_string()))?;
        let mut pixels = Vec::with_capacity((unpadded_bytes_per_row * height) as usize);
        for row in 0..height {
            let start = (row * padded_bytes_per_row) as usize;
            let end = start + unpadded_bytes_per_row as usize;
            pixels.extend_from_slice(&padded[start..end]);
        }
        drop(padded);
        buffer.unmap();

        if swap_red_and_blue {
            for pixel in pixels.as_chunks_mut::<4>().0 {
                pixel.swap(0, 2);
            }
        }

        image::save_buffer_with_format(
            path,
            &pixels,
            width,
            height,
            image::ColorType::Rgba8,
            image::ImageFormat::Png,
        )
        .map_err(|err| RendererError::Screenshot(err.to_string()))?;

        Ok(pixels.len())
    }

    /// Toggles the "Help" panel (keyboard shortcut reference) — the `H`
    /// key, bound in `app.rs`.
    pub fn toggle_help(&mut self) {
        self.show_help = !self.show_help;
    }

    /// Feeds `event` to egui so it tracks window/input state and the
    /// interactive panels correctly. Returns whether egui claimed the
    /// event, so callers can skip camera/pick handling when a click
    /// landed on a panel instead of the 3D scene.
    pub fn handle_egui_event(&mut self, event: &WindowEvent) -> bool {
        self.egui_winit
            .on_window_event(&self.window, event)
            .consumed
    }

    /// Whether physical-pixel window coordinates `(x, y)` fall within
    /// one of the floating UI panels as laid out on the last completed
    /// frame. Used instead of `on_window_event`'s `consumed` flag to
    /// gate starting a camera drag or a wheel-zoom: that flag reflects
    /// `egui`'s pointer state as of the *previous* frame and was
    /// observed reporting a press squarely inside the bare 3D view as
    /// "consumed" — this checks known-accurate rects instead.
    pub fn point_is_over_ui(&self, x: f32, y: f32) -> bool {
        let pixels_per_point = self.egui_ctx.pixels_per_point();
        let point = egui::pos2(x / pixels_per_point, y / pixels_per_point);
        self.ui_panel_rects.iter().any(|rect| rect.contains(point))
    }

    /// Whether an egui text field currently has keyboard focus (editing
    /// a region/axis label, or the add-item form) — used to stop our own
    /// keyboard shortcuts (F/R/F11/WASD) from firing while typing.
    pub fn wants_keyboard_input(&self) -> bool {
        self.egui_ctx.egui_wants_keyboard_input()
    }

    /// Whether a smooth camera transition (see [`State::
    /// start_camera_transition`]) is still in progress — `app.rs` keeps
    /// requesting redraws while this is true, the same way it does for
    /// continuous free-fly movement, since nothing else about a purely
    /// time-driven animation would otherwise wake the (event-driven,
    /// `ControlFlow::Wait`) event loop back up frame after frame until
    /// it finishes.
    pub fn is_transitioning_camera(&self) -> bool {
        self.camera_transition.is_some()
    }

    /// Whether egui explicitly asked for another frame during the pass
    /// that just ran — `app.rs` keeps requesting redraws while this is
    /// true, the same `ControlFlow::Wait` reasoning as [`State::
    /// is_transitioning_camera`]. A real but narrow signal: egui requests
    /// exactly one immediate repaint the instant something like a
    /// collapsible panel's "▼"/"▶" is toggled (so the very next frame
    /// reflects the click at all), but its open/closed height animation
    /// itself (`Style::animation_time`) advances purely by *elapsed
    /// wall-clock time* between calls into egui and never re-requests a
    /// repaint on its own for the rest of that animation — egui's own
    /// blanket "keep repainting while any widget's rect changes" option
    /// (`repaint_on_widget_change`) exists for exactly this gap, but its
    /// own docs recommend leaving it off ("may lead to endless repaints
    /// for an unknown reason"). This method alone only ever buys that one
    /// extra frame; see `app.rs`'s short fixed-duration "keep redrawing
    /// after any egui interaction" window for what actually carries a
    /// collapse animation through to visibly easing closed/open instead
    /// of jumping most of the way there whenever the next unrelated event
    /// happens to wake the loop back up.
    pub fn egui_wants_repaint(&self) -> bool {
        self.egui_ctx.has_requested_repaint()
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
    /// [`State::render`] already does for a manual filter change (see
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
        self.start_camera_transition(destination.position(), destination.target());
        Some(())
    }

    /// The item nearest the camera along the ray through pixel `(x, y)`,
    /// restricted to items currently passing the region filter and
    /// tag visibility toggles — picking never selects something
    /// that isn't actually drawn.
    fn pick_item_at(&self, x: f32, y: f32) -> Option<&Item> {
        let viewport = (self.size.width as f32, self.size.height as f32);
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
                ray_sphere_hit(origin, direction, center, PICK_RADIUS * self.cube_scale)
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
            return;
        };
        let Some(index) = self.items.iter().position(|item| item.id() == &id) else {
            return;
        };

        let removed = self.items.remove(index);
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

        let min = (start.0.min(end.0), start.1.min(end.1));
        let max = (start.0.max(end.0), start.1.max(end.1));
        let viewport = (self.size.width as f32, self.size.height as f32);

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
        let mut visible: Vec<ItemId> = self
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
            .map(|item| item.id().clone())
            .collect();
        visible.sort_by(|a, b| a.as_str().cmp(b.as_str()));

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

        log::debug!("focusing camera on {id:?}");
        self.start_camera_transition(target + direction * FOCUS_DISTANCE, target);
    }

    fn build_highlight_lines(
        &self,
        size_by: Option<(&str, &HashMap<String, f32>)>,
    ) -> Vec<LineVertex> {
        let mut lines = Vec::new();
        let base_half_extent = HIGHLIGHT_HALF_EXTENT * self.cube_scale;

        let find = |id: &ItemId| self.items.iter().find(|item| item.id() == id);
        // Matches each highlighted item's own rendered size (see
        // `geometry::build_visible_instances`'s `scale`), so the
        // wireframe reads as an outline of the actual cube rather than
        // visibly mismatching it whenever "Scale boxes by" is active.
        let half_extent_for = |item: &Item| -> f32 {
            let scale = size_by
                .and_then(|(key, scales)| item.properties().get(key).and_then(|v| scales.get(v)))
                .copied()
                .unwrap_or(1.0);
            base_half_extent * scale
        };

        if let Some(item) = self.selected_id.as_ref().and_then(find) {
            lines.extend(cube_wireframe(
                item.position().as_array(),
                half_extent_for(item),
                [1.0, 1.0, 1.0],
            ));
        }
        if let Some(item) = self.compare_id.as_ref().and_then(find) {
            lines.extend(cube_wireframe(
                item.position().as_array(),
                half_extent_for(item),
                [1.0, 0.85, 0.2],
            ));
        }
        for id in &self.multi_selected {
            if let Some(item) = find(id) {
                lines.extend(cube_wireframe(
                    item.position().as_array(),
                    half_extent_for(item),
                    [0.3, 0.7, 1.0],
                ));
            }
        }

        lines
    }

    fn acquire_frame(&mut self) -> Result<Option<wgpu::SurfaceTexture>, RendererError> {
        match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame) => Ok(Some(frame)),
            wgpu::CurrentSurfaceTexture::Suboptimal(frame) => Ok(Some(frame)),
            wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Outdated => {
                // Logged because a driver/compositor that keeps reporting
                // Lost/Outdated on every reconfigure attempt is exactly
                // what a "renders nothing new, but the app is still alive"
                // freeze would look like from in here.
                log::warn!(
                    "surface texture lost/outdated; reconfiguring at {}x{}",
                    self.config.width,
                    self.config.height
                );
                self.surface.configure(&self.device, &self.config);
                self.window.request_redraw();
                Ok(None)
            }
            wgpu::CurrentSurfaceTexture::Timeout => {
                log::warn!("surface texture acquisition timed out");
                self.window.request_redraw();
                Ok(None)
            }
            wgpu::CurrentSurfaceTexture::Occluded => Ok(None),
            wgpu::CurrentSurfaceTexture::Validation => Err(RendererError::SurfaceValidationFailed),
        }
    }

    fn render_items(
        &self,
        color_view: &wgpu::TextureView,
        resolve_target: Option<&wgpu::TextureView>,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Item Pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: color_view,
                depth_slice: None,
                resolve_target,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(self.clear_color),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.depth.view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            occlusion_query_set: None,
            timestamp_writes: None,
            multiview_mask: None,
        });

        pass.set_pipeline(&self.item_pipeline);
        pass.set_bind_group(0, &self.camera_bind_group, &[]);
        pass.set_vertex_buffer(0, self.item_vertex_buffer.slice(..));
        pass.set_vertex_buffer(1, self.instance_buffer.slice(..));
        pass.set_index_buffer(self.item_index_buffer.slice(..), wgpu::IndexFormat::Uint16);
        pass.draw_indexed(0..self.index_count, 0, 0..self.instance_count);
    }

    /// Draws the static compass rose and, if anything is selected, the
    /// dynamic highlight wireframe(s) — as a second pass over the same
    /// color/depth targets so lines are correctly occluded by item cubes.
    fn render_lines(
        &self,
        color_view: &wgpu::TextureView,
        resolve_target: Option<&wgpu::TextureView>,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Line Pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: color_view,
                depth_slice: None,
                resolve_target,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.depth.view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            occlusion_query_set: None,
            timestamp_writes: None,
            multiview_mask: None,
        });

        pass.set_pipeline(&self.line_pipeline);
        pass.set_bind_group(0, &self.camera_bind_group, &[]);

        if self.show_compass {
            pass.set_vertex_buffer(0, self.compass_buffer.slice(..));
            pass.draw(0..self.compass_count, 0..1);
        }

        if self.show_connections && self.connection_count > 0 {
            pass.set_vertex_buffer(0, self.connection_buffer.slice(..));
            pass.draw(0..self.connection_count, 0..1);
        }

        if self.group_count > 0 {
            pass.set_vertex_buffer(0, self.group_buffer.slice(..));
            pass.draw(0..self.group_count, 0..1);
        }

        if self.highlight_count > 0 {
            pass.set_vertex_buffer(0, self.highlight_buffer.slice(..));
            pass.draw(0..self.highlight_count, 0..1);
        }
    }

    /// Renders a frame: runs the egui overlay logic first (so a filter
    /// checkbox or legend click this frame is reflected in which items
    /// draw), then the 3D item/line passes, then paints the overlay on
    /// top. Returns `Ok(())` on success or on a transient surface
    /// condition, which requests its own redraw instead of dropping the
    /// frame silently.
    pub fn render(&mut self) -> Result<(), RendererError> {
        let Some(frame) = self.acquire_frame()? else {
            return Ok(());
        };

        let surface_view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        // Captured before anything this frame can touch `self.items`, so
        // a finished background generation (below) is its own distinct,
        // undoable step — separate from `items_before_edits` further
        // down, which covers everything the rest of the frame changes.
        let items_before_generation = self.items.clone();

        // Non-blocking: picks up a finished background generation (see
        // `ollama::generate_graph`) if there is one, before anything
        // below needs `&mut self.items`. `try_recv` never waits, so this
        // costs nothing on the many frames where nothing's pending.
        if let Some(rx) = &self.generation_rx {
            match rx.try_recv() {
                Ok(Ok(generated)) => {
                    let count = generated.len();
                    if self.settings.replace_existing {
                        self.items.clear();
                        self.selected_id = None;
                        self.compare_id = None;
                    }

                    // Two passes: every generated item needs its fresh id
                    // decided *before* any `links` (which the model wrote
                    // as plain `name`s — it has no id-generation state of
                    // its own) can be resolved to one. Safe to compute
                    // every id up front without pushing each into
                    // `self.items` in between — `fresh_item_id`'s
                    // monotonic counter already guarantees two calls in
                    // the same pass can never collide with each other,
                    // only with something already in `self.items`, which
                    // is checked regardless of push order.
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
                        // A link name the model invented, misspelled, or
                        // that just isn't anywhere else in this same
                        // batch resolves to nothing and is silently
                        // dropped — same tolerance `parse_graph_response`
                        // already applies to a malformed item as a whole.
                        for link_name in &generated_item.links {
                            if let Some(&target_id) = id_by_name.get(link_name.as_str())
                                && target_id != id
                            {
                                item.links_mut().push(target_id.clone());
                            }
                        }
                        self.items.push(item);
                    }

                    log::debug!("generation finished: {count} items");
                    self.generation_status = GenerationStatus::Success(count);
                    self.generation_rx = None;
                }
                Ok(Err(err)) => {
                    log::warn!("generation failed: {err}");
                    self.generation_status = GenerationStatus::Error(err.to_string());
                    self.generation_rx = None;
                }
                Err(mpsc::TryRecvError::Empty) => {}
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.generation_status =
                        GenerationStatus::Error("generation thread ended unexpectedly".to_owned());
                    self.generation_rx = None;
                }
            }
        }

        // Same non-blocking poll as the generation handling just above,
        // and folded into the same `items_before_generation`/
        // `record_undo_step` pair below — the two background jobs are
        // independent (nothing stops both running, and finishing, in the
        // same frame), and combining them into one undo step on the rare
        // occasion that happens is harmless, cheaper than a third
        // before/after diff pass just to keep that edge case separate.
        if let Some(rx) = &self.suggestion_rx {
            match rx.try_recv() {
                Ok(Ok((key, suggestions))) => {
                    let requested = suggestions.len();
                    let mut applied = 0usize;
                    for suggestion in &suggestions {
                        for item in &mut self.items {
                            // Re-checks "is this still missing a value"
                            // at apply time, not just at request time —
                            // a property the user filled in by hand while
                            // the request was in flight shouldn't be
                            // silently overwritten by a suggestion for
                            // what was, when it was asked for, a blank.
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
                    log::debug!(
                        "property suggestion finished: applied {applied} of {requested} for {key:?}"
                    );
                    self.suggestion_status = GenerationStatus::Success(applied);
                    self.suggestion_rx = None;
                }
                Ok(Err(err)) => {
                    log::warn!("property suggestion failed: {err}");
                    self.suggestion_status = GenerationStatus::Error(err.to_string());
                    self.suggestion_rx = None;
                }
                Err(mpsc::TryRecvError::Empty) => {}
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.suggestion_status =
                        GenerationStatus::Error("suggestion thread ended unexpectedly".to_owned());
                    self.suggestion_rx = None;
                }
            }
        }

        // Same non-blocking poll as generation/suggestion above, and
        // folded into the same undo step for the same reason: an import
        // only ever *merges* (see `merge_items`), applied here rather
        // than in `State::import_from` itself so the background thread
        // only ever does the (I/O-bound) load, never touches `self.items`
        // directly from off the render thread.
        if let Some(rx) = &self.import_rx {
            match rx.try_recv() {
                Ok(Ok(loaded)) => {
                    let count = loaded.len();
                    merge_items(&mut self.items, &loaded);
                    log::debug!("imported {count} items");
                    self.import_status = SaveStatus::Success(count);
                    self.import_rx = None;
                }
                Ok(Err(err)) => {
                    log::warn!("import failed: {err}");
                    self.import_status = SaveStatus::Error(err.to_string());
                    self.import_rx = None;
                }
                Err(mpsc::TryRecvError::Empty) => {}
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.import_status =
                        SaveStatus::Error("import thread ended unexpectedly".to_owned());
                    self.import_rx = None;
                }
            }
        }

        record_undo_step(
            &mut self.undo_stack,
            &mut self.redo_stack,
            items_before_generation,
            &self.items,
        );

        // Save/export don't touch `self.items`, so — unlike import just
        // above — they don't need to share `items_before_generation`'s
        // undo-step baseline; polled here anyway, right alongside every
        // other background job, for locality.
        if let Some(rx) = &self.save_rx {
            match rx.try_recv() {
                Ok(Ok(count)) => {
                    log::debug!("saved {count} items");
                    self.save_status = SaveStatus::Success(count);
                    self.save_rx = None;
                }
                Ok(Err(err)) => {
                    log::warn!("save failed: {err}");
                    self.save_status = SaveStatus::Error(err.to_string());
                    self.save_rx = None;
                }
                Err(mpsc::TryRecvError::Empty) => {}
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.save_status =
                        SaveStatus::Error("save thread ended unexpectedly".to_owned());
                    self.save_rx = None;
                }
            }
        }
        if let Some(rx) = &self.export_rx {
            match rx.try_recv() {
                Ok(Ok(count)) => {
                    log::debug!("exported {count} items");
                    self.export_status = SaveStatus::Success(count);
                    self.export_rx = None;
                }
                Ok(Err(err)) => {
                    log::warn!("export failed: {err}");
                    self.export_status = SaveStatus::Error(err.to_string());
                    self.export_rx = None;
                }
                Err(mpsc::TryRecvError::Empty) => {}
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.export_status =
                        SaveStatus::Error("export thread ended unexpectedly".to_owned());
                    self.export_rx = None;
                }
            }
        }

        // Advances an in-progress camera transition (see `State::
        // start_camera_transition`) by however much wall-clock time has
        // actually passed — before anything
        // below reads `self.camera` (picking aside, which only ever
        // happens from a click outside `render` — see `pick_and_select`),
        // so the compass labels and 3D pass painted later this same
        // frame reflect exactly where the interpolation landed just now,
        // not a frame-stale position.
        if let Some(transition) = &self.camera_transition {
            let (position, target, finished) = transition.sample(transition.started_at.elapsed());
            self.camera.set_position(position);
            self.camera.set_target(target);
            if finished {
                self.camera_transition = None;
            }
        }

        let viewport_size = (self.config.width as f32, self.config.height as f32);
        let mut clear_selection = false;
        let mut delete_requested = false;
        let mut list_selection_requested: Option<(ItemId, bool)> = None;
        let mut bookmark_save_clicked = false;
        let mut bookmark_goto_requested: Option<usize> = None;
        let mut bookmark_remove_requested: Option<usize> = None;
        let mut filter_preset_save_clicked = false;
        let mut filter_preset_apply_requested: Option<usize> = None;
        let mut filter_preset_remove_requested: Option<usize> = None;
        let mut focus_requested = false;
        let mut color_override_requested: Option<(String, [f32; 3])> = None;
        let mut color_reset_requested: Option<String> = None;
        let mut property_color_override_requested: Option<(String, String, [f32; 3])> = None;
        let mut property_color_reset_requested: Option<(String, String)> = None;
        let mut property_rename_requested: Option<(String, String, String)> = None;
        let mut property_key_rename_requested: Option<(String, String)> = None;
        let mut bucket_hidden_requested: Option<(String, (f64, f64), bool)> = None;
        let mut bucket_count_requested: Option<(String, usize)> = None;
        let mut gradient_style_requested: Option<(String, GradientStyle)> = None;
        let mut gradient_reset_requested: Option<String> = None;

        // Computed before `inspector_target` (which may hand out a
        // mutable borrow of one specific item) rather than passing
        // `&self.items` alongside it: the borrow checker won't allow
        // both a `&mut` into one element and a `&` over the whole `Vec`
        // at once, so the legend gets just the per-tag counts it
        // actually needs instead of the full item list. Counts every
        // item, not just currently-visible ones — see `RegionCounts`'
        // doc comment for the same reasoning applied to `region_counts`
        // below.
        let mut tag_counts: BTreeMap<String, usize> = BTreeMap::new();
        for item in &self.items {
            *tag_counts.entry(item.tag().to_owned()).or_insert(0) += 1;
        }

        let region_counts = region_counts_for(&self.items);

        // "History" panel labels — same borrow-checker reasoning as
        // `tag_counts` above (computed before `inspector_target`'s
        // mutable borrow), and cheap enough to just build unconditionally
        // every frame like everything else here: bounded by
        // `MAX_UNDO_STEPS` regardless of session length.
        let undo_labels = undo_history_labels(&self.undo_stack, &self.items);
        let redo_labels = redo_history_labels(&self.redo_stack, &self.items);

        // Same borrow-checker reasoning as `tag_counts` above: an
        // owned snapshot (not `&Item` references, which would keep
        // borrowing `self.items` for as long as this `Vec` is alive) of
        // every item currently passing the region/tag/search
        // filters, for the "Items" list panel — the same set that's
        // drawn, pickable, and labeled (see `geometry::item_is_visible`).
        // Sorted by name so the list is actually browsable by eye —
        // `self.items`' own order isn't meaningful (see
        // `next_selection`'s doc comment).
        let mut visible_items: Vec<(ItemId, String, String)> = self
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
            .map(|item| {
                (
                    item.id().clone(),
                    item.name().to_owned(),
                    item.tag().to_owned(),
                )
            })
            .collect();
        visible_items.sort_by(|a, b| a.1.cmp(&b.1));

        // The "Items" list's actual on-screen order, for resolving a
        // Ctrl+Shift+click range-select against — see
        // `State::multi_select_range`.
        let visible_order: Vec<ItemId> =
            visible_items.iter().map(|(id, _, _)| id.clone()).collect();

        // Computed here rather than inline in the `draw_panels` call
        // below, for the same borrow-checker reason as `tags`
        // above: that call already holds a `&mut Item` (via
        // `inspector_target`) borrowed from `self.items`, which a
        // `self.items.len()` read passed alongside it would conflict
        // with.
        let total_item_count = self.items.len();

        // How many items are currently missing the drafted "Suggest a
        // property" key — same borrow-checker reasoning as
        // `total_item_count` just above, so the "Suggest" section can
        // show it live as the user types a key, without waiting for a
        // click to find out there's nothing to do. `None` for a blank
        // draft, since "how many items are missing \"\"" isn't a
        // meaningful question.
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

        // Every item's id + name (not just the currently-visible ones —
        // a link to something temporarily filtered out is still a
        // perfectly sensible connection to have, or to add), sorted by
        // name, for the Inspector editor's "Connections" picker. Same
        // borrow-checker reasoning as `tag_counts`/`total_item_count`
        // above.
        let mut all_items_for_links: Vec<(ItemId, String)> = self
            .items
            .iter()
            .map(|item| (item.id().clone(), item.name().to_owned()))
            .collect();
        all_items_for_links.sort_by(|a, b| a.1.cmp(&b.1));

        let bookmark_names: Vec<String> = self
            .bookmarks
            .iter()
            .map(|bookmark| bookmark.name.clone())
            .collect();
        let filter_preset_names: Vec<String> = self
            .filter_presets
            .iter()
            .map(|preset| preset.name.clone())
            .collect();

        let filter_before = self.filter;
        let cube_scale_before = self.cube_scale;
        let mut item_submitted = false;
        let mut remove_property_key: Option<String> = None;

        let raw_input = self.egui_winit.take_egui_input(&self.window);
        self.egui_ctx.begin_pass(raw_input);

        // Applied here, right at the start of the pass, so every panel
        // drawn *this* frame already reflects whatever "Dark mode" was
        // left at by the end of the previous one — the "Settings"
        // checkbox that flips `dark_mode` itself only takes effect
        // starting the frame *after* it's clicked, same one-frame lag
        // every other toggle here has between being set mid-frame and
        // being read at the next frame's start.
        self.egui_ctx.set_visuals(if self.dark_mode {
            egui::Visuals::dark()
        } else {
            egui::Visuals::light()
        });

        // `modifiers.command` is egui's cross-platform "the OS's primary
        // shortcut modifier" — Cmd on macOS, Ctrl elsewhere — so this
        // fires on Ctrl+S/Cmd+S regardless of host platform, matching
        // the equivalent "Save" button (see `ui::draw_settings`) that's
        // shown alongside it. Checked here rather than in `app.rs`
        // (unlike F/R/F11, which winit sees directly) since egui already
        // tracks modifier state cleanly from the events fed to it above.
        if self
            .egui_ctx
            .input(|i| i.modifiers.command && i.key_pressed(egui::Key::S))
        {
            self.save_to_disk();
        }
        // Same rationale, for `Ctrl+Z`/`Ctrl+Shift+Z` — checked (and
        // applied) here, *before* `items_before_edits` is captured below,
        // so undo/redo's own item-list swap is never itself mistaken for
        // "an edit that happened this frame" by the diff at the bottom
        // of this function (which would otherwise immediately push right
        // back what undo/redo just popped, and wipe the stack redo/undo
        // just populated).
        if self
            .egui_ctx
            .input(|i| i.modifiers.command && !i.modifiers.shift && i.key_pressed(egui::Key::Z))
        {
            self.undo();
        }
        if self.egui_ctx.input(|i| {
            i.modifiers.command
                && ((i.modifiers.shift && i.key_pressed(egui::Key::Z))
                    || i.key_pressed(egui::Key::Y))
        }) {
            self.redo();
        }
        // `Ctrl+A` — unlike Ctrl+S/Z/Shift+Z above, this *is* gated on no
        // text field having focus: egui's own `TextEdit` widgets already
        // bind `Ctrl+A` to "select all text", and both would otherwise
        // fire on the exact same keystroke — silently multi-selecting
        // every visible item while, say, renaming a tag or typing a
        // property value, which would be a confusing surprise rather
        // than a useful shortcut.
        if !self.wants_keyboard_input()
            && self
                .egui_ctx
                .input(|i| i.modifiers.command && i.key_pressed(egui::Key::A))
        {
            self.select_all_visible(&visible_order);
        }
        // `Ctrl+D` duplicates the current selection — mirrors the
        // "Duplicate" button in the (single-item) Inspector (see
        // `duplicate_requested`'s handling below). Same text-field
        // gating as `Ctrl+A` just above, so renaming something whose
        // draft happens to contain a "d" character (or any other field)
        // never accidentally duplicates the selected item.
        let duplicate_shortcut_pressed = !self.wants_keyboard_input()
            && self
                .egui_ctx
                .input(|i| i.modifiers.command && i.key_pressed(egui::Key::D));

        // Captured *after* undo/redo (see above), so this is the correct
        // baseline for "did the rest of this frame change anything" —
        // compared against `self.items` again near the end of this
        // function. Covers the property-key backfill just below, every
        // `draw_panels`-driven edit, and the various `*_requested`
        // handling blocks that follow it.
        let mut items_before_edits = self.items.clone();

        // Property keys are a schema shared by every item, not private
        // to whichever one happened to be given a key first — so before
        // anything else, backfill every item with an empty value for
        // any key *some other* item already has (see
        // `backfill_property_keys`). Cheap (a handful of keys across a
        // modest item count) enough to just do unconditionally every
        // frame, same as the instance/compass/highlight buffers below.
        // Computed (and applied) before `inspector_target` for the same
        // borrow-checker reason as `tag_counts` above. Run again
        // further down, after `draw_panels` and the `*_requested`
        // handling blocks that follow it, in case one of those just
        // introduced a key that didn't exist yet when this pass ran —
        // see that call's own comment.
        let all_property_keys = backfill_property_keys(&mut self.items);

        // The data behind the "Properties" panel (see
        // `ui::draw_property_filters`) — the same shape `tag_counts`
        // is for the built-in Tag field, one level deeper: every
        // property key mapped to its own distinct values and how many
        // items currently hold each. Computed after the backfill above
        // so a key some items don't set explicitly still shows its
        // (possibly empty-string) value consistently across all of them.
        let property_value_counts: BTreeMap<String, BTreeMap<String, usize>> = {
            let mut counts: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();
            for item in &self.items {
                for (key, value) in item.properties() {
                    *counts
                        .entry(key.clone())
                        .or_default()
                        .entry(value.clone())
                        .or_default() += 1;
                }
            }
            counts
        };

        // Numeric properties (every non-empty value parses as a plain
        // number, e.g. `loc`) get bucketed into ranges instead of
        // showing one row per exact value — see `numeric_buckets_for`.
        // Computed once here and reused both for the "Properties"
        // panel's numeric rows and to translate a bucket-level
        // show/hide toggle into the same per-exact-value hiding every
        // other property uses (right below), so nothing downstream of
        // this point needs to know buckets exist at all.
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

        // The "Stats" panel's per-numeric-property average — computed
        // once here (from the same `property_value_counts` numeric
        // buckets are, restricted to the same numeric keys) rather than
        // in `ui::draw_stats` itself, same reasoning as every other
        // heavier computation in this file staying out of the purely
        // presentational `ui` module.
        let numeric_averages: BTreeMap<String, f64> = numeric_property_buckets
            .keys()
            .filter_map(|key| {
                let average = numeric_average(property_value_counts.get(key)?)?;
                Some((key.clone(), average))
            })
            .collect();

        // Drops hidden-bucket state for a property that's no longer
        // numeric (or no longer exists) — same staleness reasoning as
        // `tag_name_drafts.retain` above: a stale bucket index
        // would otherwise silently apply to whatever range that index
        // happens to mean if the property becomes numeric again later.
        self.hidden_numeric_buckets
            .retain(|key, _| numeric_property_buckets.contains_key(key));
        self.numeric_bucket_counts
            .retain(|key, _| numeric_property_buckets.contains_key(key));
        self.gradient_styles
            .retain(|key, _| numeric_property_buckets.contains_key(key));

        // Syncs each numeric property's hidden buckets into
        // `hidden_property_values` — the same per-exact-value hiding
        // mechanism a categorical property's rows edit directly, one
        // value at a time (see `ui::draw_property_filters`), just
        // computed here from bucket indices instead. Every filtering
        // call site downstream (`geometry::item_is_visible` and
        // friends) only ever reads `hidden_property_values`, so none of
        // them need to know numeric buckets exist.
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

        // Same staleness handling as `hidden_numeric_buckets`/
        // `numeric_bucket_counts` just above: a `color_by_property`
        // naming a key that's since been removed (or that no longer has
        // any values at all) would otherwise keep the "Properties"
        // panel's "Color boxes by" selector showing a choice that no
        // longer means anything, and every cube would silently fall back
        // to Tag anyway (its `color_by_colors` lookup below would
        // just be empty) — clearing it here instead keeps the panel's
        // displayed selection honest.
        if self
            .color_by_property
            .as_ref()
            .is_some_and(|key| !property_value_counts.contains_key(key))
        {
            self.color_by_property = None;
        }

        // Same reasoning, but gated on staying *numeric* rather than
        // merely existing — `size_by_property` only ever names a
        // property with a low-to-high spread to scale by (see
        // `numeric_property_buckets`), never a plain category.
        if self
            .size_by_property
            .as_ref()
            .is_some_and(|key| !numeric_property_buckets.contains_key(key))
        {
            self.size_by_property = None;
        }

        // Same reasoning as `color_by_property` — `group_by_property`
        // isn't restricted to numeric keys (see its own doc comment), so
        // it's gated on merely existing, same as `color_by_property`.
        if self
            .group_by_property
            .as_ref()
            .is_some_and(|key| !property_value_counts.contains_key(key))
        {
            self.group_by_property = None;
        }

        // Computed inline via direct field access, not through the
        // (otherwise identical) `Self::inspector_target` helper: a
        // method call borrows `*self` as a whole from the caller's side
        // regardless of which fields it actually touches, which would
        // conflict with every other `&mut self.field` below in this
        // same call — direct field expressions are what let the borrow
        // checker see they're disjoint.
        let inspector_target = if self.multi_selected.len() > 2 {
            // Priority over `compare_id`/`selected_id` below — see
            // `ui::InspectorTarget::CompareMany`'s own doc comment for
            // why. Exactly 2 multi-selected still falls through to the
            // ordinary `Compare` path below rather than this one, so a
            // pair keeps its distance/Δ display either way it was picked.
            // Shows whatever subset of the multi-selection still resolves
            // to a real item — same graceful-degradation tolerance
            // `next_selection` already applies when a stale id (deleted
            // individually rather than through the bulk-delete path that
            // keeps `multi_selected` itself in sync) lingers — rather
            // than blanking out entirely just because the count dropped.
            let items: Vec<&Item> = self
                .items
                .iter()
                .filter(|item| self.multi_selected.contains(item.id()))
                .collect();
            if items.is_empty() {
                ui::InspectorTarget::None
            } else {
                ui::InspectorTarget::CompareMany(items)
            }
        } else if let Some(compare_id) = self.compare_id.clone() {
            let selected = self
                .selected_id
                .as_ref()
                .and_then(|id| self.items.iter().find(|item| item.id() == id));
            let compare = self.items.iter().find(|item| item.id() == &compare_id);
            match (selected, compare) {
                (Some(a), Some(b)) => ui::InspectorTarget::Compare(a, b),
                _ => ui::InspectorTarget::None,
            }
        } else if let Some(selected_id) = self.selected_id.clone() {
            match self.items.iter_mut().find(|item| item.id() == &selected_id) {
                Some(item) => ui::InspectorTarget::Edit(item),
                None => ui::InspectorTarget::None,
            }
        } else {
            ui::InspectorTarget::None
        };

        let mut tag_rename_requested: Option<(String, String)> = None;
        let mut generate_clicked = false;
        let mut generate_cancel_clicked = false;
        let generation_in_progress = self.generation_rx.is_some();
        let mut suggest_property_clicked = false;
        let mut suggest_cancel_clicked = false;
        let suggestion_in_progress = self.suggestion_rx.is_some();
        let mut duplicate_requested = false;
        let mut save_clicked = false;
        let mut undo_clicked = false;
        let mut redo_clicked = false;
        let mut export_clicked = false;
        let mut import_clicked = false;
        let mut screenshot_clicked = false;
        let mut multi_toggle_requested: Option<ItemId> = None;
        let mut range_select_requested: Option<ItemId> = None;
        let mut bulk_delete_requested = false;
        let mut multi_select_clear_requested = false;
        let mut clear_all_requested = false;
        let mut bulk_move_requested = false;
        let mut bulk_set_tag_requested = false;
        let mut bulk_set_property_requested = false;
        let mut undo_to_requested: Option<usize> = None;
        let mut redo_to_requested: Option<usize> = None;
        let mut multi_focus_requested = false;

        self.ui_panel_rects = ui::draw_panels(
            &self.egui_ctx,
            &mut self.search_query,
            &mut self.show_item_labels,
            &mut self.show_compass,
            &mut self.show_connections,
            &mut self.cube_scale,
            &filter_preset_names,
            &mut self.filter_preset_name_draft,
            &mut filter_preset_save_clicked,
            &mut filter_preset_apply_requested,
            &mut filter_preset_remove_requested,
            &mut self.show_help,
            &tag_counts,
            &region_counts,
            &mut self.filter,
            &mut self.region_labels,
            &mut self.axis_labels,
            &mut self.show_axis_labels_panel,
            &mut self.hidden_tags,
            &mut self.tag_name_drafts,
            &mut tag_rename_requested,
            &self.custom_colors,
            &mut color_override_requested,
            &mut color_reset_requested,
            &property_value_counts,
            &numeric_property_buckets,
            &numeric_averages,
            &self.hidden_numeric_buckets,
            &mut bucket_hidden_requested,
            &self.numeric_bucket_counts,
            &mut bucket_count_requested,
            &self.gradient_styles,
            &mut gradient_style_requested,
            &mut gradient_reset_requested,
            &mut self.hidden_property_values,
            &self.property_value_colors,
            &mut self.color_by_property,
            &mut self.size_by_property,
            &mut self.group_by_property,
            &mut property_color_override_requested,
            &mut property_color_reset_requested,
            &mut self.property_value_drafts,
            &mut property_rename_requested,
            &mut self.property_key_drafts,
            &mut property_key_rename_requested,
            &visible_items,
            self.selected_id.as_ref(),
            self.compare_id.as_ref(),
            &mut list_selection_requested,
            &self.multi_selected,
            &mut multi_toggle_requested,
            &mut range_select_requested,
            &mut bulk_delete_requested,
            &mut multi_select_clear_requested,
            &mut self.bulk_edit_form,
            &mut bulk_move_requested,
            &mut bulk_set_tag_requested,
            &mut bulk_set_property_requested,
            &mut multi_focus_requested,
            inspector_target,
            &all_items_for_links,
            &mut self.editing_selected,
            &mut clear_selection,
            &mut delete_requested,
            &mut duplicate_requested,
            &mut focus_requested,
            &mut remove_property_key,
            &all_property_keys,
            &mut self.new_property_form,
            &mut self.new_item_form,
            &mut item_submitted,
            &mut self.settings,
            &self.generation_status,
            generation_in_progress,
            &mut generate_clicked,
            &mut generate_cancel_clicked,
            &mut self.suggest_property_key,
            suggest_missing_count,
            &self.suggestion_status,
            suggestion_in_progress,
            &mut suggest_property_clicked,
            &mut suggest_cancel_clicked,
            self.save_path.is_some(),
            &self.save_status,
            self.save_rx.is_some(),
            &mut save_clicked,
            !self.undo_stack.is_empty(),
            !self.redo_stack.is_empty(),
            &mut undo_clicked,
            &mut redo_clicked,
            &undo_labels,
            &redo_labels,
            &mut undo_to_requested,
            &mut redo_to_requested,
            &mut self.export_path_draft,
            &self.export_status,
            self.export_rx.is_some(),
            &mut export_clicked,
            &mut self.import_path_draft,
            &self.import_status,
            self.import_rx.is_some(),
            &mut import_clicked,
            &mut self.screenshot_path_draft,
            &self.screenshot_status,
            &mut screenshot_clicked,
            &mut self.dark_mode,
            &bookmark_names,
            &mut self.bookmark_name_draft,
            &mut bookmark_save_clicked,
            &mut bookmark_goto_requested,
            &mut bookmark_remove_requested,
            total_item_count,
            &mut clear_all_requested,
        );

        if let Some(key) = remove_property_key {
            log::debug!(
                "removing property {key:?} from all {} items",
                self.items.len()
            );
            for item in &mut self.items {
                item.properties_mut().remove(&key);
            }
            // Otherwise this key's hidden/color/draft state would sit
            // around unreachable (the "Properties" panel has nothing
            // left to show it against) and silently reattach, as if the
            // user had set it up fresh, if a key with the same name is
            // ever added again later.
            self.hidden_property_values.remove(&key);
            self.property_value_colors.remove(&key);
            self.property_value_drafts.remove(&key);
            if self.color_by_property.as_deref() == Some(key.as_str()) {
                self.color_by_property = None;
            }
        }

        // "Cancel" (shown only while a request is in flight — see
        // `ui::draw_settings`) doesn't actually stop the blocking
        // `ureq` call already running on the background thread; it just
        // drops this end of its channel and goes back to `Idle` right
        // away, so the UI stops showing "in progress" and a fresh
        // request can start immediately instead of waiting out
        // `ollama::REQUEST_TIMEOUT`. The abandoned thread's own
        // `tx.send(result)`, whenever it eventually finishes, then finds
        // nobody listening and is silently dropped — same as if `State`
        // itself had been dropped mid-request.
        if generate_cancel_clicked {
            log::debug!("generation cancelled");
            self.generation_rx = None;
            self.generation_status = GenerationStatus::Idle;
        }
        if suggest_cancel_clicked {
            log::debug!("property suggestion cancelled");
            self.suggestion_rx = None;
            self.suggestion_status = GenerationStatus::Idle;
        }

        if generate_clicked && self.generation_rx.is_none() {
            let host = self.settings.ollama_host.trim().to_owned();
            let model = self.settings.ollama_model.trim().to_owned();
            let prompt = self.settings.graph_prompt.trim().to_owned();

            log::debug!("starting generation: host={host:?} model={model:?}");
            let (tx, rx) = mpsc::channel();
            self.generation_rx = Some(rx);
            self.generation_status = GenerationStatus::InProgress;

            std::thread::spawn(move || {
                let result = ollama::generate_graph(&host, &model, &prompt);
                // The receiver only goes away if `State` itself is
                // dropped (e.g. the window closed) or the request is
                // cancelled (see the `generate_cancel_clicked` handling
                // above) mid-request; nothing to report back to at that
                // point.
                let _ = tx.send(result);
            });
        }

        if suggest_property_clicked && self.suggestion_rx.is_none() {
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
            } else {
                log::debug!(
                    "starting property suggestion: key={key:?} host={host:?} model={model:?} items={}",
                    contexts.len()
                );
                let (tx, rx) = mpsc::channel();
                self.suggestion_rx = Some(rx);
                self.suggestion_status = GenerationStatus::InProgress;

                std::thread::spawn(move || {
                    let result = ollama::suggest_property(&host, &model, &key, &contexts)
                        .map(|suggestions| (key, suggestions));
                    let _ = tx.send(result);
                });
            }
        }

        if let Some((old_name, new_name)) = tag_rename_requested {
            log::debug!(
                "renaming tag {old_name:?} -> {new_name:?} on all {} items",
                self.items.len()
            );
            for item in &mut self.items {
                if item.tag() == old_name {
                    *item.tag_mut() = new_name.clone();
                }
            }
            if self.hidden_tags.remove(&old_name) {
                self.hidden_tags.insert(new_name.clone());
            }
            // A custom color follows a rename too, same as visibility —
            // it's the *tag's* color, not tied to the specific
            // string it happened to be spelled as before.
            if let Some(color) = self.custom_colors.remove(&old_name) {
                self.custom_colors.insert(new_name.clone(), color);
            }
            // Drops the stale draft under the old name and reseeds the
            // new one to its own (just-confirmed) name, rather than
            // leaving whatever partial text was typed sitting there.
            self.tag_name_drafts.remove(&old_name);
            self.tag_name_drafts.insert(new_name.clone(), new_name);
        }

        if let Some((tag, color)) = color_override_requested {
            log::debug!("custom color for {tag:?}: {color:?}");
            self.custom_colors.insert(tag, color);
        }
        if let Some(tag) = color_reset_requested {
            log::debug!("reset {tag:?} to its default color");
            self.custom_colors.remove(&tag);
        }

        if let Some((key, old_value, new_value)) = property_rename_requested {
            log::debug!(
                "renaming property {key:?} value {old_value:?} -> {new_value:?} on all {} items",
                self.items.len()
            );
            for item in &mut self.items {
                if item.properties().get(&key).map(String::as_str) == Some(old_value.as_str()) {
                    item.properties_mut().insert(key.clone(), new_value.clone());
                }
            }
            if let Some(hidden) = self.hidden_property_values.get_mut(&key)
                && hidden.remove(&old_value)
            {
                hidden.insert(new_value.clone());
            }
            // A custom color follows a rename too, same as visibility —
            // it's the *value's* color, not tied to the specific string
            // it happened to be spelled as before.
            if let Some(colors) = self.property_value_colors.get_mut(&key)
                && let Some(color) = colors.remove(&old_value)
            {
                colors.insert(new_value.clone(), color);
            }
            if let Some(drafts) = self.property_value_drafts.get_mut(&key) {
                drafts.remove(&old_value);
                drafts.insert(new_value.clone(), new_value);
            }
        }

        if let Some((old_key, new_key)) = property_key_rename_requested {
            log::debug!(
                "renaming property key {old_key:?} -> {new_key:?} on all {} items",
                self.items.len()
            );
            for item in &mut self.items {
                if let Some(value) = item.properties_mut().remove(&old_key) {
                    item.properties_mut().insert(new_key.clone(), value);
                }
            }
            // Every other piece of per-key state follows the rename too,
            // same reasoning as a tag/value rename above — it's the
            // *key's* hidden set/colors/bucket settings/gradient, not
            // tied to the specific string it happened to be spelled as
            // before.
            if let Some(hidden) = self.hidden_property_values.remove(&old_key) {
                self.hidden_property_values.insert(new_key.clone(), hidden);
            }
            if let Some(colors) = self.property_value_colors.remove(&old_key) {
                self.property_value_colors.insert(new_key.clone(), colors);
            }
            if let Some(drafts) = self.property_value_drafts.remove(&old_key) {
                self.property_value_drafts.insert(new_key.clone(), drafts);
            }
            if let Some(hidden_buckets) = self.hidden_numeric_buckets.remove(&old_key) {
                self.hidden_numeric_buckets
                    .insert(new_key.clone(), hidden_buckets);
            }
            if let Some(count) = self.numeric_bucket_counts.remove(&old_key) {
                self.numeric_bucket_counts.insert(new_key.clone(), count);
            }
            if let Some(style) = self.gradient_styles.remove(&old_key) {
                self.gradient_styles.insert(new_key.clone(), style);
            }
            if self.color_by_property.as_deref() == Some(old_key.as_str()) {
                self.color_by_property = Some(new_key.clone());
            }
            if self.size_by_property.as_deref() == Some(old_key.as_str()) {
                self.size_by_property = Some(new_key.clone());
            }
            if self.group_by_property.as_deref() == Some(old_key.as_str()) {
                self.group_by_property = Some(new_key.clone());
            }
            if self.suggest_property_key == old_key {
                self.suggest_property_key = new_key.clone();
            }
            // Drops the stale draft under the old key — the pruning at
            // the top of `draw_property_filters` would clear it next
            // frame anyway (the old key no longer exists), but doing it
            // here avoids relying on that timing.
            self.property_key_drafts.remove(&old_key);
        }

        if let Some((key, value, color)) = property_color_override_requested {
            log::debug!("custom color for property {key:?}={value:?}: {color:?}");
            self.property_value_colors
                .entry(key)
                .or_default()
                .insert(value, color);
        }
        if let Some((key, value)) = property_color_reset_requested {
            log::debug!("reset property {key:?}={value:?} to its default color");
            if let Some(colors) = self.property_value_colors.get_mut(&key) {
                colors.remove(&value);
            }
        }
        if let Some((key, count)) = bucket_count_requested {
            log::debug!("numeric property {key:?} bucket count -> {count}");
            if count == DEFAULT_NUMERIC_BUCKET_COUNT {
                self.numeric_bucket_counts.remove(&key);
            } else {
                self.numeric_bucket_counts.insert(key, count);
            }
        }
        if let Some((key, (low, high), hidden)) = bucket_hidden_requested {
            log::debug!("numeric property {key:?} bucket {low}-{high}: hidden={hidden}");
            let bits = (low.to_bits(), high.to_bits());
            let bounds = self.hidden_numeric_buckets.entry(key).or_default();
            if hidden {
                bounds.insert(bits);
            } else {
                bounds.remove(&bits);
            }
        }
        if let Some((key, style)) = gradient_style_requested {
            log::debug!(
                "numeric property {key:?} gradient -> low={:?} high={:?} contrast={}",
                style.low,
                style.high,
                style.contrast
            );
            // Same sparse-entries convention as `bucket_count_requested`
            // just above: a style that's back to matching the default
            // (e.g. the user dragged contrast back to `1.0` by hand)
            // doesn't need its own entry at all.
            if style == GradientStyle::default() {
                self.gradient_styles.remove(&key);
            } else {
                self.gradient_styles.insert(key, style);
            }
        }
        if let Some(key) = gradient_reset_requested {
            log::debug!("reset numeric property {key:?} gradient to its default");
            self.gradient_styles.remove(&key);
        }

        if clear_selection {
            self.clear_selection();
        }

        if delete_requested {
            self.delete_selected();
        }

        if let Some((id, as_compare)) = list_selection_requested {
            self.select_item(Some(id), as_compare);
        }
        if let Some(id) = multi_toggle_requested {
            self.multi_select_toggle(id);
        }
        if let Some(id) = range_select_requested {
            self.multi_select_range(id, &visible_order);
        }
        if multi_select_clear_requested {
            self.clear_multi_selection();
        }
        if bulk_delete_requested {
            self.delete_multi_selected();
        }
        if clear_all_requested {
            self.clear_all_items();
        }
        if bulk_move_requested {
            let (dx, dy, dz) = (
                self.bulk_edit_form.dx,
                self.bulk_edit_form.dy,
                self.bulk_edit_form.dz,
            );
            self.bulk_move_selected(dx, dy, dz);
            // Reset back to "no offset" so a stray extra click on "Move"
            // doesn't silently nudge the same items again.
            self.bulk_edit_form.dx = 0.0;
            self.bulk_edit_form.dy = 0.0;
            self.bulk_edit_form.dz = 0.0;
        }
        if bulk_set_tag_requested {
            let tag = self.bulk_edit_form.tag.trim().to_owned();
            if !tag.is_empty() {
                self.bulk_set_tag(&tag);
            }
            self.bulk_edit_form.tag.clear();
        }
        if bulk_set_property_requested {
            let key = self.bulk_edit_form.property_key.trim().to_owned();
            let value = self.bulk_edit_form.property_value.trim().to_owned();
            if !key.is_empty() {
                self.bulk_set_property(&key, &value);
            }
            self.bulk_edit_form.property_key.clear();
            self.bulk_edit_form.property_value.clear();
        }
        if multi_focus_requested {
            self.focus_on_multi_selected();
        }

        if focus_requested {
            self.focus_on_selected();
        }

        if (duplicate_requested || duplicate_shortcut_pressed)
            && let Some(id) = self.selected_id.clone()
            && let Some(original) = self.items.iter().find(|item| item.id() == &id).cloned()
        {
            let new_id = fresh_item_id(&self.items, &mut self.next_item_ordinal, "duplicate");
            let duplicate = duplicate_of(&original, new_id);
            log::debug!("duplicated item {:?} as {:?}", id, duplicate.id());
            self.selected_id = Some(duplicate.id().clone());
            self.items.push(duplicate);
        }

        if save_clicked {
            self.save_to_disk();
        }
        // Re-baselines `items_before_edits` immediately after applying,
        // same reasoning as the `Ctrl+Z`/`Ctrl+Shift+Z` handling above —
        // undo/redo triggered by a button click can only be discovered
        // here, *after* `items_before_edits` was already captured (it
        // depends on `draw_panels`'s return value), so without this the
        // diff at the bottom of this function would mistake undo/redo's
        // own item-list swap for a fresh edit: pushing the pre-undo state
        // right back onto `undo_stack` and wiping the `redo_stack` entry
        // `self.undo()` just correctly populated.
        if undo_clicked {
            self.undo();
            items_before_edits = self.items.clone();
        }
        if redo_clicked {
            self.redo();
            items_before_edits = self.items.clone();
        }
        // Same re-baselining as `undo_clicked`/`redo_clicked` just above,
        // for the same reason — a "History" panel row can jump several
        // steps in one click, but it's still discovered only after
        // `items_before_edits` was already captured.
        if let Some(count) = undo_to_requested {
            self.undo_to(count);
            items_before_edits = self.items.clone();
        }
        if let Some(count) = redo_to_requested {
            self.redo_to(count);
            items_before_edits = self.items.clone();
        }
        if export_clicked {
            let path = self.export_path_draft.clone();
            self.export_visible(&path);
        }
        if import_clicked {
            let path = self.import_path_draft.clone();
            self.import_from(&path);
        }
        if screenshot_clicked {
            // Only *arms* the capture here — the frame this button click
            // was drawn in hasn't actually been rendered yet at this
            // point in `render`, so the real work happens at the very
            // end of this same call (see `capture_screenshot`'s doc
            // comment and its call site below).
            if self.screenshot_path_draft.trim().is_empty() {
                self.screenshot_status = SaveStatus::Error("enter a file path first".to_owned());
            } else {
                self.screenshot_requested = true;
            }
        }

        if bookmark_save_clicked {
            let name = std::mem::take(&mut self.bookmark_name_draft);
            self.save_bookmark(&name);
        }
        if let Some(index) = bookmark_goto_requested {
            self.goto_bookmark(index);
        }
        if let Some(index) = bookmark_remove_requested {
            self.remove_bookmark(index);
        }

        if filter_preset_save_clicked {
            let name = std::mem::take(&mut self.filter_preset_name_draft);
            self.save_filter_preset(&name);
        }
        if let Some(index) = filter_preset_apply_requested {
            self.apply_filter_preset(index);
        }
        if let Some(index) = filter_preset_remove_requested {
            self.remove_filter_preset(index);
        }

        if item_submitted {
            let id = fresh_item_id(&self.items, &mut self.next_item_ordinal, "added");

            let position = Position::new(
                self.new_item_form.x,
                self.new_item_form.y,
                self.new_item_form.z,
            );
            let item = Item::new(
                id,
                self.new_item_form.name.trim(),
                self.new_item_form.tag.trim(),
                position,
            );
            log::debug!("added item {:?} at {:?}", item.name(), position);
            self.items.push(item);

            // Not auto-reframed: the "region filter changed" block below
            // is the only place this function reframes the camera, and
            // adding an item — like hiding a tag — is populating
            // the current view, not navigating to a new one.
            self.new_item_form = NewItemForm::default();
        }

        // A property key can also first appear *during* this same frame
        // — "Add property" in the Inspector only ever touches the one
        // item being edited (see `ui::draw_item_editor`), and "Import
        // from..." merges in whatever keys the loaded file happens to
        // carry — so the backfill above (computed from `self.items`
        // *before* `draw_panels` and the `*_requested` blocks below it
        // ran) can't have seen it yet. Re-running it now, right before
        // the undo diff, folds that propagation into the very same undo
        // step as the edit that introduced the key, instead of it
        // showing up a frame later as its own separate, confusingly-
        // labeled step that a plain `Ctrl+Z` would undo first, leaving
        // the actual edit still applied.
        backfill_property_keys(&mut self.items);

        record_undo_step(
            &mut self.undo_stack,
            &mut self.redo_stack,
            items_before_edits,
            &self.items,
        );

        // Filtering *down* to a region should feel like zooming into it —
        // reframe the camera whenever the region filter change hid
        // something that was visible a moment ago (see
        // `filter_hides_something_new`'s doc comment for why unhiding
        // alone deliberately doesn't reframe, same as a tag
        // visibility toggle never does). Done *before* the compass
        // labels are painted below (and before the GPU camera buffer is
        // written, later in this function) so both use this frame's
        // final camera — using the pre-reframe one for either would make
        // the labels/3D-scene visibly lag the reframe by a frame.
        if filter_hides_something_new(filter_before, self.filter) {
            log::debug!(
                "region filter hid something: {:?} -> reframing",
                self.filter
            );
            self.reset_camera();
        }

        // Only rewrites the vertex buffer when the "Cube size" slider
        // actually moved this frame — cheap regardless (8 vertices), but
        // no reason to hit the GPU with an identical write on the many
        // frames where it didn't.
        if self.cube_scale != cube_scale_before {
            let scaled: [Vertex; 8] = CUBE_VERTICES.map(|vertex| Vertex {
                position: [
                    vertex.position[0] * self.cube_scale,
                    vertex.position[1] * self.cube_scale,
                    vertex.position[2] * self.cube_scale,
                ],
            });
            self.queue
                .write_buffer(&self.item_vertex_buffer, 0, bytemuck::cast_slice(&scaled));
        }

        if self.show_compass {
            ui::draw_compass_labels(
                &self.egui_ctx,
                &self.camera,
                viewport_size,
                self.compass_reach,
                &self.axis_labels,
            );
        }
        ui::draw_item_labels(
            &self.egui_ctx,
            &self.items,
            self.filter,
            &self.hidden_tags,
            &self.hidden_property_values,
            &self.search_query,
            self.show_item_labels,
            &self.camera,
            viewport_size,
        );

        // Drawn from the same post-reframe camera as the two calls
        // above, for the same reason (see `draw_panels`'s own doc
        // comment on why it can't itself be called from that camera —
        // this function isn't part of `draw_panels`, so it doesn't share
        // that constraint, but it does share the "must reflect this
        // frame's *final* camera" requirement). Its rect is appended to
        // `ui_panel_rects` by hand (rather than folded into
        // `draw_panels`'s own return value) for the same reason: it
        // isn't drawn until after `draw_panels` has already returned.
        let (minimap_rect, minimap_clicked) = ui::draw_minimap(
            &self.egui_ctx,
            &self.items,
            self.filter,
            &self.hidden_tags,
            &self.hidden_property_values,
            &self.search_query,
            &self.custom_colors,
            self.compass_reach,
            &self.camera,
            self.selected_id.as_ref(),
        );
        if let Some(rect) = minimap_rect {
            self.ui_panel_rects.push(rect);
        }
        if let Some(id) = minimap_clicked {
            self.select_item(Some(id), false);
        }

        if let Some((start, end)) = self.box_select_drag {
            ui::draw_box_select(&self.egui_ctx, start, end);
        }
        let mut full_output = self.egui_ctx.end_pass();

        // Uploads this frame's final camera (after the possible reframe
        // above) to the GPU. Doing this here, rather than relying on a
        // separate external call before `render()`, guarantees the 3D
        // pass below never draws with a stale matrix — a caller-driven
        // `update()` before `render()` can't see a reframe that only
        // happens *inside* this function.
        self.update();

        // The "color boxes by <property>" lookup (value -> color) for
        // whichever property (if any) `color_by_property` currently
        // names — computed fresh each frame, after `draw_panels` above
        // (so a selector change this same frame already takes effect,
        // not one frame late), from the same `property_value_counts`/
        // `numeric_property_buckets` it read. A numeric property gets
        // the same low-to-high gradient the "Properties" panel's own
        // bucket rows use (see `gradient_color`/`apply_contrast` and
        // `gradient_styles` for that property's own low/high/contrast,
        // if customized), just evaluated per exact value here rather
        // than snapped to a bucket, so two items only a little apart in
        // value read as only a little apart in color instead of jumping
        // a whole bucket's width at a time. A categorical property
        // reuses its panel row color — a custom override from
        // `property_value_colors` where one was set, otherwise the same
        // deterministic hash-based default every unstyled value gets
        // there — so the 3D view and the panel never show a given value
        // two different colors.
        let color_by_colors: Option<HashMap<String, [f32; 3]>> =
            self.color_by_property.as_ref().map(|key| {
                if let Some(buckets) = numeric_property_buckets.get(key) {
                    let overall_low = buckets.first().map_or(0.0, |bucket| bucket.low);
                    let overall_high = buckets.last().map_or(0.0, |bucket| bucket.high);
                    let overall_span = overall_high - overall_low;
                    let style = self.gradient_styles.get(key).copied().unwrap_or_default();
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
                                gradient_color(
                                    apply_contrast(t, style.contrast),
                                    style.low,
                                    style.high,
                                ),
                            ))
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

        // The "scale boxes by <property>" lookup (value -> size
        // multiplier) for whichever numeric property (if any)
        // `size_by_property` currently names — same freshness and
        // per-exact-value reasoning as `color_by_colors` above, just
        // mapped to `[MIN_SIZE_SCALE, MAX_SIZE_SCALE]` instead of a
        // color. Always the numeric branch: `size_by_property` is kept
        // numeric-only by the staleness check above, since a plain
        // category has no "small vs. large" ordering to map to a size.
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
        upload(
            &self.device,
            &self.queue,
            &mut self.instance_buffer,
            &mut self.instance_capacity,
            &instances,
            "Item Instance Buffer",
        );
        self.instance_count = instances.len() as u32;

        // Rebuilt every frame from the current filter (not just once at
        // startup) so a hidden region's arms/boundary edges actually
        // fade — cheap regardless (a couple dozen vertices) given items
        // and the highlight wireframe below are already rebuilt the
        // same way every frame.
        let compass_lines = build_compass_lines(self.compass_reach, self.filter);
        upload(
            &self.device,
            &self.queue,
            &mut self.compass_buffer,
            &mut self.compass_capacity,
            &compass_lines,
            "Compass Line Buffer",
        );
        self.compass_count = compass_lines.len() as u32;

        let highlight = self.build_highlight_lines(
            self.size_by_property
                .as_deref()
                .zip(size_by_scales.as_ref()),
        );
        upload(
            &self.device,
            &self.queue,
            &mut self.highlight_buffer,
            &mut self.highlight_capacity,
            &highlight,
            "Highlight Line Buffer",
        );
        self.highlight_count = highlight.len() as u32;

        let connections = build_connection_lines(
            &self.items,
            self.filter,
            &self.hidden_tags,
            &self.hidden_property_values,
            &self.search_query,
        );
        upload(
            &self.device,
            &self.queue,
            &mut self.connection_buffer,
            &mut self.connection_capacity,
            &connections,
            "Connection Line Buffer",
        );
        self.connection_count = connections.len() as u32;

        // The "Group boxes by" lookup for whichever property (if any)
        // `group_by_property` currently names. A numeric property (see
        // `geometry::build_group_boxes`'s doc comment for why) groups by
        // *bucket*, not by raw exact value — `group_by_value_buckets`
        // maps every exact value string to its bucket's range label
        // (e.g. "900 – 1800"), and `group_by_colors` is keyed by that
        // same label, colored the same low-to-high gradient the
        // "Properties" panel's own bucket rows use (see
        // `color_by_colors`'s numeric branch above). A categorical
        // property needs no such translation (label == value already),
        // and reuses the exact same per-value coloring `color_by_colors`'
        // categorical branch computes — a custom override from
        // `property_value_colors`, falling back to the deterministic
        // hash-based default — so a group's box color always matches
        // what that value would render as if "Color boxes by" were also
        // set to the same property.
        let group_by_value_buckets: Option<HashMap<String, String>> =
            self.group_by_property.as_ref().and_then(|key| {
                let buckets = numeric_property_buckets.get(key)?;
                Some(
                    buckets
                        .iter()
                        .flat_map(|bucket| {
                            let label = format!(
                                "{} – {}",
                                ui::format_range_bound(bucket.low),
                                ui::format_range_bound(bucket.high)
                            );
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
                    let overall_low = buckets.first().map_or(0.0, |bucket| bucket.low);
                    let overall_high = buckets.last().map_or(0.0, |bucket| bucket.high);
                    let overall_span = overall_high - overall_low;
                    let style = self.gradient_styles.get(key).copied().unwrap_or_default();
                    buckets
                        .iter()
                        .map(|bucket| {
                            let label = format!(
                                "{} – {}",
                                ui::format_range_bound(bucket.low),
                                ui::format_range_bound(bucket.high)
                            );
                            let t = if overall_span <= 0.0 {
                                0.0
                            } else {
                                let midpoint = f64::midpoint(bucket.low, bucket.high);
                                ((midpoint - overall_low) / overall_span) as f32
                            };
                            let color = gradient_color(
                                apply_contrast(t, style.contrast),
                                style.low,
                                style.high,
                            );
                            (label, color)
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

        let group_boxes = build_group_boxes(
            &self.items,
            self.filter,
            &self.hidden_tags,
            &self.hidden_property_values,
            &self.search_query,
            self.group_by_property
                .as_deref()
                .zip(group_by_colors.as_ref())
                .map(|(key, colors)| (key, colors, group_by_value_buckets.as_ref())),
        );
        upload(
            &self.device,
            &self.queue,
            &mut self.group_buffer,
            &mut self.group_capacity,
            &group_boxes,
            "Group Box Line Buffer",
        );
        self.group_count = group_boxes.len() as u32;

        self.egui_winit
            .handle_platform_output(&self.window, full_output.platform_output);
        let paint_jobs = self
            .egui_ctx
            .tessellate(full_output.shapes, full_output.pixels_per_point);

        for (id, deltas) in &full_output.textures_delta.set {
            for image_delta in deltas {
                self.egui_renderer
                    .update_texture(&self.device, &self.queue, *id, image_delta);
            }
        }

        let screen_descriptor = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [self.config.width, self.config.height],
            pixels_per_point: full_output.pixels_per_point,
        };

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Render Encoder"),
            });

        let user_cmd_bufs = self.egui_renderer.update_buffers(
            &self.device,
            &self.queue,
            &mut encoder,
            &paint_jobs,
            &screen_descriptor,
        );

        // Deferred until here (rather than computed up front): it holds
        // a borrow of `self.msaa` that would otherwise span the whole
        // function, conflicting with the `&mut self` calls above (namely
        // `reset_camera`) that run between acquiring the frame and
        // actually needing this.
        let (color_view, resolve_target) = match &self.msaa.view {
            Some(msaa_view) => (msaa_view, Some(&surface_view)),
            None => (&surface_view, None),
        };

        self.render_items(color_view, resolve_target, &mut encoder);
        self.render_lines(color_view, resolve_target, &mut encoder);

        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Egui Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &surface_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
                multiview_mask: None,
            });

            // `Renderer::render` requires a `'static` pass; sound here
            // since this pass is scoped to this call and never outlives
            // `encoder`.
            let mut pass = pass.forget_lifetime();
            self.egui_renderer
                .render(&mut pass, &paint_jobs, &screen_descriptor);
        }

        for id in &full_output.textures_delta.free {
            self.egui_renderer.free_texture(id);
        }
        // `TexturesDelta::drop` asserts it was fully handled; the loop
        // above only borrowed it, so it needs telling explicitly.
        full_output.textures_delta.clear();

        if !user_cmd_bufs.is_empty() {
            self.queue.submit(user_cmd_bufs);
        }
        self.queue.submit(Some(encoder.finish()));

        // After this frame's own passes are submitted (so the copy sees
        // what was actually drawn) but before `frame` is presented and
        // consumed below — see `capture_screenshot`'s own doc comment.
        if self.screenshot_requested {
            self.screenshot_requested = false;
            let path = self.screenshot_path_draft.trim().to_owned();
            match self.capture_screenshot(&frame.texture, &path) {
                Ok(bytes) => {
                    log::debug!("saved screenshot to {path} ({bytes} bytes)");
                    self.screenshot_status = SaveStatus::Success(bytes);
                }
                Err(err) => {
                    log::warn!("screenshot to {path} failed: {err}");
                    self.screenshot_status = SaveStatus::Error(err.to_string());
                }
            }
        }

        // `Queue::present` (not dropping `frame`, which would discard
        // the texture instead of presenting it and eventually stall the
        // swapchain).
        self.queue.present(frame);

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefers_fifo_when_available() {
        let supported = [wgpu::PresentMode::Immediate, wgpu::PresentMode::Fifo];
        assert_eq!(
            select_present_mode(&supported),
            Some(wgpu::PresentMode::Fifo)
        );
    }

    #[test]
    fn falls_back_through_preference_order() {
        let supported = [wgpu::PresentMode::Mailbox, wgpu::PresentMode::Immediate];
        assert_eq!(
            select_present_mode(&supported),
            Some(wgpu::PresentMode::Mailbox)
        );
    }

    #[test]
    fn returns_none_for_empty_input() {
        assert_eq!(select_present_mode(&[]), None);
    }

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
}
