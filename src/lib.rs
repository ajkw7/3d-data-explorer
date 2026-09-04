//! `dcv` renders items — each with a name, a short tag, a
//! world position, and free-form properties — as a colored 3D voxel-ish
//! map with an actual 3D compass rose, using `wgpu` for GPU rendering
//! and `winit` for windowing. The camera and window-loop plumbing are
//! adapted from `net_rf_mapper`'s RF voxel viewer.
//!
//! # Quick start
//!
//! ```no_run
//! use dcv::{Item, ItemMap, Position, RenderConfig, renderer};
//!
//! fn main() -> Result<(), dcv::RendererError> {
//!     let mut map = ItemMap::new();
//!     map.push(Item::new("scanner", "net_scanner", "Rust", Position::new(3.0, 1.0, 2.0)));
//!     map.push(Item::new("api", "ingest-api", "Python", Position::new(-4.0, -1.0, 5.0)));
//!
//!     // Returns the final items — including any live edits made in the
//!     // window before it was closed — for the caller to do with as it
//!     // pleases (see `RenderConfig::save_path` for automatic persistence).
//!     let final_map = renderer::run(map, "My Item Map", RenderConfig::default())?;
//!     println!("{} items when the window closed", final_map.len());
//!     Ok(())
//! }
//! ```
//!
//! # How the pieces fit together
//!
//! - [`model::ItemMap`] is the data: a sparse, id-deduplicated set of
//!   [`model::Item`]s, persisted via [`model::ItemMap::save_to_file`] /
//!   [`model::ItemMap::load_from_file`] (JSON). Besides its own name/
//!   tag/position/properties, an item can also hold
//!   [`model::Item::links`] — ids of other items it's connected to,
//!   drawn as a line between the two cubes (the "Item connections"
//!   feature, edited from the Inspector — see [`renderer::run`] below).
//! - [`model::RegionFilter`] hides items whose horizontal quadrant (N/E/S/W,
//!   from [`model::quadrant_of`]) or vertical half (Up/Down, from
//!   [`model::vertical_of`]) isn't enabled — the "which region" filter.
//!   [`model::RegionLabels`] and [`model::AxisLabels`] are the (purely
//!   cosmetic, independently editable at runtime through their own UI
//!   panels) display names for those 6 regions and the compass rose's 6
//!   directions — [`renderer::RenderConfig`] just supplies their
//!   starting values.
//! - [`model::tag_color`] gives every distinct tag string a
//!   stable, distinct color, used for both the rendered cubes and the
//!   on-screen legend — overridable per session via the "Tags"
//!   panel's color picker. A "Properties" panel generalizes that same
//!   show/hide-by-value idea to every other free-form property items
//!   carry (`role`, `team`, `loc`, ...), one collapsing section per
//!   property key in use — its swatch colors reuse `tag_color` as
//!   a stable-looking default too, but stay purely local to that panel
//!   (nothing about it changes what color a cube renders — only
//!   `tag` does that).
//! - [`renderer::run`] opens a window and renders an [`model::ItemMap`]
//!   until closed, auto-framing the camera to the data on load, then
//!   returns the final items (including any live edits) to the caller.
//!   Every floating panel is collapsible, one consistent "▼"/"▶"
//!   convention throughout (egui remembers each one's state for the
//!   session); the less-frequently-reached-for ones ("Tags",
//!   "Properties", "Settings", "Bookmarks") start collapsed so the
//!   initial view isn't wall-to-wall panels, and "Axis Labels" starts
//!   hidden entirely (a checkbox in "Regions" brings it back) since
//!   renaming the compass
//!   directions is rarer still. An "Add item" section nested inside
//!   "Items" (collapsed by default, but always present even with zero
//!   items showing, so there's always a way to add the first one) can
//!   add more at runtime; a "Search" panel filters by name, tag, or
//!   property text, on top of the "Tags" panel's per-tag
//!   show/hide and the "Properties" panel's same idea generalized to
//!   any other property's values (`role`, `team`, `loc`, ...) — an item
//!   has to pass every one of these to be drawn/pickable/labeled, and
//!   the "Items" panel lists that same filtered set by name for
//!   selecting one directly. Camera defaults to orbit
//!   (left-drag, scroll to zoom); `F` toggles free-fly (mouse-look with
//!   cursor grabbed, WASD + Space / Left-Shift to move, scroll to adjust
//!   fly speed); `R` smoothly reframes on the currently-visible items
//!   (also done automatically whenever the region filter change hides
//!   something that was visible a moment ago, so filtering down to — or
//!   hiding — a region eases the camera into it; *unhiding* one back, a
//!   tag or property-value visibility toggle, and typing in Search
//!   deliberately don't trigger this, since none of them are navigating
//!   to a new view, just decluttering or growing the current one); `F11`
//!   toggles borderless fullscreen; `H` toggles a "Help" panel listing
//!   every shortcut; `Ctrl+S` saves to
//!   [`renderer::RenderConfig::save_path`], if one was configured, and
//!   "Settings" can also export just the currently-filtered items to
//!   their own file, or import/merge another file's items in; a
//!   "Bookmarks" panel saves/restores up to 9 named camera viewpoints,
//!   jumpable by number key (`1`-`9`). Every discrete camera jump —
//!   a bookmark, `R`/a region-filter reframe, double-click/"Focus",
//!   multi-select "Focus" — eases the camera there over about half a
//!   second rather than snapping instantly, redirecting mid-flight
//!   rather than restarting if another jump arrives before the first
//!   finishes, and yielding outright to direct manual camera input
//!   (orbit/zoom/free-fly). Every edit —
//!   add/delete (single or bulk)/move/duplicate/clear-all/property/
//!   rename/generation/import — is undoable with `Ctrl+Z` and redoable
//!   with `Ctrl+Shift+Z` (also buttons in "Settings"), by diffing the
//!   item list before/after each frame's changes; "Settings" also has a
//!   collapsible "History" list describing each step in the stack (e.g.
//!   "+2 added, 1 edited"), clickable to jump straight to it — several
//!   steps in one click, rather than only one `Ctrl+Z` at a time. A
//!   plain click (or an "Items" row) selects an item for inspection
//!   (read-only — an "Edit"
//!   button opens it for editing, duplicating, or deletion; the item's
//!   properties are a schema shared by every item, so adding or removing
//!   a *key* there applies to all of them, while editing a *value* only
//!   ever changes that one item); a Shift-click (or Shift-clicking an
//!   "Items" row) picks a second item to compare properties against, and
//!   Ctrl+click/Ctrl+Shift+click there, `Ctrl+A` (once no text field has
//!   focus), or a Ctrl+drag directly in the 3D view — build up a
//!   separate multi-item selection for a "Delete N selected" bulk
//!   action, a "Focus" button that frames the camera on the whole
//!   multi-selection at once, or the "Items" panel's own bulk-edit
//!   section ("Move" everything selected by a position offset, or "Set
//!   tag" on all of it at once). `Tab`/`Shift+Tab` cycles the
//!   (single-item) selection through the currently-visible items
//!   without clicking; `Delete`/`Backspace` deletes it; `Escape` clears
//!   it. A double-click (or the Inspector's "Focus" button) tightly
//!   frames the camera on just the selected item, keeping the camera's
//!   current viewing angle rather than resetting it, unlike `R`; the
//!   comparison view (Shift-click a second item) shows a Distance line
//!   (straight-line + per-axis Δ) between the two, in addition to the
//!   property diff. The (single-item) editor's "Connections" section
//!   picks other items to link to, or removes an existing link — drawn
//!   as amber lines in the 3D view, toggleable independently via
//!   "Search"'s "Show connections" checkbox. "Search"-panel checkboxes
//!   independently toggle the floating item name labels, the compass
//!   rose, and connections, for a decluttered or pure item-cloud view,
//!   and its "Cube size" slider scales every item cube (and its pick
//!   radius/selection outline to match). Every text field guards against
//!   a click leaving behind an accidental selection: `egui::TextEdit`'s
//!   own default treats *any* pointer movement between press and
//!   release — including unavoidable sub-pixel jitter — as a drag,
//!   continuously extending the selection; while the movement is still
//!   small enough to be a click, this collapses it back to a plain
//!   cursor every frame the button is down, so an ordinary click never
//!   leaves a stray highlight, while a real click-and-drag still selects
//!   text completely normally once the movement is clearly deliberate.
//!   Plain text — window titles, hint text, "Items" rows, counts,
//!   checkbox captions, effectively everything that isn't a `TextEdit` —
//!   is never drag-selectable either, unlike egui's own default: that's
//!   disabled once, globally, at startup, since none of this app's own
//!   labels are meant to be copied that way.
//! - The renderer's own "Settings" panel can generate a whole new set of
//!   items with a local [Ollama](https://ollama.com) model, given a
//!   text description of the graph to build — see [`ollama::generate_graph`]
//!   for the request and [`ollama::parse_graph_response`] for the
//!   (independently testable, no network needed) parser that turns the
//!   model's raw output into items. The model can also emit
//!   [`ollama::GeneratedItem::links`] — other items' *names*, from the
//!   same generated batch, that one connects to — resolved to real
//!   [`model::ItemId`]s once ids are assigned; an unresolvable name
//!   (invented or misspelled) is dropped rather than failing the item.
//!   The same "Settings" panel can also ask Ollama to guess a value for
//!   one existing property on whichever current items are missing it
//!   (e.g. filling in `team`), via [`ollama::suggest_property`] /
//!   [`ollama::parse_property_suggestions`] — a suggestion is matched
//!   back to a real item by name, the same tolerant resolution
//!   `GeneratedItem::links` already gets.
//! - Errors are centralized in [`error`]: [`RendererError`] for
//!   windowing/GPU failures, [`ItemMapError`] for save/load failures.
//!
//! See `examples/viewer.rs` for a runnable program.

pub mod error;
pub mod model;
pub mod ollama;
pub mod renderer;

pub use error::{ItemMapError, RendererError};
pub use model::{
    AxisLabels, BoundingBox, Item, ItemId, ItemMap, Position, Quadrant, RegionFilter, RegionLabels,
    Vertical, bounding_box_of, quadrant_of, tag_color, vertical_of,
};
pub use ollama::{GeneratedItem, ItemContext, OllamaError, PropertySuggestion};
pub use renderer::{Antialiasing, RenderConfig};
