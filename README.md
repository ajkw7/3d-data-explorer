# dcv

A 3D compass-style map: items — each with a name, a **short free-form
tag**, a world position, and free-form properties — rendered as
colored cubes inside an actual 3D compass rose (6 direction arms + a
straight-edged square ground boundary — the 4 rectangular quadrants the
arms divide it into, not a circle), using `wgpu` for GPU rendering and
`winit` for windowing. Both the compass' direction names and each
region's name are editable live in the UI, and start from whatever
`AxisLabels`/`RegionLabels` the embedding app passes in — the bundled
example uses names suited to its own demo data (`Cloud`/`On-Prem`,
`Backend`/`Frontend`, `Stable`/`Experimental`) rather than raw compass
directions.

The camera (orbit + free-fly), window/event loop, and GPU render-pass
plumbing are adapted from
[`net_toolkit/net_rf_mapper`](../net_toolkit/net_rf_mapper)'s RF voxel
viewer — vendored and modified rather than depended on, so this stays a
fully independent project.

## Quick start

```sh
cargo run --example viewer
```

Loads `data/items.json` if present, otherwise falls back to a synthetic
demo scattered across all 8 regions.

Every floating panel is collapsible — click its "▼"/"▶" to tuck it away
or bring it back, same convention everywhere, easing open/closed rather
than snapping (egui's own animation, not something this app rolls
itself — see `app.rs`'s `ui_settle_until` for what it takes to keep that
animation redrawing on an otherwise event-driven, only-repaint-when-
something-happens loop), remembered for the rest of the session.
"Tags", "Properties", "Settings", "Bookmarks", and
"Stats" (see [Stats](#stats)) start collapsed (and every property key
inside "Properties" starts collapsed too), since they're the ones
reached for occasionally rather than kept an eye on constantly; "Search",
"Regions", "Inspector", "Items", and "Minimap" (see
[Minimap](#minimap)) start open. "Search"
also hosts "Filter presets" (see [Filter presets](#filter-presets)) and
"Items" hosts "Add item" as their own nested, collapsed-by-default
sections — each is about that same panel's own concern, not a separate
one. "Axis Labels" goes a step further and starts
*hidden* entirely — check "Show axis label editor" at the bottom of
"Regions" to bring it back; renaming the compass directions is rare
enough that even a collapsed panel for it isn't worth the permanent
space. Expand whatever you actually need — nothing here is ever
permanently hidden, just out of the way until asked
for.

**Controls:** left-drag to orbit, scroll to zoom. `F` toggles free-fly
(cursor grabbed, mouse-look, `WASD` + `Space`/`Left Shift` to move,
scroll adjusts fly speed). `R` reframes the camera on the
currently-visible items. `F11` toggles borderless fullscreen. `H` shows/
hides a full in-app shortcut reference. `Ctrl+S` saves changes back to
the loaded file (see [Saving](#saving)); `Ctrl+Z`/`Ctrl+Shift+Z` undo/
redo any edit (see [Undo/redo](#undoredo)). `1`-`9` jumps to a saved
camera bookmark (see [Camera bookmarks](#camera-bookmarks)). **Click**
an item to inspect its properties; **double-click** it to tightly frame
the camera on just that one item (a "Focus" button in the Inspector does
the same); **Shift-click** a second item to compare the two side by
side (also showing the distance between them); **Ctrl-drag** a rectangle
to box-select every item inside it into a separate multi-selection —
`Ctrl+A` selects every currently-visible item into it instead, and its
own "Focus" button frames the camera on the whole thing at once — for
bulk delete/move/relabel (see [Editing live](#editing-live));
`Tab`/`Shift+Tab` cycles the selection through whatever's currently
visible without clicking at all; `Delete`/`Backspace` deletes the
selection; `Escape` clears it. (Keyboard shortcuts are ignored while a
text field has focus, so typing a name or filter never accidentally
triggers one — `Ctrl+A` included, since egui's own text fields already
use it to select their text — press `H` any time you forget one of
these.)

## Regions

The map is divided into 8 compass/vertical regions — the 4 horizontal
quadrants (NE/NW/SE/SW, by `x`/`z` sign) crossed with 2 vertical halves
(Up/Down, by `y` sign). The "Regions" panel filters each axis
independently (each row shows how many items fall in it, out of the
whole map, regardless of what's currently filtered); each quadrant also
has a one-click "only" button to isolate it (and "Show all regions" to
undo). The "Tags" panel doubles as a per-tag visibility toggle
and legend, likewise with an item count per tag — each row is three
square buttons on the left (show/hide, filled with that tag's own
color so it's never a separate, possibly-out-of-sync indicator next to
the real one; the color picker, to override it for the session; and a
"⟲" to reset back to the auto-generated default, which only appears once
there's actually something to reset) followed by an editable name field
that fills the rest of the row. The "Properties" panel generalizes that
same show/hide/color/rename idea to every other property items carry
(`role`, `team`, `loc`, ...) — one collapsing section per property key
in use, each listing its own distinct values the same way. A property's
color there is purely local to that panel *unless* it's also the
"Color boxes by" selector's current choice (defaulting to Tag, at
the top of "Properties"), in which case it's exactly what colors the 3D
view's cubes too — a numeric property (every value a plain number, e.g.
`loc`) gets a low-to-high gradient there instead of one row per exact
value, customizable via that section's own "Contrast"/"Low color"/
"High color" controls. "Scale boxes by", right below it, does the same
for cube *size* instead of color, but only ever offers numeric
properties (a plain category has no "small vs. large" ordering to map a
size to) — the lowest observed value renders smallest, the highest
largest, on top of (not instead of) the "Cube size" slider. "Group boxes
by", right below that, draws a wireframe bounding box around every
cluster of two or more items sharing a value for the chosen property
(any property, not just numeric ones, since grouping only needs a
partition, not an ordering) — colored the same way that property's
values already are, and skipping any value held by just a single item
(a box around one cube says nothing a bounding box couldn't already
show). For a numeric property, grouping is by the same range buckets the
"Properties" panel already lists that property under (see the numeric
paragraph just above) rather than by exact value — a numeric field like
`loc` is typically near-unique per item, so grouping by its raw value
would put exactly one item in every group and never draw a box at all.
The "Search" panel filters by
name, tag, or property text (case-insensitive substring match) — an
item has to pass the region filter, the tag toggle, every property
filter, *and* the search box to be drawn, pickable, or labeled — and
also holds "Show item name labels", "Show compass
rose", and "Show connections" (independent toggles, and independent of
the item cubes/legend, the latter two for a pure item-cloud view with no
compass geometry or connection lines at all — see
[Item connections](#item-connections) for what the third one toggles),
and a "Cube size" slider that scales every item cube (and its clickable
radius/selection outline to match) up or down, for very dense or very
sparse maps. The "Items" panel lists exactly that same filtered set,
alphabetically by name, for selecting one without a precise click in a
dense or occluded view — click a row to select it, Shift-click to
compare it against the current selection, same as clicking its cube;
separately, Ctrl+click builds up a *multi*-selection (checkbox-marked in
the list) and Ctrl+Shift+click extends it as a range — or skip the list
entirely, `Ctrl+A` to select everything currently visible, or Ctrl-drag
a rectangle over the 3D view itself, which adds every item inside it the
same way. Once anything's multi-selected, the "Items" panel shows a
"Delete N selected" bulk action, a "Focus" button that frames the camera
on the whole multi-selection's extent at once (unlike double-click/the
single-item "Focus" button, this resets the viewing angle the same way
`R` does, since an arbitrary group of items has no one "natural" close-
up angle the way a single cube does), and a bulk-edit section below it:
"Move" nudges every selected item's position by the same `(dx, dy, dz)`
offset, "Set tag" reassigns all of them to one tag at once,
and "Set property" does the same for one arbitrary property key/value —
each distinct from the "Properties"/"Tags" panels' own renaming,
which relabels *every* item already using that name/value rather than
reassigning a chosen subset. A "Set property" key that doesn't exist yet
is simply created, backfilled onto every other item as blank the same
way adding one through the Inspector does. All of it — delete, move,
and relabel alike — is undoable, and every multi-selected cube shows as
a blue
wireframe in the 3D view (the same blue as the box-select rectangle
while dragging one). Pressing `R`, or *hiding* a region, smoothly
reframes the camera on whatever's still visible (see
[Smooth camera movement](#smooth-camera-movement)); *unhiding* one back
deliberately does not — that's adding more of the map back into view,
not navigating somewhere new, same reasoning as why hiding a tag,
or typing in Search, never reframes either (it's decluttering the
current view, not navigating to a new one — press `R` any time you do
want the camera to catch up with everything currently visible).

A hidden region's compass arm isn't drawn full-length and dimmed — it's
cut down to a short **stem** right at the center (fading out over that
short length), and nothing past that. The square boundary's edges get
the same treatment: a hidden edge shrinks to two short fading stubs
meeting at its own midpoint (the point on it that sits exactly on the
corresponding arm's axis line), leaving its corners undrawn. Only
active regions reach all the way to the edge of the compass.

## Editing live

- **A plain click into any text field never leaves behind an accidental
  selection.** Every `TextEdit` here (names, labels, paths, key/values,
  Search, the Ollama prompt) is protected against a well-known
  `egui::TextEdit` default: *any* movement between press and release —
  including the sub-pixel jitter a trackpad or a sensitive mouse can't
  avoid — is normally treated as a drag, extending the selection to
  wherever the pointer ends up. While a click is still small enough to
  be a click and not a deliberate drag, this app continuously collapses
  that back down to a plain cursor, frame by frame, for as long as the
  button stays down — so an ordinary click reliably places a cursor,
  never a stray one-or-few-character highlight that then has to be
  clicked away. A real, deliberate click-and-drag to select text still
  works completely normally the moment the movement is clearly more
  than a click.
- **Plain text (window titles, hint text, item-list rows, counts,
  checkbox captions — everything that isn't a `TextEdit`) is never
  drag-selectable either.** egui defaults every label to the same
  click-and-drag text selection a text field gets; disabled once,
  globally, at startup, since nothing in this app's own labels is meant
  to be copied that way — clicking and dragging across ordinary UI text
  no longer highlights it.
- **Region/axis names** — each region checkbox in "Regions" has an
  editable text field, and each compass direction has one too in "Axis
  Labels" (hidden by default — "Show axis label editor" in "Regions"
  brings it up); typing renames it immediately (purely cosmetic —
  renaming doesn't change what a region filters or which arm an axis
  label sits on).
- **Adding items** — the "Add item" section at the bottom of "Items"
  (collapsed by default) takes a name, tag, and `x`/`y`/`z`
  position (drag or type into each), and "Add Item" pushes it into the
  map immediately. Shown even when the list above it is empty — the map
  starting with (or being filtered/edited down to) zero items never
  leaves you without a way to add the next one. The camera doesn't jump
  to it — press `R` if it's outside the current view.
- **Inspecting/editing/deleting an existing item** — clicking one opens
  it in "Inspector" as a read-only summary; nothing becomes editable
  until "Edit" is pressed, so casually clicking around to look at items
  can't accidentally change one. A "Focus" button (available whether or
  not you're editing, and in the comparison view too) tightly frames the
  camera on just that item — same as double-clicking its cube. In edit
  mode, name, tag, and position are all editable in place;
  "Duplicate" clones the item under a fresh id (offset slightly so the
  copy doesn't render exactly on top of the original) and selects the
  copy for immediate repositioning; "Delete item" removes it from the
  map entirely — recoverable with `Ctrl+Z`, like any other edit (see
  [Undo/redo](#undoredo)). This editor only appears with a single item
  selected — Shift-click a second item and "Inspector" switches to the
  (read-only) comparison view instead, which besides the property diff
  also shows the straight-line distance and per-axis `Δx`/`Δy`/`Δz`
  between the two.
- **Properties are a schema shared by every item**, not private to
  whichever one they were first added to: adding a new property key (in
  edit mode) gives every other item that same key too (blank until
  filled in), and removing one (the "x" next to a row) removes it from
  every item, not just the one being edited. Editing a *value*, though,
  only ever changes that one item.
- **Renaming a tag (or a property value)** — in the "Tags"
  panel, editing a tag's name relabels *every* item currently
  tagged with it live, as you type (and carries over its visibility/
  color state) — no separate confirm step, it just applies the moment
  the field holds a valid, distinct name; the "Properties" panel does
  the same for a property's value, scoped to that one property key. The
  show/hide button still just toggles visibility on click.
- **Renaming a property *key*** — each key's section in the "Properties"
  panel starts with its own "Rename key to" field, same live-apply
  behavior as a value/tag rename (applies the moment the field holds a
  non-empty, distinct name — blocked if it collides with an existing
  key or the built-in "Tag" field). Unlike a value rename, this changes
  which key every item's existing value is stored under, map-wide — a
  property's visibility, custom colors, numeric bucket/gradient
  settings, and whether "Color/Scale/Group boxes by" currently points
  at it all carry over to the new name intact.
- **Clearing everything** — "Settings" has a "Clear all N items" button
  that empties the map in one action. No confirmation prompt — like
  every other edit here, `Ctrl+Z` undoes it, so one isn't needed.

## Item connections

An item can link to any number of other items — drawn as an amber line
between the two cubes in the 3D view (toggle it off with "Search"'s
"Show connections" checkbox), and edited from the (single-item) editor's
"Connections" section: pick another item from the scrollable list to add
a link, or press the "x" next to an existing one to remove it. A link
only ever lives on the one item it was added to (not both ends of the
pair), but reads the same either way — the line is drawn regardless of
which item "owns" it, so which one that is isn't something the UI
exposes at all. Connections go through the normal undo history like any
other edit, are copied along when an item is duplicated (pointing at the
same targets the original did, not retargeted to the copy), and are left
in place — not swept up — if a linked-to item is deleted; a dangling
link just stops drawing a line (and reads "(deleted item)" in the
Inspector) until it's removed by hand or the target comes back via
`Ctrl+Z` or a re-import. The read-only summary view also lists an item's
connections (by name), just without the add/remove controls.

## Undo/redo

Every edit — add, delete (single or bulk), move (single or bulk),
duplicate, clear-all, a name/tag/property change, a tag
rename or bulk relabel, even a finished Ollama generation or import — is
undoable with `Ctrl+Z`, and redoable with `Ctrl+Shift+Z`, up to 50 steps
back. (The multi-select set itself isn't part of this — it's selection
state, same as the primary/comparison selection, not map data — so
undoing a bulk delete restores the items but not which ones happened to
be checked at the time.) "Settings" also has plain "Undo"/"Redo" buttons
(greyed out when there's nothing to step to) for anyone who'd rather
click than remember the shortcut, plus a collapsible "History" list
right below them once there's anything to show: every step in both
directions, each labeled with what it changes (e.g. "+2 added, 1
edited"), and clickable to jump straight to it — several steps in one
click, rather than one `Ctrl+Z`/"Undo" at a time. Under the hood this
works by comparing the item list before and after each frame's edits
and, if anything actually changed, pushing the *before* snapshot onto
the undo stack (any subsequent Redo history is cleared the moment a
fresh edit happens, the usual convention) — so it's exact, not an
approximation, needs no special handling from any individual editing
feature, and a History label is derived purely from diffing two
snapshots rather than each feature describing itself.

## Saving

Every edit above only ever changes the renderer's own in-memory copy —
nothing touches disk on its own. A few ways to persist it:

- **Live, during the session** — if the embedding app set
  `RenderConfig::save_path` (the bundled `viewer` example does, to
  whatever `--items` file it loaded), a "Save" button appears at the top
  of the "Settings" panel, and `Ctrl+S` does the same thing, writing the
  current items back to that path. Its result (item count or error) is
  shown right there. No path is configured — no button, no shortcut —
  when the data being shown is the synthetic demo (no real `--items`
  file was found), so there's no risk of accidentally overwriting real
  data with demo nodes.
- **Exporting a subset** — "Settings" also has an "Export visible
  items..." field: type any file path and press "Export" to write out
  *only* the items currently passing the region/tag/search filters,
  as their own independent file. Doesn't need `RenderConfig::save_path`
  configured at all — useful for pulling one region or tag out of a
  larger map to share on its own.
- **Importing/merging** — the counterpart, "Import from...": loads
  another file and merges it into the current map — an item whose id
  already exists gets overwritten in place, anything new is appended
  (same rule [`ItemMap::push`] uses). Goes through the normal undo
  history like any other edit, so a bad import is a plain `Ctrl+Z` away.
- **On exit, from the caller** — `renderer::run` returns the final items
  (including anything changed above) once the window closes, for the
  embedding app to do with as it likes. `viewer` uses this as a
  belt-and-suspenders save to the same path, in case the window was
  closed without ever pressing Ctrl+S.
- **A picture, not just the data** — "Settings" also has a "Screenshot"
  field: type a file path and press "Save Screenshot" to write the
  current 3D view, exactly as currently framed/filtered, to a PNG file.
  Independent of everything else above (it doesn't touch `ItemMap` at
  all); needs the GPU/surface to support reading back the rendered frame,
  which isn't universal across every backend, so the panel shows a clear
  error instead if it isn't available here.

Every one of the above writes/reads JSON by default, but typing a path
that ends in `.csv` (in "Export"/"Import from...", or as `--items` itself)
switches that operation to CSV instead — fixed `id,name,tag,x,y,z,
links` columns, followed by one column per property key any item
actually uses, with `links` as a `;`-separated list of target ids (see
[`ItemMap::save_to_csv_file`]). Handy for pulling a map into (or out of)
a spreadsheet; `id` is the only column a CSV file must have, everything
else falls back the same way a JSON file predating that field would.

## Filter presets

Beyond the region/tag/property/search filters themselves (see
[Regions](#regions)), "Search" has a collapsed-by-default "Filter
presets" section: "Save current filters" captures the region filter,
every hidden tag/property value (numeric buckets included), the
search query, and the "Color boxes by"/"Scale boxes by"/"Group boxes by"
selectors under a name (auto-numbered "Preset N" if left blank) — up to
20 at a time. Each
saved preset gets an "Apply" button to jump straight back to that whole
combination at once, and an "x" to remove it. The same "filtering *down*
reframes the camera, unhiding never does" rule from
[Regions](#regions) applies to applying one, since under the hood it's
just setting the region filter the same way toggling it by hand would.
Like camera bookmarks, presets are view state, not item data — they
aren't part of the saved `ItemMap`, so they don't survive closing the
window, and applying one is never itself an undoable step.

## Minimap

The "Minimap" panel (bottom-center) plots a small top-down (North up,
East right) view of every currently-visible item as a dot in its
tag color, plus the camera's own position and a short line for
which way it's facing — for keeping a sense of where things are, and
where you're looking from, in a large or dense map where the 3D orbit
view alone can lose that context. An item (or the camera) beyond the
compass' current reach pins to the canvas edge rather than vanishing off
it. Clicking a dot selects that item, same as clicking its cube in 3D or
a row in "Items".

## Stats

The "Stats" panel (collapsed by default, chained below "Properties")
gives a read-only, at-a-glance aggregate view instead of having to open
every other panel and add its rows up by eye: total item count, a count
per tag, a count per region, and one line per property key — a
numeric property's observed low–high range and mean, or a categorical
property's number of distinct values. Purely a summary of the *current*
item list (not affected by region/tag/search filters — it answers
"what's in the map", the same scope [Regions](#regions)' own per-row
counts already use, not "what's currently shown").

## Camera bookmarks

The "Bookmarks" panel (bottom-left) saves the current camera
position/target under a name (auto-numbered "View N" if left blank) —
up to 9 at a time, one per number key. Each saved bookmark gets a "Go"
button to jump back to it and an "x" to remove it, and pressing its
number key (`1` for the first saved, `2` for the second, ...) jumps to
it directly without opening the panel. Bookmarks aren't part of the
saved `ItemMap` — they're camera state, local to the running session,
not data — so they don't survive closing the window.

## Smooth camera movement

Every discrete "jump the camera somewhere" action — going to a bookmark,
`R`/region-filter-triggered reframing (only when the change actually
*hides* something that was visible — unhiding a region alone never
reframes, see [Regions](#regions)), double-click/"Focus", and
multi-select's "Focus" — eases the camera there over about half a
second instead of snapping instantly, so hiding a region, focusing an
item, or recalling a bookmark all read as the same kind of deliberate,
smooth move. Triggering a second one before the first finishes smoothly
redirects from the camera's current in-flight position rather than
restarting from where it began; direct manual camera input (orbit
drag, scroll-zoom, free-fly WASD/look) cancels an in-progress move
outright instead of fighting it for control.

## Generating a graph with Ollama

The "Settings" panel (bottom-right, collapsible) can generate a whole
new set of items with a local [Ollama](https://ollama.com) model: give
it the server host (defaults to Ollama's own `http://localhost:11434`),
a model you've already pulled there, and a text description of the
graph you want, then press "Generate 3D Graph". The request runs on a
background thread — the UI stays responsive while it waits, since
larger models can take a while — and the result either replaces or adds
to the current items, per the "Replace existing items" checkbox.

This needs an actual Ollama server running with that model available;
if it isn't, or the model's output isn't usable, the panel shows the
error instead. The request/response handling lives in `src/ollama.rs`
— `generate_graph` does the (blocking) HTTP call, and
`parse_graph_response` is the part that turns the model's raw text into
items, kept separate and independently unit-tested since model output
is never fully trustworthy (it tolerates a stray markdown code fence or
the array being nested in an object, and drops individual malformed
items rather than failing the whole batch). The model is also asked for
each item's [connections](#item-connections) to others in the same
batch, by name (it has no ids to reference yet) — a name that doesn't
match anything else it generated is silently dropped, same tolerance as
everything else here.

Below that, "Suggest a property with Ollama" asks the same server/model
to fill in one property across *existing* items instead of generating
new ones: type a property key (e.g. `team`), and once at least one
current item is missing it, "Suggest values" sends just the items
missing it — name, tag, and their other known properties — and
asks for a short guessed value per item, by name. A suggestion only ever
fills in an item that's *still* missing that value once the response
comes back (so a value typed by hand while the request was in flight
never gets silently overwritten), and the whole batch lands as one
undoable step, same as a generation. `suggest_property`/
`parse_property_suggestions` in `src/ollama.rs` mirror
`generate_graph`/`parse_graph_response`'s own split and tolerance for
exactly the same reasons.

## Data model

- **`Position`** — a world-space `(x, y, z)` in `f32`; not grid-snapped.
- **`Item`** — an id, display name, `tag` (the property driving
  color, the legend, and comparison), position, free-form `properties`,
  and `links` — ids of other items it's [connected](#item-connections)
  to.
- **`ItemMap`** — a sparse map keyed by item id; persisted as JSON via
  `save_to_file` / `load_from_file`, or as CSV via `save_to_csv_file` /
  `load_from_csv_file` (see [Saving](#saving)). See `data/items.json`
  for the JSON shape.

## Testing

```sh
cargo test
```

Unit tests live inline (`#[cfg(test)] mod tests` per file).
