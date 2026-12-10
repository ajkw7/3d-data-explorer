# 3D Data Explorer

Rust 3D data viewer and editor (`wgpu`, `iced`). Items appear as coloured cubes on a 6-arm 3D compass divided into 8 regions (`NE`, `NW`, `SE`, `SW` × `Up`/`Down` by `x`, `y`, `z` sign).

- Axis and region labels are initialized via `AxisLabels` and `RegionLabels` (demo uses `Cloud`/`On-Prem`, `Backend`/`Frontend`, `Stable`/`Experimental`) and can be edited in the UI (**Show axis label editor** in Regions).
- Camera, event loop, and GPU render-pass setup are adapted from `net_toolkit/net_rf_mapper` as local source (no external dependency).

## Quick Start

```sh
cargo run --example viewer
cargo test
```

Loads `data/items.json` if present (or pass `--items <path.json|path.csv>`); otherwise generates sample items across all 8 regions.

The `dcv` command can inspect item maps and convert between JSON and CSV without opening a window:

```sh
cargo run -- inspect data/items.json
cargo run -- inspect data/items.json --json
cargo run -- convert data/items.json data/items.csv
```

## Controls

On macOS, use Command (`⌘`) wherever the controls below say `Ctrl`. Shortcuts are ignored while a text field has focus (text fields keep standard select-all behaviour).

| Camera / Window | Action | Items / Selection | Action |
| --- | --- | --- | --- |
| Left-drag | Orbit | Click | Select item, open Inspector |
| Right / Middle-drag | Pan | Double-click | Focus camera on item |
| Mouse wheel | Zoom / free-fly speed | Shift-click | Compare two items (`Δx`, `Δy`, `Δz`, distance, diffs) |
| `F` | Toggle free-fly (left-drag to look) | Ctrl-drag | Box-select visible items |
| `W` / `A` / `S` / `D` | Move in free-fly | `Ctrl+A` / `Ctrl+D` | Select all visible / Duplicate selected |
| `Space` / `Left Shift` | Move up / down in free-fly | `Tab` / `Shift+Tab` | Cycle visible items |
| `R` | Frame all visible items | `Delete` / `Backspace` | Delete selection |
| `F11` | Fullscreen | `Escape` | Exit free-fly / clear selection |
| `H` | Toggle shortcut help | `Ctrl+S` / `Ctrl+Z` / `Ctrl+Shift+Z` | Save / Undo / Redo (up to 50 steps) |
| `1`–`9` | Load camera bookmark | | |

## Features

- **Panels**: `▼`/`▶` collapse state persists per session. Open by default: Search, Regions, Inspector, Items, Minimap. Collapsed by default: Tags, Properties, Settings, Bookmarks, Stats, Filter presets, Add item.
- **Regions**: Filters each axis independently with full-map counts and **Only** / **Show all regions**. Hidden arms/edges shrink; hiding a region reframes the camera (~0.5 s animation; manual input cancels).
- **Tags & Properties**: Controls visibility, colour, and renaming across all matching items. Property keys are shared across all items (`Tag` is reserved); adding, removing, or renaming a key updates every item.
- **3D Mapping**: **Color boxes by** (defaults to Tag; numeric properties use a Contrast + Low/High gradient), **Scale boxes by** (numeric property + Cube size slider, also scaling hitboxes), and **Group boxes by** (wireframe around 2+ items with matching values).
- **Search & Items**: Case-insensitive partial match across name, tag, and properties, plus toggles for labels, compass, and connections. Items lists filtered items alphabetically (Shift-click compares; Ctrl-click toggles; Ctrl+Shift-click selects range).
- **Multi-select & Inspector**: Bulk **Delete**, **Focus**, **Move** `(dx, dy, dz)`, **Set tag**, and **Set property** (undoable; selection state is not in undo history). Single Inspector supports **Edit**, **Focus**, **Duplicate**, **Delete item**, and **Connections** (amber lines; deleting a target leaves `(deleted item)` until removed or undone). Settings includes **Clear all N items** and a collapsible History list.
- **Presets, Minimap & Bookmarks**: Up to 20 session-only Filter presets (`Preset N`), top-down Minimap (North up, East right, clickable dots), Stats (full-map counts, min/max/mean for numeric properties), and up to 9 session-only camera Bookmarks (`View N`).

## Saving, Formats, and Ollama

- **Saving**: Edits stay in memory until saved. When `RenderConfig::save_path` is set (automatic when the example viewer loads a file, not on demo data), `Ctrl+S` and **Save** write to that path, and the example viewer saves on exit (`renderer::run` returns the final item list).
- **Import / Export**: **Export visible items...** writes filtered items; **Import from...** merges by ID (`ItemMap::push`, undoable). **Save Screenshot** saves the window, panels included, as a PNG.
- **JSON & CSV**: `.csv` uses `id,name,tag,x,y,z,links` plus one column per property key (`links` semicolon-separated; only `id` required) via `ItemMap::save_to_csv_file` / `load_from_csv_file`.
- **Ollama**: Settings connects to a local [Ollama](https://ollama.com) server (default `http://localhost:11434`) on a background thread (`src/ollama.rs`). **Generate 3D Graph** (`generate_graph`, `parse_graph_response`) creates or replaces items from a prompt, tolerating Markdown fences and skipping malformed items or unmatched link names; **Suggest values** (`suggest_property`, `parse_property_suggestions`) fills a missing property key for items still blank when the response returns (one undoable action).

## Data Model

- `Position`: `(x, y, z)` as `f32` (not grid-snapped).
- `Item`: ID, name, `tag`, position, custom properties, and linked item IDs.
- `ItemMap`: sparse ID-keyed map with JSON (`save_to_file`/`load_from_file`) and CSV (`save_to_csv_file`/`load_from_csv_file`) I/O. See `data/items.json`.
