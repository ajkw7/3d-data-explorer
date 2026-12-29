# 3D Data Explorer

Rust 3D data viewer and editor (`wgpu`, `iced`) plotting items as cubes on a 6-arm compass across 8 octants (`NE`, `NW`, `SE`, `SW` × `Up`/`Down`).

## Live Demo

**[Open 3D Data Explorer in your browser →](https://ajkw7.github.io/3d-data-explorer/)**

Zero-install WebAssembly / WebGPU demo — click and explore in 5 seconds.

## Quick start

```sh
cargo run --example viewer
cargo run -- inspect data/items.json [--json]
cargo run -- convert data/items.json data/items.csv
```

Release archives contain the viewer and `dcv`, the `inspect` / `convert` command line tool.

## Using the viewer

- Press `H` in the app for keyboard shortcuts. Letters go by your keyboard layout, except for `W` `A` `S` `D` in free-fly mode, which go by position.
- Loads `data/items.json` (or `--items <path.json|path.csv>`); otherwise generates sample items.
- Edits stay in memory until saved with `Ctrl+S`; closing with unsaved changes to an opened file asks to save, discard or cancel.
- Bookmarks, filter presets, custom colours and axis/region labels are remembered for each opened file, but not for the generated sample. They are stored outside your data, in `3d-data-explorer/views/` under `%LOCALAPPDATA%` (Windows), `~/Library/Application Support` (macOS) or `$XDG_CONFIG_HOME`, by default `~/.config` (Linux).
  - The file is found by the full path of the data file, so moving or renaming the data starts afresh.
  - A settings file that is damaged or from a newer version is not loaded, and is copied to `.bak` before a new one is written.
  - If the same data is open in two windows, the last one to save wins.
- Exports and screenshots ask before replacing an existing file.
- Optional local [Ollama](https://ollama.com) integration (`http://localhost:11434`) to generate graphs or fill missing properties.

## Data files

- Supports JSON and CSV (`id,name,tag,x,y,z,links` plus property columns; `links` semicolon-separated). If a linked id contains a `;` itself, `links` is written as `__dcv_property__:escaped_links` instead, with `;` and `\` escaped by a `\`.
- A file can have up to 100,000 items and 32 MiB. A map over either limit isn't saved, and an import that would go over the first is refused.
- What a file holds but the viewer can't keep is reported when it loads, and lost if you save over it: unknown JSON fields, repeated property keys or CSV columns, and digits of a coordinate beyond 32-bit floating point (about 7). So are names left blank in a CSV file, which become the id.

## Browser (WebAssembly / WebGPU)

The viewer also builds for `wasm32-unknown-unknown` with the bundled `data/items.json` (WebGPU with WebGL2 fallback via `iced`/`wgpu`). Local Ollama requests, view settings, import, export and screenshots are disabled in the browser build, so edits made there are lost when the page is closed.

```sh
rustup target add wasm32-unknown-unknown
cargo build --target wasm32-unknown-unknown --no-default-features --features web --bin dcv-web --release
# Or serve directly with Trunk (`mise install` gets it; uses index.html and Trunk.toml):
trunk serve
```

## Testing

```sh
cargo test
```

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
