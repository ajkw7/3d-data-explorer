# 3D Data Explorer

Rust 3D data viewer and editor (`wgpu`, `iced`) plotting items as cubes on a 6-arm compass across 8 octants (`NE`, `NW`, `SE`, `SW` × `Up`/`Down`).

```sh
cargo run --example viewer
cargo test
cargo run -- inspect data/items.json [--json]
cargo run -- convert data/items.json data/items.csv
```

- Loads `data/items.json` (or `--items <path.json|path.csv>`); otherwise generates sample items.
- Edits stay in memory until saved (`Ctrl+S` or on exit when opened from a file).
- Supports JSON and CSV (`id,name,tag,x,y,z,links` plus property columns; `links` semicolon-separated).
- Optional local [Ollama](https://ollama.com) integration (`http://localhost:11434`) to generate graphs or fill missing properties.
- Press `H` in the app for keyboard shortcuts.
