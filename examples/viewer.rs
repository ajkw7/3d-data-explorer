use std::path::{Path, PathBuf};

use clap::Parser;
use dcv::{AxisLabels, Item, ItemMap, Position, RegionLabels, RenderConfig, renderer};

/// Demo viewer for `dcv`. Loads `--items` if present, otherwise falls
/// back to a synthetic demo scattered across all 8 compass octants.
///
/// Set `RUST_LOG` (e.g. `RUST_LOG=dcv=debug`) for more verbose logging —
/// this example's own `env_logger` shows warnings and errors by default.
#[derive(Parser, Debug)]
#[command(name = "viewer", version, author)]
struct Args {
    /// Item map to load. JSON, or CSV if the path ends in ".csv"; see
    /// data/items.json for the JSON shape.
    #[arg(long, default_value = "data/items.json")]
    items: PathBuf,

    /// Starting window width, in logical pixels (defaults to 1280).
    /// Ignored unless --height is also given.
    #[arg(long)]
    width: Option<u32>,

    /// Starting window height, in logical pixels (defaults to 800).
    /// Ignored unless --width is also given.
    #[arg(long)]
    height: Option<u32>,
}

fn main() -> anyhow::Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn")).init();

    let args = Args::parse();

    let (map, window_title, save_path) = load_map(&args.items)?;

    println!("starting renderer with {} items", map.len());
    println!("controls: left-drag orbit, scroll zoom, F free-fly, R reframe, F11 fullscreen");
    println!("          click an item to inspect it, shift-click a second to compare");
    println!("          type in the Search panel to filter by name/tag/property");
    println!("          axis/region names and the item list are editable live in the UI");
    println!(
        "          Settings panel (bottom-right) can generate a graph via a local Ollama server"
    );
    if save_path.is_some() {
        let save_shortcut = "Ctrl+S";
        println!(
            "          {save_shortcut}, or the Settings panel's Save button, saves changes back to"
        );
        println!("          {}", args.items.display());
    }

    let mut render_config = demo_render_config(save_path.clone());
    render_config.initial_window_size = args.width.zip(args.height);

    let final_map = renderer::run(map, &window_title, render_config)?;

    // A belt-and-suspenders save on exit, in case the window was closed
    // without ever pressing Ctrl+S/Save — `renderer::run`'s own live
    // Save affordance already covers the common case, but nothing forces
    // it. Skipped entirely for synthetic demo data (`save_path` is only
    // `Some` when `--items` was an actual file) so exploring the demo
    // can never accidentally write demo nodes over real data.
    if let Some(path) = save_path {
        if is_csv_path(&path) {
            final_map.save_to_csv_file(&path)?;
        } else {
            final_map.save_to_file(&path)?;
        }
        println!("saved {} items to {}", final_map.len(), path.display());
    }

    println!("renderer exited");

    Ok(())
}

/// This example's items are tools/services tagged by team (backend vs.
/// frontend) and deployment status (stable vs. experimental) — see
/// `data/items.json`'s `team`/`status` properties — so the generic
/// compass/region names are swapped for ones that actually describe
/// what the axes mean *here*. Both stay editable live in the UI
/// regardless (see the "Regions" and "Axis Labels" panels); this is
/// just a more fitting starting point than "North"/"South".
///
/// `save_path`, when given, is threaded straight through as
/// [`RenderConfig::save_path`] — see `load_map`'s doc comment for why
/// it's only ever set for real loaded data, never synthetic demo data.
fn demo_render_config(save_path: Option<PathBuf>) -> RenderConfig {
    RenderConfig {
        axis_labels: AxisLabels {
            east: "Cloud".to_owned(),
            west: "On-Prem".to_owned(),
            north: "Backend".to_owned(),
            south: "Frontend".to_owned(),
            up: "Stable".to_owned(),
            down: "Experimental".to_owned(),
        },
        region_labels: RegionLabels {
            north_east: "Backend Cloud".to_owned(),
            north_west: "Backend On-Prem".to_owned(),
            south_east: "Frontend Cloud".to_owned(),
            south_west: "Frontend On-Prem".to_owned(),
            up: "Stable".to_owned(),
            down: "Experimental".to_owned(),
        },
        save_path,
        ..RenderConfig::default()
    }
}

/// The returned `Option<PathBuf>` is `Some(items_path)` only when actual
/// data was loaded from it — left `None` for the synthetic demo
/// fallback, so a "Save" (or `Ctrl+S`) pressed while just exploring the
/// demo can never overwrite `items_path` with synthetic nodes.
fn load_map(items_path: &Path) -> anyhow::Result<(ItemMap, String, Option<PathBuf>)> {
    if file_is_non_empty(items_path) {
        println!("loading items: {}", items_path.display());
        let map = if is_csv_path(items_path) {
            ItemMap::load_from_csv_file(items_path)?
        } else {
            ItemMap::load_from_file(items_path)?
        };
        return Ok((
            map,
            "3D Data Explorer — Item Map".to_owned(),
            Some(items_path.to_owned()),
        ));
    }

    print_demo_banner();
    Ok((
        synthetic_demo_map(),
        "3D Data Explorer — Demo Data".to_owned(),
        None,
    ))
}

fn file_is_non_empty(path: &Path) -> bool {
    std::fs::metadata(path).is_ok_and(|metadata| metadata.is_file() && metadata.len() > 0)
}

/// Whether `path`'s extension is `.csv`, case-insensitively — the same
/// JSON-vs-CSV switch the renderer's own Save/Export/Import UI uses (see
/// `renderer::state`'s private helper of the same name), duplicated here
/// rather than shared since this example is otherwise independent of the
/// renderer's internals and the check is only a few lines.
fn is_csv_path(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("csv"))
}

fn print_demo_banner() {
    println!("================================================================");
    println!("  NO ITEM FILE FOUND");
    println!("  Showing SYNTHETIC DEMO DATA scattered across all 8 regions.");
    println!("================================================================");
}

/// A handful of items per octant, cycling through a small set of tags
/// (here, programming languages — this demo's own data happens to be
/// about developer tools; `tag` itself is just a free-form string, with
/// no meaning `dcv` imposes), so every region filter and legend toggle
/// has something to show even with no `--items` file.
fn synthetic_demo_map() -> ItemMap {
    const TAGS: [&str; 6] = ["Rust", "Python", "Go", "TypeScript", "C++", "Java"];
    const OCTANTS: [(f32, f32, f32); 8] = [
        (1.0, 1.0, 1.0),
        (-1.0, 1.0, 1.0),
        (1.0, 1.0, -1.0),
        (-1.0, 1.0, -1.0),
        (1.0, -1.0, 1.0),
        (-1.0, -1.0, 1.0),
        (1.0, -1.0, -1.0),
        (-1.0, -1.0, -1.0),
    ];

    let mut map = ItemMap::new();
    let mut index = 0;

    for &(sx, sy, sz) in &OCTANTS {
        for spread in 0..3 {
            let tag = TAGS[index % TAGS.len()];
            let offset = 2.0 + spread as f32 * 1.5;
            let position = Position::new(
                sx * offset,
                sy * (1.0 + spread as f32 * 0.6),
                sz * (offset * 0.8),
            );

            let id = format!("demo-{index}");
            let name = format!("demo-node-{index}");

            map.push(
                Item::new(id, name, tag, position)
                    .with_property("role", "synthetic demo node")
                    .with_property("index", index.to_string()),
            );

            index += 1;
        }
    }

    map
}
