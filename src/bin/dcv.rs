use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, bail};
use clap::{Parser, Subcommand};
use dcv::ItemMap;
use serde::Serialize;

#[derive(Debug, Parser)]
#[command(name = "dcv", about = "Inspect and convert 3D Data Explorer item maps")]
struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Summarize an item map without opening the 3D viewer.
    Inspect {
        input: PathBuf,
        /// Print the summary as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Convert an item map between JSON and CSV, selected by file extension.
    Convert { input: PathBuf, output: PathBuf },
}

#[derive(Serialize)]
struct Summary {
    item_count: usize,
    tags: BTreeMap<String, usize>,
    bounds: Option<Bounds>,
}

#[derive(Serialize)]
struct Bounds {
    min: [f32; 3],
    max: [f32; 3],
}

fn is_csv(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("csv"))
}

fn load(path: &Path) -> anyhow::Result<ItemMap> {
    let (map, report) = if is_csv(path) {
        ItemMap::load_from_csv_file_with_report(path)
    } else {
        ItemMap::load_from_file_with_report(path)
    }
    .with_context(|| format!("failed to read item map {}", path.display()))?;
    for issue in report.issues() {
        eprintln!("Warning: {}: {issue}", path.display());
    }
    Ok(map)
}

fn save(map: &ItemMap, path: &Path) -> anyhow::Result<()> {
    if is_csv(path) {
        map.save_to_csv_file(path)
    } else {
        map.save_to_file(path)
    }
    .with_context(|| format!("failed to write item map {}", path.display()))
}

fn summary(map: &ItemMap) -> Summary {
    let mut tags = BTreeMap::new();
    for item in map.iter() {
        *tags.entry(item.tag().to_owned()).or_insert(0) += 1;
    }
    let bounds = map.bounding_box().map(|bounds| Bounds {
        min: bounds.min.as_array(),
        max: bounds.max.as_array(),
    });
    Summary {
        item_count: map.len(),
        tags,
        bounds,
    }
}

fn run() -> anyhow::Result<()> {
    match Args::parse().command {
        Command::Inspect { input, json } => {
            let result = summary(&load(&input)?);
            if json {
                println!("{}", serde_json::to_string_pretty(&result)?);
            } else {
                println!("Items: {}", result.item_count);
                println!("Tags:");
                if result.tags.is_empty() {
                    println!("  (none)");
                } else {
                    for (tag, count) in result.tags {
                        println!("  {tag}: {count}");
                    }
                }
                if let Some(bounds) = result.bounds {
                    println!("Bounds: {:?} to {:?}", bounds.min, bounds.max);
                } else {
                    println!("Bounds: (empty map)");
                }
            }
        }
        Command::Convert { input, output } => {
            if is_csv(&input) == is_csv(&output) {
                bail!("input and output must use different formats (JSON and CSV)");
            }
            let map = load(&input)?;
            save(&map, &output)?;
            println!(
                "Converted {} items: {} -> {}",
                map.len(),
                input.display(),
                output.display()
            );
        }
    }
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("Error: {error:#}");
        std::process::exit(2);
    }
}
