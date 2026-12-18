//! Item data: a world-space position, a short descriptive tag, and
//! free-form properties, held in a sparse [`ItemMap`]. Also the compass
//! [`RegionFilter`] items are filtered against, and the deterministic
//! per-tag color used for both the legend and the rendered cubes.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::io::{BufReader, BufWriter, Write as _};
use std::path::Path;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::error::ItemMapError;

/// A world-space position. Not grid-snapped like a voxel coordinate —
/// items can sit anywhere.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(from = "RawPosition")]
pub struct Position {
    /// East (+) / West (-).
    pub x: f32,
    /// Up (+) / Down (-).
    pub y: f32,
    /// North (+) / South (-).
    pub z: f32,
}

#[derive(Deserialize)]
struct RawPosition {
    x: f32,
    y: f32,
    z: f32,
}

impl From<RawPosition> for Position {
    fn from(raw: RawPosition) -> Self {
        Self::new(raw.x, raw.y, raw.z)
    }
}

impl Position {
    /// Builds a position, replacing any non-finite component with `0.0`
    /// so a malformed input (e.g. a hand-edited JSON file) can't poison
    /// rendering or picking downstream.
    pub fn new(x: f32, y: f32, z: f32) -> Self {
        let fix = |v: f32| if v.is_finite() { v } else { 0.0 };
        Self {
            x: fix(x),
            y: fix(y),
            z: fix(z),
        }
    }

    /// The components as `[x, y, z]`.
    pub fn as_array(self) -> [f32; 3] {
        [self.x, self.y, self.z]
    }
}

/// The axis-aligned bounding box of every position present in an
/// [`ItemMap`]. `None` for an empty map.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoundingBox {
    /// The corner with the smallest coordinate on each axis.
    pub min: Position,
    /// The corner with the largest coordinate on each axis.
    pub max: Position,
}

impl BoundingBox {
    /// The midpoint between [`BoundingBox::min`] and [`BoundingBox::max`].
    pub fn center(self) -> [f32; 3] {
        [
            midpoint(self.min.x, self.max.x),
            midpoint(self.min.y, self.max.y),
            midpoint(self.min.z, self.max.z),
        ]
    }

    /// Half the diagonal of the box — a sane "how far back does a
    /// camera need to be" measure for framing the whole thing.
    pub fn radius(self) -> f32 {
        // Do the subtraction and length calculation in f64: finite f32
        // endpoints can still have a difference or squared length that
        // overflows f32 (for example, corners at +/-1e30).
        let dx = self.max.x as f64 - self.min.x as f64;
        let dy = self.max.y as f64 - self.min.y as f64;
        let dz = self.max.z as f64 - self.min.z as f64;
        ((dx.hypot(dy).hypot(dz) / 2.0).min(f32::MAX as f64)) as f32
    }
}

fn midpoint(min: f32, max: f32) -> f32 {
    // Adding two same-sign, large finite f32 values can overflow before
    // halving. Their f64 midpoint is always within the original bounds.
    ((min as f64 + max as f64) / 2.0) as f32
}

/// A unique item identifier.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ItemId(pub String);

impl ItemId {
    /// The identifier as a plain string slice.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl From<&str> for ItemId {
    fn from(value: &str) -> Self {
        Self(value.to_owned())
    }
}

impl From<String> for ItemId {
    fn from(value: String) -> Self {
        Self(value)
    }
}

/// One placed item: identity, a short descriptive tag, a world position,
/// whatever extra key/value properties the caller wants shown in the
/// inspector panel, and ids of other items it's connected to. `PartialEq`
/// (structural — every field, id included) is what lets the renderer's
/// undo/redo history detect whether a frame actually changed anything.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Item {
    id: ItemId,
    name: String,
    tag: String,
    position: Position,
    #[serde(default)]
    properties: BTreeMap<String, String>,
    /// Ids of other items this one is connected to, drawn as a line
    /// between the two cubes in 3D (see `renderer::geometry::
    /// build_connection_lines`). One-directional in storage — a link
    /// only lives on whichever item it was added to — but drawn the same
    /// either way, so which of the pair "owns" it is an implementation
    /// detail, not something the UI exposes as a direction. `#[serde(
    /// default)]` so a file saved before this field existed still loads.
    /// A link whose target has since been deleted is left in place
    /// rather than swept up (same tolerance `hidden_tags`/
    /// `custom_colors` already show a vanished tag) — it simply
    /// stops being drawn (or shown in the Inspector as "(deleted
    /// item)") until either the id is removed by hand or an undo/import
    /// brings the target back.
    #[serde(default)]
    links: Vec<ItemId>,
}

impl Item {
    /// Builds an item with no extra properties or connections; chain
    /// [`Item::with_property`] to add some.
    pub fn new(
        id: impl Into<ItemId>,
        name: impl Into<String>,
        tag: impl Into<String>,
        position: Position,
    ) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            tag: tag.into(),
            position,
            properties: BTreeMap::new(),
            links: Vec::new(),
        }
    }

    /// Adds one property, overwriting any existing value for `key`.
    pub fn with_property(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.properties.insert(key.into(), value.into());
        self
    }

    /// This item's unique identifier.
    pub fn id(&self) -> &ItemId {
        &self.id
    }

    /// The display name shown in the inspector.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The tag this item carries — drives both the rendered cube color
    /// and the tag legend/filter. Free-form: an embedding app decides
    /// what it represents (a programming language, a product brand, a
    /// department, ...) — this crate has no built-in vocabulary for it.
    pub fn tag(&self) -> &str {
        &self.tag
    }

    /// This item's world-space position.
    pub fn position(&self) -> Position {
        self.position
    }

    /// Free-form key/value properties, in sorted key order.
    pub fn properties(&self) -> &BTreeMap<String, String> {
        &self.properties
    }

    /// Mutable access to the display name — e.g. for an in-place text
    /// field editor, which needs to mutate the buffer as-you-type rather
    /// than replace it all at once.
    pub fn name_mut(&mut self) -> &mut String {
        &mut self.name
    }

    /// Mutable access to the tag — same rationale as
    /// [`Item::name_mut`]. Changing it moves the item to a different
    /// color/legend entry the next time instances are rebuilt.
    pub fn tag_mut(&mut self) -> &mut String {
        &mut self.tag
    }

    /// Mutable access to the position — e.g. for per-axis numeric
    /// editors (`&mut item.position_mut().x`), since [`Position`]'s
    /// fields are public.
    pub fn position_mut(&mut self) -> &mut Position {
        &mut self.position
    }

    /// Mutable access to the properties map, for adding, editing, or
    /// removing entries in place.
    pub fn properties_mut(&mut self) -> &mut BTreeMap<String, String> {
        &mut self.properties
    }

    /// Ids of other items this one is connected to — see [`Item::links`]
    /// (the field's own doc comment) for what a link means and how a
    /// dangling one (target deleted) is handled.
    pub fn links(&self) -> &[ItemId] {
        &self.links
    }

    /// Mutable access to the connection list, for adding ([`Vec::push`])
    /// or removing (e.g. [`Vec::remove`]) entries in place — the
    /// Inspector's editor uses this directly rather than going through a
    /// `*_requested` flag, since (unlike removing a property *key*,
    /// which has to touch every item) adding or removing one item's own
    /// link only ever touches that one item.
    pub fn links_mut(&mut self) -> &mut Vec<ItemId> {
        &mut self.links
    }
}

impl From<&ItemId> for ItemId {
    fn from(value: &ItemId) -> Self {
        value.clone()
    }
}

/// Which of the 3D compass' 4 horizontal quadrants a position falls in.
/// `+x` is East, `+z` is North.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quadrant {
    /// `x >= 0, z >= 0`.
    NorthEast,
    /// `x < 0, z >= 0`.
    NorthWest,
    /// `x >= 0, z < 0`.
    SouthEast,
    /// `x < 0, z < 0`.
    SouthWest,
}

impl Quadrant {
    /// The compass abbreviation ("NE", "NW", "SE", "SW").
    pub fn label(self) -> &'static str {
        match self {
            Quadrant::NorthEast => "NE",
            Quadrant::NorthWest => "NW",
            Quadrant::SouthEast => "SE",
            Quadrant::SouthWest => "SW",
        }
    }
}

/// Which vertical half of the map a position falls in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Vertical {
    /// `y >= 0`.
    Up,
    /// `y < 0`.
    Down,
}

impl Vertical {
    /// "Up" or "Down".
    pub fn label(self) -> &'static str {
        match self {
            Vertical::Up => "Up",
            Vertical::Down => "Down",
        }
    }
}

/// The horizontal quadrant `position` falls in.
pub fn quadrant_of(position: Position) -> Quadrant {
    match (position.x >= 0.0, position.z >= 0.0) {
        (true, true) => Quadrant::NorthEast,
        (false, true) => Quadrant::NorthWest,
        (true, false) => Quadrant::SouthEast,
        (false, false) => Quadrant::SouthWest,
    }
}

/// The vertical half `position` falls in.
pub fn vertical_of(position: Position) -> Vertical {
    if position.y >= 0.0 {
        Vertical::Up
    } else {
        Vertical::Down
    }
}

/// Which of the 8 compass/vertical regions are currently shown. Each
/// axis (horizontal quadrant, vertical half) is filtered independently:
/// an item is visible only if both its quadrant and its vertical half
/// are enabled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegionFilter {
    /// Show items in the North-East quadrant.
    pub north_east: bool,
    /// Show items in the North-West quadrant.
    pub north_west: bool,
    /// Show items in the South-East quadrant.
    pub south_east: bool,
    /// Show items in the South-West quadrant.
    pub south_west: bool,
    /// Show items with `y >= 0`.
    pub up: bool,
    /// Show items with `y < 0`.
    pub down: bool,
}

impl Default for RegionFilter {
    fn default() -> Self {
        Self {
            north_east: true,
            north_west: true,
            south_east: true,
            south_west: true,
            up: true,
            down: true,
        }
    }
}

impl RegionFilter {
    /// Whether `position` passes both the quadrant and vertical gates.
    pub fn allows(self, position: Position) -> bool {
        let quadrant_ok = match quadrant_of(position) {
            Quadrant::NorthEast => self.north_east,
            Quadrant::NorthWest => self.north_west,
            Quadrant::SouthEast => self.south_east,
            Quadrant::SouthWest => self.south_west,
        };
        let vertical_ok = match vertical_of(position) {
            Vertical::Up => self.up,
            Vertical::Down => self.down,
        };
        quadrant_ok && vertical_ok
    }
}

/// Editable display names for the 6 regions [`RegionFilter`] gates —
/// purely cosmetic (renaming a region doesn't change what it filters),
/// so a caller can relabel "North-East" etc. to fit their own domain
/// instead of raw compass directions. Mirrors [`RegionFilter`]'s fields.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegionLabels {
    /// Display name for the North-East quadrant.
    pub north_east: String,
    /// Display name for the North-West quadrant.
    pub north_west: String,
    /// Display name for the South-East quadrant.
    pub south_east: String,
    /// Display name for the South-West quadrant.
    pub south_west: String,
    /// Display name for `y >= 0`.
    pub up: String,
    /// Display name for `y < 0`.
    pub down: String,
}

impl Default for RegionLabels {
    fn default() -> Self {
        Self {
            north_east: "NE".to_owned(),
            north_west: "NW".to_owned(),
            south_east: "SE".to_owned(),
            south_west: "SW".to_owned(),
            up: "Up".to_owned(),
            down: "Down".to_owned(),
        }
    }
}

/// Editable display names for the 6 directions the 3D compass rose
/// labels — likewise purely cosmetic. `east`/`west` sit on the `+x`/`-x`
/// arms, `north`/`south` on `+z`/`-z`, `up`/`down` on `+y`/`-y`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AxisLabels {
    /// Display name for the `+x` arm.
    pub east: String,
    /// Display name for the `-x` arm.
    pub west: String,
    /// Display name for the `+z` arm.
    pub north: String,
    /// Display name for the `-z` arm.
    pub south: String,
    /// Display name for the `+y` arm.
    pub up: String,
    /// Display name for the `-y` arm.
    pub down: String,
}

impl Default for AxisLabels {
    fn default() -> Self {
        Self {
            east: "East".to_owned(),
            west: "West".to_owned(),
            north: "North".to_owned(),
            south: "South".to_owned(),
            up: "Up".to_owned(),
            down: "Down".to_owned(),
        }
    }
}

/// The bounding box of a set of positions, or `None` if empty. Shared by
/// [`ItemMap::bounding_box`] and the renderer, which frames the camera
/// on a materialized `Vec<Item>` rather than the map itself.
pub fn bounding_box_of(positions: impl IntoIterator<Item = Position>) -> Option<BoundingBox> {
    let mut positions = positions.into_iter();
    let first = positions.next()?;
    let (mut min, mut max) = (first, first);

    for p in positions {
        min.x = min.x.min(p.x);
        min.y = min.y.min(p.y);
        min.z = min.z.min(p.z);
        max.x = max.x.max(p.x);
        max.y = max.y.max(p.y);
        max.z = max.z.max(p.z);
    }

    Some(BoundingBox { min, max })
}

/// Sanity caps on input, checked before it's parsed — this file may be
/// hand-edited (JSON or CSV alike), so a corrupted or runaway-large file
/// can't force unbounded allocation.
const MAX_FILE_BYTES: u64 = 32 * 1024 * 1024;
const MAX_ITEMS: usize = 100_000;
const CSV_PROPERTY_PREFIX: &str = "__dcv_property__:";

fn is_csv_fixed_column(name: &str) -> bool {
    matches!(name, "id" | "name" | "tag" | "x" | "y" | "z" | "links")
}

/// Keeps arbitrary property names distinct from the fixed CSV columns.
/// Prefix-shaped keys are escaped too, so encoding remains reversible.
fn csv_property_header(key: &str) -> String {
    if is_csv_fixed_column(key) || key.starts_with(CSV_PROPERTY_PREFIX) {
        format!("{CSV_PROPERTY_PREFIX}{key}")
    } else {
        key.to_owned()
    }
}

/// Decodes a property column header, or returns `None` for a fixed field.
fn csv_property_key(header: &str) -> Option<String> {
    if let Some(key) = header.strip_prefix(CSV_PROPERTY_PREFIX) {
        Some(key.to_owned())
    } else if is_csv_fixed_column(header) {
        None
    } else {
        Some(header.to_owned())
    }
}

/// A sparse collection of items, keyed by [`ItemId`]: pushing a second
/// item under an already-used id overwrites the first.
#[derive(Clone, Debug, Default)]
pub struct ItemMap {
    items: HashMap<ItemId, Item>,
}

impl ItemMap {
    /// Creates an empty map.
    pub fn new() -> Self {
        Self {
            items: HashMap::new(),
        }
    }

    /// Inserts `item`, overwriting any existing entry with the same id.
    pub fn push(&mut self, item: Item) {
        self.items.insert(item.id().clone(), item);
    }

    /// The item with the given id, if present.
    pub fn get(&self, id: &ItemId) -> Option<&Item> {
        self.items.get(id)
    }

    /// Iterates over every item in the map, in arbitrary order.
    pub fn iter(&self) -> impl Iterator<Item = &Item> {
        self.items.values()
    }

    /// The number of items in the map.
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// Whether the map has no items.
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// The bounding box of every position present, or `None` if the map
    /// is empty.
    pub fn bounding_box(&self) -> Option<BoundingBox> {
        bounding_box_of(self.items.values().map(Item::position))
    }

    /// Writes this map to `path` as pretty-printed JSON.
    pub fn save_to_file(&self, path: impl AsRef<Path>) -> Result<(), ItemMapError> {
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        serde_json::to_writer_pretty(&mut writer, self).map_err(ItemMapError::Encode)?;
        // `BufWriter::drop` flushes but silently discards any error;
        // flush explicitly so a real write failure surfaces.
        writer.flush()?;
        Ok(())
    }

    /// Reads a map previously written by [`ItemMap::save_to_file`] (or
    /// any JSON array of items in the same shape). Duplicate ids collapse
    /// to their last entry, same as calling [`ItemMap::push`] repeatedly.
    pub fn load_from_file(path: impl AsRef<Path>) -> Result<Self, ItemMapError> {
        let path = path.as_ref();

        let len = std::fs::metadata(path)?.len();
        if len > MAX_FILE_BYTES {
            return Err(ItemMapError::TooLarge(len));
        }

        let file = File::open(path)?;
        let map: Self =
            serde_json::from_reader(BufReader::new(file)).map_err(ItemMapError::Decode)?;

        if map.len() > MAX_ITEMS {
            return Err(ItemMapError::TooManyItems(map.len()));
        }

        Ok(map)
    }

    /// Writes this map to `path` as CSV: fixed `id,name,tag,x,y,z,
    /// links` columns, followed by one column per property key any item
    /// actually uses — the same "properties are a schema shared by every
    /// item" idea the renderer's own Inspector already applies (see
    /// `renderer::state`'s per-frame property backfill), just
    /// materialized as columns instead of per-item defaults, so a
    /// property nobody sets at all doesn't get an all-empty column.
    /// `links` is a `;`-separated list of target ids, since a plain CSV
    /// cell can't hold a nested list. An alternative to
    /// [`ItemMap::save_to_file`]'s JSON for pulling a map into (or out
    /// of) a spreadsheet.
    pub fn save_to_csv_file(&self, path: impl AsRef<Path>) -> Result<(), ItemMapError> {
        // Sorted, not the `HashMap`'s own arbitrary order — a human
        // opening the file (or diffing two exports) shouldn't see rows
        // shuffled for no reason every time.
        let mut items: Vec<&Item> = self.items.values().collect();
        items.sort_by(|a, b| a.id().as_str().cmp(b.id().as_str()));

        let mut property_keys: BTreeSet<&str> = BTreeSet::new();
        for item in &items {
            property_keys.extend(item.properties().keys().map(String::as_str));
        }

        let file = File::create(path)?;
        let mut writer = csv::Writer::from_writer(BufWriter::new(file));

        let mut header: Vec<String> = ["id", "name", "tag", "x", "y", "z", "links"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        header.extend(property_keys.iter().map(|key| csv_property_header(key)));
        writer
            .write_record(&header)
            .map_err(ItemMapError::EncodeCsv)?;

        for item in &items {
            let position = item.position();
            let links = item
                .links()
                .iter()
                .map(ItemId::as_str)
                .collect::<Vec<_>>()
                .join(";");
            let mut record = vec![
                item.id().as_str().to_owned(),
                item.name().to_owned(),
                item.tag().to_owned(),
                position.x.to_string(),
                position.y.to_string(),
                position.z.to_string(),
                links,
            ];
            for key in &property_keys {
                record.push(item.properties().get(*key).cloned().unwrap_or_default());
            }
            writer
                .write_record(&record)
                .map_err(ItemMapError::EncodeCsv)?;
        }

        // `Writer::drop` flushes but silently discards any error; flush
        // explicitly so a real write failure surfaces, same reason
        // `save_to_file` does for its own `BufWriter`.
        writer.flush()?;
        Ok(())
    }

    /// Reads a map previously written by [`ItemMap::save_to_csv_file`]
    /// (or any hand-edited CSV in the same shape). `id` must be present
    /// as a column — there's no reasonable id to fall back to — but
    /// every other fixed column (`name`, `tag`, `x`, `y`, `z`,
    /// `links`) is optional, defaulting the same way `Item`'s own
    /// `#[serde(default)]` fields let a JSON file predating them still
    /// load. Any column that isn't one of those seven becomes a property
    /// key. A row with a blank `id` cell is skipped rather than failing
    /// the whole file — CSV is, if anything, even more likely to be
    /// hand-edited than `data/items.json` (see [`Item::links`]'s doc
    /// comment on that file's own tolerance), and one bad row shouldn't
    /// sink an otherwise-usable import.
    pub fn load_from_csv_file(path: impl AsRef<Path>) -> Result<Self, ItemMapError> {
        let path = path.as_ref();

        let len = std::fs::metadata(path)?.len();
        if len > MAX_FILE_BYTES {
            return Err(ItemMapError::TooLarge(len));
        }

        let file = File::open(path)?;
        let mut reader = csv::Reader::from_reader(BufReader::new(file));

        let headers = reader.headers().map_err(ItemMapError::DecodeCsv)?.clone();
        let column = |name: &str| headers.iter().position(|header| header == name);

        let id_col = column("id").ok_or(ItemMapError::CsvMissingColumn("id"))?;
        let name_col = column("name");
        let tag_col = column("tag");
        let x_col = column("x");
        let y_col = column("y");
        let z_col = column("z");
        let links_col = column("links");
        let property_cols: Vec<(usize, String)> = headers
            .iter()
            .enumerate()
            .filter_map(|(index, name)| csv_property_key(name).map(|key| (index, key)))
            .collect();

        let parse_axis = |column: Option<usize>, record: &csv::StringRecord| -> f32 {
            column
                .and_then(|index| record.get(index))
                .and_then(|value| value.parse().ok())
                .unwrap_or(0.0)
        };

        let mut map = ItemMap::new();
        for result in reader.records() {
            let record = result.map_err(ItemMapError::DecodeCsv)?;

            let Some(id) = record.get(id_col).filter(|id| !id.is_empty()) else {
                continue;
            };
            let name = name_col
                .and_then(|c| record.get(c))
                .filter(|value| !value.is_empty())
                .unwrap_or(id);
            let tag = tag_col.and_then(|c| record.get(c)).unwrap_or_default();
            let position = Position::new(
                parse_axis(x_col, &record),
                parse_axis(y_col, &record),
                parse_axis(z_col, &record),
            );

            let mut item = Item::new(id, name, tag, position);

            if let Some(links) = links_col.and_then(|c| record.get(c)) {
                for link in links.split(';') {
                    let link = link.trim();
                    if !link.is_empty() {
                        item.links_mut().push(ItemId::from(link));
                    }
                }
            }

            for (index, key) in &property_cols {
                if let Some(value) = record.get(*index)
                    && !value.is_empty()
                {
                    item = item.with_property(key, value);
                }
            }

            map.push(item);
        }

        if map.len() > MAX_ITEMS {
            return Err(ItemMapError::TooManyItems(map.len()));
        }

        Ok(map)
    }
}

// `ItemMap` (de)serializes as a flat JSON array of `Item`s, not the
// internal `HashMap` directly: a plain array lets internal storage
// change without breaking saved files, and matches what a human hand-
// editing `data/items.json` expects to see.
impl Serialize for ItemMap {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut items: Vec<&Item> = self.items.values().collect();
        items.sort_by(|a, b| a.id().as_str().cmp(b.id().as_str()));
        items.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for ItemMap {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Ok(Vec::<Item>::deserialize(deserializer)?
            .into_iter()
            .collect())
    }
}

/// Duplicate ids collapse to their last entry, same as calling
/// [`ItemMap::push`] repeatedly — e.g. for building a map back up from a
/// `Vec<Item>` snapshot (the renderer's live item list is one such
/// `Vec`, kept separately from an `ItemMap` for editing).
impl FromIterator<Item> for ItemMap {
    fn from_iter<I: IntoIterator<Item = Item>>(iter: I) -> Self {
        let mut map = ItemMap::new();
        for item in iter {
            map.push(item);
        }
        map
    }
}

/// A stable, distinct-looking color for a tag, so the same tag always
/// renders the same color across a run without needing a hand-
/// maintained palette table.
pub fn tag_color(tag: &str) -> [f32; 3] {
    let hash = fnv1a(tag.as_bytes());
    let hue = (hash % 360) as f32;
    hsv_to_rgb(hue, 0.62, 0.95)
}

fn fnv1a(bytes: &[u8]) -> u64 {
    const OFFSET_BASIS: u64 = 0xcbf29ce484222325;
    const PRIME: u64 = 0x100000001b3;

    let mut hash = OFFSET_BASIS;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(PRIME);
    }
    hash
}

fn hsv_to_rgb(hue_deg: f32, saturation: f32, value: f32) -> [f32; 3] {
    let c = value * saturation;
    let h = hue_deg / 60.0;
    let x = c * (1.0 - (h % 2.0 - 1.0).abs());
    let (r1, g1, b1) = match h as u32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    let m = value - c;
    [r1 + m, g1 + m, b1 + m]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn position_replaces_non_finite_components() {
        let p = Position::new(f32::NAN, f32::INFINITY, -3.0);
        assert_eq!(p, Position::new(0.0, 0.0, -3.0));
    }

    #[test]
    fn quadrant_and_vertical_cover_all_eight_octants() {
        assert_eq!(
            quadrant_of(Position::new(1.0, 0.0, 1.0)),
            Quadrant::NorthEast
        );
        assert_eq!(
            quadrant_of(Position::new(-1.0, 0.0, 1.0)),
            Quadrant::NorthWest
        );
        assert_eq!(
            quadrant_of(Position::new(1.0, 0.0, -1.0)),
            Quadrant::SouthEast
        );
        assert_eq!(
            quadrant_of(Position::new(-1.0, 0.0, -1.0)),
            Quadrant::SouthWest
        );
        assert_eq!(vertical_of(Position::new(0.0, 1.0, 0.0)), Vertical::Up);
        assert_eq!(vertical_of(Position::new(0.0, -1.0, 0.0)), Vertical::Down);
    }

    #[test]
    fn origin_is_north_east_up_by_convention() {
        // The `>= 0.0` boundary case: zero belongs to the positive side
        // on every axis, so nothing at the exact origin is ever hidden
        // by every filter combination missing it.
        assert_eq!(
            quadrant_of(Position::new(0.0, 0.0, 0.0)),
            Quadrant::NorthEast
        );
        assert_eq!(vertical_of(Position::new(0.0, 0.0, 0.0)), Vertical::Up);
    }

    #[test]
    fn region_filter_default_allows_everything() {
        let filter = RegionFilter::default();
        for (x, y, z) in [
            (1.0, 1.0, 1.0),
            (-1.0, 1.0, 1.0),
            (1.0, -1.0, -1.0),
            (-1.0, -1.0, -1.0),
        ] {
            assert!(filter.allows(Position::new(x, y, z)));
        }
    }

    #[test]
    fn region_filter_hides_only_the_disabled_octant() {
        let filter = RegionFilter {
            north_east: false,
            ..RegionFilter::default()
        };

        assert!(!filter.allows(Position::new(1.0, 1.0, 1.0)));
        assert!(filter.allows(Position::new(-1.0, 1.0, 1.0)));
    }

    #[test]
    fn region_filter_requires_both_quadrant_and_vertical_to_pass() {
        let filter = RegionFilter {
            down: false,
            ..RegionFilter::default()
        };

        // North-East is enabled, but Down is not — the item is in the
        // North-East-Down octant, so it must still be hidden.
        assert!(!filter.allows(Position::new(1.0, -1.0, 1.0)));
    }

    #[test]
    fn item_map_tracks_length_and_emptiness() {
        let mut map = ItemMap::new();
        assert!(map.is_empty());

        map.push(Item::new(
            "a",
            "Alpha",
            "Rust",
            Position::new(0.0, 0.0, 0.0),
        ));

        assert_eq!(map.len(), 1);
        assert!(!map.is_empty());
    }

    #[test]
    fn from_iter_collects_items_like_repeated_push() {
        let items = vec![
            Item::new("a", "Alpha", "Rust", Position::new(0.0, 0.0, 0.0)),
            Item::new("b", "Beta", "Go", Position::new(1.0, 1.0, 1.0)),
            // A repeated id should collapse to its last entry, same as
            // `ItemMap::push` — this is what lets `State::item_map`
            // round-trip a `Vec<Item>` snapshot through `.collect()`.
            Item::new("a", "Alpha v2", "Python", Position::new(2.0, 2.0, 2.0)),
        ];

        let map: ItemMap = items.into_iter().collect();

        assert_eq!(map.len(), 2);
        assert_eq!(map.get(&ItemId::from("a")).unwrap().name(), "Alpha v2");
        assert_eq!(map.get(&ItemId::from("b")).unwrap().name(), "Beta");
    }

    #[test]
    fn pushing_the_same_id_twice_overwrites_not_duplicates() {
        let mut map = ItemMap::new();
        map.push(Item::new(
            "a",
            "Alpha",
            "Rust",
            Position::new(0.0, 0.0, 0.0),
        ));
        map.push(Item::new(
            "a",
            "Alpha v2",
            "Go",
            Position::new(1.0, 1.0, 1.0),
        ));

        assert_eq!(map.len(), 1);
        assert_eq!(map.get(&ItemId::from("a")).unwrap().name(), "Alpha v2");
    }

    #[test]
    fn bounding_box_covers_all_pushed_positions() {
        let mut map = ItemMap::new();
        map.push(Item::new("a", "A", "Rust", Position::new(-3.0, 5.0, 0.0)));
        map.push(Item::new("b", "B", "Go", Position::new(2.0, -1.0, 7.0)));

        let bbox = map.bounding_box().unwrap();
        assert_eq!(bbox.min, Position::new(-3.0, -1.0, 0.0));
        assert_eq!(bbox.max, Position::new(2.0, 5.0, 7.0));
    }

    #[test]
    fn bounding_box_is_none_for_empty_map() {
        assert!(ItemMap::new().bounding_box().is_none());
    }

    #[test]
    fn save_and_load_round_trips_through_json() {
        let mut map = ItemMap::new();
        map.push(
            Item::new("a", "Alpha", "Rust", Position::new(1.0, 2.0, 3.0))
                .with_property("role", "scanner"),
        );

        let path = std::env::temp_dir().join(format!("dcv_test_{}.json", std::process::id()));
        map.save_to_file(&path).unwrap();
        let loaded = ItemMap::load_from_file(&path).unwrap();
        std::fs::remove_file(&path).ok();

        assert_eq!(loaded.len(), map.len());
        let item = loaded.get(&ItemId::from("a")).unwrap();
        assert_eq!(item.name(), "Alpha");
        assert_eq!(
            item.properties().get("role").map(String::as_str),
            Some("scanner")
        );
    }

    #[test]
    fn save_and_load_round_trips_through_csv() {
        let mut map = ItemMap::new();
        let mut a = Item::new("a", "Alpha", "Rust", Position::new(1.0, 2.0, 3.0))
            .with_property("role", "scanner");
        a.links_mut().push(ItemId::from("b"));
        map.push(a);
        map.push(Item::new("b", "Beta", "Go", Position::new(-1.0, 0.0, 4.0)));

        let path = std::env::temp_dir().join(format!("dcv_test_{}.csv", std::process::id()));
        map.save_to_csv_file(&path).unwrap();
        let loaded = ItemMap::load_from_csv_file(&path).unwrap();
        std::fs::remove_file(&path).ok();

        assert_eq!(loaded.len(), map.len());
        let a = loaded.get(&ItemId::from("a")).unwrap();
        assert_eq!(a.name(), "Alpha");
        assert_eq!(a.tag(), "Rust");
        assert_eq!(a.position(), Position::new(1.0, 2.0, 3.0));
        assert_eq!(
            a.properties().get("role").map(String::as_str),
            Some("scanner")
        );
        assert_eq!(a.links(), &[ItemId::from("b")]);
        // An empty cell under a property column some *other* item uses
        // leaves that item without the key entirely, same as a JSON item
        // that never had it — it's `renderer::state`'s per-frame
        // backfill that turns "doesn't have it" into "has it, blank" for
        // display, not something the model layer does itself.
        let b = loaded.get(&ItemId::from("b")).unwrap();
        assert_eq!(b.properties().get("role"), None);
        assert!(b.links().is_empty());
    }

    #[test]
    fn load_from_csv_file_skips_a_row_with_a_blank_id() {
        let path =
            std::env::temp_dir().join(format!("dcv_test_blank_id_{}.csv", std::process::id()));
        std::fs::write(
            &path,
            "id,name,tag,x,y,z,links\n,Nameless,Rust,0,0,0,\nb,Beta,Go,1,1,1,\n",
        )
        .unwrap();

        let loaded = ItemMap::load_from_csv_file(&path).unwrap();
        std::fs::remove_file(&path).ok();

        assert_eq!(loaded.len(), 1);
        assert!(loaded.get(&ItemId::from("b")).is_some());
    }

    #[test]
    fn load_from_csv_file_rejects_a_file_with_no_id_column() {
        let path =
            std::env::temp_dir().join(format!("dcv_test_no_id_col_{}.csv", std::process::id()));
        std::fs::write(&path, "name,tag\nAlpha,Rust\n").unwrap();

        let result = ItemMap::load_from_csv_file(&path);
        std::fs::remove_file(&path).ok();

        assert!(matches!(result, Err(ItemMapError::CsvMissingColumn("id"))));
    }

    #[test]
    fn load_from_csv_file_defaults_missing_optional_columns() {
        let path =
            std::env::temp_dir().join(format!("dcv_test_defaults_{}.csv", std::process::id()));
        // Only "id" — every other fixed column, and any property, is
        // absent.
        std::fs::write(&path, "id\na\n").unwrap();

        let loaded = ItemMap::load_from_csv_file(&path).unwrap();
        std::fs::remove_file(&path).ok();

        let item = loaded.get(&ItemId::from("a")).unwrap();
        // Falls back to the id itself when "name" is missing.
        assert_eq!(item.name(), "a");
        assert_eq!(item.tag(), "");
        assert_eq!(item.position(), Position::new(0.0, 0.0, 0.0));
        assert!(item.links().is_empty());
    }

    #[test]
    fn new_items_start_with_no_links() {
        let item = Item::new("a", "Alpha", "Rust", Position::new(0.0, 0.0, 0.0));
        assert!(item.links().is_empty());
    }

    #[test]
    fn links_mut_supports_adding_and_removing_in_place() {
        let mut item = Item::new("a", "Alpha", "Rust", Position::new(0.0, 0.0, 0.0));
        item.links_mut().push(ItemId::from("b"));
        item.links_mut().push(ItemId::from("c"));
        assert_eq!(item.links(), &[ItemId::from("b"), ItemId::from("c")]);

        item.links_mut().retain(|id| id != &ItemId::from("b"));
        assert_eq!(item.links(), &[ItemId::from("c")]);
    }

    #[test]
    fn loading_a_file_saved_before_links_existed_defaults_to_no_links() {
        // `#[serde(default)]` is what makes this backward-compatible —
        // a hand-edited or pre-existing `data/items.json` won't have a
        // "links" key at all.
        let path =
            std::env::temp_dir().join(format!("dcv_test_no_links_{}.json", std::process::id()));
        std::fs::write(
            &path,
            r#"[{"id":"a","name":"Alpha","tag":"Rust","position":{"x":0.0,"y":0.0,"z":0.0}}]"#,
        )
        .unwrap();

        let loaded = ItemMap::load_from_file(&path).unwrap();
        std::fs::remove_file(&path).ok();

        assert!(loaded.get(&ItemId::from("a")).unwrap().links().is_empty());
    }

    #[test]
    fn load_from_file_replaces_coordinates_that_overflow_f32() {
        // Valid JSON numbers, but past f32's range — serde's plain f32
        // deserializer turns them into +/-infinity, which `Position::new`
        // exists to keep out of the renderer.
        let path =
            std::env::temp_dir().join(format!("dcv_test_overflow_{}.json", std::process::id()));
        std::fs::write(
            &path,
            r#"[{"id":"a","name":"Alpha","tag":"Rust","position":{"x":1e39,"y":-1e39,"z":2.5}}]"#,
        )
        .unwrap();

        let loaded = ItemMap::load_from_file(&path).unwrap();
        std::fs::remove_file(&path).ok();

        let position = loaded.get(&ItemId::from("a")).unwrap().position();
        assert_eq!(position, Position::new(0.0, 0.0, 2.5));
        let bounds = loaded.bounding_box().unwrap();
        assert!(bounds.center().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn load_from_file_reports_decode_not_encode_on_malformed_json() {
        let path = std::env::temp_dir().join(format!("dcv_test_bad_{}.json", std::process::id()));
        std::fs::write(&path, "not valid json").unwrap();

        let result = ItemMap::load_from_file(&path);
        std::fs::remove_file(&path).ok();

        assert!(matches!(result, Err(ItemMapError::Decode(_))));
    }

    #[test]
    fn load_from_file_rejects_a_file_over_the_byte_cap_without_parsing_it() {
        let path =
            std::env::temp_dir().join(format!("dcv_test_oversized_{}.json", std::process::id()));
        std::fs::write(&path, vec![b'0'; MAX_FILE_BYTES as usize + 1]).unwrap();

        let result = ItemMap::load_from_file(&path);
        std::fs::remove_file(&path).ok();

        assert!(matches!(result, Err(ItemMapError::TooLarge(_))));
    }

    #[test]
    fn tag_color_is_deterministic_and_in_unit_range() {
        let a = tag_color("Rust");
        let b = tag_color("Rust");
        assert_eq!(a, b);
        for c in a {
            assert!((0.0..=1.0).contains(&c));
        }
    }

    #[test]
    fn tag_color_differs_for_different_tags() {
        assert_ne!(tag_color("Rust"), tag_color("Python"));
    }

    #[test]
    fn item_map_json_serialization_is_sorted_by_id() {
        let mut map = ItemMap::new();
        map.push(Item::new("c", "C", "Rust", Position::new(0.0, 0.0, 0.0)));
        map.push(Item::new("a", "A", "Rust", Position::new(1.0, 0.0, 0.0)));
        map.push(Item::new("b", "B", "Rust", Position::new(2.0, 0.0, 0.0)));

        let json = serde_json::to_string(&map).unwrap();
        let pos_a = json.find("\"id\":\"a\"").unwrap();
        let pos_b = json.find("\"id\":\"b\"").unwrap();
        let pos_c = json.find("\"id\":\"c\"").unwrap();
        assert!(pos_a < pos_b && pos_b < pos_c);
    }
}
