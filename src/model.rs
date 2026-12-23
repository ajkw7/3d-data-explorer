//! Item data: a world-space position, a short descriptive tag, and
//! free-form properties, held in a sparse [`ItemMap`]. Also the compass
//! [`RegionFilter`] items are filtered against, and the deterministic
//! per-tag color used for both the legend and the rendered cubes.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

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

    /// How far the box's farthest corner is from the origin. The same as
    /// [`BoundingBox::radius`] for a box centered on it.
    pub(crate) fn reach(self) -> f32 {
        let farthest = |min: f32, max: f32| f64::from(min.abs().max(max.abs()));
        let dx = farthest(self.min.x, self.max.x);
        let dy = farthest(self.min.y, self.max.y);
        let dz = farthest(self.min.z, self.max.z);
        dx.hypot(dy).hypot(dz).min(f64::from(f32::MAX)) as f32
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
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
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
/// can't force unbounded allocation. Checked on writing too, so that
/// nothing is saved that couldn't be opened again.
pub(crate) const MAX_FILE_BYTES: u64 = 32 * 1024 * 1024;
pub(crate) const MAX_ITEMS: usize = 100_000;
const CSV_PROPERTY_PREFIX: &str = "__dcv_property__:";
/// Replaces the `links` column when an id wouldn't survive in it (see
/// [`links_need_escaping`]). Files using plain `links` never escaped
/// anything, so escapes there would be ambiguous. This name can't clash
/// with a property either: [`csv_property_header`] only prefixes keys that
/// are fixed column names or already start with the prefix.
const CSV_ESCAPED_LINKS_COLUMN: &str = "__dcv_property__:escaped_links";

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
    if header == CSV_ESCAPED_LINKS_COLUMN {
        None
    } else if let Some(key) = header.strip_prefix(CSV_PROPERTY_PREFIX) {
        Some(key.to_owned())
    } else if is_csv_fixed_column(header) {
        None
    } else {
        Some(header.to_owned())
    }
}

/// The columns that stand for the same field or property as another one,
/// and how many there are of each.
fn repeated_columns(headers: &csv::StringRecord) -> Vec<(String, usize)> {
    let mut counts: BTreeMap<(bool, String), usize> = BTreeMap::new();
    for header in headers {
        let property = csv_property_key(header);
        let column = (property.is_some(), property.unwrap_or(header.to_owned()));
        *counts.entry(column).or_default() += 1;
    }
    counts
        .into_iter()
        .filter(|(_, count)| *count > 1)
        .map(|((_, name), count)| (name, count))
        .collect()
}

/// Whether the plain `links` column, which is split on `;` and trimmed,
/// would load any of `links` differently.
fn links_need_escaping(links: &[ItemId]) -> bool {
    links
        .iter()
        .map(ItemId::as_str)
        .any(|link| link.contains(';') || link.trim() != link)
}

/// Joins ids with `;`, writing `;` and `\` inside an id as `\;` and `\\`.
fn escape_links(links: &[ItemId]) -> String {
    links
        .iter()
        .map(|link| link.as_str().replace('\\', r"\\").replace(';', r"\;"))
        .collect::<Vec<_>>()
        .join(";")
}

/// Reverses [`escape_links`]. Blank ids are dropped, and a `\` before
/// anything else stands for itself.
fn unescape_links(cell: &str) -> Vec<ItemId> {
    let mut links = vec![String::new()];
    let mut chars = cell.chars().peekable();
    while let Some(c) = chars.next() {
        let mut literal = c;
        if c == ';' {
            links.push(String::new());
            continue;
        } else if c == '\\'
            && let Some(escaped) = chars.next_if(|next| matches!(next, ';' | '\\'))
        {
            literal = escaped;
        }
        if let Some(link) = links.last_mut() {
            link.push(literal);
        }
    }
    links.retain(|link| !link.is_empty());
    links.into_iter().map(ItemId).collect()
}

/// What a loader had to change or drop to make sense of a file. While
/// this isn't empty, the loaded map holds less than the file does, so
/// saving over that file would lose data.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LoadReport {
    issues: Vec<String>,
}

impl LoadReport {
    /// Whether the file loaded with nothing changed or dropped.
    pub fn is_empty(&self) -> bool {
        self.issues.is_empty()
    }

    /// One line per problem in an item, in file order, then one per kind of
    /// loss that can affect many items at once.
    pub fn issues(&self) -> &[String] {
        &self.issues
    }

    /// The first few problems and a count of the rest, one per line.
    pub fn summary(&self) -> String {
        const SHOWN: usize = 5;
        let mut lines: Vec<String> = self.issues.iter().take(SHOWN).cloned().collect();
        if self.issues.len() > SHOWN {
            lines.push(format!("... and {} more", self.issues.len() - SHOWN));
        }
        lines.join("\n")
    }

    /// Notes each axis whose value [`Position::new`] would replace, and
    /// returns the position along with whether an `f32` can't hold one of
    /// its coordinates as written.
    fn check_axes(&mut self, place: &str, id: &str, axes: [f64; 3]) -> (Position, bool) {
        let mut rounded = false;
        for (axis, value) in ["x", "y", "z"].into_iter().zip(axes) {
            if (value as f32).is_finite() {
                rounded |= is_rounded(value);
            } else {
                self.issues.push(format!(
                    "{place}: item \"{id}\" has an unusable {axis} coordinate, loaded as 0"
                ));
            }
        }
        let [x, y, z] = axes.map(|value| value as f32);
        (Position::new(x, y, z), rounded)
    }

    /// Notes one kind of loss found in several items, if it was.
    fn push_tally(&mut self, loss: &str, tally: Tally) {
        let Tally { count, first } = tally;
        if count > 0 {
            let items = if count == 1 { "item" } else { "items" };
            self.issues
                .push(format!("{loss} ({count} {items}, first in {first})"));
        }
    }

    /// Notes each field in `entries`, the items of a JSON file, that no
    /// item has a place for: once per name, however many items use it.
    fn check_fields(&mut self, entries: &[serde_json::Value]) {
        let mut unknown: BTreeMap<String, Tally> = BTreeMap::new();
        for (index, entry) in entries.iter().enumerate() {
            let keys = |value: Option<&serde_json::Value>| -> Vec<String> {
                value
                    .and_then(serde_json::Value::as_object)
                    .map(|fields| fields.keys().cloned().collect())
                    .unwrap_or_default()
            };
            let item_fields = keys(Some(entry)).into_iter().filter(|key| {
                !matches!(
                    key.as_str(),
                    "id" | "name" | "tag" | "position" | "properties" | "links"
                )
            });
            let position_fields = keys(entry.get("position"))
                .into_iter()
                .filter(|key| !matches!(key.as_str(), "x" | "y" | "z"))
                .map(|key| format!("position.{key}"));
            for field in item_fields.chain(position_fields) {
                let place = format!("entry {}", index + 1);
                unknown.entry(field).or_default().add(&place);
            }
        }
        for (field, tally) in unknown {
            let loss = format!("field \"{field}\" is not supported and will be lost on save");
            self.push_tally(&loss, tally);
        }
    }

    /// Adds `item` to `map`, noting it if that replaces an earlier one.
    fn push_item(&mut self, map: &mut ItemMap, place: &str, item: Item) {
        if map.get(item.id()).is_some() {
            self.issues.push(format!(
                "{place}: id \"{}\" is used more than once, only the last item was kept",
                item.id().as_str()
            ));
        }
        map.push(item);
    }
}

/// How many items a kind of loss affects, and where the first of them is.
#[derive(Default)]
struct Tally {
    count: usize,
    first: String,
}

impl Tally {
    fn add(&mut self, place: &str) {
        if self.count == 0 {
            self.first = place.to_owned();
        }
        self.count += 1;
    }
}

const ROUNDED_COORDINATES: &str = "coordinates have more digits than can be kept, and are rounded";

/// Whether saving the finite `value` as an `f32` would write another number.
/// Trailing noise of the `f64` it was computed with doesn't count.
fn is_rounded(value: f64) -> bool {
    let kept = value as f32;
    let differs = |text: String| {
        text.parse()
            .is_ok_and(|kept: f64| (kept - value).abs() > value.abs() * 1e-12)
    };
    // The CSV and the JSON writer can pick a different last digit when two
    // are equally close.
    differs(kept.to_string()) && serde_json::to_string(&kept).is_ok_and(differs)
}

/// A position as written in a JSON file, before it's rounded to `f32`.
#[derive(Deserialize)]
struct RawCoordinates {
    x: f64,
    y: f64,
    z: f64,
}

/// An item's properties as written in a JSON file, where a key can be
/// repeated. As usual for JSON, the last value counts.
#[derive(Default)]
struct RawProperties {
    values: BTreeMap<String, String>,
    repeated: BTreeSet<String>,
}

impl<'de> Deserialize<'de> for RawProperties {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct PropertiesVisitor;

        impl<'de> serde::de::Visitor<'de> for PropertiesVisitor {
            type Value = RawProperties;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a map of property values")
            }

            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut entries: A,
            ) -> Result<RawProperties, A::Error> {
                let mut properties = RawProperties::default();
                while let Some((key, value)) = entries.next_entry::<String, String>()? {
                    if properties.values.insert(key.clone(), value).is_some() {
                        properties.repeated.insert(key);
                    }
                }
                Ok(properties)
            }
        }

        deserializer.deserialize_map(PropertiesVisitor)
    }
}

/// [`Item`] as it appears in a JSON file, before [`Position::new`] has
/// hidden any unusable coordinate.
#[derive(Deserialize)]
struct RawItem {
    id: ItemId,
    name: String,
    tag: String,
    position: RawCoordinates,
    #[serde(default)]
    properties: RawProperties,
    #[serde(default)]
    links: Vec<ItemId>,
}

/// This process's id, or 0 in a browser, where asking for one panics.
fn process_id() -> u32 {
    if cfg!(target_arch = "wasm32") {
        0
    } else {
        std::process::id()
    }
}

/// Writes `path` through a temporary file in the same directory that is
/// renamed into place once complete, so a crash or error part-way leaves
/// the previous contents intact.
pub(crate) fn write_atomically(
    path: &Path,
    write: impl FnOnce(&mut BufWriter<File>) -> Result<(), ItemMapError>,
) -> Result<(), ItemMapError> {
    static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

    // Follow a symlink to the real file, rather than replacing the link.
    let target = path.canonicalize().unwrap_or_else(|_| path.to_owned());
    let permissions = match std::fs::metadata(&target) {
        Ok(metadata) if metadata.permissions().readonly() => {
            return Err(std::io::Error::from(std::io::ErrorKind::PermissionDenied).into());
        }
        Ok(metadata) => Some(metadata.permissions()),
        Err(_) => None,
    };

    let mut temp_name = std::ffi::OsString::from(".");
    temp_name.push(target.file_name().unwrap_or_default());
    temp_name.push(format!(
        ".{}-{}.tmp",
        process_id(),
        NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
    ));
    let temp: PathBuf = target.with_file_name(temp_name);

    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temp)?;
    let result = (|| {
        let mut writer = BufWriter::new(file);
        write(&mut writer)?;
        // `BufWriter::drop` flushes but silently discards any error;
        // flush explicitly so a real write failure surfaces.
        writer.flush()?;
        writer.get_ref().sync_all()?;
        drop(writer);
        if let Some(permissions) = permissions {
            std::fs::set_permissions(&temp, permissions)?;
        }
        std::fs::rename(&temp, &target)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&temp);
    }
    result
}

/// Writes an item map file's `contents`, unless they are too large to be
/// loaded again.
fn write_file(path: &Path, contents: &[u8]) -> Result<(), ItemMapError> {
    let len = contents.len() as u64;
    if len > MAX_FILE_BYTES {
        return Err(ItemMapError::TooLarge(len));
    }
    write_atomically(path, |writer| Ok(writer.write_all(contents)?))
}

/// A sparse collection of items, keyed by [`ItemId`]: pushing a second
/// item under an already-used id overwrites the first.
#[derive(Clone, Debug, Default, PartialEq)]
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

    /// Refuses more items than a file may hold.
    fn check_item_count(&self) -> Result<(), ItemMapError> {
        if self.len() > MAX_ITEMS {
            return Err(ItemMapError::TooManyItems(self.len()));
        }
        Ok(())
    }

    /// Writes this map to `path` as pretty-printed JSON. An existing file
    /// is only replaced once the new contents are completely written. Fails
    /// without writing anything if the file would be too large to load. The
    /// indentation is left out if that is what makes it too large.
    pub fn save_to_file(&self, path: impl AsRef<Path>) -> Result<(), ItemMapError> {
        self.check_item_count()?;
        let mut json = serde_json::to_vec_pretty(self).map_err(ItemMapError::Encode)?;
        if json.len() as u64 > MAX_FILE_BYTES {
            json = serde_json::to_vec(self).map_err(ItemMapError::Encode)?;
        }
        write_file(path.as_ref(), &json)
    }

    /// Reads a map previously written by [`ItemMap::save_to_file`] (or
    /// any JSON array of items in the same shape). Duplicate ids collapse
    /// to their last entry, same as calling [`ItemMap::push`] repeatedly.
    /// Anything changed or dropped is only logged; use
    /// [`ItemMap::load_from_file_with_report`] to handle it.
    pub fn load_from_file(path: impl AsRef<Path>) -> Result<Self, ItemMapError> {
        let (map, report) = Self::load_from_file_with_report(path)?;
        for issue in report.issues() {
            log::warn!("{issue}");
        }
        Ok(map)
    }

    /// [`ItemMap::load_from_file`], also returning what couldn't be
    /// loaded as written.
    pub fn load_from_file_with_report(
        path: impl AsRef<Path>,
    ) -> Result<(Self, LoadReport), ItemMapError> {
        let path = path.as_ref();

        let len = std::fs::metadata(path)?.len();
        if len > MAX_FILE_BYTES {
            return Err(ItemMapError::TooLarge(len));
        }

        let json = std::fs::read(path)?;
        Self::load_from_json_bytes_with_report(&json)
    }

    /// Parses a JSON item map from raw bytes (used by both file loading
    /// and the browser build's bundled dataset). A byte-order mark, which
    /// some Windows programs write, is skipped.
    pub fn load_from_json_bytes_with_report(
        json: &[u8],
    ) -> Result<(Self, LoadReport), ItemMapError> {
        let json = json.strip_prefix(b"\xef\xbb\xbf").unwrap_or(json);
        let raw_items: Vec<RawItem> = serde_json::from_slice(json).map_err(ItemMapError::Decode)?;

        let mut map = Self::new();
        let mut report = LoadReport::default();
        let mut rounded = Tally::default();
        let mut repeated: BTreeMap<String, Tally> = BTreeMap::new();
        for (index, raw) in raw_items.into_iter().enumerate() {
            let place = format!("entry {}", index + 1);
            if raw.id.as_str().is_empty() {
                report.issues.push(format!("{place}: the id is blank"));
            }
            let RawCoordinates { x, y, z } = raw.position;
            let (position, is_rounded) = report.check_axes(&place, raw.id.as_str(), [x, y, z]);
            if is_rounded {
                rounded.add(&place);
            }
            for key in raw.properties.repeated {
                repeated.entry(key).or_default().add(&place);
            }
            let item = Item {
                id: raw.id,
                name: raw.name,
                tag: raw.tag,
                position,
                properties: raw.properties.values,
                links: raw.links,
            };
            report.push_item(&mut map, &place, item);
        }

        map.check_item_count()?;
        report.push_tally(ROUNDED_COORDINATES, rounded);
        for (key, tally) in repeated {
            let loss =
                format!("property \"{key}\" is repeated in one item, only its last value was kept");
            report.push_tally(&loss, tally);
        }

        // `RawItem` skips fields it doesn't know, so look for them separately.
        let entries: Vec<serde_json::Value> =
            serde_json::from_slice(json).map_err(ItemMapError::Decode)?;
        report.check_fields(&entries);

        Ok((map, report))
    }

    /// Writes this map to `path` as CSV: fixed `id,name,tag,x,y,z,
    /// links` columns, followed by one column per property key any item
    /// actually uses — the same "properties are a schema shared by every
    /// item" idea the renderer's own Inspector already applies (see
    /// `renderer::state`'s per-frame property backfill), just
    /// materialized as columns instead of per-item defaults, so a
    /// property nobody sets at all doesn't get an all-empty column.
    /// `links` is a `;`-separated list of target ids, since a plain CSV
    /// cell can't hold a nested list; if any id contains a `;` itself, an
    /// escaped column takes its place. An alternative to
    /// [`ItemMap::save_to_file`]'s JSON for pulling a map into (or out
    /// of) a spreadsheet. Like that, fails without writing anything if the
    /// file would be too large to load.
    pub fn save_to_csv_file(&self, path: impl AsRef<Path>) -> Result<(), ItemMapError> {
        self.check_item_count()?;
        // Sorted, not the `HashMap`'s own arbitrary order — a human
        // opening the file (or diffing two exports) shouldn't see rows
        // shuffled for no reason every time.
        let mut items: Vec<&Item> = self.items.values().collect();
        items.sort_by(|a, b| a.id().as_str().cmp(b.id().as_str()));

        let mut property_keys: BTreeSet<&str> = BTreeSet::new();
        for item in &items {
            property_keys.extend(item.properties().keys().map(String::as_str));
        }

        let escape = items.iter().any(|item| links_need_escaping(item.links()));
        let links_column = if escape {
            CSV_ESCAPED_LINKS_COLUMN
        } else {
            "links"
        };
        let mut header: Vec<String> = ["id", "name", "tag", "x", "y", "z", links_column]
            .into_iter()
            .map(str::to_owned)
            .collect();
        header.extend(property_keys.iter().map(|key| csv_property_header(key)));
        let mut records = vec![header];

        for item in &items {
            let position = item.position();
            let links = if escape {
                escape_links(item.links())
            } else {
                item.links()
                    .iter()
                    .map(ItemId::as_str)
                    .collect::<Vec<_>>()
                    .join(";")
            };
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
            records.push(record);
        }

        let mut writer = csv::Writer::from_writer(Vec::new());
        for record in &records {
            writer
                .write_record(record)
                .map_err(ItemMapError::EncodeCsv)?;
        }
        let csv = writer.into_inner().map_err(|err| err.into_error())?;
        write_file(path.as_ref(), &csv)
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
    /// sink an otherwise-usable import. Anything changed or dropped is only
    /// logged; use [`ItemMap::load_from_csv_file_with_report`] to handle it.
    pub fn load_from_csv_file(path: impl AsRef<Path>) -> Result<Self, ItemMapError> {
        let (map, report) = Self::load_from_csv_file_with_report(path)?;
        for issue in report.issues() {
            log::warn!("{issue}");
        }
        Ok(map)
    }

    /// [`ItemMap::load_from_csv_file`], also returning what couldn't be
    /// loaded as written: coordinates that aren't numbers or have too many
    /// digits, blank ids and names, and ids and columns used more than once.
    pub fn load_from_csv_file_with_report(
        path: impl AsRef<Path>,
    ) -> Result<(Self, LoadReport), ItemMapError> {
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
        let escaped_links_col = column(CSV_ESCAPED_LINKS_COLUMN);
        let property_cols: Vec<(usize, String)> = headers
            .iter()
            .enumerate()
            .filter_map(|(index, name)| csv_property_key(name).map(|key| (index, key)))
            .collect();

        // A blank or missing cell is a legitimate default; anything else
        // that isn't a number comes back as NaN, for the report.
        let parse_axis = |column: Option<usize>, record: &csv::StringRecord| -> f64 {
            column
                .and_then(|index| record.get(index))
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map_or(0.0, |value| value.parse().unwrap_or(f64::NAN))
        };

        let mut map = ItemMap::new();
        let mut report = LoadReport::default();
        let mut rounded = Tally::default();
        let mut unnamed = Tally::default();
        for result in reader.records() {
            let record = result.map_err(ItemMapError::DecodeCsv)?;
            let line = record.position().map_or(0, |position| position.line());
            let place = format!("line {line}");

            let Some(id) = record.get(id_col).filter(|id| !id.is_empty()) else {
                report
                    .issues
                    .push(format!("{place}: the id is blank, row skipped"));
                continue;
            };
            let mut name = name_col.and_then(|c| record.get(c)).unwrap_or(id);
            if name.is_empty() {
                unnamed.add(&place);
                name = id;
            }
            let tag = tag_col.and_then(|c| record.get(c)).unwrap_or_default();
            let [x, y, z] = [x_col, y_col, z_col].map(|column| parse_axis(column, &record));
            let (position, is_rounded) = report.check_axes(&place, id, [x, y, z]);
            if is_rounded {
                rounded.add(&place);
            }

            let mut item = Item::new(id, name, tag, position);

            if let Some(links) = links_col.and_then(|c| record.get(c)) {
                for link in links.split(';') {
                    let link = link.trim();
                    if !link.is_empty() {
                        item.links_mut().push(ItemId::from(link));
                    }
                }
            }
            if let Some(links) = escaped_links_col.and_then(|c| record.get(c)) {
                item.links_mut().extend(unescape_links(links));
            }

            for (index, key) in &property_cols {
                if let Some(value) = record.get(*index)
                    && !value.is_empty()
                {
                    item = item.with_property(key, value);
                }
            }

            report.push_item(&mut map, &place, item);
        }

        map.check_item_count()?;
        report.push_tally(ROUNDED_COORDINATES, rounded);
        report.push_tally("the name is blank, and replaced by the id", unnamed);
        for (column, count) in repeated_columns(&headers) {
            report.issues.push(format!(
                "column \"{column}\" is there {count} times, only one value per item was kept"
            ));
        }

        Ok((map, report))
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

pub(crate) fn fnv1a(bytes: &[u8]) -> u64 {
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

    /// A fresh directory for one test's files.
    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("dcv_{name}_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn csv_load_reports_bad_coordinates_blank_ids_and_duplicate_ids() {
        let dir = temp_dir("csv_report");
        let path = dir.join("items.csv");
        std::fs::write(
            &path,
            "id,x,y,z\na,oops,2,\n,1,1,1\nb, 1.5 ,inf,0\na,1,2,3\n",
        )
        .unwrap();

        let (map, report) = ItemMap::load_from_csv_file_with_report(&path).unwrap();
        std::fs::remove_dir_all(&dir).ok();

        assert_eq!(map.len(), 2);
        assert_eq!(map.get(&ItemId::from("b")).unwrap().position().x, 1.5);
        let issues = report.issues();
        assert_eq!(issues.len(), 4, "{issues:?}");
        assert!(issues[0].contains("line 2") && issues[0].contains("x coordinate"));
        assert!(issues[1].contains("line 3") && issues[1].contains("blank"));
        assert!(issues[2].contains("line 4") && issues[2].contains("y coordinate"));
        assert!(issues[3].contains("line 5") && issues[3].contains("more than once"));
    }

    #[test]
    fn json_load_reports_bad_coordinates_blank_ids_and_duplicate_ids() {
        let dir = temp_dir("json_report");
        let path = dir.join("items.json");
        let item = |id: &str, x: &str| {
            format!(r#"{{"id":"{id}","name":"n","tag":"t","position":{{"x":{x},"y":0,"z":0}}}}"#)
        };
        std::fs::write(
            &path,
            format!(
                "[{},{},{}]",
                item("a", "1e39"),
                item("", "1"),
                item("a", "2")
            ),
        )
        .unwrap();

        let (map, report) = ItemMap::load_from_file_with_report(&path).unwrap();
        std::fs::remove_dir_all(&dir).ok();

        assert_eq!(map.len(), 2);
        assert_eq!(report.issues().len(), 3, "{:?}", report.issues());
    }

    #[test]
    fn csv_round_trips_link_ids_containing_the_separator() {
        let dir = temp_dir("csv_links");
        let path = dir.join("items.csv");
        let ids = ["x;y", r"back\slash", r"both\;", ";", " padded ", "plain"];
        let mut map = ItemMap::new();
        let mut a = Item::new("a", "A", "Rust", Position::new(0.0, 0.0, 0.0))
            .with_property("escaped_links", "p")
            .with_property("links", "q")
            .with_property(CSV_ESCAPED_LINKS_COLUMN, "r");
        a.links_mut().extend(ids.map(ItemId::from));
        map.push(a);
        map.push(Item::new("b", "B", "Go", Position::new(0.0, 0.0, 0.0)));

        map.save_to_csv_file(&path).unwrap();
        let loaded = ItemMap::load_from_csv_file_with_report(&path).unwrap();
        std::fs::remove_dir_all(&dir).ok();

        assert_eq!(loaded, (map, LoadReport::default()));
    }

    #[test]
    fn a_plain_links_column_is_never_unescaped() {
        let dir = temp_dir("csv_plain_links");
        let path = dir.join("items.csv");
        // As written before escaping existed, for `back\slash` and `end\`.
        std::fs::write(&path, "id,links\na,back\\slash;end\\;b\n").unwrap();

        let map = ItemMap::load_from_csv_file(&path).unwrap();
        let links = [r"back\slash", r"end\", "b"].map(ItemId::from);
        assert_eq!(map.get(&ItemId::from("a")).unwrap().links(), &links);

        // Nothing here needs escaping, so the column stays as it was.
        map.save_to_csv_file(&path).unwrap();
        let csv = std::fs::read_to_string(&path).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        assert_eq!(
            csv,
            "id,name,tag,x,y,z,links\na,a,,0,0,0,back\\slash;end\\;b\n"
        );
    }

    #[test]
    fn json_load_reports_unknown_fields_once_each_and_still_loads() {
        let dir = temp_dir("json_unknown");
        let path = dir.join("items.json");
        std::fs::write(
            &path,
            r#"[
                {"id":"a","name":"A","tag":"t","position":{"x":1,"y":2,"z":3}},
                {"id":"b","name":"B","tag":"t","position":{"x":0,"y":0,"z":0,"w":9},
                 "color":"red","properties":{"anything":"goes"}},
                {"id":"c","name":"C","tag":"t","position":[4,5,6],"color":null}
            ]"#,
        )
        .unwrap();

        let (map, report) = ItemMap::load_from_file_with_report(&path).unwrap();
        std::fs::remove_dir_all(&dir).ok();

        assert_eq!(map.len(), 3);
        let c = map.get(&ItemId::from("c")).unwrap();
        assert_eq!(c.position(), Position::new(4.0, 5.0, 6.0));
        let issues = report.issues();
        assert_eq!(issues.len(), 2, "{issues:?}");
        assert!(issues[0].contains("\"color\"") && issues[0].contains("2 items, first in entry 2"));
        assert!(issues[1].contains("\"position.w\"") && issues[1].contains("1 item,"));
    }

    #[test]
    fn a_clean_file_loads_with_an_empty_report() {
        let dir = temp_dir("clean_report");
        let mut map = ItemMap::new();
        map.push(Item::new("a", "A", "Rust", Position::new(1.0, 2.0, 3.0)));
        map.save_to_csv_file(dir.join("items.csv")).unwrap();
        map.save_to_file(dir.join("items.json")).unwrap();

        let csv = ItemMap::load_from_csv_file_with_report(dir.join("items.csv")).unwrap();
        let json = ItemMap::load_from_file_with_report(dir.join("items.json")).unwrap();
        std::fs::remove_dir_all(&dir).ok();

        assert_eq!(csv, (map.clone(), LoadReport::default()));
        assert_eq!(json, (map, LoadReport::default()));
    }

    #[test]
    fn a_failed_write_leaves_the_original_file_and_no_temp_file() {
        let dir = temp_dir("atomic");
        let path = dir.join("items.json");
        std::fs::write(&path, "original").unwrap();

        let result = write_atomically(&path, |writer| {
            writer.write_all(b"half a fi")?;
            Err(std::io::Error::other("disk full").into())
        });
        assert!(result.is_err());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "original");
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);

        ItemMap::new().save_to_file(&path).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "[]");
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        std::fs::remove_dir_all(&dir).ok();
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

    /// A path for one test's file, which the test removes again.
    fn temp_file(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("dcv_{}_{name}", std::process::id()))
    }

    fn load_csv(name: &str, contents: &str) -> (ItemMap, LoadReport) {
        let path = temp_file(name);
        std::fs::write(&path, contents).unwrap();
        let loaded = ItemMap::load_from_csv_file_with_report(&path);
        std::fs::remove_file(&path).ok();
        loaded.unwrap()
    }

    #[test]
    fn reach_is_measured_from_the_origin() {
        let bbox = |min: f32, max: f32| BoundingBox {
            min: Position::new(min, 0.0, 0.0),
            max: Position::new(max, 0.0, 0.0),
        };
        assert_eq!(bbox(-5.0, 5.0).reach(), bbox(-5.0, 5.0).radius());
        assert_eq!(bbox(100.0, 109.0).reach(), 109.0);
        assert_eq!(bbox(-109.0, -100.0).reach(), 109.0);
        assert!(bbox(-f32::MAX, f32::MAX).reach().is_finite());
    }

    #[test]
    fn a_map_that_could_not_be_opened_again_is_not_saved() {
        let item = |n: usize| Item::new(n.to_string(), "", "", Position::new(0.0, 0.0, 0.0));
        let many: ItemMap = (0..=MAX_ITEMS).map(item).collect();
        let long = "x".repeat(MAX_FILE_BYTES as usize);
        let large: ItemMap = [item(0).with_property("p", long)].into_iter().collect();

        for name in ["limit.json", "limit.csv"] {
            let path = temp_file(name);
            std::fs::write(&path, "previous").unwrap();
            let save = |map: &ItemMap| match name {
                "limit.csv" => map.save_to_csv_file(&path),
                _ => map.save_to_file(&path),
            };
            let error = save(&many).unwrap_err();
            assert!(matches!(error, ItemMapError::TooManyItems(100_001)));
            assert!(error.to_string().contains("the limit is 100000"));
            assert!(matches!(save(&large), Err(ItemMapError::TooLarge(_))));
            assert_eq!(std::fs::read_to_string(&path).unwrap(), "previous");
            std::fs::remove_file(&path).ok();
        }
    }

    #[test]
    fn json_is_only_indented_while_that_fits() {
        // Much larger when indented: every link gets a line of its own.
        let mut item = Item::new("a", "", "", Position::new(0.0, 0.0, 0.0));
        *item.links_mut() = vec![ItemId::from("b"); 3_500_000];
        let map: ItemMap = [item].into_iter().collect();
        assert!(serde_json::to_vec_pretty(&map).unwrap().len() as u64 > MAX_FILE_BYTES);

        let path = temp_file("compact.json");
        map.save_to_file(&path).unwrap();
        let loaded = ItemMap::load_from_file(&path);
        std::fs::remove_file(&path).ok();
        assert_eq!(loaded.unwrap(), map);
    }

    #[test]
    fn json_with_a_byte_order_mark_loads() {
        let json = b"\xef\xbb\xbf[{\"id\":\"a\",\"name\":\"A\",\"tag\":\"\",\"position\":{\"x\":1,\"y\":0,\"z\":0}}]";
        let (map, report) = ItemMap::load_from_json_bytes_with_report(json).unwrap();
        assert_eq!(map.len(), 1);
        assert!(report.is_empty());
    }

    #[test]
    fn json_losses_are_reported_by_kind() {
        let json = br#"[
            {"id":"a","name":"","tag":"","position":{"x":0.1,"y":-7.25,"z":1.2000000000000002}},
            {"id":"b","name":"","tag":"","position":{"x":123456789.0,"y":51.50735091,"z":0},
             "properties":{"k":"1","k":"2","k":"3","other":"1"}},
            {"id":"c","name":"","tag":"","position":{"x":1e-60,"y":0,"z":0},
             "properties":{"k":"1","k":"2"}}
        ]"#;
        let (map, report) = ItemMap::load_from_json_bytes_with_report(json).unwrap();
        assert_eq!(map.get(&ItemId::from("b")).unwrap().properties()["k"], "3");
        assert_eq!(
            report.issues(),
            [
                format!("{ROUNDED_COORDINATES} (2 items, first in entry 2)"),
                "property \"k\" is repeated in one item, only its last value was kept \
                 (2 items, first in entry 2)"
                    .to_owned(),
            ]
        );
    }

    #[test]
    fn csv_losses_are_reported_by_kind() {
        let (map, report) = load_csv(
            "losses.csv",
            "id,name,x,x,team,team,__dcv_property__:team\n\
             a,A,1,2,red,blue,\n\
             b,,0.123456789012,0,,,green\n",
        );
        assert_eq!(map.get(&ItemId::from("b")).unwrap().name(), "b");
        assert_eq!(
            report.issues(),
            [
                format!("{ROUNDED_COORDINATES} (1 item, first in line 3)"),
                "the name is blank, and replaced by the id (1 item, first in line 3)".to_owned(),
                "column \"x\" is there 2 times, only one value per item was kept".to_owned(),
                "column \"team\" is there 3 times, only one value per item was kept".to_owned(),
            ]
        );

        // No name column at all is just a smaller file.
        let (_, report) = load_csv("no_names.csv", "id,x\na,0.1\n");
        assert!(report.is_empty(), "{report:?}");
    }

    #[test]
    fn what_is_saved_loads_without_any_report() {
        // xorshift, so that a failure is repeatable.
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut any_coordinate = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            f32::from_bits(seed as u32)
        };
        let map: ItemMap = (0..5_000)
            .map(|n| {
                let [x, y, z] = [any_coordinate(), any_coordinate(), any_coordinate()];
                Item::new(n.to_string(), "name", "tag", Position::new(x, y, z))
            })
            .collect();
        let (json, csv) = (temp_file("saved.json"), temp_file("saved.csv"));
        map.save_to_file(&json).unwrap();
        map.save_to_csv_file(&csv).unwrap();
        let from_json = ItemMap::load_from_file_with_report(&json).unwrap();
        let from_csv = ItemMap::load_from_csv_file_with_report(&csv).unwrap();
        std::fs::remove_file(&json).ok();
        std::fs::remove_file(&csv).ok();
        for (loaded, report) in [from_json, from_csv] {
            assert!(report.is_empty(), "{report:?}");
            assert_eq!(loaded, map);
        }
    }

    #[test]
    fn a_file_error_says_the_reason() {
        let error = ItemMap::load_from_file("no-such-dir/items.json").unwrap_err();
        let ItemMapError::Io(reason) = &error else {
            panic!("expected a file error, got {error:?}");
        };
        assert!(error.to_string().contains(&reason.to_string()));
        // Said once, also where a caller prints every cause in turn.
        assert!(std::error::Error::source(&error).is_none());
    }
}
