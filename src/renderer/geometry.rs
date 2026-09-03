//! GPU vertex/instance types: the cube mesh items render as (position +
//! per-instance language color), and the line-list geometry for the
//! compass rose and selection-highlight wireframes.

use std::collections::{HashMap, HashSet};

use bytemuck::{Pod, Zeroable};

use crate::model::{Item, ItemId, RegionFilter, language_color};

/// A single cube-mesh vertex, shared by every item instance.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Vertex {
    /// Position in model space.
    pub position: [f32; 3],
}

impl Vertex {
    pub(crate) fn layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[wgpu::VertexAttribute {
                offset: 0,
                shader_location: 0,
                format: wgpu::VertexFormat::Float32x3,
            }],
        }
    }
}

/// The 8 corner vertices of a unit cube centered on the origin.
pub const CUBE_VERTICES: [Vertex; 8] = [
    Vertex {
        position: [-0.5, -0.5, 0.5],
    },
    Vertex {
        position: [0.5, -0.5, 0.5],
    },
    Vertex {
        position: [0.5, 0.5, 0.5],
    },
    Vertex {
        position: [-0.5, 0.5, 0.5],
    },
    Vertex {
        position: [-0.5, -0.5, -0.5],
    },
    Vertex {
        position: [0.5, -0.5, -0.5],
    },
    Vertex {
        position: [0.5, 0.5, -0.5],
    },
    Vertex {
        position: [-0.5, 0.5, -0.5],
    },
];

/// Triangle indices into [`CUBE_VERTICES`] forming the cube's 12
/// triangles.
pub const CUBE_INDICES: [u16; 36] = [
    0, 1, 2, 0, 2, 3, 1, 5, 6, 1, 6, 2, 5, 4, 7, 5, 7, 6, 4, 0, 3, 4, 3, 7, 3, 2, 6, 3, 6, 7, 4, 5,
    1, 4, 1, 0,
];

/// Per-item instance data: world position and language color.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Instance {
    /// The item's world-space position.
    pub position: [f32; 3],
    /// The item's language color, `[r, g, b]` in `[0, 1]`.
    pub color: [f32; 3],
}

impl Instance {
    pub(crate) fn layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Instance>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 12,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32x3,
                },
            ],
        }
    }
}

/// Whether `item`'s name, language, or any property key/value contains
/// `query` (case-insensitive). An empty `query` matches everything, so
/// callers can pass the search box's live draft straight through without
/// special-casing "nothing typed yet".
pub fn item_matches_search(item: &Item, query: &str) -> bool {
    if query.is_empty() {
        return true;
    }

    let query = query.to_lowercase();
    item.name().to_lowercase().contains(&query)
        || item.language().to_lowercase().contains(&query)
        || item.properties().iter().any(|(key, value)| {
            key.to_lowercase().contains(&query) || value.to_lowercase().contains(&query)
        })
}

/// Whether `item` passes the region filter, the per-language visibility
/// toggle, the generic per-property-value visibility toggles (the
/// "Properties" panel — same idea as `hidden_languages`, but keyed by
/// property key, for values of arbitrary properties like `role` or
/// `team` rather than just the built-in `language` field), and the
/// search query — the single predicate shared by instance building,
/// mouse picking, and item labels, so "what's drawn", "what's
/// clickable", and "what's labeled" can never disagree.
pub fn item_is_visible(
    item: &Item,
    filter: RegionFilter,
    hidden_languages: &HashSet<String>,
    hidden_property_values: &HashMap<String, HashSet<String>>,
    search_query: &str,
) -> bool {
    filter.allows(item.position())
        && !hidden_languages.contains(item.language())
        && !item.properties().iter().any(|(key, value)| {
            hidden_property_values
                .get(key)
                .is_some_and(|hidden| hidden.contains(value))
        })
        && item_matches_search(item, search_query)
}

/// The color a language renders with: `overrides`' entry for it if one
/// was set (via the "Languages" panel's color picker — see
/// `State::render`'s handling of a color-override request), otherwise
/// the same deterministic hash-based [`language_color`] every other
/// unstyled language gets. The single source of truth for "what color is
/// this language" — used for both the rendered cubes and the legend/
/// inspector, so they can never show a language two different colors.
pub fn effective_language_color(language: &str, overrides: &HashMap<String, [f32; 3]>) -> [f32; 3] {
    overrides
        .get(language)
        .copied()
        .unwrap_or_else(|| language_color(language))
}

/// Builds one GPU instance per item that passes `filter`, isn't hidden
/// by language or by a property-value filter, and matches
/// `search_query`.
pub fn build_visible_instances(
    items: &[Item],
    filter: RegionFilter,
    hidden_languages: &HashSet<String>,
    hidden_property_values: &HashMap<String, HashSet<String>>,
    search_query: &str,
    custom_colors: &HashMap<String, [f32; 3]>,
) -> Vec<Instance> {
    items
        .iter()
        .filter(|item| {
            item_is_visible(
                item,
                filter,
                hidden_languages,
                hidden_property_values,
                search_query,
            )
        })
        .map(|item| Instance {
            position: item.position().as_array(),
            color: effective_language_color(item.language(), custom_colors),
        })
        .collect()
}

/// Flat color every "Item connections" line renders with — warm amber,
/// distinct from the compass' red/blue/green axes, the white/yellow/blue
/// selection wireframes, and the box-select rectangle's blue, so a
/// connection line always reads as its own kind of thing at a glance.
const CONNECTION_COLOR: [f32; 3] = [0.85, 0.65, 0.25];

/// One 2-vertex line segment per `item.links()` entry, from that item's
/// position to its target's — the "Item connections" feature (see
/// `Item::links`'s doc comment). Only drawn between two items that both
/// currently pass `filter`/`hidden_languages`/`search_query` (the same
/// predicate — see [`item_is_visible`] — that decides what's drawn,
/// pickable, and labeled elsewhere), so a connection to something
/// filtered out doesn't draw a line running off into nothing; a link
/// whose target id doesn't resolve to *any* current item (e.g. the
/// target was deleted) is silently skipped the same way.
pub fn build_connection_lines(
    items: &[Item],
    filter: RegionFilter,
    hidden_languages: &HashSet<String>,
    hidden_property_values: &HashMap<String, HashSet<String>>,
    search_query: &str,
) -> Vec<LineVertex> {
    let visible_by_id: HashMap<&ItemId, &Item> = items
        .iter()
        .filter(|item| {
            item_is_visible(
                item,
                filter,
                hidden_languages,
                hidden_property_values,
                search_query,
            )
        })
        .map(|item| (item.id(), item))
        .collect();

    let mut lines = Vec::new();
    for item in visible_by_id.values() {
        for target_id in item.links() {
            let Some(target) = visible_by_id.get(target_id) else {
                continue;
            };
            lines.push(LineVertex {
                position: item.position().as_array(),
                color: CONNECTION_COLOR,
            });
            lines.push(LineVertex {
                position: target.position().as_array(),
                color: CONNECTION_COLOR,
            });
        }
    }

    lines
}

/// A single line-list vertex: world position plus its own flat color
/// (no lighting — used for the compass rose and selection wireframes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct LineVertex {
    /// Position in world space.
    pub position: [f32; 3],
    /// Flat color, `[r, g, b]` in `[0, 1]`.
    pub color: [f32; 3],
}

impl LineVertex {
    pub(crate) fn layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<LineVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 12,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x3,
                },
            ],
        }
    }
}

fn scale_color(color: [f32; 3], factor: f32) -> [f32; 3] {
    [color[0] * factor, color[1] * factor, color[2] * factor]
}

/// A hidden stub's brightness at its near end — the origin for an arm,
/// the edge's own midpoint for a boundary edge (see [`build_compass_lines`]'s
/// doc comment on why that's the equivalent reference point for an
/// edge). Dim relative to an active line, but bright enough to read as
/// a real stub, not just a slightly-less-dark starting point.
const HIDDEN_STUB_NEAR_FADE: f32 = 0.5;

/// A hidden stub's brightness at its far (truncated) end — faded almost
/// to nothing, so the short stub itself visibly fades rather than being
/// one flat dim color for its whole (short) length.
const HIDDEN_STUB_FAR_FADE: f32 = 0.06;

/// How much of an arm's *full* length, or an edge's *half*-length out
/// from its midpoint, the stub covers — the rest isn't drawn at all.
/// Short enough to clearly read as "a stub", not "most of the line".
const HIDDEN_STUB_FRACTION: f32 = 0.18;

/// How much dimmer the negative half of an axis renders than the
/// positive half, so a direction can be told apart from its opposite by
/// color alone (independent of, and stacked with, region fading).
const NEGATIVE_DIRECTION_DIM: f32 = 0.35;

/// Line segments in world space along each axis (X = East/West, Y =
/// Up/Down, Z = North/South) plus a square ground boundary, so the map
/// reads as a literal 3D compass. `reach` is the arm length; the
/// boundary sits at `0.85 * reach`. Each arm/boundary edge shrinks to a
/// short fading stub (see `HIDDEN_STUB_FRACTION`) when every quadrant
/// it touches is hidden by `filter` — e.g. isolating the North-East
/// quadrant shrinks the West, South, and Down arms along with the
/// boundary edges that border only hidden quadrants — so the compass
/// itself shows what's focused on, not just the items.
pub fn build_compass_lines(reach: f32, filter: RegionFilter) -> Vec<LineVertex> {
    let reach = reach.max(1.0);
    let mut lines = Vec::new();

    let east_active = filter.north_east || filter.south_east;
    let west_active = filter.north_west || filter.south_west;
    let north_active = filter.north_east || filter.north_west;
    let south_active = filter.south_east || filter.south_west;

    // An active arm is a full-length 2-vertex line reaching `tip`. A
    // hidden arm is a short stub instead — from the origin out to
    // HIDDEN_STUB_FRACTION of the way to `tip`, *fading* over that short
    // span from HIDDEN_STUB_NEAR_FADE down to HIDDEN_STUB_FAR_FADE — and
    // *nothing* beyond that point. Not a full-length line that fades:
    // the rest of the arm simply isn't drawn.
    let push_arm = |lines: &mut Vec<LineVertex>,
                    tip: [f32; 3],
                    base_color: [f32; 3],
                    brightness: f32,
                    active: bool| {
        if active {
            let color = scale_color(base_color, brightness);
            lines.push(LineVertex {
                position: [0.0, 0.0, 0.0],
                color,
            });
            lines.push(LineVertex {
                position: tip,
                color,
            });
            return;
        }

        let stub_end = [
            tip[0] * HIDDEN_STUB_FRACTION,
            tip[1] * HIDDEN_STUB_FRACTION,
            tip[2] * HIDDEN_STUB_FRACTION,
        ];
        let near_color = scale_color(base_color, brightness * HIDDEN_STUB_NEAR_FADE);
        let far_color = scale_color(base_color, brightness * HIDDEN_STUB_FAR_FADE);

        lines.push(LineVertex {
            position: [0.0, 0.0, 0.0],
            color: near_color,
        });
        lines.push(LineVertex {
            position: stub_end,
            color: far_color,
        });
    };

    // East/West (X) in warm red, North/South (Z) in cool blue, Up/Down
    // (Y) in green — a standard axis-gizmo palette.
    push_arm(
        &mut lines,
        [reach, 0.0, 0.0],
        [0.95, 0.25, 0.2],
        1.0,
        east_active,
    );
    push_arm(
        &mut lines,
        [-reach, 0.0, 0.0],
        [0.95, 0.25, 0.2],
        NEGATIVE_DIRECTION_DIM,
        west_active,
    );
    push_arm(
        &mut lines,
        [0.0, 0.0, reach],
        [0.25, 0.45, 0.95],
        1.0,
        north_active,
    );
    push_arm(
        &mut lines,
        [0.0, 0.0, -reach],
        [0.25, 0.45, 0.95],
        NEGATIVE_DIRECTION_DIM,
        south_active,
    );
    push_arm(
        &mut lines,
        [0.0, reach * 0.6, 0.0],
        [0.3, 0.9, 0.35],
        1.0,
        filter.up,
    );
    push_arm(
        &mut lines,
        [0.0, -reach * 0.6, 0.0],
        [0.3, 0.9, 0.35],
        NEGATIVE_DIRECTION_DIM,
        filter.down,
    );

    // A square boundary, not a circle: the map's regions are the 4
    // rectangular quadrants the East/West and North/South arms above
    // already divide the ground into (each arm sits exactly on one
    // quadrant's dividing line — East/West along Z=0, North/South along
    // X=0), so a square perimeter matches that shape instead of fighting
    // it with an unrelated round "radar" outline.
    let half_extent = reach * 0.85;
    let boundary_color = [0.55, 0.55, 0.6];
    let north_east = [half_extent, 0.0, half_extent];
    let south_east = [half_extent, 0.0, -half_extent];
    let south_west = [-half_extent, 0.0, -half_extent];
    let north_west = [-half_extent, 0.0, half_extent];

    let lerp3 = |a: [f32; 3], b: [f32; 3], t: f32| {
        [
            a[0] + (b[0] - a[0]) * t,
            a[1] + (b[1] - a[1]) * t,
            a[2] + (b[2] - a[2]) * t,
        ]
    };

    // Each edge is really two independent halves, not one all-or-
    // nothing line: it's shared by the two quadrants that meet at its
    // two corners (e.g. the East edge runs between the North-East and
    // South-East corners, one half bordering each), and each half
    // should reflect *its own* corner's quadrant — isolating just
    // North-East should fade the SE-half of the East edge and the
    // NW-half of the North edge, even though NE itself, and so the rest
    // of both those edges, stays fully visible. Same short-and-fading
    // stub treatment as a hidden arm applied to a hidden half: it
    // shrinks from the edge's midpoint (the "near" reference point,
    // same role the origin plays for an arm) toward the corner, fading
    // out, with the corner itself left undrawn.
    let push_half_edge =
        |lines: &mut Vec<LineVertex>, mid: [f32; 3], corner: [f32; 3], active: bool| {
            if active {
                lines.push(LineVertex {
                    position: mid,
                    color: boundary_color,
                });
                lines.push(LineVertex {
                    position: corner,
                    color: boundary_color,
                });
                return;
            }

            let stub_end = lerp3(mid, corner, HIDDEN_STUB_FRACTION);
            let near_color = scale_color(boundary_color, HIDDEN_STUB_NEAR_FADE);
            let far_color = scale_color(boundary_color, HIDDEN_STUB_FAR_FADE);
            lines.push(LineVertex {
                position: mid,
                color: near_color,
            });
            lines.push(LineVertex {
                position: stub_end,
                color: far_color,
            });
        };

    let push_edge =
        |lines: &mut Vec<LineVertex>, a: [f32; 3], b: [f32; 3], a_active: bool, b_active: bool| {
            let mid = lerp3(a, b, 0.5);
            push_half_edge(lines, mid, a, a_active);
            push_half_edge(lines, mid, b, b_active);
        };
    push_edge(
        &mut lines,
        north_east,
        south_east,
        filter.north_east,
        filter.south_east,
    );
    push_edge(
        &mut lines,
        south_east,
        south_west,
        filter.south_east,
        filter.south_west,
    );
    push_edge(
        &mut lines,
        south_west,
        north_west,
        filter.south_west,
        filter.north_west,
    );
    push_edge(
        &mut lines,
        north_west,
        north_east,
        filter.north_west,
        filter.north_east,
    );

    lines
}

/// Which arm of [`build_compass_lines`] a label sits at. Carries no
/// text of its own — the actual display string is a caller-editable
/// [`crate::model::AxisLabels`] field, looked up by direction, since
/// axis names are runtime-editable rather than fixed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompassDirection {
    East,
    West,
    North,
    South,
    Up,
    Down,
}

/// World-space points to label at — the tip of each [`build_compass_lines`] arm.
pub fn compass_label_points(reach: f32) -> [(CompassDirection, [f32; 3]); 6] {
    let reach = reach.max(1.0);
    [
        (CompassDirection::East, [reach, 0.0, 0.0]),
        (CompassDirection::West, [-reach, 0.0, 0.0]),
        (CompassDirection::North, [0.0, 0.0, reach]),
        (CompassDirection::South, [0.0, 0.0, -reach]),
        (CompassDirection::Up, [0.0, reach * 0.6, 0.0]),
        (CompassDirection::Down, [0.0, -reach * 0.6, 0.0]),
    ]
}

/// A wireframe cube (12 edges, 24 vertices) centered on `center`, for
/// highlighting a selected/compared item.
pub fn cube_wireframe(center: [f32; 3], half_extent: f32, color: [f32; 3]) -> Vec<LineVertex> {
    let corners: [[f32; 3]; 8] = CUBE_VERTICES.map(|v| {
        [
            center[0] + v.position[0] * 2.0 * half_extent,
            center[1] + v.position[1] * 2.0 * half_extent,
            center[2] + v.position[2] * 2.0 * half_extent,
        ]
    });

    const EDGES: [(usize, usize); 12] = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0), // front face
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4), // back face
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7), // connecting edges
    ];

    EDGES
        .iter()
        .flat_map(|&(a, b)| {
            [
                LineVertex {
                    position: corners[a],
                    color,
                },
                LineVertex {
                    position: corners[b],
                    color,
                },
            ]
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Item, Position};

    #[test]
    fn visible_instances_exclude_filtered_out_regions() {
        let items = vec![
            Item::new("a", "A", "Rust", Position::new(1.0, 1.0, 1.0)),
            Item::new("b", "B", "Go", Position::new(-1.0, 1.0, 1.0)),
        ];
        let filter = RegionFilter {
            north_east: false,
            ..RegionFilter::default()
        };

        let instances = build_visible_instances(
            &items,
            filter,
            &HashSet::new(),
            &HashMap::new(),
            "",
            &HashMap::new(),
        );

        assert_eq!(instances.len(), 1);
    }

    #[test]
    fn visible_instances_exclude_hidden_languages() {
        let items = vec![
            Item::new("a", "A", "Rust", Position::new(1.0, 1.0, 1.0)),
            Item::new("b", "B", "Go", Position::new(1.0, 1.0, 1.0)),
        ];
        let mut hidden = HashSet::new();
        hidden.insert("Go".to_owned());

        let instances = build_visible_instances(
            &items,
            RegionFilter::default(),
            &hidden,
            &HashMap::new(),
            "",
            &HashMap::new(),
        );

        assert_eq!(instances.len(), 1);
        assert_eq!(instances[0].color, language_color("Rust"));
    }

    #[test]
    fn visible_instances_exclude_items_hidden_by_a_property_value_filter() {
        let items = vec![
            Item::new("a", "A", "Rust", Position::new(1.0, 1.0, 1.0))
                .with_property("role", "backend"),
            Item::new("b", "B", "Go", Position::new(1.0, 1.0, 1.0))
                .with_property("role", "frontend"),
        ];
        let mut hidden_property_values = HashMap::new();
        hidden_property_values.insert("role".to_owned(), {
            let mut hidden = HashSet::new();
            hidden.insert("frontend".to_owned());
            hidden
        });

        let instances = build_visible_instances(
            &items,
            RegionFilter::default(),
            &HashSet::new(),
            &hidden_property_values,
            "",
            &HashMap::new(),
        );

        assert_eq!(instances.len(), 1);
        assert_eq!(instances[0].color, language_color("Rust"));
    }

    #[test]
    fn visible_instances_exclude_items_that_dont_match_the_search_query() {
        let items = vec![
            Item::new("a", "net_scanner", "Rust", Position::new(1.0, 1.0, 1.0)),
            Item::new("b", "ingest_api", "Python", Position::new(1.0, 1.0, 1.0)),
        ];

        let instances = build_visible_instances(
            &items,
            RegionFilter::default(),
            &HashSet::new(),
            &HashMap::new(),
            "scan",
            &HashMap::new(),
        );

        assert_eq!(instances.len(), 1);
    }

    #[test]
    fn visible_instances_use_a_custom_color_override_when_set() {
        let items = vec![Item::new("a", "A", "Rust", Position::new(1.0, 1.0, 1.0))];
        let mut overrides = HashMap::new();
        overrides.insert("Rust".to_owned(), [1.0, 0.0, 0.0]);

        let instances = build_visible_instances(
            &items,
            RegionFilter::default(),
            &HashSet::new(),
            &HashMap::new(),
            "",
            &overrides,
        );

        assert_eq!(instances[0].color, [1.0, 0.0, 0.0]);
    }

    #[test]
    fn effective_language_color_falls_back_to_the_deterministic_default() {
        assert_eq!(
            effective_language_color("Rust", &HashMap::new()),
            language_color("Rust")
        );
    }

    #[test]
    fn effective_language_color_prefers_an_override() {
        let mut overrides = HashMap::new();
        overrides.insert("Rust".to_owned(), [0.1, 0.2, 0.3]);
        assert_eq!(
            effective_language_color("Rust", &overrides),
            [0.1, 0.2, 0.3]
        );
    }

    #[test]
    fn build_connection_lines_draws_a_segment_between_a_linked_pair() {
        let mut a = Item::new("a", "A", "Rust", Position::new(0.0, 0.0, 0.0));
        a.links_mut().push(crate::model::ItemId::from("b"));
        let b = Item::new("b", "B", "Go", Position::new(3.0, 0.0, 0.0));
        let items = vec![a, b];

        let lines = build_connection_lines(
            &items,
            RegionFilter::default(),
            &HashSet::new(),
            &HashMap::new(),
            "",
        );

        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0].position, [0.0, 0.0, 0.0]);
        assert_eq!(lines[1].position, [3.0, 0.0, 0.0]);
    }

    #[test]
    fn build_connection_lines_skips_a_link_to_a_deleted_item() {
        let mut a = Item::new("a", "A", "Rust", Position::new(0.0, 0.0, 0.0));
        a.links_mut().push(crate::model::ItemId::from("missing"));
        let items = vec![a];

        let lines = build_connection_lines(
            &items,
            RegionFilter::default(),
            &HashSet::new(),
            &HashMap::new(),
            "",
        );

        assert!(lines.is_empty());
    }

    #[test]
    fn build_connection_lines_skips_a_link_to_a_filtered_out_item() {
        let mut a = Item::new("a", "A", "Rust", Position::new(0.0, 0.0, 0.0));
        a.links_mut().push(crate::model::ItemId::from("b"));
        let b = Item::new("b", "B", "Go", Position::new(3.0, 0.0, 0.0));
        let items = vec![a, b];

        let mut hidden = HashSet::new();
        hidden.insert("Go".to_owned());
        let lines = build_connection_lines(
            &items,
            RegionFilter::default(),
            &hidden,
            &HashMap::new(),
            "",
        );

        assert!(lines.is_empty());
    }

    #[test]
    fn item_matches_search_is_case_insensitive_and_checks_name_language_and_properties() {
        let item = Item::new("a", "net_scanner", "Rust", Position::new(0.0, 0.0, 0.0))
            .with_property("role", "network discovery");

        assert!(item_matches_search(&item, ""));
        assert!(item_matches_search(&item, "SCANNER"));
        assert!(item_matches_search(&item, "rust"));
        assert!(item_matches_search(&item, "discovery"));
        assert!(item_matches_search(&item, "role"));
        assert!(!item_matches_search(&item, "python"));
    }

    #[test]
    fn compass_lines_include_both_axis_directions_and_the_square_boundary() {
        let lines = build_compass_lines(10.0, RegionFilter::default());
        // 3 axes * 4 vertices (2 endpoints each direction) + a 4-edge
        // square boundary, each edge split into 2 independently-active
        // halves (midpoint to corner), 2 vertices per half.
        assert_eq!(lines.len(), 3 * 4 + 4 * 2 * 2);
        assert!(lines.iter().any(|v| v.position[0] > 9.0));
        assert!(lines.iter().any(|v| v.position[0] < -9.0));
    }

    #[test]
    fn compass_boundary_has_four_straight_edges_not_a_circle() {
        let lines = build_compass_lines(10.0, RegionFilter::default());
        // Every real square corner (both x and z simultaneously at
        // ±half_extent — a circle's points vary smoothly and
        // essentially never hit both axis extents at once) should still
        // be present; each is referenced by its two adjacent edges'
        // halves, so 4 corners * 2 references = 8.
        let half_extent = 10.0 * 0.85;
        let corners: Vec<_> = lines
            .iter()
            .filter(|v| {
                (v.position[0].abs() - half_extent).abs() < 1e-4
                    && (v.position[2].abs() - half_extent).abs() < 1e-4
            })
            .collect();
        assert_eq!(corners.len(), 8);
        for vertex in corners {
            assert_eq!(vertex.position[1], 0.0);
        }
    }

    #[test]
    fn compass_reach_is_never_degenerate() {
        let lines = build_compass_lines(0.0, RegionFilter::default());
        assert!(lines.iter().any(|v| v.position[0].abs() >= 1.0 - 1e-4));
    }

    #[test]
    fn compass_hidden_arm_is_a_short_fading_stub_not_a_full_length_line() {
        let filter = RegionFilter {
            north_east: true,
            north_west: false,
            south_east: false,
            south_west: false,
            ..RegionFilter::default()
        };
        let lines = build_compass_lines(10.0, filter);

        // `build_compass_lines` pushes East (active, 2 vertices) then
        // West (hidden, also 2 vertices) — indices 2 and 3 are exactly
        // West's stub, unambiguously (its origin point can't be told
        // apart from East's by position alone, since both arms start at
        // the true origin).
        let west_arm_vertices = &lines[2..4];
        assert!(
            west_arm_vertices[0].color[0] > west_arm_vertices[1].color[0] * 2.0,
            "the stub should fade from its near end to its far end, not hold one flat color"
        );

        let stub_reach = 10.0 * HIDDEN_STUB_FRACTION;
        for vertex in west_arm_vertices {
            assert!(
                vertex.position[0].abs() <= stub_reach + 1e-3,
                "{:?} extends past the stub — the hidden arm should stop there, not run its full length",
                vertex.position
            );
        }

        // The East arm still has an active quadrant (NE) — untouched,
        // still reaching the actual tip at full brightness.
        let east_tip = lines
            .iter()
            .find(|v| v.position[0] > 9.0)
            .expect("East arm should still reach its full tip");
        assert!((east_tip.color[0] - 0.95).abs() < 1e-3);
    }

    #[test]
    fn compass_hidden_edge_is_two_short_fading_stubs_meeting_at_its_midpoint() {
        let filter = RegionFilter {
            north_east: true,
            north_west: false,
            south_east: false,
            south_west: false,
            ..RegionFilter::default()
        };
        let lines = build_compass_lines(10.0, filter);

        let half_extent = 10.0 * 0.85;
        // The West edge's two halves (bordering NW and SW, both hidden
        // in this filter) run from South-West and North-West to a
        // shared midpoint at x = -half_extent, z = 0.
        let midpoint_vertices: Vec<_> = lines
            .iter()
            .filter(|v| v.position[0] == -half_extent && v.position[2] == 0.0)
            .collect();
        assert_eq!(
            midpoint_vertices.len(),
            2,
            "two stubs should meet at the edge's midpoint, one per corner"
        );

        // Specifically near `stub_reach`, not just "any nonzero z" — a
        // corner vertex at the same x would otherwise be mistaken for a
        // stub end (not relevant for this particular filter, where
        // every edge touching x = -half_extent is fully hidden, but
        // kept as a precise check rather than a coincidentally-passing
        // loose one).
        let stub_reach = half_extent * HIDDEN_STUB_FRACTION;
        let far_vertices: Vec<_> = lines
            .iter()
            .filter(|v| {
                v.position[0] == -half_extent && (v.position[2].abs() - stub_reach).abs() < 1e-3
            })
            .collect();
        assert_eq!(far_vertices.len(), 2, "exactly one truncated end per stub");

        // Each stub fades from the (brighter) midpoint to its (dimmer)
        // truncated end.
        assert!(midpoint_vertices[0].color[0] > far_vertices[0].color[0] * 2.0);
    }

    #[test]
    fn compass_edge_halves_fade_independently_per_adjacent_quadrant() {
        // Isolating just North-East: East and North edges each have one
        // half bordering NE (still visible) and one half bordering a
        // hidden quadrant (SE, NW respectively). Each half must reflect
        // *its own* quadrant — not the edge as a whole reflecting
        // "at least one adjacent quadrant is visible", which would
        // incorrectly draw both edges' hidden-quadrant halves at full
        // brightness too.
        let filter = RegionFilter {
            north_east: true,
            north_west: false,
            south_east: false,
            south_west: false,
            ..RegionFilter::default()
        };
        let lines = build_compass_lines(10.0, filter);

        let half_extent = 10.0 * 0.85;

        // Both edges' NE-halves border the visible NE quadrant — they
        // should still reach the real North-East corner at full
        // brightness.
        let north_east_corner = lines
            .iter()
            .find(|v| v.position[0] == half_extent && v.position[2] == half_extent)
            .expect("the NE corner should still be drawn, at full brightness, from both edges' NE-halves");
        assert!(
            (north_east_corner.color[0] - 0.55).abs() < 1e-3,
            "expected full boundary brightness, got {:?}",
            north_east_corner.color
        );

        // The East edge's SE-half borders the hidden SE quadrant — it
        // must NOT reach the actual South-East corner.
        let reaches_south_east_corner = lines
            .iter()
            .any(|v| v.position[0] == half_extent && v.position[2] == -half_extent);
        assert!(
            !reaches_south_east_corner,
            "East edge's SE-half borders a hidden quadrant and shouldn't reach the real SE corner"
        );

        // The North edge's NW-half borders the hidden NW quadrant — it
        // must NOT reach the actual North-West corner either.
        let reaches_north_west_corner = lines
            .iter()
            .any(|v| v.position[0] == -half_extent && v.position[2] == half_extent);
        assert!(
            !reaches_north_west_corner,
            "North edge's NW-half borders a hidden quadrant and shouldn't reach the real NW corner"
        );
    }

    #[test]
    fn cube_wireframe_produces_twelve_edges() {
        let lines = cube_wireframe([1.0, 2.0, 3.0], 0.5, [1.0, 1.0, 1.0]);
        assert_eq!(lines.len(), 24);
    }
}
