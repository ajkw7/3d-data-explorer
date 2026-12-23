//! Canvases drawn over the 3D scene: item name labels, compass direction
//! pills and the box-select rectangle (one canvas, so hundreds of labels
//! share a single layer), plus the top-down minimap.

use std::cell::RefCell;
use std::collections::HashMap;

use glam::{Vec2, Vec3};
use iced::advanced::graphics::text::Paragraph;
use iced::advanced::text::Paragraph as _;
use iced::alignment;
use iced::mouse::{self, Cursor};
use iced::widget::canvas::{self, Frame, Geometry, Path, Stroke};
use iced::widget::{Canvas, canvas as make_canvas};
use iced::{Color, Element, Font, Pixels, Point, Rectangle, Renderer, Size, Theme, Vector};

use crate::model::{Item, ItemId, tag_color};

use super::geometry::{CompassDirection, compass_label_points};
use super::message::UiMessage;
use super::state::State;
use super::ui::to_color;

/// Side length of the minimap canvas, in logical pixels.
pub(super) const MINIMAP_SIZE: f32 = 160.0;

/// A dot within this many pixels of the pointer counts as clicked —
/// generous relative to the dot's own radius so a slightly imprecise
/// click still lands.
const MINIMAP_CLICK_RADIUS: f32 = 6.0;

/// Sanity cap on how many name labels get drawn in one frame.
const MAX_ITEM_LABELS: usize = 500;

#[cfg(not(target_arch = "wasm32"))]
const LABEL_FONT: Font = Font::DEFAULT;
/// Named, because browsers have no font behind the generic families and would draw nothing.
#[cfg(target_arch = "wasm32")]
const LABEL_FONT: Font = Font::with_name("Fira Sans");

const LABEL_TEXT_SIZE: f32 = 11.5;
const COMPASS_TEXT_SIZE: f32 = 13.0;

fn rgba(r: u8, g: u8, b: u8, a: u8) -> Color {
    Color::from_rgba8(r, g, b, f32::from(a) / 255.0)
}

fn gray(v: u8) -> Color {
    Color::from_rgb8(v, v, v)
}

thread_local! {
    static TEXT_WIDTHS: RefCell<HashMap<(String, u32), f32>> = RefCell::new(HashMap::new());
}

/// The rendered width of `content` at `size`, cached — labels are laid
/// out every frame, but their texts rarely change.
fn text_width(content: &str, size: f32) -> f32 {
    let key = (content.to_owned(), size.to_bits());
    if let Some(width) = TEXT_WIDTHS.with(|cache| cache.borrow().get(&key).copied()) {
        return width;
    }
    let paragraph = Paragraph::with_text(iced::advanced::Text {
        content,
        bounds: Size::INFINITE,
        size: Pixels(size),
        line_height: iced::widget::text::LineHeight::default(),
        font: LABEL_FONT,
        align_x: iced::widget::text::Alignment::Left,
        align_y: alignment::Vertical::Top,
        shaping: iced::widget::text::Shaping::Advanced,
        wrapping: iced::widget::text::Wrapping::None,
    });
    let width = paragraph.min_bounds().width;
    TEXT_WIDTHS.with(|cache| {
        let mut cache = cache.borrow_mut();
        if cache.len() > 4096 {
            cache.clear();
        }
        cache.insert(key, width);
    });
    width
}

fn label_text(content: String, position: Point, size: f32, color: Color) -> canvas::Text {
    canvas::Text {
        content,
        position,
        color,
        size: Pixels(size),
        align_x: iced::widget::text::Alignment::Left,
        align_y: alignment::Vertical::Center,
        shaping: iced::widget::text::Shaping::Advanced,
        font: LABEL_FONT,
        ..canvas::Text::default()
    }
}

/// The 3D scene's overlay: everything drawn in screen space on top of it.
pub(super) fn scene_overlay<'a, Message: 'a>(state: &'a State) -> Element<'a, Message> {
    make_canvas(SceneOverlay { state })
        .width(iced::Length::Fill)
        .height(iced::Length::Fill)
        .into()
}

struct SceneOverlay<'a> {
    state: &'a State,
}

impl<Message> canvas::Program<Message> for SceneOverlay<'_> {
    type State = ();

    fn draw(
        &self,
        _state: &(),
        renderer: &Renderer,
        _theme: &Theme,
        bounds: Rectangle,
        _cursor: Cursor,
    ) -> Vec<Geometry> {
        let mut frame = Frame::new(renderer, bounds.size());
        let state = self.state;
        let viewport = (bounds.width, bounds.height);
        if state.show_compass {
            draw_compass_labels(&mut frame, state, viewport);
        }
        draw_item_labels(&mut frame, state, viewport);
        if let Some((start, end)) = state.box_select_drag {
            let top_left = Point::new(start.0.min(end.0), start.1.min(end.1));
            let size = Size::new((start.0 - end.0).abs(), (start.1 - end.1).abs());
            let rect = Path::rectangle(top_left, size);
            frame.fill(&rect, rgba(60, 140, 255, 40));
            frame.stroke(
                &rect,
                Stroke::default()
                    .with_width(1.0)
                    .with_color(Color::from_rgb8(80, 160, 255)),
            );
        }
        vec![frame.into_geometry()]
    }
}

/// Projects `world` into the overlay, or `None` when it's behind the
/// camera or off screen.
fn project(state: &State, world: Vec3, viewport: (f32, f32)) -> Option<Point> {
    let (x, y) = state.camera.project_to_screen(world, viewport)?;
    (x >= 0.0 && y >= 0.0 && x <= viewport.0 && y <= viewport.1).then(|| Point::new(x, y))
}

/// The compass rose's 6 direction names, as pills at the arms' tips —
/// dimmed when that direction's region is filtered out.
fn draw_compass_labels(frame: &mut Frame, state: &State, viewport: (f32, f32)) {
    let filter = state.filter;
    let labels = &state.axis_labels;
    let dark = state.dark_mode;
    let east_active = filter.north_east || filter.south_east;
    let west_active = filter.north_west || filter.south_west;
    let north_active = filter.north_east || filter.north_west;
    let south_active = filter.south_east || filter.south_west;

    for (direction, world) in compass_label_points(state.compass_reach) {
        let Some(center) = project(state, Vec3::from(world), viewport) else {
            continue;
        };
        let (label, dot_rgb, active) = match direction {
            CompassDirection::East => (labels.east.as_str(), [0.95, 0.25, 0.2], east_active),
            CompassDirection::West => (labels.west.as_str(), [0.65, 0.2, 0.18], west_active),
            CompassDirection::North => (labels.north.as_str(), [0.25, 0.45, 0.95], north_active),
            CompassDirection::South => (labels.south.as_str(), [0.2, 0.35, 0.72], south_active),
            CompassDirection::Up => (labels.up.as_str(), [0.3, 0.85, 0.35], filter.up),
            CompassDirection::Down => (labels.down.as_str(), [0.2, 0.6, 0.25], filter.down),
        };

        let alpha = if active { 225 } else { 110 };
        let text_alpha = if active { 245 } else { 130 };
        let (text_color, bg, border) = if dark {
            (
                rgba(238, 240, 244, text_alpha),
                rgba(18, 20, 25, alpha),
                rgba(64, 70, 84, alpha),
            )
        } else {
            (
                rgba(24, 28, 34, text_alpha),
                rgba(246, 247, 250, alpha),
                rgba(190, 196, 206, alpha),
            )
        };

        let dot_space = 11.0;
        let padding = Vector::new(7.0, 3.0);
        let size = Size::new(
            text_width(label, COMPASS_TEXT_SIZE) + dot_space + padding.x * 2.0,
            COMPASS_TEXT_SIZE * 1.3 + padding.y * 2.0,
        );
        let top_left = Point::new(center.x - size.width / 2.0, center.y - size.height / 2.0);
        let pill = Path::rounded_rectangle(top_left, size, 4.0.into());
        frame.fill(&pill, bg);
        frame.stroke(&pill, Stroke::default().with_width(1.0).with_color(border));
        let dot = to_color(dot_rgb).scale_alpha(if active { 1.0 } else { 0.47 });
        frame.fill(
            &Path::circle(Point::new(top_left.x + padding.x + 3.0, center.y), 3.0),
            dot,
        );
        frame.fill_text(label_text(
            label.to_owned(),
            Point::new(top_left.x + padding.x + dot_space, center.y),
            COMPASS_TEXT_SIZE,
            text_color,
        ));
    }
}

/// A small name pill above every visible item (or only the hovered one,
/// with its tag, when "Show item name labels" is off), with a stem down
/// to the cube.
fn draw_item_labels(frame: &mut Frame, state: &State, viewport: (f32, f32)) {
    let show = state.show_item_labels;
    let hovered_id = state.hovered_id.as_ref();
    if !show && hovered_id.is_none() {
        return;
    }
    let selected_id = state.selected_id.as_ref();
    let compare_id = state.compare_id.as_ref();
    let dark = state.dark_mode;
    let camera_position = state.camera.position();

    let priority = |id: &ItemId| -> u8 {
        if hovered_id == Some(id) {
            3
        } else if selected_id == Some(id) {
            2
        } else if compare_id == Some(id) {
            1
        } else {
            0
        }
    };

    let mut visible: Vec<&Item> = state
        .items
        .iter()
        .filter(|item| state.is_visible(item) && (show || hovered_id == Some(item.id())))
        .collect();
    // Keep the most important labels when over the cap, then paint
    // back-to-front with the active ones last so they land on top.
    if visible.len() > MAX_ITEM_LABELS {
        visible.sort_by_key(|item| std::cmp::Reverse(priority(item.id())));
        visible.truncate(MAX_ITEM_LABELS);
    }
    visible.sort_by(|a, b| {
        priority(a.id()).cmp(&priority(b.id())).then_with(|| {
            let da = (Vec3::from(a.position().as_array()) - camera_position).length_squared();
            let db = (Vec3::from(b.position().as_array()) - camera_position).length_squared();
            db.total_cmp(&da)
        })
    });

    let size_by = state
        .size_by_property
        .as_deref()
        .zip(state.derived.size_by_scales.as_ref());
    let (text_color, bg_color, idle_border, stem_color) = if dark {
        (
            Color::from_rgb8(240, 242, 246),
            rgba(20, 22, 27, 232),
            gray(78),
            gray(130),
        )
    } else {
        (
            Color::from_rgb8(24, 28, 34),
            rgba(248, 249, 251, 238),
            gray(190),
            gray(155),
        )
    };

    for item in visible {
        let item_scale = size_by
            .and_then(|(key, scales)| item.properties().get(key).and_then(|v| scales.get(v)))
            .copied()
            .unwrap_or(1.0);
        let cube_center = Vec3::from(item.position().as_array());
        let mut anchor = cube_center;
        anchor.y += 0.5 * state.cube_scale * item_scale + 0.35;
        let Some(bubble_center) = project(state, anchor, viewport) else {
            continue;
        };

        let is_selected = selected_id == Some(item.id());
        let is_compare = compare_id == Some(item.id());
        let is_hovered = hovered_id == Some(item.id());
        let content = if !show && is_hovered {
            format!("{} · {}", item.name(), item.tag())
        } else {
            item.name().to_owned()
        };
        let border_color = if is_selected {
            if dark {
                gray(230)
            } else {
                Color::from_rgb8(30, 34, 42)
            }
        } else if is_compare {
            Color::from_rgb8(235, 185, 50)
        } else if is_hovered {
            Color::from_rgb8(120, 170, 230)
        } else {
            idle_border
        };

        let dot_space = 10.0;
        let padding = Vector::new(6.0, 2.5);
        let size = Size::new(
            text_width(&content, LABEL_TEXT_SIZE) + dot_space + padding.x * 2.0,
            LABEL_TEXT_SIZE * 1.3 + padding.y * 2.0,
        );
        let top_left = Point::new(
            bubble_center.x - size.width / 2.0,
            bubble_center.y - size.height / 2.0,
        );

        if let Some(cube_point) = project(state, cube_center, viewport) {
            frame.stroke(
                &Path::line(
                    Point::new(bubble_center.x, top_left.y + size.height),
                    cube_point,
                ),
                Stroke::default().with_width(1.0).with_color(stem_color),
            );
        }

        let bubble = Path::rounded_rectangle(top_left, size, 4.0.into());
        frame.fill(&bubble, bg_color);
        frame.stroke(
            &bubble,
            Stroke::default().with_width(1.0).with_color(border_color),
        );
        let item_rgb = state
            .derived
            .item_colors
            .get(item.id())
            .copied()
            .unwrap_or_else(|| tag_color(item.tag()));
        frame.fill(
            &Path::circle(
                Point::new(top_left.x + padding.x + 2.5, bubble_center.y),
                3.0,
            ),
            to_color(item_rgb),
        );
        frame.fill_text(label_text(
            content,
            Point::new(top_left.x + padding.x + dot_space, bubble_center.y),
            LABEL_TEXT_SIZE,
            text_color,
        ));
    }
}

/// The top-down (X/Z) minimap: every visible item as a dot in its color,
/// the camera's position and facing, and a crosshair through the origin.
/// World positions are scaled by the compass reach and clamped to the
/// edge, so far-off items pin to the border instead of vanishing.
/// Clicking a dot selects that item.
pub(super) fn minimap(state: &State) -> Element<'_, UiMessage> {
    Canvas::new(Minimap { state })
        .width(MINIMAP_SIZE)
        .height(MINIMAP_SIZE)
        .into()
}

struct Minimap<'a> {
    state: &'a State,
}

impl Minimap<'_> {
    fn to_canvas(&self, size: Size, x: f32, z: f32) -> Point {
        let reach = self.state.compass_reach.max(1.0);
        let u = ((x / reach) * 0.5 + 0.5).clamp(0.0, 1.0);
        let v = (1.0 - ((z / reach) * 0.5 + 0.5)).clamp(0.0, 1.0);
        Point::new(u * size.width, v * size.height)
    }

    fn nearest(&self, size: Size, pointer: Point) -> Option<&Item> {
        let mut nearest: Option<(f32, &Item)> = None;
        for item in self
            .state
            .items
            .iter()
            .filter(|item| self.state.is_visible(item))
        {
            let position = item.position();
            let distance = pointer.distance(self.to_canvas(size, position.x, position.z));
            if distance <= MINIMAP_CLICK_RADIUS && nearest.is_none_or(|(best, _)| distance < best) {
                nearest = Some((distance, item));
            }
        }
        nearest.map(|(_, item)| item)
    }
}

impl canvas::Program<UiMessage> for Minimap<'_> {
    type State = ();

    fn update(
        &self,
        _state: &mut (),
        event: &canvas::Event,
        bounds: Rectangle,
        cursor: Cursor,
    ) -> Option<canvas::Action<UiMessage>> {
        if let canvas::Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left)) = event {
            let pointer = cursor.position_in(bounds)?;
            return Some(match self.nearest(bounds.size(), pointer) {
                Some(item) => canvas::Action::publish(UiMessage::MinimapClicked(item.id().clone()))
                    .and_capture(),
                None => canvas::Action::capture(),
            });
        }
        if let canvas::Event::Mouse(mouse::Event::CursorMoved { .. }) = event
            && cursor.is_over(bounds)
        {
            // Redraw so the hover tooltip follows the pointer.
            return Some(canvas::Action::request_redraw());
        }
        None
    }

    fn draw(
        &self,
        _state: &(),
        renderer: &Renderer,
        _theme: &Theme,
        bounds: Rectangle,
        cursor: Cursor,
    ) -> Vec<Geometry> {
        let state = self.state;
        let dark = state.dark_mode;
        let size = bounds.size();
        let mut frame = Frame::new(renderer, size);

        let (bg, border, crosshair, edge_text) = if dark {
            (Color::from_rgb8(16, 18, 22), gray(72), gray(44), gray(105))
        } else {
            (
                Color::from_rgb8(235, 237, 242),
                gray(180),
                gray(200),
                gray(120),
            )
        };
        let canvas_rect = Path::rounded_rectangle(Point::ORIGIN, size, 4.0.into());
        frame.fill(&canvas_rect, bg);
        frame.stroke(
            &canvas_rect,
            Stroke::default().with_width(1.0).with_color(border),
        );

        let center = Point::new(size.width / 2.0, size.height / 2.0);
        let thin = Stroke::default().with_width(1.0).with_color(crosshair);
        frame.stroke(
            &Path::line(Point::new(0.0, center.y), Point::new(size.width, center.y)),
            thin,
        );
        frame.stroke(
            &Path::line(Point::new(center.x, 0.0), Point::new(center.x, size.height)),
            thin,
        );
        for (letter, position) in [
            ("N", Point::new(center.x, 7.0)),
            ("S", Point::new(center.x, size.height - 7.0)),
            ("E", Point::new(size.width - 7.0, center.y)),
            ("W", Point::new(7.0, center.y)),
        ] {
            frame.fill_text(canvas::Text {
                content: letter.to_owned(),
                position,
                color: edge_text,
                size: Pixels(9.5),
                align_x: iced::widget::text::Alignment::Center,
                align_y: alignment::Vertical::Center,
                font: LABEL_FONT,
                ..canvas::Text::default()
            });
        }

        const DOT_RADIUS: f32 = 2.5;
        for item in state.items.iter().filter(|item| state.is_visible(item)) {
            let position = item.position();
            let point = self.to_canvas(size, position.x, position.z);
            let id = Some(item.id());
            let ring = if state.selected_id.as_ref() == id {
                Some((
                    DOT_RADIUS + 2.5,
                    1.5,
                    if dark {
                        Color::WHITE
                    } else {
                        Color::from_rgb8(24, 28, 34)
                    },
                ))
            } else if state.compare_id.as_ref() == id {
                Some((DOT_RADIUS + 2.5, 1.5, Color::from_rgb8(235, 185, 50)))
            } else if state.multi_selected.contains(item.id()) {
                Some((DOT_RADIUS + 2.0, 1.2, Color::from_rgb8(75, 160, 240)))
            } else if state.hovered_id.as_ref() == id {
                Some((DOT_RADIUS + 2.0, 1.2, gray(170)))
            } else {
                None
            };
            if let Some((radius, width, color)) = ring {
                frame.stroke(
                    &Path::circle(point, radius),
                    Stroke::default().with_width(width).with_color(color),
                );
            }
            let color = state
                .derived
                .item_colors
                .get(item.id())
                .copied()
                .unwrap_or_else(|| tag_color(item.tag()));
            frame.fill(&Path::circle(point, DOT_RADIUS), to_color(color));
        }

        let camera_position = state.camera.position();
        let camera_point = self.to_canvas(size, camera_position.x, camera_position.z);
        let target = state.camera.target();
        let facing = Vec2::new(target.x - camera_position.x, target.z - camera_position.z)
            .normalize_or_zero();
        let camera_color = if dark {
            Color::from_rgb8(245, 205, 105)
        } else {
            Color::from_rgb8(195, 115, 20)
        };
        if facing != Vec2::ZERO {
            let tip = Point::new(
                camera_point.x + facing.x * 10.0,
                camera_point.y - facing.y * 10.0,
            );
            frame.stroke(
                &Path::line(camera_point, tip),
                Stroke::default().with_width(1.5).with_color(camera_color),
            );
        }
        frame.fill(&Path::circle(camera_point, 3.0), camera_color);

        if let Some(pointer) = cursor.position_in(bounds)
            && let Some(item) = self.nearest(size, pointer)
        {
            let content = format!("{} ({})", item.name(), item.tag());
            let width = text_width(&content, 11.0) + 10.0;
            let height = 18.0;
            let x = (pointer.x + 10.0).min(size.width - width).max(0.0);
            let y = (pointer.y - height - 4.0).max(0.0);
            let tip =
                Path::rounded_rectangle(Point::new(x, y), Size::new(width, height), 3.0.into());
            let (tip_bg, tip_text) = if dark {
                (rgba(30, 33, 40, 240), Color::from_rgb8(232, 236, 242))
            } else {
                (rgba(255, 255, 255, 245), Color::from_rgb8(24, 28, 34))
            };
            frame.fill(&tip, tip_bg);
            frame.stroke(&tip, Stroke::default().with_width(1.0).with_color(border));
            frame.fill_text(label_text(
                content,
                Point::new(x + 5.0, y + height / 2.0),
                11.0,
                tip_text,
            ));
        }

        vec![frame.into_geometry()]
    }

    fn mouse_interaction(
        &self,
        _state: &(),
        bounds: Rectangle,
        cursor: Cursor,
    ) -> mouse::Interaction {
        match cursor.position_in(bounds) {
            Some(pointer) if self.nearest(bounds.size(), pointer).is_some() => {
                mouse::Interaction::Pointer
            }
            _ => mouse::Interaction::default(),
        }
    }
}
