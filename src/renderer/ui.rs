//! The `iced` panels: Search, Regions, Axis Labels, Inspector and
//! Bookmarks down the left; Items, Properties, Stats and Settings down the
//! right; the Minimap at the bottom and Help on demand at the top. Every
//! panel is collapsible from its "▾"/"▸" header. (Not "▼"/"▶": "▶" has an
//! emoji presentation, which some system fonts render as a colored glyph.)
//!
//! Views only read [`State`] (and the [`UiState`] that's purely about
//! presentation) and emit [`UiMessage`]s; `app.rs` applies them.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use iced::widget::{
    Column, Row, Space, button, checkbox, column, container, opaque, pick_list, row, rule,
    scrollable, slider, space, stack, text, text_editor, text_input, tooltip,
};
use iced::{Alignment, Background, Border, Color, Element, Font, Length, Shadow, Theme, Vector};
use iced::{font, theme};

use crate::model::{Item, ItemId, Position, RegionFilter, tag_color};

use super::geometry::{apply_contrast, gradient_color};
use super::message::{
    Axis, ColorTarget, KeyChoice, NumField, Panel, PropertyRole, Region, UiMessage,
};
use super::overlay;
use super::state::{
    DEFAULT_NUMERIC_BUCKET_COUNT, GRADIENT_CONTRAST_RANGE, GenerationStatus, MAX_BOOKMARKS,
    MAX_CUBE_SCALE, MAX_FILTER_PRESETS, MIN_CUBE_SCALE, NO_FILES_MESSAGE, Prompt, SaveStatus,
    State, bucket_gradient_position, bucket_label,
};
use super::view_settings::ViewStore;

type El<'a> = Element<'a, UiMessage>;

/// Shared width of the left-hand panel stack.
const LEFT_STACK_PANEL_WIDTH: f32 = 300.0;

/// Shared width of the right-hand panel stack.
const RIGHT_STACK_PANEL_WIDTH: f32 = 320.0;

/// Side length of a show/hide swatch or color button.
const FILTER_BUTTON_SIZE: f32 = 20.0;

/// Sanity cap on rows in the "Items" list — narrowing Search is the
/// intended way past it, not scrolling.
const MAX_ITEM_LIST_ROWS: usize = 500;

/// Sanity cap on columns in the multi-item comparison table.
const MAX_COMPARE_ITEMS: usize = 6;

/// Viewport width threshold (in logical pixels) below which the
/// dismissible desktop/touch hint banner is shown.
pub(super) const SMALL_SCREEN_WIDTH: f32 = 768.0;

/// Whether the small-screen desktop note banner should be visible.
pub(super) fn show_desktop_note(viewport_width: f32, dismissed: bool) -> bool {
    viewport_width.is_finite() && viewport_width < SMALL_SCREEN_WIDTH && !dismissed
}

// The web build only has its bundled Fira Sans, which lacks the symbols used on the desktop.
#[cfg(not(target_arch = "wasm32"))]
const OPEN_MARK: &str = "▾";
#[cfg(not(target_arch = "wasm32"))]
const CLOSED_MARK: &str = "▸";
#[cfg(not(target_arch = "wasm32"))]
const RESET_MARK: &str = "⟲";
#[cfg(not(target_arch = "wasm32"))]
const SELECTED_MARK: &str = "☑ ";
#[cfg(target_arch = "wasm32")]
const OPEN_MARK: &str = "−";
#[cfg(target_arch = "wasm32")]
const CLOSED_MARK: &str = "+";
#[cfg(target_arch = "wasm32")]
const RESET_MARK: &str = "Reset";
#[cfg(target_arch = "wasm32")]
const SELECTED_MARK: &str = "√ ";

#[cfg(not(target_arch = "wasm32"))]
const BOLD: Font = Font {
    weight: font::Weight::Semibold,
    ..Font::DEFAULT
};
/// Named, because browsers have no font behind the generic families and would draw nothing.
/// Regular, because that is the only weight bundled.
#[cfg(target_arch = "wasm32")]
const BOLD: Font = Font::with_name("Fira Sans");

/// Presentation-only state: which panels/sections are expanded, numeric
/// field drafts, and which inline color editor is open.
pub(super) struct UiState {
    open_panels: HashSet<Panel>,
    open_sections: HashSet<String>,
    /// Text typed into a numeric field that doesn't (yet) parse, or that
    /// the user is mid-way through typing — shown instead of the value
    /// itself until submitted or cleared.
    pub(super) number_drafts: HashMap<NumField, String>,
    pub(super) color_editor: Option<ColorTarget>,
    pub(super) desktop_note_dismissed: bool,
}

impl Default for UiState {
    fn default() -> Self {
        Self {
            open_panels: [
                Panel::Search,
                Panel::Regions,
                Panel::AxisLabels,
                Panel::Inspector,
                Panel::Items,
                Panel::Minimap,
            ]
            .into_iter()
            .collect(),
            open_sections: HashSet::new(),
            number_drafts: HashMap::new(),
            color_editor: None,
            desktop_note_dismissed: false,
        }
    }
}

impl UiState {
    pub(super) fn toggle_panel(&mut self, panel: Panel) {
        if !self.open_panels.remove(&panel) {
            self.open_panels.insert(panel);
        }
    }

    pub(super) fn toggle_section(&mut self, section: String) {
        if !self.open_sections.remove(&section) {
            self.open_sections.insert(section);
        }
    }

    pub(super) fn toggle_color_editor(&mut self, target: ColorTarget) {
        if self.color_editor.as_ref() == Some(&target) {
            self.color_editor = None;
        } else {
            self.color_editor = Some(target);
        }
    }

    /// Whether no numeric field matching `predicate` shows something that
    /// isn't a number. What such a field last held must not be used.
    pub(super) fn numbers_readable(&self, predicate: impl Fn(&NumField) -> bool) -> bool {
        self.number_drafts
            .iter()
            .all(|(field, text)| !predicate(field) || parse_number(text).is_some())
    }

    /// Drops the drafts of every numeric field matching `predicate`.
    pub(super) fn clear_number_drafts(&mut self, predicate: impl Fn(&NumField) -> bool) {
        self.number_drafts.retain(|field, _| !predicate(field));
    }

    fn is_open(&self, panel: Panel) -> bool {
        self.open_panels.contains(&panel)
    }

    fn section_open(&self, section: &str) -> bool {
        self.open_sections.contains(section)
    }
}

/// The app's light or dark theme: Windows 11 (design-lab-iced "Windows 11").
pub(super) fn theme(dark_mode: bool) -> Theme {
    let (name, palette) = if dark_mode {
        (
            "Windows 11 Dark",
            theme::Palette {
                background: Color::from_rgb8(0x20, 0x20, 0x20),
                text: Color::from_rgb8(255, 255, 255),
                primary: Color::from_rgb8(0x1b, 0x6a, 0x82),
                success: Color::from_rgb8(0x6c, 0xcb, 0x5f),
                warning: Color::from_rgb8(0xfc, 0xe1, 0x00),
                danger: Color::from_rgb8(0xff, 0x99, 0xa4),
            },
        )
    } else {
        (
            "Windows 11 Light",
            theme::Palette {
                background: Color::from_rgb8(0xf3, 0xf3, 0xf3),
                text: Color::from_rgb8(0x1a, 0x1a, 0x1a),
                primary: Color::from_rgb8(0x1b, 0x6a, 0x82),
                success: Color::from_rgb8(0x0f, 0x7b, 0x0f),
                warning: Color::from_rgb8(0x9d, 0x5d, 0x00),
                danger: Color::from_rgb8(0xc4, 0x2b, 0x1c),
            },
        )
    };
    Theme::custom(name.to_owned(), palette)
}

/// A stored color as it should be painted: colors are kept as *linear*
/// RGB (what the cube shader consumes), so swatches convert to sRGB to
/// match the cubes on screen.
pub(super) fn to_color(rgb: [f32; 3]) -> Color {
    Color::from_linear_rgba(
        rgb[0].clamp(0.0, 1.0),
        rgb[1].clamp(0.0, 1.0),
        rgb[2].clamp(0.0, 1.0),
        1.0,
    )
}

fn is_dark(theme: &Theme) -> bool {
    theme.extended_palette().is_dark
}

fn panel_style(theme: &Theme) -> container::Style {
    let dark = is_dark(theme);
    let palette = theme.palette();
    let surface = if dark {
        Color::from_rgb8(0x2b, 0x2b, 0x2b)
    } else {
        Color::from_rgb8(255, 255, 255)
    };
    container::Style {
        background: Some(Background::Color(surface.scale_alpha(0.94))),
        text_color: Some(palette.text),
        border: Border {
            color: if dark {
                Color::from_rgb8(0x3a, 0x3a, 0x3a)
            } else {
                Color::from_rgb8(0xe0, 0xe0, 0xe0)
            },
            width: 0.75,
            radius: 8.0.into(),
        },
        shadow: Shadow {
            color: Color::from_rgba8(0, 0, 0, if dark { 0.28 } else { 0.12 }),
            offset: Vector::new(0.0, 4.0),
            blur_radius: 16.0,
        },
        snap: false,
    }
}

fn weak_style(theme: &Theme) -> text::Style {
    text::Style {
        color: Some(theme.palette().text.scale_alpha(0.55)),
    }
}

fn danger_style(theme: &Theme) -> text::Style {
    text::Style {
        color: Some(theme.palette().danger),
    }
}

fn success_style(theme: &Theme) -> text::Style {
    text::Style {
        color: Some(theme.palette().success),
    }
}

fn diff_style(theme: &Theme) -> text::Style {
    text::Style {
        color: Some(theme.palette().warning),
    }
}

/// Small, dimmed caption text.
fn weak<'a>(content: impl text::IntoFragment<'a>) -> text::Text<'a> {
    text(content).size(11).style(weak_style)
}

fn strong<'a>(content: impl text::IntoFragment<'a>) -> text::Text<'a> {
    text(content).size(13).font(BOLD)
}

fn label<'a>(content: impl text::IntoFragment<'a>) -> text::Text<'a> {
    text(content).size(13)
}

fn btn(content: &str) -> button::Button<'_, UiMessage> {
    button(text(content).size(13)).padding([3, 8])
}

fn small_btn(content: &str) -> button::Button<'_, UiMessage> {
    button(text(content).size(12))
        .padding([1, 6])
        .style(button::secondary)
}

fn danger_btn(content: String) -> button::Button<'static, UiMessage> {
    button(text(content).size(13))
        .padding([3, 8])
        .style(button::danger)
}

fn input<'a>(placeholder: &str, value: &str) -> text_input::TextInput<'a, UiMessage> {
    text_input(placeholder, value).size(13).padding([3, 6])
}

fn separator<'a>() -> El<'a> {
    rule::horizontal(1).into()
}

fn plural(count: usize, singular: &str, plural: &str) -> String {
    if count == 1 {
        format!("{count} {singular}")
    } else {
        format!("{count} {plural}")
    }
}

/// How many decimals tell apart the ends of a numeric bucket `step` wide,
/// which is 1, 2 or 5 times a power of ten (see `state::nice_step`).
pub(super) fn decimals_for_step(step: f64) -> usize {
    // The margin is for a step that comes out slightly too small.
    let magnitude = (step.log10() + 0.05).floor();
    // A step of 0 is one lost in the rounding of very large values.
    if step > 0.0 && magnitude < 0.0 {
        -magnitude as usize
    } else {
        0
    }
}

/// Formats one end of a numeric bucket's range with up to `decimals`
/// decimals, or in scientific notation if that takes too many.
pub(super) fn format_range_bound(value: f64, decimals: usize) -> String {
    const MAX_DECIMALS: usize = 6;
    if decimals > MAX_DECIMALS && value != 0.0 {
        let digits = value.abs().log10().floor() + decimals as f64;
        // An `f64` has no more than 17 digits.
        return format!("{value:.*e}", digits.clamp(0.0, 16.0) as usize);
    }
    trim_zeros(&format!("{value:.*}", decimals.min(MAX_DECIMALS)))
}

/// Drops the trailing zeros of a number's decimals.
fn trim_zeros(text: &str) -> String {
    let text = if text.contains('.') {
        text.trim_end_matches('0').trim_end_matches('.')
    } else {
        text
    };
    if text == "-0" { "0" } else { text }.to_owned()
}

/// A numeric field's display text, without trailing zeros.
fn format_number(value: f32) -> String {
    trim_zeros(&format!("{value:.3}"))
}

/// Parses a numeric field's text, rejecting non-finite values. A blank field
/// is 0, which is also what it shows as its placeholder.
pub(super) fn parse_number(text: &str) -> Option<f32> {
    let text = text.trim();
    if text.is_empty() {
        return Some(0.0);
    }
    text.parse().ok().filter(|value: &f32| value.is_finite())
}

/// A floating panel with a collapsible header.
fn panel<'a>(
    ui: &UiState,
    id: Panel,
    title: &'a str,
    width: f32,
    body: impl FnOnce() -> El<'a>,
) -> El<'a> {
    let open = ui.is_open(id);
    let header = button(
        row![
            text(if open { OPEN_MARK } else { CLOSED_MARK })
                .size(14)
                .style(weak_style),
            text(title).size(14).font(BOLD),
        ]
        .spacing(6)
        .align_y(Alignment::Center),
    )
    .padding(0)
    .style(button::text)
    .on_press(UiMessage::TogglePanel(id));

    let mut content = column![header].spacing(10);
    if open {
        content = content.push(body());
    }
    opaque(
        container(content)
            .padding(12)
            .width(width)
            .style(panel_style),
    )
}

/// A collapsible section inside a panel, closed by default.
fn section<'a>(ui: &UiState, key: String, title: String, body: impl FnOnce() -> El<'a>) -> El<'a> {
    let open = ui.section_open(&key);
    let header = button(
        row![
            text(if open { OPEN_MARK } else { CLOSED_MARK })
                .size(12)
                .style(weak_style),
            text(title).size(13),
        ]
        .spacing(6)
        .align_y(Alignment::Center),
    )
    .padding(0)
    .style(button::text)
    .on_press(UiMessage::ToggleSection(key));

    let mut content = column![header].spacing(6);
    if open {
        content = content.push(container(body()).padding(iced::Padding {
            left: 12.0,
            ..iced::Padding::ZERO
        }));
    }
    content.into()
}

/// A square show/hide toggle filled with the value's color while
/// visible, or only outlined in it while hidden.
fn swatch_toggle<'a>(color: [f32; 3], hidden: bool, on_press: UiMessage) -> El<'a> {
    let fill = to_color(color);
    let toggle = button(Space::new())
        .width(FILTER_BUTTON_SIZE)
        .height(FILTER_BUTTON_SIZE)
        .padding(0)
        .on_press(on_press)
        .style(move |theme: &Theme, status| {
            let hovered = matches!(status, button::Status::Hovered | button::Status::Pressed);
            let ring = if hovered {
                theme.palette().text.scale_alpha(0.7)
            } else {
                fill
            };
            button::Style {
                background: (!hidden).then_some(Background::Color(fill)),
                border: Border {
                    color: ring,
                    width: if hidden || hovered { 1.5 } else { 0.0 },
                    radius: 3.0.into(),
                },
                ..button::Style::default()
            }
        });
    tooltip(
        toggle,
        container(
            text(if hidden {
                "Hidden — click to show"
            } else {
                "Visible — click to hide"
            })
            .size(12),
        )
        .padding(4)
        .style(container::rounded_box),
        tooltip::Position::Top,
    )
    .into()
}

/// A small filled color square that opens an inline color editor.
fn color_button<'a>(color: [f32; 3], target: ColorTarget) -> El<'a> {
    let fill = to_color(color);
    button(Space::new())
        .width(FILTER_BUTTON_SIZE)
        .height(FILTER_BUTTON_SIZE)
        .padding(0)
        .on_press(UiMessage::ToggleColorEditor(target))
        .style(move |theme: &Theme, status| button::Style {
            background: Some(Background::Color(fill)),
            border: Border {
                color: if matches!(status, button::Status::Hovered | button::Status::Pressed) {
                    theme.palette().text.scale_alpha(0.7)
                } else {
                    theme.palette().text.scale_alpha(0.25)
                },
                width: 1.0,
                radius: 8.0.into(),
            },
            ..button::Style::default()
        })
        .into()
}

/// Inline R/G/B sliders for one color, shown under the row whose color
/// button opened it.
fn color_editor<'a>(target: ColorTarget, color: [f32; 3]) -> El<'a> {
    let mut sliders = Column::new().spacing(2);
    for (channel, name) in ["R", "G", "B"].into_iter().enumerate() {
        let target = target.clone();
        sliders = sliders.push(
            row![
                text(name).size(11).width(12),
                slider(0.0..=1.0, color[channel], move |value| {
                    let mut edited = color;
                    edited[channel] = value;
                    UiMessage::ColorEdited(target.clone(), edited)
                })
                .step(0.01_f32),
                text(format!("{:.2}", color[channel])).size(11).width(30),
            ]
            .spacing(6)
            .align_y(Alignment::Center),
        );
    }
    container(
        row![
            container(Space::new())
                .width(28)
                .height(28)
                .style(move |_theme| container::Style {
                    background: Some(Background::Color(to_color(color))),
                    border: Border {
                        radius: 4.0.into(),
                        ..Border::default()
                    },
                    ..container::Style::default()
                }),
            sliders,
        ]
        .spacing(8)
        .align_y(Alignment::Center),
    )
    .padding([4, 0])
    .into()
}

/// A numeric text field. Shows the in-progress draft while one exists, so
/// partial input like "-" or "1." isn't immediately reformatted away.
fn number_input<'a>(prefix: &'a str, field: NumField, value: f32, ui: &UiState) -> El<'a> {
    let shown = ui
        .number_drafts
        .get(&field)
        .cloned()
        .unwrap_or_else(|| format_number(value));
    let submit_field = field.clone();
    row![
        text(prefix).size(12).style(weak_style),
        text_input("0", &shown)
            .on_input(move |value| UiMessage::NumberEdited(field.clone(), value))
            .on_submit(UiMessage::NumberSubmitted(submit_field))
            .size(12)
            .padding([2, 4])
            .width(52),
    ]
    .spacing(3)
    .align_y(Alignment::Center)
    .into()
}

/// One show/hide + color + rename row — shared by the "Tag" section and
/// every categorical property section, so they look and behave the same.
#[allow(clippy::too_many_arguments)]
fn filter_row<'a>(
    ui: &UiState,
    count: usize,
    hidden: bool,
    color: [f32; 3],
    has_custom_color: bool,
    draft: &str,
    on_toggle: UiMessage,
    target: ColorTarget,
    on_draft: impl Fn(String) -> UiMessage + 'a,
    on_submit: UiMessage,
) -> El<'a> {
    let mut controls = Row::new()
        .spacing(4)
        .align_y(Alignment::Center)
        .push(swatch_toggle(color, hidden, on_toggle))
        .push(color_button(color, target.clone()));
    if has_custom_color {
        controls =
            controls.push(small_btn(RESET_MARK).on_press(UiMessage::ColorReset(target.clone())));
    }
    controls = controls
        .push(
            input("", draft)
                .on_input(on_draft)
                .on_submit(on_submit)
                .width(Length::Fill),
        )
        .push(weak(format!("({count})")));

    let mut column = column![controls].spacing(2);
    if ui.color_editor.as_ref() == Some(&target) {
        column = column.push(color_editor(target, color));
    }
    column.into()
}

/// Every panel layer, stacked: the left/right panel columns, the minimap,
/// the Help panel, and the free-fly HUD.
pub(super) fn panels<'a>(state: &'a State, ui: &'a UiState) -> El<'a> {
    let mut left = Column::new().spacing(12);
    if let Some(store) = &state.view_store
        && (store.notice.is_some() || store.error.is_some())
    {
        left = left.push(view_notice(store));
    }
    left = left.push(search_panel(state, ui));
    left = left.push(regions_panel(state, ui));
    if state.show_axis_labels_panel {
        left = left.push(axis_labels_panel(state, ui));
    }
    left = left
        .push(inspector_panel(state, ui))
        .push(bookmarks_panel(state, ui));

    let mut right = Column::new().spacing(12).push(items_panel(state, ui));
    if !state.derived.tag_counts.is_empty() || !state.derived.property_value_counts.is_empty() {
        right = right.push(properties_panel(state, ui));
    }
    right = right
        .push(stats_panel(state, ui))
        .push(settings_panel(state, ui));

    let column_scroll = |content: Column<'a, UiMessage>| {
        scrollable(content)
            .direction(scrollable::Direction::Vertical(
                scrollable::Scrollbar::new().width(4).scroller_width(4),
            ))
            .spacing(4)
            .height(Length::Shrink)
    };

    let columns = row![
        column_scroll(left),
        space::horizontal(),
        column_scroll(right),
    ]
    .padding(14)
    .width(Length::Fill)
    .height(Length::Fill);

    let minimap = container(minimap_panel(state, ui))
        .width(Length::Fill)
        .height(Length::Fill)
        .align_x(Alignment::Center)
        .align_y(Alignment::End)
        .padding(14);

    let mut layers = stack![columns, minimap]
        .width(Length::Fill)
        .height(Length::Fill);

    if state.show_help {
        layers = layers.push(
            container(help_panel())
                .width(Length::Fill)
                .height(Length::Fill)
                .align_x(Alignment::Center)
                .padding(12),
        );
    }
    if let Some(fly_speed) = state.free_fly_hud {
        layers = layers.push(
            container(
                container(
                    text(format!(
                        "Free-fly · drag to look · WASD / Space / Shift · Speed {fly_speed:.1} · Esc or F to exit"
                    ))
                    .size(12),
                )
                .padding([5, 10])
                .style(panel_style),
            )
            .width(Length::Fill)
            .align_x(Alignment::Center)
            .padding(10),
        );
    }

    if show_desktop_note(state.viewport.0, ui.desktop_note_dismissed) {
        layers = layers.push(
            container(desktop_note_banner())
                .width(Length::Fill)
                .align_x(Alignment::Center)
                .padding(10),
        );
    }

    if let Some(prompt) = &state.prompt {
        layers = layers.push(prompt_dialog(state, prompt));
    }

    layers.into()
}

/// Compact dismissible banner shown on narrow viewports with touch hints.
fn desktop_note_banner<'a>() -> El<'a> {
    opaque(
        container(
            row![
                text("Best experienced on desktop · Touch: 1-finger orbit, 2-finger pinch/pan")
                    .size(12),
                small_btn("Dismiss").on_press(UiMessage::DismissDesktopNote),
            ]
            .spacing(8)
            .align_y(Alignment::Center),
        )
        .padding([6, 10])
        .style(panel_style),
    )
}

/// The question blocking the window, over a dimmed background that keeps
/// clicks from reaching anything else.
fn prompt_dialog<'a>(state: &'a State, prompt: &'a Prompt) -> El<'a> {
    let mut content = Column::new().spacing(10);
    let mut buttons = Row::new().spacing(8);
    match prompt {
        Prompt::LoadIssues => {
            content = content
                .push(strong("This file did not load completely"))
                .push(label(state.load_report.summary()))
                .push(label(
                    "The file itself has not been changed. Saving over it will ask first.",
                ));
            buttons = buttons.push(btn("OK").on_press(UiMessage::PromptConfirm));
        }
        Prompt::LossySave => {
            content = content
                .push(strong("Save over a file that did not load completely?"))
                .push(label(state.load_report.summary()))
                .push(label("Saving makes these losses permanent."));
            buttons = buttons
                .push(danger_btn("Save anyway".to_owned()).on_press(UiMessage::PromptConfirm))
                .push(btn("Cancel").on_press(UiMessage::PromptCancel));
        }
        Prompt::UnsavedChanges(_) => {
            content = content.push(strong("Save changes before closing?"));
            if let SaveStatus::Error(message) = &state.save_status {
                content = content.push(
                    text(format!("The last save failed: {message}"))
                        .size(13)
                        .style(danger_style),
                );
            }
            let save = if state.is_source_lossy() {
                content = content
                    .push(label("This file did not load completely:"))
                    .push(label(state.load_report.summary()))
                    .push(label("Saving makes these losses permanent."));
                danger_btn("Save anyway".to_owned())
            } else {
                btn("Save")
            };
            buttons = buttons
                .push(save.on_press(UiMessage::PromptConfirm))
                .push(danger_btn("Discard".to_owned()).on_press(UiMessage::PromptDiscard))
                .push(btn("Cancel").on_press(UiMessage::PromptCancel));
        }
        Prompt::OverwriteExport { path, is_source } => {
            content = content
                .push(strong("Replace the existing file?"))
                .push(label(path.display().to_string()));
            if *is_source {
                content = content.push(label(
                    "This is the file you opened. Exporting keeps only the visible items in it.",
                ));
            }
            buttons = buttons
                .push(danger_btn("Replace".to_owned()).on_press(UiMessage::PromptConfirm))
                .push(btn("Cancel").on_press(UiMessage::PromptCancel));
        }
        Prompt::OverwriteScreenshot { path, .. } => {
            content = content
                .push(strong("Replace the existing file?"))
                .push(label(path.display().to_string()));
            buttons = buttons
                .push(danger_btn("Replace".to_owned()).on_press(UiMessage::PromptConfirm))
                .push(btn("Cancel").on_press(UiMessage::PromptCancel));
        }
    }
    opaque(
        container(
            container(content.push(buttons))
                .padding(16)
                .max_width(480)
                .style(panel_style),
        )
        .center(Length::Fill)
        .style(|_: &Theme| container::Style {
            background: Some(Background::Color(Color::BLACK.scale_alpha(0.5))),
            ..container::Style::default()
        }),
    )
}

fn search_panel<'a>(state: &'a State, ui: &'a UiState) -> El<'a> {
    panel(ui, Panel::Search, "Search", LEFT_STACK_PANEL_WIDTH, || {
        let any_filter_active = !state.search_query.is_empty()
            || state.filter != RegionFilter::default()
            || !state.hidden_tags.is_empty()
            || state
                .hidden_property_values
                .values()
                .any(|hidden| !hidden.is_empty());

        let mut search_row = row![
            input("name, tag, or property...", &state.search_query)
                .on_input(UiMessage::SearchChanged)
                .width(Length::Fill),
        ]
        .spacing(4)
        .align_y(Alignment::Center);
        if !state.search_query.is_empty() {
            search_row =
                search_row.push(small_btn("×").on_press(UiMessage::SearchChanged(String::new())));
        }

        let mut footer = Row::new().align_y(Alignment::Center);
        if any_filter_active {
            footer =
                footer.push(small_btn("Reset all filters").on_press(UiMessage::ResetAllFilters));
        }
        footer = footer
            .push(space::horizontal())
            .push(weak("H for shortcuts"));

        column![
            search_row,
            checkbox(state.show_item_labels)
                .label("Show item name labels")
                .on_toggle(UiMessage::ShowItemLabels)
                .size(14)
                .text_size(13),
            checkbox(state.show_compass)
                .label("Show compass rose")
                .on_toggle(UiMessage::ShowCompass)
                .size(14)
                .text_size(13),
            checkbox(state.show_connections)
                .label("Show connections")
                .on_toggle(UiMessage::ShowConnections)
                .size(14)
                .text_size(13),
            row![
                label("Cube size"),
                slider(
                    MIN_CUBE_SCALE..=MAX_CUBE_SCALE,
                    state.cube_scale,
                    UiMessage::CubeScale
                )
                .step(0.05_f32),
                text(format!("{:.2}", state.cube_scale)).size(12).width(32),
            ]
            .spacing(8)
            .align_y(Alignment::Center),
            footer,
            separator(),
            section(
                ui,
                "filter_presets".to_owned(),
                "Filter presets".to_owned(),
                || filter_presets(state),
            ),
        ]
        .spacing(6)
        .into()
    })
}

/// Save/apply/remove a named snapshot of every current filter (see
/// `state::FilterPreset` for exactly what's captured).
fn filter_presets(state: &State) -> El<'_> {
    let can_save = state.filter_presets.len() < MAX_FILTER_PRESETS;
    let mut content = column![
        weak("Save the region/tag/property/search filters currently in effect"),
        row![
            input("name (optional)", &state.filter_preset_name_draft)
                .on_input_maybe(can_save.then_some(UiMessage::PresetNameChanged))
                .on_submit_maybe(can_save.then_some(UiMessage::SavePreset))
                .width(Length::Fill),
            btn("Save current filters").on_press_maybe(can_save.then_some(UiMessage::SavePreset)),
        ]
        .spacing(4)
        .align_y(Alignment::Center),
    ]
    .spacing(6);
    if !can_save {
        content = content.push(weak(format!("Up to {MAX_FILTER_PRESETS} presets")));
    }
    for (index, preset) in state.filter_presets.iter().enumerate() {
        content = content.push(
            row![
                label(preset.name.as_str()),
                space::horizontal(),
                small_btn("Apply").on_press(UiMessage::ApplyPreset(index)),
                small_btn("×").on_press(UiMessage::RemovePreset(index)),
            ]
            .spacing(4)
            .align_y(Alignment::Center),
        );
    }
    content.into()
}

fn command_label() -> &'static str {
    if cfg!(target_os = "macos") {
        "⌘"
    } else {
        "Ctrl+"
    }
}

fn help_panel<'a>() -> El<'a> {
    let modifier = command_label();
    let shortcuts: Vec<(String, &str)> = vec![
        ("H".into(), "Toggle this help"),
        ("F".into(), "Toggle free-fly camera"),
        ("R".into(), "Reframe camera on visible items"),
        ("F11".into(), "Toggle fullscreen"),
        ("Right / Middle-drag".into(), "Pan camera (orbit mode)"),
        (
            format!("{modifier}S"),
            "Save (if a save path is configured)",
        ),
        (format!("{modifier}Z"), "Undo"),
        (format!("{modifier}Shift+Z / {modifier}Y"), "Redo"),
        (format!("{modifier}D"), "Duplicate the selected item"),
        ("1-9".into(), "Jump to a saved camera bookmark"),
        (
            "Tab / Shift+Tab".into(),
            "Cycle selection forward / backward",
        ),
        ("Delete / Backspace".into(), "Delete the selected item(s)"),
        ("Escape".into(), "Exit free-fly / clear selection"),
        ("Click".into(), "Select the item under the cursor"),
        ("Shift+Click".into(), "Compare with the current selection"),
        ("Double-click".into(), "Focus the camera on that item"),
        (
            format!("{modifier}Drag"),
            "Box-select items into the multi-selection",
        ),
        (
            format!("{modifier}A"),
            "Add every visible item to the multi-selection",
        ),
        (
            format!("{modifier}Click (Items list)"),
            "Add/remove that row in the multi-selection",
        ),
        (
            format!("{modifier}Shift+Click (Items list)"),
            "Extend the multi-selection as a range",
        ),
        (
            "WASD / Space / Shift".into(),
            "Move (free-fly mode; drag to look)",
        ),
        ("Scroll".into(), "Zoom (orbit) / fly speed (free-fly)"),
        (
            "1-finger drag / tap".into(),
            "Orbit camera / select (double-tap to focus)",
        ),
        ("2-finger pinch / drag".into(), "Zoom and pan (orbit mode)"),
    ];

    let mut grid = Column::new().spacing(3);
    for (key, description) in shortcuts {
        grid = grid.push(
            row![
                text(key).size(12).font(BOLD).width(190),
                text(description).size(12),
            ]
            .spacing(8),
        );
    }

    opaque(
        container(
            column![
                row![
                    strong("Keyboard shortcuts"),
                    space::horizontal(),
                    small_btn("×").on_press(UiMessage::ToggleHelp),
                ]
                .align_y(Alignment::Center),
                separator(),
                grid,
                separator(),
                weak("Single keys, Tab and Ctrl+D are ignored while a text field has focus"),
            ]
            .spacing(6),
        )
        .padding(10)
        .width(520)
        .style(panel_style),
    )
}

fn region_parts(state: &State, region: Region) -> (bool, &str, usize) {
    let counts = &state.derived.region_counts;
    let labels = &state.region_labels;
    let filter = state.filter;
    match region {
        Region::NorthEast => (filter.north_east, &labels.north_east, counts.north_east),
        Region::NorthWest => (filter.north_west, &labels.north_west, counts.north_west),
        Region::SouthEast => (filter.south_east, &labels.south_east, counts.south_east),
        Region::SouthWest => (filter.south_west, &labels.south_west, counts.south_west),
        Region::Up => (filter.up, &labels.up, counts.up),
        Region::Down => (filter.down, &labels.down, counts.down),
    }
}

/// One region's checkbox + editable name + item count + "only" button.
fn region_cell(state: &State, region: Region) -> El<'_> {
    let (checked, name, count) = region_parts(state, region);
    row![
        checkbox(checked)
            .on_toggle(move |checked| UiMessage::RegionToggled(region, checked))
            .size(14),
        input("", name)
            .on_input(move |name| UiMessage::RegionLabelChanged(region, name))
            .width(Length::Fill),
        weak(format!("({count})")),
        small_btn("only").on_press(UiMessage::RegionOnly(region)),
    ]
    .spacing(4)
    .align_y(Alignment::Center)
    .width(Length::FillPortion(1))
    .into()
}

fn regions_panel<'a>(state: &'a State, ui: &'a UiState) -> El<'a> {
    panel(
        ui,
        Panel::Regions,
        "Regions",
        LEFT_STACK_PANEL_WIDTH,
        || {
            column![
                label("Horizontal quadrant"),
                region_cell(state, Region::NorthWest),
                region_cell(state, Region::NorthEast),
                region_cell(state, Region::SouthWest),
                region_cell(state, Region::SouthEast),
                separator(),
                label("Vertical half"),
                region_cell(state, Region::Up),
                region_cell(state, Region::Down),
                separator(),
                btn("Show all regions").on_press_maybe(
                    (state.filter != RegionFilter::default()).then_some(UiMessage::ShowAllRegions)
                ),
                weak("Camera reframes on the visible set"),
                separator(),
                checkbox(state.show_axis_labels_panel)
                    .label("Show axis label editor")
                    .on_toggle(UiMessage::ShowAxisLabelEditor)
                    .size(14)
                    .text_size(13),
            ]
            .spacing(6)
            .into()
        },
    )
}

/// Editable names for the compass rose's 6 directions — purely cosmetic.
fn axis_labels_panel<'a>(state: &'a State, ui: &'a UiState) -> El<'a> {
    panel(
        ui,
        Panel::AxisLabels,
        "Axis Labels",
        LEFT_STACK_PANEL_WIDTH,
        || {
            let labels = &state.axis_labels;
            let field = |caption: &'static str, axis: Axis, value: &'a str| {
                row![
                    label(caption).width(30),
                    input("", value)
                        .on_input(move |value| UiMessage::AxisLabelChanged(axis, value))
                        .width(Length::Fill),
                ]
                .spacing(6)
                .align_y(Alignment::Center)
            };
            column![
                field("+X", Axis::East, &labels.east),
                field("-X", Axis::West, &labels.west),
                field("+Z", Axis::North, &labels.north),
                field("-Z", Axis::South, &labels.south),
                field("+Y", Axis::Up, &labels.up),
                field("-Y", Axis::Down, &labels.down),
            ]
            .spacing(4)
            .into()
        },
    )
}

fn item_color(state: &State, item: &Item) -> [f32; 3] {
    state
        .derived
        .item_colors
        .get(item.id())
        .copied()
        .unwrap_or_else(|| tag_color(item.tag()))
}

fn dot<'a>(color: [f32; 3], size: f32) -> El<'a> {
    container(Space::new())
        .width(size)
        .height(size)
        .style(move |_theme| container::Style {
            background: Some(Background::Color(to_color(color))),
            border: Border {
                radius: (size / 2.0).into(),
                ..Border::default()
            },
            ..container::Style::default()
        })
        .into()
}

fn link_name<'a>(state: &'a State, link_id: &ItemId) -> &'a str {
    state
        .derived
        .all_items_for_links
        .iter()
        .find(|(id, _)| id == link_id)
        .map_or("(deleted item)", |(_, name)| name.as_str())
}

/// The "Inspector": a hint with nothing selected, a read-only summary
/// (or, after "Edit", the editor) for one selection, a side-by-side diff
/// for a Shift-click pair, or a table for 3+ multi-selected items.
fn inspector_panel<'a>(state: &'a State, ui: &'a UiState) -> El<'a> {
    panel(
        ui,
        Panel::Inspector,
        "Inspector",
        LEFT_STACK_PANEL_WIDTH,
        || {
            let find = |id: &ItemId| state.items.iter().find(|item| item.id() == id);

            if state.multi_selected.len() > 2 {
                let items: Vec<&Item> = state
                    .items
                    .iter()
                    .filter(|item| state.multi_selected.contains(item.id()))
                    .collect();
                if !items.is_empty() {
                    return column![
                        comparison_many(&items),
                        separator(),
                        row![
                            btn("Focus").on_press(UiMessage::MultiFocus),
                            btn("Clear selection").on_press(UiMessage::MultiClear),
                        ]
                        .spacing(6),
                    ]
                    .spacing(6)
                    .into();
                }
            }

            if let Some(compare_id) = &state.compare_id {
                if let (Some(a), Some(b)) =
                    (state.selected_id.as_ref().and_then(find), find(compare_id))
                {
                    return column![
                        comparison(a, b),
                        separator(),
                        row![
                            btn("Focus").on_press(UiMessage::Focus),
                            btn("Clear selection").on_press(UiMessage::ClearSelection),
                        ]
                        .spacing(6),
                    ]
                    .spacing(6)
                    .into();
                }
            } else if let Some(item) = state.selected_id.as_ref().and_then(find) {
                if state.editing_selected {
                    return column![
                        item_editor(state, ui, item),
                        separator(),
                        row![
                            btn("Done editing").on_press(UiMessage::EditSelected(false)),
                            btn("Focus").on_press(UiMessage::Focus),
                            btn("Duplicate").on_press(UiMessage::Duplicate),
                        ]
                        .spacing(6),
                        row![
                            btn("Clear selection").on_press(UiMessage::ClearSelection),
                            danger_btn("Delete item".to_owned())
                                .on_press(UiMessage::DeleteSelected),
                        ]
                        .spacing(6),
                    ]
                    .spacing(6)
                    .into();
                }
                return column![
                    item_readonly(state, item),
                    separator(),
                    row![
                        btn("Edit").on_press(UiMessage::EditSelected(true)),
                        btn("Focus").on_press(UiMessage::Focus),
                        btn("Clear selection").on_press(UiMessage::ClearSelection),
                    ]
                    .spacing(6),
                ]
                .spacing(6)
                .into();
            }

            column![
                label("Click an item to inspect it."),
                label("Shift-click a second item to compare."),
                label(format!(
                    "{}click three or more to compare at once.",
                    command_label()
                )),
                weak(format!(
                    "{}Z undoes any edit, including a delete",
                    command_label()
                )),
            ]
            .spacing(3)
            .into()
        },
    )
}

fn field_row<'a>(name: impl text::IntoFragment<'a>, value: impl Into<El<'a>>) -> El<'a> {
    row![
        text(name).size(12).style(weak_style).width(80),
        value.into()
    ]
    .spacing(6)
    .align_y(Alignment::Center)
    .into()
}

/// Name, tag, position, connections, and every property that has a
/// value. Empty shared-schema keys are skipped to keep a glance short.
fn item_readonly<'a>(state: &'a State, item: &'a Item) -> El<'a> {
    let p = item.position();
    let mut content = column![
        text(item.name()).size(16).font(BOLD),
        field_row(
            "Tag",
            row![dot(item_color(state, item), 9.0), label(item.tag())]
                .spacing(6)
                .align_y(Alignment::Center),
        ),
        field_row(
            "Position",
            label(format!("({:.1}, {:.1}, {:.1})", p.x, p.y, p.z)),
        ),
    ]
    .spacing(4);

    if !item.links().is_empty() {
        let names: Vec<&str> = item
            .links()
            .iter()
            .map(|link_id| link_name(state, link_id))
            .collect();
        content = content.push(field_row("Connections", label(names.join(", "))));
    }
    for (key, value) in item.properties() {
        if !value.is_empty() {
            content = content.push(field_row(key.as_str(), label(value.as_str())));
        }
    }
    content.into()
}

/// The live editor: name, tag, position, every shared property key (with
/// its global remove), "Add property", and connections.
fn item_editor<'a>(state: &'a State, ui: &'a UiState, item: &'a Item) -> El<'a> {
    let position = item.position();
    let mut content = column![
        input("Name", item.name()).on_input(UiMessage::ItemNameChanged),
        field_row(
            "Tag",
            input("", item.tag())
                .on_input(UiMessage::ItemTagChanged)
                .width(Length::Fill),
        ),
        field_row(
            "Position",
            row![
                number_input("x", NumField::ItemPosition(0), position.x, ui),
                number_input("y", NumField::ItemPosition(1), position.y, ui),
                number_input("z", NumField::ItemPosition(2), position.z, ui),
            ]
            .spacing(4),
        ),
        separator(),
        strong("Properties"),
        weak("keys are shared across every item"),
    ]
    .spacing(5);

    let keys: &BTreeSet<String> = &state.derived.all_property_keys;
    for key in keys {
        let value = item.properties().get(key).map_or("", String::as_str);
        let edit_key = key.clone();
        content = content.push(
            row![
                text(key.as_str()).size(12).width(80),
                input("", value)
                    .on_input(move |value| UiMessage::ItemPropertyChanged(edit_key.clone(), value))
                    .width(Length::Fill),
                tooltip(
                    small_btn("×").on_press(UiMessage::RemovePropertyKey(key.clone())),
                    container(text("Remove this property from every item").size(12))
                        .padding(4)
                        .style(container::rounded_box),
                    tooltip::Position::Left,
                ),
            ]
            .spacing(4)
            .align_y(Alignment::Center),
        );
    }

    let form = &state.new_property_form;
    let drafted_key = form.key.trim();
    let can_add = !drafted_key.is_empty() && drafted_key != "Tag" && !keys.contains(drafted_key);
    content = content.push(
        row![
            input("new key", &form.key)
                .on_input(UiMessage::NewPropertyKey)
                .on_submit_maybe(can_add.then_some(UiMessage::AddProperty))
                .width(80),
            input("value", &form.value)
                .on_input(UiMessage::NewPropertyValue)
                .on_submit_maybe(can_add.then_some(UiMessage::AddProperty))
                .width(Length::Fill),
            btn("Add property").on_press_maybe(can_add.then_some(UiMessage::AddProperty)),
        ]
        .spacing(4)
        .align_y(Alignment::Center),
    );
    if drafted_key == "Tag" {
        content = content.push(weak(
            "\"Tag\" is reserved — edit the Tag field above instead",
        ));
    } else if !drafted_key.is_empty() && keys.contains(drafted_key) {
        content = content.push(weak("That key already exists — edit its row above instead"));
    }

    content = content
        .push(separator())
        .push(strong("Connections"))
        .push(weak("Lines to other items in the 3D view"));
    for (index, link_id) in item.links().iter().enumerate() {
        content = content.push(
            row![
                label(link_name(state, link_id)),
                space::horizontal(),
                small_btn("×").on_press(UiMessage::RemoveLink(index)),
            ]
            .align_y(Alignment::Center),
        );
    }

    let others = &state.derived.all_items_for_links;
    let candidates: Vec<&(ItemId, String)> = others
        .iter()
        .filter(|(id, _)| id != item.id() && !item.links().contains(id))
        .collect();
    if candidates.is_empty() {
        content = content.push(weak(if others.len() <= 1 {
            "No other items in map"
        } else {
            "Already connected to every other item"
        }));
    } else {
        let mut list = Column::new().spacing(2);
        for (id, name) in candidates {
            list = list.push(
                button(text(format!("+ {name}")).size(12))
                    .padding([1, 6])
                    .style(button::text)
                    .on_press(UiMessage::AddLink(id.clone())),
            );
        }
        content = content.push(container(scrollable(list)).max_height(90));
    }

    content.into()
}

fn position_distance(a: Position, b: Position) -> f32 {
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let dz = b.z - a.z;
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn row_value<'a>(value: Option<&'a str>, differs: bool) -> text::Text<'a> {
    let text = text(value.unwrap_or("—")).size(12);
    if differs {
        text.style(diff_style)
    } else {
        text
    }
}

fn non_empty_property<'a>(item: &'a Item, key: &str) -> Option<&'a str> {
    item.properties()
        .get(key)
        .map(String::as_str)
        .filter(|value| !value.is_empty())
}

/// The Shift-click pair view: distance, then every field side by side
/// with differences highlighted.
fn comparison<'a>(a: &'a Item, b: &'a Item) -> El<'a> {
    let (pa, pb) = (a.position(), b.position());
    let mut keys: BTreeSet<&str> = BTreeSet::new();
    for (key, value) in a.properties().iter().chain(b.properties()) {
        if !value.is_empty() {
            keys.insert(key.as_str());
        }
    }

    let cell_row = |name: &'a str, left: text::Text<'a>, right: text::Text<'a>| {
        row![
            text(name).size(12).style(weak_style).width(70),
            left.width(Length::FillPortion(1)),
            right.width(Length::FillPortion(1)),
        ]
        .spacing(6)
    };

    let tag_differs = a.tag() != b.tag();
    let mut table = column![
        cell_row(
            "",
            text(a.name()).size(12).font(BOLD),
            text(b.name()).size(12).font(BOLD)
        ),
        cell_row(
            "Tag",
            row_value(Some(a.tag()), tag_differs),
            row_value(Some(b.tag()), tag_differs)
        ),
    ]
    .spacing(3);
    for key in keys {
        let (va, vb) = (non_empty_property(a, key), non_empty_property(b, key));
        let differs = va != vb;
        table = table.push(cell_row(
            key,
            row_value(va, differs),
            row_value(vb, differs),
        ));
    }

    column![
        row![strong(a.name()), label("vs"), strong(b.name())].spacing(6),
        label(format!(
            "Distance: {:.2}  (\u{394}x {:+.2}, \u{394}y {:+.2}, \u{394}z {:+.2})",
            position_distance(pa, pb),
            pb.x - pa.x,
            pb.y - pa.y,
            pb.z - pa.z,
        )),
        separator(),
        table,
    ]
    .spacing(6)
    .into()
}

/// 3+ multi-selected items: one column per item (capped), one row per
/// field, highlighting rows that aren't identical across all of them.
fn comparison_many<'a>(items: &[&'a Item]) -> El<'a> {
    let shown = &items[..items.len().min(MAX_COMPARE_ITEMS)];
    let first = shown[0];

    let mut keys: BTreeSet<&str> = BTreeSet::new();
    for item in shown {
        for (key, value) in item.properties() {
            if !value.is_empty() {
                keys.insert(key.as_str());
            }
        }
    }

    let table_row = |name: &'a str, cells: Vec<text::Text<'a>>| {
        let mut row = Row::new()
            .spacing(8)
            .push(text(name).size(12).style(weak_style).width(70));
        for cell in cells {
            row = row.push(cell.width(90));
        }
        row
    };

    let tags_differ = shown.iter().any(|item| item.tag() != first.tag());
    let mut table = column![
        table_row(
            "",
            shown
                .iter()
                .map(|item| text(item.name()).size(12).font(BOLD))
                .collect()
        ),
        table_row(
            "Tag",
            shown
                .iter()
                .map(|item| row_value(Some(item.tag()), tags_differ))
                .collect()
        ),
    ]
    .spacing(3);
    for key in keys {
        let first_value = non_empty_property(first, key);
        let differs = shown
            .iter()
            .any(|item| non_empty_property(item, key) != first_value);
        table = table.push(table_row(
            key,
            shown
                .iter()
                .map(|item| row_value(non_empty_property(item, key), differs))
                .collect(),
        ));
    }

    let mut content = Column::new().spacing(6);
    if items.len() > MAX_COMPARE_ITEMS {
        content = content.push(weak(format!(
            "Showing the first {MAX_COMPARE_ITEMS} of {} selected — narrow the selection to compare the rest",
            items.len()
        )));
    }
    content
        .push(
            scrollable(table).direction(scrollable::Direction::Horizontal(
                scrollable::Scrollbar::new().width(4).scroller_width(4),
            )),
        )
        .into()
}

/// What the user should know about the saved view settings file.
fn view_notice(store: &ViewStore) -> El<'_> {
    let mut content = Column::new().spacing(6);
    if let Some(error) = &store.error {
        content = content.push(text(error).size(12).style(danger_style));
    }
    if let Some(notice) = &store.notice {
        content = content.push(text(notice).size(12));
    }
    let content = content.push(small_btn("Dismiss").on_press(UiMessage::DismissViewNotice));
    opaque(
        container(content)
            .padding(10)
            .width(Length::Fixed(LEFT_STACK_PANEL_WIDTH))
            .style(panel_style),
    )
}

/// Save the current camera view by name, and jump back via "Go" or its
/// number key.
fn bookmarks_panel<'a>(state: &'a State, ui: &'a UiState) -> El<'a> {
    panel(
        ui,
        Panel::Bookmarks,
        "Bookmarks",
        LEFT_STACK_PANEL_WIDTH,
        || {
            let can_save = state.bookmarks.len() < MAX_BOOKMARKS;
            let mut content = column![
                row![
                    input("name (optional)", &state.bookmark_name_draft)
                        .on_input_maybe(can_save.then_some(UiMessage::BookmarkName))
                        .on_submit_maybe(can_save.then_some(UiMessage::SaveBookmark))
                        .width(Length::Fill),
                    btn("Save current view")
                        .on_press_maybe(can_save.then_some(UiMessage::SaveBookmark)),
                ]
                .spacing(4)
                .align_y(Alignment::Center),
            ]
            .spacing(6);
            if !can_save {
                content = content.push(weak(format!("Up to {MAX_BOOKMARKS} bookmarks")));
            }
            for (index, bookmark) in state.bookmarks.iter().enumerate() {
                content = content.push(
                    row![
                        label(format!("{}. {}", index + 1, bookmark.name)),
                        space::horizontal(),
                        small_btn("Go").on_press(UiMessage::GotoBookmark(index)),
                        small_btn("×").on_press(UiMessage::RemoveBookmark(index)),
                    ]
                    .spacing(4)
                    .align_y(Alignment::Center),
                );
            }
            content.into()
        },
    )
}

/// Every item passing the filters, by name — click to select,
/// Shift+click to compare, Ctrl+click/Ctrl+Shift+click to build the
/// multi-selection that the bulk-edit controls below act on. Also hosts
/// "Add item", so there's always a way to add one even with nothing
/// visible.
fn items_panel<'a>(state: &'a State, ui: &'a UiState) -> El<'a> {
    panel(ui, Panel::Items, "Items", RIGHT_STACK_PANEL_WIDTH, || {
        let derived = &state.derived;
        let visible = &derived.visible_items;
        let total = state.items.len();
        let mut content = Column::new().spacing(6);

        if visible.is_empty() {
            content = content.push(weak("No items match the current filters"));
        } else {
            let count_text = if visible.len() == total {
                plural(visible.len(), "item", "items")
            } else {
                format!("{} of {}", visible.len(), plural(total, "item", "items"))
            };
            content = content.push(tooltip(
                weak(count_text),
                container(
                    text(
                        format!("Click: select\nShift+click: compare\n{}click / {}drag: multi-select\n{}Shift+click: range select\n{}A: select all visible", command_label(), command_label(), command_label(), command_label()),
                    )
                    .size(12),
                )
                .padding(6)
                .style(container::rounded_box),
                tooltip::Position::Left,
            ));
            content = content.push(separator());

            let mut rows = Column::new().spacing(1);
            for (id, name, tag) in visible.iter().take(MAX_ITEM_LIST_ROWS) {
                let is_compare = state.compare_id.as_ref() == Some(id);
                let is_shown = state.selected_id.as_ref() == Some(id) || is_compare;
                let marker = if state.multi_selected.contains(id) {
                    SELECTED_MARK
                } else {
                    ""
                };
                let suffix = if is_compare { "  [cmp]" } else { "" };
                let color = derived
                    .item_colors
                    .get(id)
                    .copied()
                    .unwrap_or_else(|| tag_color(tag));
                rows = rows.push(
                    button(
                        row![
                            dot(color, 7.0),
                            text(format!("{marker}{name}  ({tag}){suffix}")).size(12)
                        ]
                        .spacing(6)
                        .align_y(Alignment::Center),
                    )
                    .width(Length::Fill)
                    .padding([2, 6])
                    .style(move |theme: &Theme, status| {
                        let mut style = button::text(theme, status);
                        if is_shown {
                            style.background =
                                Some(Background::Color(theme.palette().primary.scale_alpha(0.35)));
                        } else if matches!(status, button::Status::Hovered) {
                            style.background =
                                Some(Background::Color(theme.palette().text.scale_alpha(0.08)));
                        }
                        style.border.radius = 3.0.into();
                        style
                    })
                    .on_press(UiMessage::ItemRowClicked(id.clone())),
                );
            }
            content = content.push(container(scrollable(rows)).max_height(220));

            if visible.len() > MAX_ITEM_LIST_ROWS {
                content = content.push(weak(format!(
                    "...and {} more — narrow the Search box to see them",
                    visible.len() - MAX_ITEM_LIST_ROWS
                )));
            }
        }

        if !state.multi_selected.is_empty() {
            let count = state.multi_selected.len();
            let form = &state.bulk_edit_form;
            let can_move = ui.numbers_readable(|field| matches!(field, NumField::BulkMove(_)));
            let can_set_tag = !form.tag.trim().is_empty();
            let can_set_property = !form.property_key.trim().is_empty();
            content = content
                .push(separator())
                .push(
                    row![
                        danger_btn(format!("Delete {count} selected"))
                            .on_press(UiMessage::BulkDelete),
                        btn("Focus").on_press(UiMessage::MultiFocus),
                        small_btn("Clear").on_press(UiMessage::MultiClear),
                    ]
                    .spacing(6)
                    .align_y(Alignment::Center),
                )
                .push(separator())
                .push(strong(format!("Bulk edit {count} selected")))
                .push(
                    row![
                        number_input("dx", NumField::BulkMove(0), form.dx, ui),
                        number_input("dy", NumField::BulkMove(1), form.dy, ui),
                        number_input("dz", NumField::BulkMove(2), form.dz, ui),
                        btn("Move").on_press_maybe(can_move.then_some(UiMessage::BulkMove)),
                    ]
                    .spacing(4)
                    .align_y(Alignment::Center),
                )
                .push(if can_move {
                    form.move_error
                        .map(|error| text(error).size(12).style(danger_style))
                } else {
                    Some(weak("Offsets must be numbers"))
                })
                .push(
                    row![
                        input("tag", &form.tag)
                            .on_input(UiMessage::BulkTagChanged)
                            .on_submit_maybe(can_set_tag.then_some(UiMessage::BulkSetTag))
                            .width(Length::Fill),
                        btn("Set tag").on_press_maybe(can_set_tag.then_some(UiMessage::BulkSetTag)),
                    ]
                    .spacing(4)
                    .align_y(Alignment::Center),
                )
                .push(
                    row![
                        input("property key", &form.property_key)
                            .on_input(UiMessage::BulkPropertyKeyChanged)
                            .on_submit_maybe(
                                can_set_property.then_some(UiMessage::BulkSetProperty)
                            ),
                        input("value", &form.property_value)
                            .on_input(UiMessage::BulkPropertyValueChanged)
                            .on_submit_maybe(
                                can_set_property.then_some(UiMessage::BulkSetProperty)
                            ),
                        btn("Set property")
                            .on_press_maybe(can_set_property.then_some(UiMessage::BulkSetProperty)),
                    ]
                    .spacing(4)
                    .align_y(Alignment::Center),
                );
        }

        content
            .push(separator())
            .push(section(
                ui,
                "add_item".to_owned(),
                "Add item".to_owned(),
                || add_item_fields(state, ui),
            ))
            .into()
    })
}

fn add_item_fields<'a>(state: &'a State, ui: &'a UiState) -> El<'a> {
    let form = &state.new_item_form;
    let named = !form.name.trim().is_empty() && !form.tag.trim().is_empty();
    let placed = ui.numbers_readable(|field| matches!(field, NumField::NewItem(_)));
    let can_submit = named && placed;
    let mut content = column![
        field_row(
            "Name",
            input("", &form.name)
                .on_input(UiMessage::NewItemName)
                .on_submit_maybe(can_submit.then_some(UiMessage::AddItem))
                .width(Length::Fill),
        ),
        field_row(
            "Tag",
            input("", &form.tag)
                .on_input(UiMessage::NewItemTag)
                .on_submit_maybe(can_submit.then_some(UiMessage::AddItem))
                .width(Length::Fill),
        ),
        field_row(
            "Position",
            row![
                number_input("x", NumField::NewItem(0), form.x, ui),
                number_input("y", NumField::NewItem(1), form.y, ui),
                number_input("z", NumField::NewItem(2), form.z, ui),
            ]
            .spacing(4),
        ),
        btn("Add Item").on_press_maybe(can_submit.then_some(UiMessage::AddItem)),
    ]
    .spacing(5);
    if !named {
        content = content.push(weak("Name and tag are required"));
    }
    if !placed {
        content = content.push(weak("Position must be numbers"));
    }
    content.into()
}

/// One pick list for a property selector ("Color/Scale/Group boxes by").
fn property_selector<'a>(
    caption: &'a str,
    hint: &'a str,
    role: PropertyRole,
    default_label: &'static str,
    keys: impl Iterator<Item = &'a String>,
    selected: Option<&'a String>,
) -> El<'a> {
    let mut options = vec![KeyChoice::Default(default_label)];
    options.extend(keys.map(|key| KeyChoice::Key(key.clone())));
    let selected = Some(match selected {
        Some(key) => KeyChoice::Key(key.clone()),
        None => KeyChoice::Default(default_label),
    });
    row![
        tooltip(
            label(caption).width(110),
            container(text(hint).size(12))
                .padding(4)
                .style(container::rounded_box),
            tooltip::Position::Top,
        ),
        pick_list(options, selected, move |choice| UiMessage::PropertyChoice(
            role, choice
        ))
        .text_size(13)
        .padding([3, 6])
        .width(Length::Fill),
    ]
    .spacing(6)
    .align_y(Alignment::Center)
    .into()
}

/// Show/hide, color and rename by any field's value: a "Tag" section,
/// then one per property key. Numeric properties get range buckets on a
/// low-to-high gradient instead of one row per value.
fn properties_panel<'a>(state: &'a State, ui: &'a UiState) -> El<'a> {
    panel(
        ui,
        Panel::Properties,
        "Properties",
        RIGHT_STACK_PANEL_WIDTH,
        || {
            let derived = &state.derived;
            let mut content = column![
                weak("Filter items by any field's value"),
                separator(),
                property_selector(
                    "Color boxes by",
                    "Which field colors the 3D view's cubes",
                    PropertyRole::ColorBy,
                    "Tag",
                    derived.property_value_counts.keys(),
                    state.color_by_property.as_ref(),
                ),
                property_selector(
                    "Scale boxes by",
                    "Which numeric field sizes the 3D view's cubes, on top of the Cube size slider",
                    PropertyRole::SizeBy,
                    "(uniform)",
                    derived.numeric_property_buckets.keys(),
                    state.size_by_property.as_ref(),
                ),
                property_selector(
                    "Group boxes by",
                    "Draws a wireframe box around each cluster of visible items sharing a value",
                    PropertyRole::GroupBy,
                    "(none)",
                    derived.property_value_counts.keys(),
                    state.group_by_property.as_ref(),
                ),
                separator(),
            ]
            .spacing(6);

            if !derived.tag_counts.is_empty() {
                content = content.push(section(
                    ui,
                    "property:Tag".to_owned(),
                    "Tag".to_owned(),
                    || tag_rows(state, ui),
                ));
            }
            for (key, values) in &derived.property_value_counts {
                content =
                    content.push(section(ui, format!("property::{key}"), key.clone(), || {
                        property_section(state, ui, key, values)
                    }));
            }
            content.into()
        },
    )
}

fn tag_rows<'a>(state: &'a State, ui: &'a UiState) -> El<'a> {
    let mut rows = column![
        weak("Toggle swatch to hide · color circle to customize · Enter to rename"),
        separator(),
    ]
    .spacing(4);
    for (tag, count) in &state.derived.tag_counts {
        let custom = state.custom_colors.get(tag).copied();
        let draft = state
            .tag_name_drafts
            .get(tag)
            .map_or(tag.as_str(), String::as_str);
        let draft_tag = tag.clone();
        rows = rows.push(filter_row(
            ui,
            *count,
            state.hidden_tags.contains(tag),
            custom.unwrap_or_else(|| tag_color(tag)),
            custom.is_some(),
            draft,
            UiMessage::TagHiddenToggled(tag.clone()),
            ColorTarget::Tag(tag.clone()),
            move |draft| UiMessage::TagDraftChanged(draft_tag.clone(), draft),
            UiMessage::TagRenameSubmitted(tag.clone()),
        ));
    }
    rows.into()
}

fn property_section<'a>(
    state: &'a State,
    ui: &'a UiState,
    key: &'a String,
    values: &'a BTreeMap<String, usize>,
) -> El<'a> {
    let key_draft = state
        .property_key_drafts
        .get(key)
        .map_or(key.as_str(), String::as_str);
    let draft_key = key.clone();
    let mut content = column![
        row![
            tooltip(
                label("Rename key to"),
                container(
                    text("Renames this property across every item, keeping each item's value")
                        .size(12)
                )
                .padding(4)
                .style(container::rounded_box),
                tooltip::Position::Top,
            ),
            input("", key_draft)
                .on_input(move |draft| UiMessage::PropertyKeyDraftChanged(draft_key.clone(), draft))
                .on_submit(UiMessage::PropertyKeyRenameSubmitted(key.clone()))
                .width(Length::Fill),
        ]
        .spacing(6)
        .align_y(Alignment::Center),
        separator(),
    ]
    .spacing(4);

    if let Some(buckets) = state.derived.numeric_property_buckets.get(key) {
        let bucket_count = state
            .numeric_bucket_counts
            .get(key)
            .copied()
            .unwrap_or(DEFAULT_NUMERIC_BUCKET_COUNT);
        let style = state.gradient_styles.get(key).copied().unwrap_or_default();
        let contrast_key = key.clone();

        let mut gradient_row = row![
            label("Low color"),
            color_button(style.low, ColorTarget::GradientLow(key.clone())),
            label("High color"),
            color_button(style.high, ColorTarget::GradientHigh(key.clone())),
        ]
        .spacing(6)
        .align_y(Alignment::Center);
        if style != Default::default() {
            gradient_row = gradient_row
                .push(small_btn(RESET_MARK).on_press(UiMessage::GradientReset(key.clone())));
        }

        content = content
            .push(
                row![
                    label("Buckets"),
                    small_btn("−").on_press(UiMessage::BucketCountStep(key.clone(), -1)),
                    label(bucket_count.to_string()),
                    small_btn("+").on_press(UiMessage::BucketCountStep(key.clone(), 1)),
                ]
                .spacing(6)
                .align_y(Alignment::Center),
            )
            .push(
                row![
                    tooltip(
                        label("Contrast"),
                        container(
                            text("Below 1 pulls colors toward the middle; above 1 pushes them toward the extremes")
                                .size(12)
                        )
                        .padding(4)
                        .style(container::rounded_box),
                        tooltip::Position::Top,
                    ),
                    slider(GRADIENT_CONTRAST_RANGE, style.contrast, move |value| {
                        UiMessage::GradientContrast(contrast_key.clone(), value)
                    })
                    .step(0.05_f32),
                    text(format!("{:.2}", style.contrast)).size(12).width(32),
                ]
                .spacing(6)
                .align_y(Alignment::Center),
            )
            .push(gradient_row);

        match &ui.color_editor {
            Some(target @ ColorTarget::GradientLow(k)) if k == key => {
                content = content.push(color_editor(target.clone(), style.low));
            }
            Some(target @ ColorTarget::GradientHigh(k)) if k == key => {
                content = content.push(color_editor(target.clone(), style.high));
            }
            _ => {}
        }
        content = content.push(separator());

        let hidden_bounds = state.hidden_numeric_buckets.get(key);
        for bucket in buckets {
            let bits = (bucket.low.to_bits(), bucket.high.to_bits());
            let hidden = hidden_bounds.is_some_and(|bounds| bounds.contains(&bits));
            let color = gradient_color(
                apply_contrast(bucket_gradient_position(buckets, bucket), style.contrast),
                style.low,
                style.high,
            );
            content = content.push(
                row![
                    swatch_toggle(
                        color,
                        hidden,
                        UiMessage::BucketHiddenToggled(key.clone(), (bucket.low, bucket.high)),
                    ),
                    label(bucket_label(bucket)),
                    space::horizontal(),
                    weak(format!("({})", bucket.count)),
                ]
                .spacing(6)
                .align_y(Alignment::Center),
            );
        }
        return content.into();
    }

    let hidden = state.hidden_property_values.get(key);
    let colors = state.property_value_colors.get(key);
    let drafts = state.property_value_drafts.get(key);
    for (value, count) in values {
        let custom = colors.and_then(|colors| colors.get(value)).copied();
        let draft = drafts
            .and_then(|drafts| drafts.get(value))
            .map_or(value.as_str(), String::as_str);
        let (draft_key, draft_value) = (key.clone(), value.clone());
        content = content.push(filter_row(
            ui,
            *count,
            hidden.is_some_and(|hidden| hidden.contains(value)),
            custom.unwrap_or_else(|| tag_color(value)),
            custom.is_some(),
            draft,
            UiMessage::PropertyValueHiddenToggled(key.clone(), value.clone()),
            ColorTarget::PropertyValue(key.clone(), value.clone()),
            move |draft| {
                UiMessage::PropertyValueDraftChanged(draft_key.clone(), draft_value.clone(), draft)
            },
            UiMessage::PropertyValueRenameSubmitted(key.clone(), value.clone()),
        ));
    }
    content.into()
}

/// Read-only totals by tag, region and property.
fn stats_panel<'a>(state: &'a State, ui: &'a UiState) -> El<'a> {
    panel(ui, Panel::Stats, "Stats", RIGHT_STACK_PANEL_WIDTH, || {
        let derived = &state.derived;
        let stat_row = |name: String, value: String| {
            row![label(name).width(Length::Fill), label(value)].spacing(6)
        };

        let mut content = column![strong(format!(
            "{} total",
            plural(state.items.len(), "item", "items")
        ))]
        .spacing(4);

        if !derived.tag_counts.is_empty() {
            content = content.push(separator()).push(strong("By tag"));
            for (tag, count) in &derived.tag_counts {
                content = content.push(stat_row(tag.clone(), count.to_string()));
            }
        }

        let counts = &derived.region_counts;
        let labels = &state.region_labels;
        content = content.push(separator()).push(strong("By region"));
        for (name, count) in [
            (&labels.north_east, counts.north_east),
            (&labels.north_west, counts.north_west),
            (&labels.south_east, counts.south_east),
            (&labels.south_west, counts.south_west),
            (&labels.up, counts.up),
            (&labels.down, counts.down),
        ] {
            content = content.push(stat_row(name.clone(), count.to_string()));
        }

        if !derived.property_value_counts.is_empty() {
            content = content.push(separator()).push(strong("By property"));
            for (key, values) in &derived.property_value_counts {
                let summary = if let Some(buckets) = derived.numeric_property_buckets.get(key) {
                    let low = buckets.first().map_or(0.0, |bucket| bucket.low);
                    let high = buckets.last().map_or(0.0, |bucket| bucket.high);
                    let step = buckets.first().map_or(1.0, |bucket| bucket.high - low);
                    let decimals = decimals_for_step(step);
                    let range = format!(
                        "{} – {}",
                        format_range_bound(low, decimals),
                        format_range_bound(high, decimals)
                    );
                    match derived.numeric_averages.get(key) {
                        Some(average) => {
                            let average = format_range_bound(*average, decimals + 1);
                            format!("{range}, avg {average}")
                        }
                        None => range,
                    }
                } else {
                    let distinct = values.keys().filter(|value| !value.is_empty()).count();
                    plural(distinct, "distinct value", "distinct values")
                };
                content = content.push(stat_row(key.clone(), summary));
            }
        }
        content.into()
    })
}

fn save_status_line<'a>(status: &SaveStatus, verb: &str) -> Option<El<'a>> {
    match status {
        SaveStatus::Idle | SaveStatus::InProgress => None,
        SaveStatus::Success(count) => Some(
            text(format!("{verb} {}", plural(*count, "item", "items")))
                .size(12)
                .style(success_style)
                .into(),
        ),
        SaveStatus::Error(message) => {
            Some(text(message.clone()).size(12).style(danger_style).into())
        }
    }
}

fn generation_status_line<'a>(
    status: &GenerationStatus,
    on_cancel: UiMessage,
    success: impl FnOnce(usize) -> String,
) -> Option<El<'a>> {
    match status {
        GenerationStatus::Idle => None,
        GenerationStatus::InProgress => Some(
            row![
                weak("Waiting on Ollama — this can take a while for larger models")
                    .width(Length::Fill),
                small_btn("Cancel").on_press(on_cancel),
            ]
            .spacing(6)
            .align_y(Alignment::Center)
            .into(),
        ),
        GenerationStatus::Error(message) => {
            Some(text(message.clone()).size(12).style(danger_style).into())
        }
        GenerationStatus::Success(count) => {
            Some(text(success(*count)).size(12).style(success_style).into())
        }
    }
}

/// Appearance, saving, undo history, export/import, screenshots,
/// clearing, and the two Ollama features.
fn settings_panel<'a>(state: &'a State, ui: &'a UiState) -> El<'a> {
    panel(
        ui,
        Panel::Settings,
        "Settings",
        RIGHT_STACK_PANEL_WIDTH,
        || {
            let derived = &state.derived;
            let total = state.items.len();
            let settings = &state.settings;
            let mut content = column![
                strong("Appearance"),
                checkbox(state.dark_mode)
                    .label("Dark mode")
                    .on_toggle(UiMessage::DarkMode)
                    .size(14)
                    .text_size(13),
                separator(),
            ]
            .spacing(6);

            if state.save_path.is_some() {
                let saving = matches!(state.save_status, SaveStatus::InProgress);
                let label_text = if saving {
                    "Saving..."
                } else if derived.is_dirty {
                    "Save *"
                } else {
                    "Save"
                };
                content = content.push(strong("File")).push(
                    row![
                        btn(label_text).on_press_maybe((!saving).then_some(UiMessage::Save)),
                        weak(if derived.is_dirty {
                            if cfg!(target_os = "macos") {
                                "Unsaved changes · ⌘S"
                            } else {
                                "Unsaved changes · Ctrl+S"
                            }
                        } else {
                            if cfg!(target_os = "macos") {
                                "⌘S also saves"
                            } else {
                                "Ctrl+S also saves"
                            }
                        }),
                    ]
                    .spacing(8)
                    .align_y(Alignment::Center),
                );
                if let Some(line) = save_status_line(&state.save_status, "Saved") {
                    content = content.push(line);
                }
                content = content.push(separator());
            }

            content = content.push(strong("Edit history")).push(
                row![
                    btn("Undo").on_press_maybe(
                        (!derived.undo_labels.is_empty()).then_some(UiMessage::Undo)
                    ),
                    btn("Redo").on_press_maybe(
                        (!derived.redo_labels.is_empty()).then_some(UiMessage::Redo)
                    ),
                    weak(if cfg!(target_os = "macos") {
                        "⌘Z / ⌘Shift+Z"
                    } else {
                        "Ctrl+Z / Ctrl+Shift+Z"
                    }),
                ]
                .spacing(6)
                .align_y(Alignment::Center),
            );
            if !derived.undo_labels.is_empty() || !derived.redo_labels.is_empty() {
                content = content.push(section(
                    ui,
                    "history".to_owned(),
                    "History".to_owned(),
                    || {
                        let mut steps =
                            column![weak("Click a step to jump straight to it")].spacing(2);
                        for (index, step) in derived.redo_labels.iter().enumerate().rev() {
                            steps = steps.push(
                                small_btn(step)
                                    .on_press(UiMessage::RedoTo(index + 1))
                                    .width(Length::Fill),
                            );
                            let _ = step;
                        }
                        steps = steps.push(weak("— current —"));
                        for (index, step) in derived.undo_labels.iter().enumerate() {
                            steps = steps.push(
                                small_btn(step)
                                    .on_press(UiMessage::UndoTo(index + 1))
                                    .width(Length::Fill),
                            );
                        }
                        container(scrollable(steps)).max_height(150).into()
                    },
                ));
            }
            content = content.push(separator());

            let exporting = matches!(state.export_status, SaveStatus::InProgress);
            let files = state.files_available;
            let can_export = files && !exporting && !state.export_path_draft.trim().is_empty();
            if !files {
                content = content.push(weak(NO_FILES_MESSAGE)).push(separator());
            }
            content = content
                .push(strong("Export visible items"))
                .push(weak("A \".csv\" path exports CSV, anything else JSON"))
                .push(
                    row![
                        input("export.json or export.csv", &state.export_path_draft)
                            .on_input(UiMessage::ExportPath)
                            .on_submit_maybe(can_export.then_some(UiMessage::Export))
                            .width(Length::Fill),
                        btn(if exporting { "Exporting..." } else { "Export" })
                            .on_press_maybe(can_export.then_some(UiMessage::Export)),
                    ]
                    .spacing(4)
                    .align_y(Alignment::Center),
                );
            if let Some(line) = save_status_line(&state.export_status, "Exported") {
                content = content.push(line);
            }
            content = content.push(separator());

            let importing = matches!(state.import_status, SaveStatus::InProgress);
            let can_import = files && !importing && !state.import_path_draft.trim().is_empty();
            content = content
            .push(strong("Import from..."))
            .push(weak(
                "Merges into the current map by id, doesn't replace it — reads \".csv\" as CSV, anything else as JSON",
            ))
            .push(
                row![
                    input("items.json or items.csv", &state.import_path_draft)
                        .on_input(UiMessage::ImportPath)
                        .on_submit_maybe(can_import.then_some(UiMessage::Import))
                        .width(Length::Fill),
                    btn(if importing { "Importing..." } else { "Import" })
                        .on_press_maybe(can_import.then_some(UiMessage::Import)),
                ]
                .spacing(4)
                .align_y(Alignment::Center),
            );
            if let Some(line) = save_status_line(&state.import_status, "Imported") {
                content = content.push(line);
            }
            if !state.import_report.is_empty() {
                content = content.push(
                    text(state.import_report.summary())
                        .size(12)
                        .style(danger_style),
                );
            }
            content = content.push(separator());

            let capturing = matches!(state.screenshot_status, SaveStatus::InProgress);
            let can_capture = files && !capturing && !state.screenshot_path_draft.trim().is_empty();
            content = content
                .push(strong("Screenshot"))
                .push(weak("Saves the window as currently shown, as a PNG"))
                .push(
                    row![
                        input("screenshot.png", &state.screenshot_path_draft)
                            .on_input(UiMessage::ScreenshotPath)
                            .on_submit_maybe(can_capture.then_some(UiMessage::Screenshot))
                            .width(Length::Fill),
                        btn(if capturing {
                            "Saving..."
                        } else {
                            "Save Screenshot"
                        })
                        .on_press_maybe(can_capture.then_some(UiMessage::Screenshot)),
                    ]
                    .spacing(4)
                    .align_y(Alignment::Center),
                );
            match &state.screenshot_status {
                SaveStatus::Success(bytes) => {
                    content = content.push(
                        text(format!("Saved screenshot ({bytes} bytes)"))
                            .size(12)
                            .style(success_style),
                    );
                }
                SaveStatus::Error(message) => {
                    content = content.push(text(message.as_str()).size(12).style(danger_style));
                }
                SaveStatus::Idle | SaveStatus::InProgress => {}
            }
            content = content.push(separator()).push(
                row![
                    danger_btn(format!("Clear all {}", plural(total, "item", "items")))
                        .on_press_maybe((total > 0).then_some(UiMessage::ClearAll)),
                    weak(if cfg!(target_os = "macos") {
                        "⌘Z undoes this"
                    } else {
                        "Ctrl+Z undoes this"
                    }),
                ]
                .spacing(8)
                .align_y(Alignment::Center),
            );
            content = content.push(separator());

            let host_and_model =
                !settings.ollama_host.trim().is_empty() && !settings.ollama_model.trim().is_empty();
            let generating = state.generation_request.is_some();
            let can_generate =
                !generating && host_and_model && !settings.graph_prompt.text().trim().is_empty();
            content = content
                .push(strong("Generate a graph with Ollama"))
                .push(weak(
                    "Requires a local Ollama server with the model already pulled",
                ))
                .push(field_row(
                    "Host",
                    input("http://localhost:11434", &settings.ollama_host)
                        .on_input(UiMessage::OllamaHost)
                        .width(Length::Fill),
                ))
                .push(field_row(
                    "Model",
                    input("llama3.2", &settings.ollama_model)
                        .on_input(UiMessage::OllamaModel)
                        .width(Length::Fill),
                ))
                .push(label("Describe the graph to generate:"))
                .push(
                    text_editor(&settings.graph_prompt)
                        .on_action(UiMessage::PromptAction)
                        .size(13)
                        .height(70),
                )
                .push(
                    checkbox(settings.replace_existing)
                        .label("Replace existing items (otherwise adds to them)")
                        .on_toggle(UiMessage::ReplaceExisting)
                        .size(14)
                        .text_size(13),
                )
                .push(
                    btn(if generating {
                        "Generating..."
                    } else {
                        "Generate 3D Graph"
                    })
                    .on_press_maybe(can_generate.then_some(UiMessage::Generate)),
                );
            if let Some(line) = generation_status_line(
                &state.generation_status,
                UiMessage::CancelGenerate,
                |count| {
                    let added = format!("Added {} generated", plural(count, "item", "items"));
                    match state.generation_skipped {
                        0 => added,
                        skipped => format!("{added}, skipped {skipped} unusable"),
                    }
                },
            ) {
                content = content.push(line);
            }
            content = content.push(separator());

            let suggesting = state.suggestion_request.is_some();
            let can_suggest = !suggesting
                && host_and_model
                && derived
                    .suggest_missing_count
                    .is_some_and(|missing| missing > 0);
            content = content
            .push(strong("Suggest a property with Ollama"))
            .push(weak(
                "Guesses a value for whichever current items are missing it (uses the same server/model above)",
            ))
            .push(
                input("property key, e.g. team", &state.suggest_property_key)
                    .on_input(UiMessage::SuggestKey),
            );
            if let Some(missing) = derived.suggest_missing_count {
                content = content.push(weak(format!(
                    "{missing} of {} are missing it",
                    plural(total, "item", "items")
                )));
            }
            content = content.push(
                btn(if suggesting {
                    "Suggesting..."
                } else {
                    "Suggest values"
                })
                .on_press_maybe(can_suggest.then_some(UiMessage::Suggest)),
            );
            if let Some(line) = generation_status_line(
                &state.suggestion_status,
                UiMessage::CancelSuggest,
                |count| format!("Filled in {}", plural(count, "item", "items")),
            ) {
                content = content.push(line);
            }

            content.into()
        },
    )
}

/// The top-down minimap, in its own (bottom-center) panel.
fn minimap_panel<'a>(state: &'a State, ui: &'a UiState) -> El<'a> {
    panel(
        ui,
        Panel::Minimap,
        "Minimap",
        overlay::MINIMAP_SIZE + 20.0,
        || {
            column![weak("Top-down · N up, E right"), overlay::minimap(state)]
                .spacing(4)
                .align_x(Alignment::Center)
                .into()
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn position_distance_computes_straight_line_distance() {
        let a = Position::new(0.0, 0.0, 0.0);
        let b = Position::new(3.0, 4.0, 0.0);
        assert_eq!(position_distance(a, b), 5.0);
    }

    #[test]
    fn position_distance_is_zero_for_the_same_position() {
        let a = Position::new(1.5, -2.0, 7.0);
        assert_eq!(position_distance(a, a), 0.0);
    }

    #[test]
    fn plural_formats_singular_and_plural_counts() {
        assert_eq!(plural(1, "item", "items"), "1 item");
        assert_eq!(plural(0, "item", "items"), "0 items");
        assert_eq!(plural(3, "item", "items"), "3 items");
    }

    #[test]
    fn format_number_drops_trailing_zeros() {
        assert_eq!(format_number(1.0), "1");
        assert_eq!(format_number(-2.5), "-2.5");
        assert_eq!(format_number(0.125), "0.125");
        assert_eq!(format_number(-0.0001), "0");
    }

    #[test]
    fn to_color_clamps_out_of_unit_range_components() {
        let color = to_color([-1.0, 2.0, 0.0]);
        assert!(color.r.abs() < 1e-5);
        assert!((color.g - 1.0).abs() < 1e-5);
        assert!(color.b.abs() < 1e-5);
    }

    #[test]
    fn format_range_bound_keeps_what_the_step_needs() {
        let bound = |value, step| format_range_bound(value, decimals_for_step(step));
        assert_eq!(bound(900.0, 900.0), "900");
        assert_eq!(bound(-0.5, 0.5), "-0.5");
        assert_eq!(bound(1.0, 0.5), "1");
        assert_eq!(bound(0.1 * 3.0, 0.1), "0.3");
        assert_eq!(bound(0.02, 0.03 - 0.02), "0.02");
        assert_eq!(bound(1000.25, 0.05), "1000.25");
        assert_eq!(bound(3e-9, 1e-9), "3e-9");
        assert_eq!(bound(0.0, 1e-9), "0");
        assert_eq!(bound(1.000000003, 1e-9), "1.000000003e0");
        assert_eq!(bound(1e17, 0.0), "100000000000000000");
        assert_eq!(bound(1.0, 1e-300), "1.0000000000000000e0");
    }

    #[test]
    fn a_blank_number_is_zero_and_an_unreadable_one_is_noticed() {
        assert_eq!(parse_number(" "), Some(0.0));
        let ui = UiState {
            number_drafts: [
                (NumField::NewItem(1), "-".to_owned()),
                (NumField::BulkMove(0), String::new()),
            ]
            .into(),
            ..UiState::default()
        };
        assert!(ui.numbers_readable(|field| matches!(field, NumField::BulkMove(_))));
        assert!(!ui.numbers_readable(|field| matches!(field, NumField::NewItem(_))));
    }

    #[test]
    fn show_desktop_note_respects_width_threshold_and_dismissed_flag() {
        assert!(show_desktop_note(SMALL_SCREEN_WIDTH - 1.0, false));
        assert!(!show_desktop_note(SMALL_SCREEN_WIDTH, false));
        assert!(!show_desktop_note(SMALL_SCREEN_WIDTH + 100.0, false));
        assert!(!show_desktop_note(400.0, true));
        assert!(!show_desktop_note(f32::NAN, false));
    }
}
