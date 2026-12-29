//! The `iced` application: window, orbit and free-fly camera input,
//! click-to-select / Shift-click-to-compare item picking (a Command/Ctrl-held
//! left-drag box-selects into the multi-selection instead, and
//! right/middle-drag pans in orbit mode), and the panel messages.
//!
//! The window is one [`iced::widget::Stack`]: the 3D scene (a shader
//! widget, see the `scene` module) at the bottom, the label overlay canvas
//! over it, and the panels on top. Panels are `opaque`, so a click on one
//! never also reaches the scene.

use std::collections::HashSet;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::time::Instant;

use iced::keyboard::{self, key};
use iced::mouse;
use iced::touch;
use iced::widget::{shader, stack};
use iced::{Element, Event, Length, Point, Size, Subscription, Task, Theme, event, window};

use crate::error::RendererError;
use crate::model::{ItemId, ItemMap, Position, RegionFilter};

use super::config::RenderConfig;
use super::geometry::{DEFAULT_GRADIENT_HIGH, DEFAULT_GRADIENT_LOW};
use super::message::{
    Axis, ColorTarget, Message, NumField, PropertyRole, Region, SceneInput, Shortcut, UiMessage,
};
use super::overlay;
use super::scene::SceneProgram;
use super::state::{FieldEdit, ItemField, MAX_CUBE_SCALE, MIN_CUBE_SCALE, State};
use super::ui::{self, UiState, parse_number};
use super::view_settings::ViewStore;

/// Degrees the camera turns per pixel of mouse motion — shared by orbit
/// drag and free-fly look so switching modes doesn't change feel.
const LOOK_SENSITIVITY_DEG_PER_PX: f32 = 0.3;

/// Fraction the camera zooms per "line" of scroll input, in orbit mode.
const ZOOM_SENSITIVITY: f32 = 0.1;

/// Default free-fly movement speed, in world units per second.
const DEFAULT_FLY_SPEED: f32 = 5.0;

const MIN_FLY_SPEED: f32 = 0.25;
const MAX_FLY_SPEED: f32 = 200.0;

const FLY_SPEED_SCROLL_FACTOR: f32 = 1.1;

/// Pixel-delta scroll (touchpads) per "line" of line-delta scroll.
const SCROLL_PIXELS_PER_LINE: f32 = 100.0;

/// How long a changed bookmark, preset, color or label may wait to be
/// written, so that typing or dragging doesn't write at every step.
const VIEW_SETTINGS_SAVE_INTERVAL: Duration = Duration::from_secs(1);

/// A left-click that moved the cursor less than this many pixels between
/// press and release is treated as a pick, not an orbit drag.
const CLICK_MAX_DRAG_PX: f32 = 4.0;

/// Minimum distance between two fingers (in pixels) before a pinch gesture
/// adjusts zoom, avoiding unstable ratios when fingers touch.
const MIN_PINCH_DIST_PX: f32 = 4.0;

/// Fixed upper bound on simultaneously tracked touch fingers.
const MAX_TRACKED_TOUCHES: usize = 8;

/// The most time that can elapse between two clicks, and the most either
/// can have moved from the other, for the second to count as a
/// double-click (focus the camera on whatever was just picked).
const DOUBLE_CLICK_MAX_INTERVAL: Duration = Duration::from_millis(400);
const DOUBLE_CLICK_MAX_DISTANCE_PX: f32 = CLICK_MAX_DRAG_PX;

/// The window size used when [`RenderConfig::initial_window_size`] is unset.
const DEFAULT_WINDOW_SIZE: (u32, u32) = (1280, 800);

/// The viewport's clear color in light mode.
const LIGHT_CLEAR_COLOR: wgpu::Color = wgpu::Color {
    r: 0.91,
    g: 0.92,
    b: 0.94,
    a: 1.0,
};

/// Match the current macOS appearance on launch. Other platforms keep the
/// existing dark default; the in-app Appearance control remains available.
fn initial_dark_mode() -> bool {
    #[cfg(target_os = "macos")]
    {
        std::process::Command::new("defaults")
            .args(["read", "-g", "AppleInterfaceStyle"])
            .output()
            .is_ok_and(|output| output.status.success() && output.stdout.starts_with(b"Dark"))
    }

    #[cfg(not(target_os = "macos"))]
    {
        true
    }
}

/// Opens a window and runs the viewer until it's closed, then returns
/// the final items — including any live edits (add/delete/duplicate/
/// property changes, generated items) made during the session, since
/// those only ever mutate `State`'s own in-memory copy otherwise. A
/// caller that wants them to outlive the process should persist this
/// itself (e.g. `final_items.save_to_file(path)`) — or, for the common
/// case of writing back to the file `items` was loaded from, set
/// [`RenderConfig::save_path`] instead, which also wires up a live
/// "Save" button and the platform's primary shortcut during the session,
/// and asks to save, discard or cancel when closing with unsaved changes.
/// After "discard", the returned items are the last saved ones.
///
/// `render_config` controls clear color and antialiasing; pass
/// [`RenderConfig::default`] for sane defaults.
pub fn run(
    items: ItemMap,
    window_title: &str,
    render_config: RenderConfig,
) -> Result<ItemMap, RendererError> {
    let exit_slot: Arc<Mutex<Option<ItemMap>>> = Arc::new(Mutex::new(None));
    let (width, height) = render_config
        .initial_window_size
        .unwrap_or(DEFAULT_WINDOW_SIZE);
    let window_size = Size::new(width as f32, height as f32);

    let boot_items = items.clone();
    let boot_slot = exit_slot.clone();
    let title = window_title.to_owned();
    let boot = move || {
        App::new(
            &boot_items,
            render_config.clone(),
            &title,
            window_size,
            boot_slot.clone(),
        )
    };

    let app = iced::application(boot, App::update, App::view)
        .title(App::title)
        .theme(App::theme)
        .subscription(App::subscription)
        .window_size(window_size)
        .exit_on_close_request(false)
        .antialiasing(true);
    #[cfg(not(target_arch = "wasm32"))]
    let app = app.default_font(iced::Font::with_name("Segoe UI Variable"));
    app.run()
        .map_err(|err| RendererError::Windowing(err.to_string()))?;

    // Falls back to the original items if the app never booted — there's
    // no `State` to have edited anything in that case.
    let final_items = exit_slot
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .take();
    Ok(final_items.unwrap_or(items))
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum DragMode {
    #[default]
    None,
    Orbit,
    Pan(mouse::Button),
    BoxSelect,
    /// A left-drag in free-fly mode, turning the view in place — `iced`
    /// can't grab the cursor, so looking around is drag-to-look.
    Look,
}

/// Which control scheme camera input is currently routed through.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum CameraMode {
    /// Left-click-drag orbits, right/middle-drag pans, scroll zooms; a
    /// left-click that doesn't drag picks an item instead.
    #[default]
    Orbit,
    /// Left-drag looks around and WASD/Space/Shift fly through the
    /// scene; scroll adjusts fly speed instead of zooming.
    FreeFly,
}

/// Fixed-capacity table of active touch points in scene-local coordinates.
struct TouchState {
    fingers: [Option<(touch::Finger, Point)>; MAX_TRACKED_TOUCHES],
    count: usize,
    tap_drag_px: f32,
    was_multi_touch: bool,
}

impl Default for TouchState {
    fn default() -> Self {
        Self {
            fingers: [None; MAX_TRACKED_TOUCHES],
            count: 0,
            tap_drag_px: 0.0,
            was_multi_touch: false,
        }
    }
}

impl TouchState {
    fn find_index(&self, id: touch::Finger) -> Option<usize> {
        debug_assert!(self.count <= MAX_TRACKED_TOUCHES);
        (0..self.count).find(|&i| self.fingers[i].is_some_and(|(fid, _)| fid == id))
    }

    fn first_two(&self) -> Option<(Point, Point)> {
        if self.count < 2 {
            return None;
        }
        Some((self.fingers[0]?.1, self.fingers[1]?.1))
    }

    fn press(&mut self, id: touch::Finger, position: Point) -> bool {
        debug_assert!(self.count <= MAX_TRACKED_TOUCHES);
        if let Some(index) = self.find_index(id) {
            self.fingers[index] = Some((id, position));
            return true;
        }
        if self.count >= MAX_TRACKED_TOUCHES {
            return false;
        }
        self.fingers[self.count] = Some((id, position));
        self.count += 1;
        if self.count == 1 {
            self.tap_drag_px = 0.0;
            self.was_multi_touch = false;
        } else {
            self.was_multi_touch = true;
        }
        true
    }

    fn remove(&mut self, id: touch::Finger) -> Option<Point> {
        let index = self.find_index(id)?;
        let position = self.fingers[index]?.1;
        for i in index..(self.count - 1) {
            self.fingers[i] = self.fingers[i + 1];
        }
        self.count -= 1;
        self.fingers[self.count] = None;
        Some(position)
    }

    fn clear(&mut self) {
        self.fingers = [None; MAX_TRACKED_TOUCHES];
        self.count = 0;
        self.tap_drag_px = 0.0;
        self.was_multi_touch = false;
    }
}

/// Raw input bookkeeping: drags, clicks, held keys, active touches.
struct Input {
    drag_mode: DragMode,
    /// The cursor's last viewport-space position.
    last_cursor: Option<Point>,
    /// Total cursor movement since the current orbit drag started — used
    /// to tell an orbit drag apart from a click-to-pick.
    drag_distance_px: f32,
    /// When and where the most recent pick-click landed, compared against
    /// the next one to detect a double-click.
    last_click: Option<(Instant, Point)>,
    camera_mode: CameraMode,
    /// Movement keys held, for continuous per-frame free-fly movement.
    pressed_keys: HashSet<key::Code>,
    modifiers: keyboard::Modifiers,
    /// Free-fly speed in world units/second; adjustable via scroll.
    fly_speed: f32,
    last_frame: Instant,
    touch: TouchState,
}

impl Default for Input {
    fn default() -> Self {
        Self {
            drag_mode: DragMode::None,
            last_cursor: None,
            drag_distance_px: 0.0,
            last_click: None,
            camera_mode: CameraMode::Orbit,
            pressed_keys: HashSet::new(),
            modifiers: keyboard::Modifiers::empty(),
            fly_speed: DEFAULT_FLY_SPEED,
            last_frame: Instant::now(),
            touch: TouchState::default(),
        }
    }
}

/// Maps held movement keys to free-fly axes.
fn fly_input_axes(pressed_keys: &HashSet<key::Code>) -> (f32, f32, f32) {
    let held = |code| pressed_keys.contains(&code) as i8;
    let forward = (held(key::Code::KeyW) - held(key::Code::KeyS)) as f32;
    let right = (held(key::Code::KeyD) - held(key::Code::KeyA)) as f32;
    let down = held(key::Code::ShiftLeft) | held(key::Code::ShiftRight);
    let up = (held(key::Code::Space) - down) as f32;

    (forward, right, up)
}

/// Whether `code` moves the camera in free-fly mode, going by the key's place
/// on the keyboard rather than by its letter.
fn is_movement_key(code: key::Code) -> bool {
    matches!(
        code,
        key::Code::KeyW
            | key::Code::KeyA
            | key::Code::KeyS
            | key::Code::KeyD
            | key::Code::Space
            | key::Code::ShiftLeft
            | key::Code::ShiftRight
    )
}

/// Asks whether a text field has the focus before `shortcut` does anything.
fn unless_typing(shortcut: Shortcut) -> Task<Message> {
    use iced::advanced::widget::{operate, operation::focusable};
    operate(focusable::count())
        .map(move |fields| Message::Shortcut(shortcut, fields.focused.is_some()))
}

/// Whether a non-Shift modifier (Ctrl, Alt, or Super/Cmd) is held, which
/// suppresses plain single-key viewport shortcuts like `R`, `F`, or `1`–`9`.
fn has_shortcut_blocker(modifiers: keyboard::Modifiers) -> bool {
    modifiers.control() || modifiers.alt() || modifiers.logo()
}

/// Symmetric, positive zoom multiplier for `scroll_lines`.
fn zoom_factor_for_scroll(scroll_lines: f32) -> f32 {
    (1.0 - ZOOM_SENSITIVITY).powf(scroll_lines.clamp(-20.0, 20.0))
}

/// The `State::goto_bookmark` index a top-row digit key jumps to (`1`
/// selects bookmark 0, ..., `9` selects bookmark 8), or `None` for any
/// other key.
fn bookmark_index_for_key(code: key::Code) -> Option<usize> {
    match code {
        key::Code::Digit1 => Some(0),
        key::Code::Digit2 => Some(1),
        key::Code::Digit3 => Some(2),
        key::Code::Digit4 => Some(3),
        key::Code::Digit5 => Some(4),
        key::Code::Digit6 => Some(5),
        key::Code::Digit7 => Some(6),
        key::Code::Digit8 => Some(7),
        key::Code::Digit9 => Some(8),
        _ => None,
    }
}

/// Whether a pick-click landing at `position` at time `now` counts as a
/// double-click on `last` (the previous pick-click, if any) — close
/// enough in both time and screen distance.
fn is_double_click(now: Instant, position: Point, last: Option<(Instant, Point)>) -> bool {
    last.is_some_and(|(time, previous)| {
        now.duration_since(time) <= DOUBLE_CLICK_MAX_INTERVAL
            && position.distance(previous) <= DOUBLE_CLICK_MAX_DISTANCE_PX
    })
}

/// Converts an orbit drag's cursor delta into `Camera::orbit`'s
/// `(delta_yaw_deg, delta_pitch_deg)`. Both axes keep `dx`/`dy`'s own
/// sign so content tracks the cursor — the standard trackball feel.
fn orbit_delta_deg(dx: f32, dy: f32) -> (f32, f32) {
    (
        dx * LOOK_SENSITIVITY_DEG_PER_PX,
        dy * LOOK_SENSITIVITY_DEG_PER_PX,
    )
}

/// Clears input that would otherwise get stuck on focus loss (e.g.
/// Alt-Tab) mid-drag or mid-flight.
fn clear_stuck_input_on_focus_loss(input: &mut Input) {
    input.pressed_keys.clear();
    input.modifiers = keyboard::Modifiers::empty();
    input.drag_mode = DragMode::None;
    input.last_cursor = None;
    input.touch.clear();
}

/// Scroll input as "lines", whichever unit the device reports in.
fn scroll_lines(delta: mouse::ScrollDelta) -> f32 {
    match delta {
        mouse::ScrollDelta::Lines { y, .. } => y,
        mouse::ScrollDelta::Pixels { y, .. } => y / SCROLL_PIXELS_PER_LINE,
    }
}

/// Messages that only move the camera, hover, or track input — handled
/// without the undo snapshot/diff and the derived-data refresh every
/// other message gets.
fn is_light(message: &Message) -> bool {
    match message {
        Message::Tick(_)
        | Message::SaveViewSettings
        | Message::ModifiersChanged(_)
        | Message::WindowResized(_)
        | Message::WindowUnfocused => true,
        Message::Scene(input) => matches!(
            input.event,
            Event::Mouse(
                mouse::Event::CursorMoved { .. }
                    | mouse::Event::CursorEntered
                    | mouse::Event::WheelScrolled { .. }
            ) | Event::Touch(touch::Event::FingerMoved { .. })
                | Event::Keyboard(
                    keyboard::Event::KeyReleased { .. } | keyboard::Event::ModifiersChanged(_)
                )
        ),
        _ => false,
    }
}

/// The item field `message` types into, if it's that kind of message.
fn field_edit(message: &Message, selected: Option<&ItemId>) -> Option<FieldEdit> {
    let Message::Ui(message) = message else {
        return None;
    };
    let field = match message {
        UiMessage::ItemNameChanged(_) => ItemField::Name,
        UiMessage::ItemTagChanged(_) => ItemField::Tag,
        UiMessage::ItemPropertyChanged(key, _) => ItemField::Property(key.clone()),
        UiMessage::NumberEdited(NumField::ItemPosition(axis), _) => ItemField::Position(*axis),
        _ => return None,
    };
    Some(FieldEdit {
        item: selected?.clone(),
        field,
    })
}

struct App {
    state: State,
    ui: UiState,
    input: Input,
    fullscreen: bool,
    /// Receives the final items when the window closes — how [`run`]
    /// gets them back out of the `iced` event loop.
    exit_slot: Arc<Mutex<Option<ItemMap>>>,
}

impl Drop for App {
    fn drop(&mut self) {
        self.state.save_view_settings();
        let mut slot = self
            .exit_slot
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if slot.is_none() {
            *slot = Some(self.state.exit_items());
        }
    }
}

impl App {
    fn new(
        items: &ItemMap,
        render_config: RenderConfig,
        window_title: &str,
        window_size: Size,
        exit_slot: Arc<Mutex<Option<ItemMap>>>,
    ) -> Self {
        let mut state = State::new(
            items,
            render_config,
            window_title,
            (window_size.width, window_size.height),
        );
        state.dark_mode = initial_dark_mode();
        state.refresh();

        Self {
            state,
            ui: UiState::default(),
            input: Input::default(),
            fullscreen: false,
            exit_slot,
        }
    }

    fn title(&self) -> String {
        self.state.title()
    }

    fn theme(&self) -> Theme {
        ui::theme(self.state.dark_mode)
    }

    /// Whether the camera is moving on its own this frame — a transition,
    /// or held free-fly keys — so a frame subscription should drive it.
    fn animating(&self) -> bool {
        self.state.is_transitioning_camera()
            || (self.input.camera_mode == CameraMode::FreeFly
                && fly_input_axes(&self.input.pressed_keys) != (0.0, 0.0, 0.0))
    }

    fn subscription(&self) -> Subscription<Message> {
        let mut subscriptions = vec![
            window::close_requests().map(Message::CloseRequested),
            event::listen_with(|event, _status, _window| match event {
                Event::Window(window::Event::Resized(size)) => Some(Message::WindowResized(size)),
                Event::Window(window::Event::Unfocused) => Some(Message::WindowUnfocused),
                Event::Keyboard(keyboard::Event::ModifiersChanged(modifiers)) => {
                    Some(Message::ModifiersChanged(modifiers))
                }
                _ => None,
            }),
        ];
        if self.animating() {
            subscriptions.push(window::frames().map(Message::Tick));
        }
        if self
            .state
            .view_store
            .as_ref()
            .is_some_and(ViewStore::is_pending)
        {
            subscriptions.push(
                iced::time::every(VIEW_SETTINGS_SAVE_INTERVAL).map(|_| Message::SaveViewSettings),
            );
        }
        Subscription::batch(subscriptions)
    }

    fn view(&self) -> Element<'_, Message> {
        let state = &self.state;
        let dragging = !matches!(self.input.drag_mode, DragMode::None | DragMode::BoxSelect);
        let scene = shader(SceneProgram {
            geometry: state.geometry.clone(),
            camera: state.camera.uniform(),
            clear_color: if state.dark_mode {
                state.dark_clear_color
            } else {
                LIGHT_CLEAR_COLOR
            },
            sample_count: state.sample_count,
            cube_scale: state.cube_scale,
            pointer: state.hovered_id.is_some(),
            grabbing: dragging,
        })
        .width(Length::Fill)
        .height(Length::Fill);

        stack![
            scene,
            overlay::scene_overlay(state),
            ui::panels(state, &self.ui).map(Message::Ui),
        ]
        .width(Length::Fill)
        .height(Length::Fill)
        .into()
    }

    fn update(&mut self, message: Message) -> Task<Message> {
        if is_light(&message) {
            return self.handle(message);
        }
        let selected_before = self.state.selected_id.clone();
        let position_before = self.selected_position();
        let edit = field_edit(&message, selected_before.as_ref());
        let typing_number = matches!(message, Message::Ui(UiMessage::NumberEdited(..)));
        if matches!(message, Message::Ui(_)) && edit.is_none() {
            self.state.end_field_edit();
        }
        let baseline = self.state.begin_change();
        let task = self.handle(message);
        self.state.finish_change(baseline, edit);
        self.state.track_view_settings();
        if self.state.selected_id != selected_before
            || (!typing_number && self.selected_position() != position_before)
        {
            // Position drafts belong to whichever item was selected, and to
            // where it was before an undo, say.
            self.ui
                .clear_number_drafts(|field| matches!(field, NumField::ItemPosition(_)));
        }
        task
    }

    fn selected_position(&self) -> Option<Position> {
        let id = self.state.selected_id.as_ref()?;
        let item = self.state.items.iter().find(|item| item.id() == id)?;
        Some(item.position())
    }

    /// Closes window `id`, if given, handing the items back to [`run`].
    fn close(&mut self, id: Option<window::Id>) -> Task<Message> {
        let Some(id) = id else {
            return Task::none();
        };
        self.state.discard_view_changes();
        self.state.save_view_settings();
        *self
            .exit_slot
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(self.state.exit_items());
        window::close(id)
    }

    fn handle(&mut self, message: Message) -> Task<Message> {
        match message {
            Message::Scene(input) => return self.handle_scene(input),
            Message::ModifiersChanged(modifiers) => self.input.modifiers = modifiers,
            Message::WindowUnfocused => {
                if self.input.camera_mode == CameraMode::FreeFly {
                    self.exit_free_fly();
                }
                if self.input.drag_mode == DragMode::BoxSelect {
                    self.state.cancel_box_select();
                }
                clear_stuck_input_on_focus_loss(&mut self.input);
                self.state.update_hover(None);
            }
            Message::WindowResized(size) => self.state.set_viewport(size.width, size.height),
            Message::CloseRequested(id) => {
                if self.input.camera_mode == CameraMode::FreeFly {
                    self.exit_free_fly();
                }
                let id = self.state.request_close(id);
                return self.close(id);
            }
            Message::Tick(now) => self.tick(now),
            Message::SaveViewSettings => self.state.save_view_settings(),
            Message::Ui(message) => return self.handle_ui(message),
            Message::GenerationFinished(id, result) => self.state.finish_generation(id, result),
            Message::SuggestionFinished(id, result) => self.state.finish_suggestion(id, result),
            Message::SaveFinished(result) => {
                self.state.finish_save(result);
                let id = self.state.resume_close();
                return self.close(id);
            }
            Message::ExportFinished(result) => {
                self.state.finish_export(result);
                let id = self.state.resume_close();
                return self.close(id);
            }
            Message::ImportFinished(result) => self.state.finish_import(result),
            Message::ScreenshotCaptured(screenshot) => {
                return self.state.save_screenshot(screenshot);
            }
            Message::ScreenshotSaved(result) => {
                self.state.finish_screenshot(result);
                let id = self.state.resume_close();
                return self.close(id);
            }
            Message::Shortcut(shortcut, typing) => {
                if !typing && self.state.prompt.is_none() {
                    match shortcut {
                        Shortcut::CycleSelection { forward } => {
                            self.state.cycle_selection(forward);
                        }
                        Shortcut::Duplicate => self.state.duplicate_selected(),
                    }
                }
            }
        }
        Task::none()
    }

    /// One animation frame: advance a camera transition and free-fly
    /// movement by the time since the last one.
    fn tick(&mut self, now: Instant) {
        let dt = now
            .saturating_duration_since(self.input.last_frame)
            .as_secs_f32()
            .min(0.1);
        self.input.last_frame = now;

        self.state.advance_camera_transition();

        if self.input.camera_mode == CameraMode::FreeFly {
            let (forward, right, up) = fly_input_axes(&self.input.pressed_keys);
            let magnitude = (forward * forward + right * right + up * up).sqrt();
            if magnitude > 0.0 {
                let distance = self.input.fly_speed * dt / magnitude;
                self.state
                    .fly_camera(forward * distance, right * distance, up * distance);
            }
        }
    }

    fn exit_free_fly(&mut self) {
        self.input.camera_mode = CameraMode::Orbit;
        self.input.drag_mode = DragMode::None;
        self.input.pressed_keys.clear();
        self.state.set_free_fly_hud(None);
    }

    fn toggle_camera_mode(&mut self) {
        match self.input.camera_mode {
            CameraMode::Orbit => {
                if self.input.drag_mode == DragMode::BoxSelect {
                    self.state.cancel_box_select();
                }
                self.input.drag_mode = DragMode::None;
                self.input.pressed_keys.clear();
                self.input.last_frame = Instant::now();
                self.state.update_hover(None);
                self.input.camera_mode = CameraMode::FreeFly;
                self.state.set_free_fly_hud(Some(self.input.fly_speed));
            }
            CameraMode::FreeFly => self.exit_free_fly(),
        }
    }

    fn handle_scene(&mut self, input: SceneInput) -> Task<Message> {
        let SceneInput {
            event,
            position,
            over_scene,
            viewport,
        } = input;
        self.state.set_viewport(viewport.width, viewport.height);
        match event {
            Event::Keyboard(event) => return self.handle_keyboard(event),
            Event::Mouse(event) => self.handle_mouse(event, position, over_scene),
            Event::Touch(event) => self.handle_touch(event, over_scene),
            _ => {}
        }
        Task::none()
    }

    fn handle_mouse(&mut self, event: mouse::Event, position: Option<Point>, over_scene: bool) {
        let input = &mut self.input;
        let free_fly = input.camera_mode == CameraMode::FreeFly;
        match event {
            mouse::Event::CursorMoved { .. } => {
                let Some(position) = position else {
                    return;
                };
                let delta = input
                    .last_cursor
                    .map(|last| (position.x - last.x, position.y - last.y));
                match input.drag_mode {
                    DragMode::BoxSelect => self.state.update_box_select(position.x, position.y),
                    DragMode::Pan(_) => {
                        if let Some((dx, dy)) = delta {
                            self.state.pan_camera(dx, dy);
                        }
                    }
                    DragMode::Orbit => {
                        if let Some((dx, dy)) = delta {
                            input.drag_distance_px += dx.hypot(dy);
                            let (yaw, pitch) = orbit_delta_deg(dx, dy);
                            self.state.orbit_camera(yaw, pitch);
                        }
                    }
                    DragMode::Look => {
                        if let Some((dx, dy)) = delta {
                            self.state.look_camera(
                                dx * LOOK_SENSITIVITY_DEG_PER_PX,
                                dy * LOOK_SENSITIVITY_DEG_PER_PX,
                            );
                        }
                    }
                    DragMode::None => {
                        let hover = (over_scene && !free_fly).then_some((position.x, position.y));
                        self.state.update_hover(hover);
                    }
                }
                input.last_cursor = Some(position);
            }

            mouse::Event::CursorLeft => {
                if input.drag_mode == DragMode::BoxSelect {
                    self.state.cancel_box_select();
                }
                input.drag_mode = DragMode::None;
                input.last_cursor = None;
                self.state.update_hover(None);
            }

            mouse::Event::ButtonPressed(button) => {
                if !over_scene || input.drag_mode != DragMode::None {
                    return;
                }
                if let Some(position) = position {
                    input.last_cursor = Some(position);
                }
                match (button, free_fly) {
                    (mouse::Button::Left, true) => input.drag_mode = DragMode::Look,
                    (mouse::Button::Left, false) => {
                        self.state.update_hover(None);
                        if input.modifiers.command()
                            && let Some(position) = position
                        {
                            input.drag_mode = DragMode::BoxSelect;
                            self.state.start_box_select(position.x, position.y);
                        } else {
                            input.drag_mode = DragMode::Orbit;
                            input.drag_distance_px = 0.0;
                        }
                    }
                    (mouse::Button::Right | mouse::Button::Middle, false) => {
                        input.drag_mode = DragMode::Pan(button);
                        self.state.update_hover(None);
                    }
                    _ => {}
                }
            }

            mouse::Event::ButtonReleased(button) => {
                let hover_after = || {
                    position
                        .filter(|_| over_scene && !free_fly)
                        .map(|p| (p.x, p.y))
                };
                match (input.drag_mode, button) {
                    (DragMode::BoxSelect, mouse::Button::Left) => {
                        input.drag_mode = DragMode::None;
                        self.state.finish_box_select();
                        self.state.update_hover(hover_after());
                    }
                    (DragMode::Orbit, mouse::Button::Left) => {
                        input.drag_mode = DragMode::None;
                        self.handle_click_release(position);
                        self.state.update_hover(hover_after());
                    }
                    (DragMode::Look, mouse::Button::Left) => input.drag_mode = DragMode::None,
                    (DragMode::Pan(held), _) if held == button => {
                        input.drag_mode = DragMode::None;
                        self.state.update_hover(hover_after());
                    }
                    _ => {}
                }
            }

            mouse::Event::WheelScrolled { delta } => {
                if !over_scene && !free_fly {
                    return;
                }
                let lines = scroll_lines(delta);
                if !lines.is_finite() || lines == 0.0 {
                    return;
                }
                if free_fly {
                    input.fly_speed = (input.fly_speed * FLY_SPEED_SCROLL_FACTOR.powf(lines))
                        .clamp(MIN_FLY_SPEED, MAX_FLY_SPEED);
                    self.state.set_free_fly_hud(Some(input.fly_speed));
                } else {
                    self.state.zoom_camera(zoom_factor_for_scroll(lines));
                }
            }

            mouse::Event::CursorEntered => {}
        }
    }

    /// A left-click release in orbit mode: if the cursor barely moved
    /// since the press, it's a pick rather than an orbit drag. Shift held
    /// picks the comparison item instead of the primary one.
    fn handle_click_release(&mut self, position: Option<Point>) {
        if self.input.drag_distance_px > CLICK_MAX_DRAG_PX {
            self.input.last_click = None;
            return;
        }
        let Some(position) = position.or(self.input.last_cursor) else {
            return;
        };

        let shift_held = self.input.modifiers.shift();
        self.state
            .pick_and_select(position.x, position.y, shift_held);
        if shift_held {
            self.input.last_click = None;
            return;
        }

        let now = Instant::now();
        if is_double_click(now, position, self.input.last_click) {
            self.input.last_click = None;
            self.state.focus_on_selected();
        } else {
            self.input.last_click = Some((now, position));
        }
    }

    fn handle_touch(&mut self, event: touch::Event, over_scene: bool) {
        match event {
            touch::Event::FingerPressed { id, position } => {
                if !over_scene {
                    return;
                }
                if self.input.drag_mode == DragMode::BoxSelect {
                    self.state.cancel_box_select();
                }
                self.input.drag_mode = DragMode::None;
                self.input.last_cursor = None;
                if self.input.touch.press(id, position) && self.input.touch.count == 1 {
                    self.state.update_hover(None);
                }
            }
            touch::Event::FingerMoved { id, position } => {
                self.handle_touch_move(id, position);
            }
            touch::Event::FingerLifted { id, position } => {
                if self.input.touch.remove(id).is_none() {
                    return;
                }
                let is_tap = self.input.touch.count == 0
                    && !self.input.touch.was_multi_touch
                    && self.input.touch.tap_drag_px <= CLICK_MAX_DRAG_PX;
                if is_tap {
                    self.input.drag_distance_px = self.input.touch.tap_drag_px;
                    self.handle_click_release(Some(position));
                }
            }
            touch::Event::FingerLost { id, .. } => {
                let _ = self.input.touch.remove(id);
            }
        }
    }

    fn handle_touch_move(&mut self, id: touch::Finger, position: Point) {
        let Some(index) = self.input.touch.find_index(id) else {
            return;
        };
        if self.input.touch.count == 1 {
            let Some((_, previous)) = self.input.touch.fingers[index] else {
                return;
            };
            let (dx, dy) = (position.x - previous.x, position.y - previous.y);
            self.input.touch.fingers[index] = Some((id, position));
            self.input.touch.tap_drag_px += dx.hypot(dy);
            let (yaw, pitch) = orbit_delta_deg(dx, dy);
            match self.input.camera_mode {
                CameraMode::Orbit => self.state.orbit_camera(yaw, pitch),
                CameraMode::FreeFly => self.state.look_camera(yaw, pitch),
            }
            return;
        }
        let Some((a0, b0)) = self.input.touch.first_two() else {
            return;
        };
        self.input.touch.fingers[index] = Some((id, position));
        let Some((a1, b1)) = self.input.touch.first_two() else {
            return;
        };
        if self.input.camera_mode != CameraMode::Orbit {
            return;
        }
        let m0 = Point::new((a0.x + b0.x) * 0.5, (a0.y + b0.y) * 0.5);
        let m1 = Point::new((a1.x + b1.x) * 0.5, (a1.y + b1.y) * 0.5);
        self.state.pan_camera(m1.x - m0.x, m1.y - m0.y);
        let d0 = a0.distance(b0);
        let d1 = a1.distance(b1);
        if d0.is_finite() && d1.is_finite() && d0 >= MIN_PINCH_DIST_PX && d1 >= MIN_PINCH_DIST_PX {
            let factor = (d0 / d1).clamp(0.5, 2.0);
            debug_assert!(factor.is_finite() && factor > 0.0);
            self.state.zoom_camera(factor);
        }
    }

    fn handle_keyboard(&mut self, event: keyboard::Event) -> Task<Message> {
        // The letter on the key, or on a keyboard without Latin letters the
        // one that a US keyboard has there.
        let (physical_key, letter, modifiers, repeat) = match event {
            keyboard::Event::KeyPressed {
                key,
                physical_key,
                modifiers,
                repeat,
                ..
            } => {
                let letter = key.to_latin(physical_key).map(|c| c.to_ascii_lowercase());
                (physical_key, letter, modifiers, repeat)
            }
            keyboard::Event::KeyReleased { physical_key, .. } => {
                if let key::Physical::Code(code) = physical_key {
                    self.input.pressed_keys.remove(&code);
                }
                return Task::none();
            }
            keyboard::Event::ModifiersChanged(modifiers) => {
                self.input.modifiers = modifiers;
                return Task::none();
            }
        };
        self.input.modifiers = modifiers;
        let key::Physical::Code(code) = physical_key else {
            return Task::none();
        };

        if self.state.prompt.is_some() {
            if code == key::Code::Escape && !repeat {
                self.state.prompt = None;
            }
            return Task::none();
        }

        if self.input.camera_mode == CameraMode::FreeFly && code == key::Code::Escape && !repeat {
            self.exit_free_fly();
            return Task::none();
        }

        if modifiers.command() {
            match letter {
                Some('s') if !repeat => return self.state.save_to_disk(),
                Some('z') if modifiers.shift() => self.state.redo(),
                Some('z') => self.state.undo(),
                Some('y') => self.state.redo(),
                Some('a') if !repeat => self.state.select_all_visible_items(),
                Some('d') if !repeat => return unless_typing(Shortcut::Duplicate),
                _ => {}
            }
            return Task::none();
        }

        let blocked = has_shortcut_blocker(modifiers);
        let flying = self.input.camera_mode == CameraMode::FreeFly && is_movement_key(code);
        if !blocked && !repeat && !flying {
            match letter {
                Some('f') => {
                    self.toggle_camera_mode();
                    return Task::none();
                }
                Some('r') => {
                    self.state.reset_camera();
                    return Task::none();
                }
                Some('h') => {
                    self.state.toggle_help();
                    return Task::none();
                }
                _ => {}
            }
            match code {
                key::Code::F11 => {
                    self.fullscreen = !self.fullscreen;
                    let mode = if self.fullscreen {
                        window::Mode::Fullscreen
                    } else {
                        window::Mode::Windowed
                    };
                    return window::latest().and_then(move |id| window::set_mode(id, mode));
                }
                key::Code::Delete | key::Code::Backspace => {
                    self.state.delete_selected();
                    return Task::none();
                }
                key::Code::Escape => {
                    self.state.handle_escape();
                    return Task::none();
                }
                key::Code::Tab => {
                    let forward = !modifiers.shift();
                    return unless_typing(Shortcut::CycleSelection { forward });
                }
                _ => {}
            }
            if let Some(index) = bookmark_index_for_key(code) {
                self.state.goto_bookmark(index);
                return Task::none();
            }
        }

        if is_movement_key(code) {
            if self.input.pressed_keys.is_empty() {
                self.input.last_frame = Instant::now();
            }
            self.input.pressed_keys.insert(code);
        }
        Task::none()
    }

    fn set_number(&mut self, field: &NumField, value: f32) {
        let state = &mut self.state;
        match *field {
            NumField::NewItem(axis) => {
                let form = &mut state.new_item_form;
                *[&mut form.x, &mut form.y, &mut form.z][axis.min(2)] = value;
            }
            NumField::BulkMove(axis) => {
                let form = &mut state.bulk_edit_form;
                *[&mut form.dx, &mut form.dy, &mut form.dz][axis.min(2)] = value;
                form.move_error = None;
            }
            NumField::ItemPosition(axis) => {
                if let Some(item) = state.selected_item_mut() {
                    let position = item.position_mut();
                    *[&mut position.x, &mut position.y, &mut position.z][axis.min(2)] = value;
                }
            }
        }
    }

    fn handle_ui(&mut self, message: UiMessage) -> Task<Message> {
        // A field that had focus when the prompt opened still gets keys.
        if self.state.prompt.is_some()
            && !matches!(
                message,
                UiMessage::PromptConfirm | UiMessage::PromptDiscard | UiMessage::PromptCancel
            )
        {
            return Task::none();
        }
        let state = &mut self.state;
        match message {
            UiMessage::TogglePanel(panel) => self.ui.toggle_panel(panel),
            UiMessage::ToggleSection(section) => self.ui.toggle_section(section),
            UiMessage::ToggleHelp => state.toggle_help(),
            UiMessage::DismissViewNotice => {
                if let Some(store) = &mut state.view_store {
                    store.notice = None;
                    store.error = None;
                }
            }
            UiMessage::DismissDesktopNote => self.ui.desktop_note_dismissed = true,

            // Search
            UiMessage::SearchChanged(query) => state.search_query = query,
            UiMessage::ShowItemLabels(show) => state.show_item_labels = show,
            UiMessage::ShowCompass(show) => state.show_compass = show,
            UiMessage::ShowConnections(show) => state.show_connections = show,
            UiMessage::CubeScale(scale) => {
                state.cube_scale = scale.clamp(MIN_CUBE_SCALE, MAX_CUBE_SCALE);
            }
            UiMessage::ResetAllFilters => state.reset_all_filters(),
            UiMessage::PresetNameChanged(name) => state.filter_preset_name_draft = name,
            UiMessage::SavePreset => {
                let name = std::mem::take(&mut state.filter_preset_name_draft);
                state.save_filter_preset(&name);
            }
            UiMessage::ApplyPreset(index) => state.apply_filter_preset(index),
            UiMessage::RemovePreset(index) => state.remove_filter_preset(index),

            // Regions / axis labels
            UiMessage::RegionToggled(region, checked) => {
                *region_flag(&mut state.filter, region) = checked;
            }
            UiMessage::RegionOnly(region) => isolate_region(&mut state.filter, region),
            UiMessage::RegionLabelChanged(region, label) => {
                let labels = &mut state.region_labels;
                let slot = match region {
                    Region::NorthEast => &mut labels.north_east,
                    Region::NorthWest => &mut labels.north_west,
                    Region::SouthEast => &mut labels.south_east,
                    Region::SouthWest => &mut labels.south_west,
                    Region::Up => &mut labels.up,
                    Region::Down => &mut labels.down,
                };
                *slot = label;
            }
            UiMessage::ShowAllRegions => state.filter = RegionFilter::default(),
            UiMessage::ShowAxisLabelEditor(show) => state.show_axis_labels_panel = show,
            UiMessage::AxisLabelChanged(axis, label) => {
                let labels = &mut state.axis_labels;
                let slot = match axis {
                    Axis::East => &mut labels.east,
                    Axis::West => &mut labels.west,
                    Axis::North => &mut labels.north,
                    Axis::South => &mut labels.south,
                    Axis::Up => &mut labels.up,
                    Axis::Down => &mut labels.down,
                };
                *slot = label;
            }

            // Items list, bulk edit, add item
            UiMessage::ItemRowClicked(id) | UiMessage::MinimapClicked(id) => {
                let modifiers = self.input.modifiers;
                state.click_item_row(id, modifiers.command(), modifiers.shift());
            }
            UiMessage::BulkDelete => state.delete_multi(),
            UiMessage::MultiFocus => state.focus_multi(),
            UiMessage::MultiClear => state.clear_multi(),
            UiMessage::BulkTagChanged(tag) => state.bulk_edit_form.tag = tag,
            UiMessage::BulkSetTag => state.apply_bulk_tag(),
            UiMessage::BulkPropertyKeyChanged(key) => state.bulk_edit_form.property_key = key,
            UiMessage::BulkPropertyValueChanged(value) => {
                state.bulk_edit_form.property_value = value;
            }
            UiMessage::BulkSetProperty => state.apply_bulk_property(),
            UiMessage::BulkMove => {
                let is_offset = |field: &NumField| matches!(field, NumField::BulkMove(_));
                if self.ui.numbers_readable(is_offset) && state.apply_bulk_move() {
                    self.ui.clear_number_drafts(is_offset);
                }
            }
            UiMessage::NumberEdited(field, text) => {
                if let Some(value) = parse_number(&text) {
                    self.set_number(&field, value);
                }
                self.ui.number_drafts.insert(field, text);
            }
            UiMessage::NumberSubmitted(field) => {
                // An item's position shows again what it is. In a form, text
                // that isn't a number stays, and keeps the form from being used.
                if matches!(field, NumField::ItemPosition(_))
                    || self.ui.numbers_readable(|other| *other == field)
                {
                    self.ui.number_drafts.remove(&field);
                }
            }
            UiMessage::NewItemName(name) => state.new_item_form.name = name,
            UiMessage::NewItemTag(tag) => state.new_item_form.tag = tag,
            UiMessage::AddItem => {
                let is_coordinate = |field: &NumField| matches!(field, NumField::NewItem(_));
                if self.ui.numbers_readable(is_coordinate) {
                    state.add_item_from_form();
                    self.ui.clear_number_drafts(is_coordinate);
                }
            }

            // Properties
            UiMessage::PropertyChoice(role, choice) => {
                let key = choice.key();
                match role {
                    PropertyRole::ColorBy => state.color_by_property = key,
                    PropertyRole::SizeBy => state.size_by_property = key,
                    PropertyRole::GroupBy => state.group_by_property = key,
                }
            }
            UiMessage::TagHiddenToggled(tag) => {
                if !state.hidden_tags.remove(&tag) {
                    state.hidden_tags.insert(tag);
                }
            }
            UiMessage::TagDraftChanged(tag, draft) => {
                state.tag_name_drafts.insert(tag, draft);
            }
            UiMessage::TagRenameSubmitted(tag) => state.rename_tag(&tag),
            UiMessage::ToggleColorEditor(target) => self.ui.toggle_color_editor(target),
            UiMessage::ColorEdited(target, rgb) => match target {
                ColorTarget::Tag(tag) => {
                    state.custom_colors.insert(tag, rgb);
                }
                ColorTarget::PropertyValue(key, value) => {
                    state
                        .property_value_colors
                        .entry(key)
                        .or_default()
                        .insert(value, rgb);
                }
                ColorTarget::GradientLow(key) => {
                    let mut style = state.gradient_styles.get(&key).copied().unwrap_or_default();
                    style.low = rgb;
                    state.set_gradient_style(&key, style);
                }
                ColorTarget::GradientHigh(key) => {
                    let mut style = state.gradient_styles.get(&key).copied().unwrap_or_default();
                    style.high = rgb;
                    state.set_gradient_style(&key, style);
                }
            },
            UiMessage::ColorReset(target) => {
                match &target {
                    ColorTarget::Tag(tag) => {
                        state.custom_colors.remove(tag);
                    }
                    ColorTarget::PropertyValue(key, value) => {
                        if let Some(colors) = state.property_value_colors.get_mut(key) {
                            colors.remove(value);
                        }
                    }
                    ColorTarget::GradientLow(key) => {
                        let mut style = state.gradient_styles.get(key).copied().unwrap_or_default();
                        style.low = DEFAULT_GRADIENT_LOW;
                        state.set_gradient_style(key, style);
                    }
                    ColorTarget::GradientHigh(key) => {
                        let mut style = state.gradient_styles.get(key).copied().unwrap_or_default();
                        style.high = DEFAULT_GRADIENT_HIGH;
                        state.set_gradient_style(key, style);
                    }
                }
                if self.ui.color_editor.as_ref() == Some(&target) {
                    self.ui.color_editor = None;
                }
            }
            UiMessage::PropertyValueHiddenToggled(key, value) => {
                let hidden = state.hidden_property_values.entry(key).or_default();
                if !hidden.remove(&value) {
                    hidden.insert(value);
                }
            }
            UiMessage::PropertyValueDraftChanged(key, value, draft) => {
                state
                    .property_value_drafts
                    .entry(key)
                    .or_default()
                    .insert(value, draft);
            }
            UiMessage::PropertyValueRenameSubmitted(key, value) => {
                state.rename_property_value(&key, &value);
            }
            UiMessage::PropertyKeyDraftChanged(key, draft) => {
                state.property_key_drafts.insert(key, draft);
            }
            UiMessage::PropertyKeyRenameSubmitted(key) => state.rename_property_key(&key),
            UiMessage::BucketHiddenToggled(key, bounds) => state.toggle_bucket(&key, bounds),
            UiMessage::BucketCountStep(key, delta) => state.step_bucket_count(&key, delta),
            UiMessage::GradientContrast(key, contrast) => {
                let mut style = state.gradient_styles.get(&key).copied().unwrap_or_default();
                style.contrast = contrast;
                state.set_gradient_style(&key, style);
            }
            UiMessage::GradientReset(key) => state.set_gradient_style(&key, Default::default()),

            // Inspector
            UiMessage::EditSelected(editing) => state.editing_selected = editing,
            UiMessage::Focus => state.focus_on_selected(),
            UiMessage::Duplicate => state.duplicate_selected(),
            UiMessage::ClearSelection => state.clear_selection(),
            UiMessage::DeleteSelected => state.delete_selected(),
            UiMessage::ItemNameChanged(name) => {
                if let Some(item) = state.selected_item_mut() {
                    *item.name_mut() = name;
                }
            }
            UiMessage::ItemTagChanged(tag) => {
                if let Some(item) = state.selected_item_mut() {
                    *item.tag_mut() = tag;
                }
            }
            UiMessage::ItemPropertyChanged(key, value) => {
                if let Some(item) = state.selected_item_mut() {
                    item.properties_mut().insert(key, value);
                }
            }
            UiMessage::RemovePropertyKey(key) => state.remove_property_key(&key),
            UiMessage::NewPropertyKey(key) => state.new_property_form.key = key,
            UiMessage::NewPropertyValue(value) => state.new_property_form.value = value,
            UiMessage::AddProperty => state.add_property_from_form(),
            UiMessage::RemoveLink(index) => {
                if let Some(item) = state.selected_item_mut()
                    && index < item.links().len()
                {
                    item.links_mut().remove(index);
                }
            }
            UiMessage::AddLink(id) => {
                if let Some(item) = state.selected_item_mut()
                    && *item.id() != id
                    && !item.links().contains(&id)
                {
                    item.links_mut().push(id);
                }
            }

            // Settings
            UiMessage::DarkMode(dark) => state.dark_mode = dark,
            UiMessage::Save => return state.save_to_disk(),
            UiMessage::Undo => state.undo(),
            UiMessage::Redo => state.redo(),
            UiMessage::UndoTo(count) => state.undo_to(count),
            UiMessage::RedoTo(count) => state.redo_to(count),
            UiMessage::ExportPath(path) => state.export_path_draft = path,
            UiMessage::Export => return state.export_visible(),
            UiMessage::ImportPath(path) => state.import_path_draft = path,
            UiMessage::Import => return state.import_from(),
            UiMessage::ScreenshotPath(path) => state.screenshot_path_draft = path,
            UiMessage::Screenshot => return state.request_screenshot(),
            UiMessage::ClearAll => state.clear_all(),
            UiMessage::OllamaHost(host) => state.settings.ollama_host = host,
            UiMessage::OllamaModel(model) => state.settings.ollama_model = model,
            UiMessage::PromptAction(action) => state.settings.graph_prompt.perform(action),
            UiMessage::ReplaceExisting(replace) => state.settings.replace_existing = replace,
            UiMessage::Generate => return state.start_generation(),
            UiMessage::CancelGenerate => state.cancel_generation(),
            UiMessage::SuggestKey(key) => state.suggest_property_key = key,
            UiMessage::Suggest => return state.start_suggestion(),
            UiMessage::CancelSuggest => state.cancel_suggestion(),

            // Bookmarks
            UiMessage::BookmarkName(name) => state.bookmark_name_draft = name,
            UiMessage::SaveBookmark => {
                let name = std::mem::take(&mut state.bookmark_name_draft);
                state.save_bookmark(&name);
            }
            UiMessage::GotoBookmark(index) => state.goto_bookmark(index),
            UiMessage::RemoveBookmark(index) => state.remove_bookmark(index),

            // Prompt
            UiMessage::PromptConfirm => return state.confirm_prompt(),
            UiMessage::PromptDiscard => {
                let id = state.discard_changes();
                return self.close(id);
            }
            UiMessage::PromptCancel => state.prompt = None,
        }
        Task::none()
    }
}

/// The filter flag a region's checkbox edits.
fn region_flag(filter: &mut RegionFilter, region: Region) -> &mut bool {
    match region {
        Region::NorthEast => &mut filter.north_east,
        Region::NorthWest => &mut filter.north_west,
        Region::SouthEast => &mut filter.south_east,
        Region::SouthWest => &mut filter.south_west,
        Region::Up => &mut filter.up,
        Region::Down => &mut filter.down,
    }
}

/// "only": shows just `region` within its own group (the 4 horizontal
/// quadrants, or the 2 vertical halves), leaving the other group as is.
fn isolate_region(filter: &mut RegionFilter, region: Region) {
    let group: &[Region] = match region {
        Region::Up | Region::Down => &[Region::Up, Region::Down],
        _ => &[
            Region::NorthEast,
            Region::NorthWest,
            Region::SouthEast,
            Region::SouthWest,
        ],
    };
    for &other in group {
        *region_flag(filter, other) = other == region;
    }
}

#[cfg(test)]
mod tests {
    use super::super::message::KeyChoice;
    use super::super::state::SaveStatus;
    use super::*;

    fn pressed(codes: &[key::Code]) -> HashSet<key::Code> {
        codes.iter().copied().collect()
    }

    #[test]
    fn fly_input_axes_are_zero_with_nothing_held() {
        assert_eq!(fly_input_axes(&HashSet::new()), (0.0, 0.0, 0.0));
    }

    #[test]
    fn fly_input_axes_map_w_to_forward_and_d_to_right() {
        let (forward, right, up) = fly_input_axes(&pressed(&[key::Code::KeyW, key::Code::KeyD]));
        assert_eq!(forward, 1.0);
        assert_eq!(right, 1.0);
        assert_eq!(up, 0.0);
    }

    #[test]
    fn fly_input_axes_cancel_when_opposite_keys_are_both_held() {
        let keys = pressed(&[
            key::Code::KeyW,
            key::Code::KeyS,
            key::Code::KeyA,
            key::Code::KeyD,
            key::Code::Space,
            key::Code::ShiftLeft,
        ]);
        assert_eq!(fly_input_axes(&keys), (0.0, 0.0, 0.0));
    }

    #[test]
    fn fly_input_axes_maps_right_shift_to_down() {
        assert_eq!(
            fly_input_axes(&pressed(&[key::Code::ShiftRight])),
            (0.0, 0.0, -1.0)
        );
    }

    #[test]
    fn orbit_delta_deg_keeps_dx_dy_sign_unnegated() {
        let (delta_yaw, delta_pitch) = orbit_delta_deg(3.0, 3.0);
        assert!(delta_yaw > 0.0);
        assert!(delta_pitch > 0.0);

        let (delta_yaw, delta_pitch) = orbit_delta_deg(-3.0, -3.0);
        assert!(delta_yaw < 0.0);
        assert!(delta_pitch < 0.0);
    }

    #[test]
    fn bookmark_index_for_key_maps_digit_1_through_9_to_0_through_8() {
        assert_eq!(bookmark_index_for_key(key::Code::Digit1), Some(0));
        assert_eq!(bookmark_index_for_key(key::Code::Digit5), Some(4));
        assert_eq!(bookmark_index_for_key(key::Code::Digit9), Some(8));
    }

    #[test]
    fn bookmark_index_for_key_ignores_non_digit_keys() {
        assert_eq!(bookmark_index_for_key(key::Code::Digit0), None);
        assert_eq!(bookmark_index_for_key(key::Code::KeyW), None);
    }

    #[test]
    fn is_double_click_is_false_with_no_previous_click() {
        assert!(!is_double_click(
            Instant::now(),
            Point::new(100.0, 100.0),
            None
        ));
    }

    #[test]
    fn is_double_click_is_true_within_the_time_and_distance_thresholds() {
        let first = Instant::now();
        assert!(is_double_click(
            first + Duration::from_millis(200),
            Point::new(101.0, 99.0),
            Some((first, Point::new(100.0, 100.0))),
        ));
    }

    #[test]
    fn is_double_click_is_false_once_the_time_threshold_is_exceeded() {
        let first = Instant::now();
        let position = Point::new(100.0, 100.0);
        assert!(!is_double_click(
            first + DOUBLE_CLICK_MAX_INTERVAL + Duration::from_millis(1),
            position,
            Some((first, position)),
        ));
    }

    #[test]
    fn is_double_click_is_false_once_the_distance_threshold_is_exceeded() {
        let first = Instant::now();
        let far = Point::new(100.0 + DOUBLE_CLICK_MAX_DISTANCE_PX + 1.0, 100.0);
        assert!(!is_double_click(
            first + Duration::from_millis(50),
            far,
            Some((first, Point::new(100.0, 100.0))),
        ));
    }

    #[test]
    fn zoom_factor_for_scroll_is_symmetric_and_positive() {
        let up = zoom_factor_for_scroll(1.0);
        let down = zoom_factor_for_scroll(-1.0);
        assert!((up * down - 1.0).abs() < 1e-6);

        let extreme_up = zoom_factor_for_scroll(1000.0);
        let extreme_down = zoom_factor_for_scroll(-1000.0);
        assert!(extreme_up.is_finite() && extreme_up > 0.0);
        assert!(extreme_down.is_finite() && extreme_down > 0.0);
    }

    #[test]
    fn scroll_lines_converts_pixel_deltas_to_lines() {
        assert_eq!(
            scroll_lines(mouse::ScrollDelta::Lines { x: 0.0, y: 2.0 }),
            2.0
        );
        assert_eq!(
            scroll_lines(mouse::ScrollDelta::Pixels {
                x: 0.0,
                y: -SCROLL_PIXELS_PER_LINE
            }),
            -1.0
        );
    }

    #[test]
    fn has_shortcut_blocker_checks_ctrl_alt_super_only() {
        assert!(!has_shortcut_blocker(keyboard::Modifiers::empty()));
        assert!(!has_shortcut_blocker(keyboard::Modifiers::SHIFT));
        assert!(has_shortcut_blocker(keyboard::Modifiers::CTRL));
        assert!(has_shortcut_blocker(keyboard::Modifiers::ALT));
        assert!(has_shortcut_blocker(keyboard::Modifiers::LOGO));
    }

    #[test]
    fn focus_loss_clears_held_keys_and_drag_state() {
        let mut input = Input {
            drag_mode: DragMode::Orbit,
            last_cursor: Some(Point::new(12.0, 34.0)),
            pressed_keys: pressed(&[key::Code::KeyW]),
            modifiers: keyboard::Modifiers::CTRL,
            ..Input::default()
        };

        clear_stuck_input_on_focus_loss(&mut input);

        assert!(input.pressed_keys.is_empty());
        assert_eq!(input.drag_mode, DragMode::None);
        assert!(input.last_cursor.is_none());
        assert!(input.modifiers.is_empty());
    }

    #[test]
    fn parse_number_rejects_partial_and_non_finite_input() {
        assert_eq!(parse_number(" 1.5 "), Some(1.5));
        assert_eq!(parse_number("-"), None);
        assert_eq!(parse_number("inf"), None);
        assert_eq!(parse_number("NaN"), None);
    }

    #[test]
    fn isolate_region_enables_only_the_chosen_quadrant() {
        let mut filter = RegionFilter::default();
        isolate_region(&mut filter, Region::SouthWest);

        assert!(!filter.north_east);
        assert!(!filter.north_west);
        assert!(!filter.south_east);
        assert!(filter.south_west);
        assert!(filter.up && filter.down);
    }

    #[test]
    fn isolate_region_leaves_the_other_group_untouched() {
        let mut filter = RegionFilter {
            up: true,
            down: false,
            ..RegionFilter::default()
        };
        isolate_region(&mut filter, Region::NorthEast);
        assert!(filter.up);
        assert!(!filter.down);

        let mut filter = RegionFilter::default();
        isolate_region(&mut filter, Region::Down);
        assert!(!filter.up && filter.down);
        assert!(filter.north_east && filter.south_west);
    }

    fn app_with_selected_item() -> App {
        let mut items = ItemMap::new();
        items.push(crate::model::Item::new(
            "a",
            "Alpha",
            "Rust",
            crate::model::Position::new(0.0, 0.0, 0.0),
        ));
        let config = RenderConfig {
            save_path: Some("no-such-dir/items.json".into()),
            ..RenderConfig::default()
        };
        let slot = Arc::new(Mutex::new(None));
        let mut app = App::new(&items, config, "test", Size::new(800.0, 600.0), slot);
        app.state.selected_id = Some(ItemId::from("a"));
        app
    }

    fn type_into(app: &mut App, messages: impl IntoIterator<Item = UiMessage>) {
        for message in messages {
            let _ = app.update(Message::Ui(message));
        }
    }

    fn undo_steps(app: &App) -> usize {
        app.state.derived.undo_labels.len()
    }

    #[test]
    fn consecutive_edits_to_one_field_are_one_undo_step() {
        let mut app = app_with_selected_item();
        let name = |text: &str| UiMessage::ItemNameChanged(text.to_owned());
        let tag = |text: &str| UiMessage::ItemTagChanged(text.to_owned());
        let x = |text: &str| UiMessage::NumberEdited(NumField::ItemPosition(0), text.to_owned());

        type_into(&mut app, [name("B"), name("Be"), name("Bet")]);
        assert_eq!(undo_steps(&app), 1);
        type_into(&mut app, [tag("G"), tag("Go"), x("1"), x("12")]);
        assert_eq!(undo_steps(&app), 3);

        type_into(&mut app, [UiMessage::Undo, UiMessage::Undo]);
        assert_eq!(app.state.items[0].tag(), "Rust");
        assert_eq!(app.state.items[0].name(), "Bet");
        type_into(&mut app, [UiMessage::Undo]);
        assert_eq!(app.state.items[0].name(), "Alpha");

        // Typing after an undo is a new step, and drops the redo stack.
        type_into(&mut app, [name("C"), name("Ca")]);
        assert_eq!(undo_steps(&app), 1);
        assert!(app.state.derived.redo_labels.is_empty());
        // Typing back to the original leaves nothing to undo.
        type_into(&mut app, [name("Alpha")]);
        assert_eq!(undo_steps(&app), 0);
    }

    #[test]
    fn closing_with_changes_asks_and_ignores_other_input_meanwhile() {
        let mut app = app_with_selected_item();
        let id = window::Id::unique();
        type_into(&mut app, [UiMessage::ItemNameChanged("Beta".to_owned())]);

        let _ = app.update(Message::CloseRequested(id));
        assert!(app.exit_slot.lock().unwrap().is_none());
        type_into(&mut app, [UiMessage::ItemNameChanged("Betaa".to_owned())]);
        assert_eq!(app.state.items[0].name(), "Beta");

        type_into(&mut app, [UiMessage::PromptCancel]);
        assert!(app.exit_slot.lock().unwrap().is_none());

        let _ = app.update(Message::CloseRequested(id));
        type_into(&mut app, [UiMessage::PromptDiscard]);
        let exit = app.exit_slot.lock().unwrap().take().unwrap();
        assert_eq!(exit.get(&ItemId::from("a")).unwrap().name(), "Alpha");
    }

    #[test]
    fn closing_without_changes_closes_at_once() {
        let mut app = app_with_selected_item();
        let _ = app.update(Message::CloseRequested(window::Id::unique()));
        assert!(app.exit_slot.lock().unwrap().is_some());
    }

    #[test]
    fn discarding_a_rename_keeps_the_colors_of_the_old_name() {
        let dir = std::env::temp_dir().join(format!("dcv_view_discard_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let position = crate::model::Position::new(1.0, 2.0, 3.0);
        let item = crate::model::Item::new("a", "a", "Rust", position);
        let items: ItemMap = [item].into_iter().collect();
        let open = || {
            let config = RenderConfig {
                save_path: Some(dir.join("items.json")),
                view_settings_path: Some(dir.join("view.json")),
                ..RenderConfig::default()
            };
            let slot = Arc::new(Mutex::new(None));
            App::new(&items, config, "test", Size::new(800.0, 600.0), slot)
        };
        let mut app = open();
        let color = UiMessage::ColorEdited(ColorTarget::Tag("Rust".to_owned()), [0.1, 0.2, 0.3]);
        type_into(&mut app, [color]);
        app.state
            .tag_name_drafts
            .insert("Rust".to_owned(), "Rs".to_owned());
        let baseline = app.state.begin_change();
        app.state.rename_tag("Rust");
        app.state.finish_change(baseline, None);
        app.state.track_view_settings();
        let _ = app.update(Message::SaveViewSettings);
        let _ = app.update(Message::CloseRequested(window::Id::unique()));
        type_into(&mut app, [UiMessage::PromptDiscard]);
        assert!(app.exit_slot.lock().unwrap().is_some());

        let colors = open().state.custom_colors.clone();
        std::fs::remove_dir_all(&dir).ok();
        assert_eq!(colors.get("Rust"), Some(&[0.1, 0.2, 0.3]));
        assert!(!colors.contains_key("Rs"));
    }

    #[test]
    fn view_settings_come_back_next_session_without_touching_the_items() {
        let dir = std::env::temp_dir().join(format!("dcv_view_session_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let data = dir.join("items.json");
        let item = |id: &str, size: &str| {
            crate::model::Item::new(id, id, "Rust", crate::model::Position::new(1.0, 2.0, 3.0))
                .with_property("size", size)
                .with_property("team", "core")
        };
        let items: ItemMap = [item("a", "1.1"), item("b", "7.3")].into_iter().collect();
        items.save_to_file(&data).unwrap();
        let before = std::fs::read(&data).unwrap();
        let open = || {
            let config = RenderConfig {
                save_path: Some(data.clone()),
                view_settings_path: Some(dir.join("settings/view.json")),
                ..RenderConfig::default()
            };
            let slot = Arc::new(Mutex::new(None));
            App::new(&items, config, "test", Size::new(800.0, 600.0), slot)
        };
        let is_pending = |app: &App| app.state.view_store.as_ref().unwrap().is_pending();

        let mut app = open();
        let bucket = &app.state.derived.numeric_property_buckets["size"][0];
        let bounds = (bucket.low, bucket.high);
        let team = ColorTarget::PropertyValue("team".to_owned(), "core".to_owned());
        type_into(
            &mut app,
            [
                UiMessage::BucketHiddenToggled("size".to_owned(), bounds),
                UiMessage::SearchChanged("a".to_owned()),
                UiMessage::PresetNameChanged("small".to_owned()),
                UiMessage::SavePreset,
                UiMessage::BookmarkName("home".to_owned()),
                UiMessage::SaveBookmark,
                UiMessage::ColorEdited(ColorTarget::Tag("Rust".to_owned()), [0.1, 0.2, 0.3]),
                UiMessage::ColorEdited(team, [0.4, 0.5, 0.6]),
                UiMessage::GradientContrast("size".to_owned(), 2.0),
                UiMessage::AxisLabelChanged(Axis::Up, "Sky".to_owned()),
                UiMessage::RegionLabelChanged(Region::Down, "Ground".to_owned()),
            ],
        );
        assert!(is_pending(&app));
        let _ = app.update(Message::SaveViewSettings);
        assert!(!is_pending(&app));
        // The last change is still waiting when the window closes.
        type_into(
            &mut app,
            [UiMessage::RegionLabelChanged(Region::Up, "High".to_owned())],
        );
        let _ = app.update(Message::CloseRequested(window::Id::unique()));

        let mut next = open();
        assert!(next.state.bookmarks == app.state.bookmarks && next.state.bookmarks.len() == 1);
        assert!(next.state.filter_presets == app.state.filter_presets);
        assert_eq!(next.state.custom_colors["Rust"], [0.1, 0.2, 0.3]);
        assert_eq!(
            next.state.property_value_colors["team"]["core"],
            [0.4, 0.5, 0.6]
        );
        assert_eq!(next.state.gradient_styles["size"].contrast, 2.0);
        assert_eq!(next.state.axis_labels.up, "Sky");
        assert_eq!(next.state.region_labels.down, "Ground");
        assert_eq!(next.state.region_labels.up, "High");
        assert!(!is_pending(&next));

        // The current filters are not remembered, but the preset still fits.
        assert_eq!(next.state.derived.visible_items.len(), 2);
        type_into(&mut next, [UiMessage::ApplyPreset(0)]);
        assert_eq!(next.state.search_query, "a");
        // "a" also matches the shared "team" property key, so the
        // remaining item is the one outside the hidden size bucket.
        assert_eq!(next.state.derived.visible_items.len(), 1);
        assert_eq!(next.state.derived.visible_items[0].0, ItemId::from("b"));

        assert_eq!(std::fs::read(&data).unwrap(), before);
        drop((app, next));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn light_messages_skip_the_change_baseline() {
        assert!(is_light(&Message::Tick(Instant::now())));
        assert!(!is_light(&Message::Ui(UiMessage::Undo)));
    }

    fn item_at(id: &str, x: f32, y: f32, z: f32) -> crate::model::Item {
        crate::model::Item::new(id, id, "T", Position::new(x, y, z))
    }

    fn app_with(items: impl IntoIterator<Item = crate::model::Item>) -> App {
        let config = RenderConfig {
            save_path: Some("no-such-dir/items.json".into()),
            ..RenderConfig::default()
        };
        let slot = Arc::new(Mutex::new(None));
        let items = items.into_iter().collect();
        App::new(&items, config, "test", Size::new(1280.0, 800.0), slot)
    }

    fn number(field: &NumField, text: &str) -> UiMessage {
        UiMessage::NumberEdited(field.clone(), text.to_owned())
    }

    fn finish_camera_transition(app: &mut App) {
        std::thread::sleep(Duration::from_millis(520));
        app.state.advance_camera_transition();
    }

    /// Clicks the center of every visible item that is on screen. Each click
    /// has to pick that item, or one in front of it. Returns how many.
    fn click_every_item(app: &mut App, context: &str) -> usize {
        let state = &mut app.state;
        let (width, height) = state.viewport;
        let eye = state.camera.position();
        let center = |item: &crate::model::Item| glam::Vec3::from(item.position().as_array());
        let items: Vec<_> = state
            .items
            .iter()
            .filter(|item| state.is_visible(item))
            .cloned()
            .collect();
        let mut clicks = 0;
        for item in &items {
            let point = state.camera.project_to_screen(center(item), state.viewport);
            let Some((x, y)) =
                point.filter(|(x, y)| (0.0..width).contains(x) && (0.0..height).contains(y))
            else {
                continue;
            };
            state.selected_id = None;
            state.pick_and_select(x, y, false);
            let picked = items
                .iter()
                .find(|other| Some(other.id()) == state.selected_id.as_ref())
                .unwrap_or_else(|| panic!("{context}: nothing picked at {:?}", item.id()));
            assert!(
                picked.id() == item.id()
                    || center(picked).distance(eye) <= center(item).distance(eye),
                "{context}: picked {:?}, which is behind {:?}",
                picked.id(),
                item.id()
            );
            clicks += 1;
        }
        clicks
    }

    #[test]
    fn clicking_an_item_picks_it_at_every_scale() {
        for spread in [
            0.0_f32, 0.5, 2.0, 5.0, 30.0, 100.0, 500.0, 5_000.0, 50_000.0,
        ] {
            for offset in [0.0, 100.0, 1_000.0] {
                let mut app = app_with((0..12).map(|n| {
                    let turn = n as f32 * 0.9;
                    item_at(
                        &format!("i{n}"),
                        offset + spread * turn.cos(),
                        spread * (turn * 1.7).sin(),
                        offset + spread * turn.sin(),
                    )
                }));
                let context = format!("spread {spread}, offset {offset}");
                assert_eq!(click_every_item(&mut app, &context), 12, "{context}");
                for step in 0..8 {
                    app.state
                        .orbit_camera(40.0, if step % 2 == 0 { 11.0 } else { -9.0 });
                    assert!(click_every_item(&mut app, &context) > 0, "{context}");
                }
            }
        }
    }

    #[test]
    fn clicking_an_item_picks_it_after_the_camera_moved_in() {
        let bundled = ItemMap::load_from_file("data/items.json").unwrap();
        let mut app = app_with(bundled.iter().cloned());
        assert!(click_every_item(&mut app, "bundled") > 0);
        for region in [
            Region::NorthEast,
            Region::NorthWest,
            Region::SouthEast,
            Region::SouthWest,
        ] {
            type_into(
                &mut app,
                [UiMessage::ShowAllRegions, UiMessage::RegionOnly(region)],
            );
            finish_camera_transition(&mut app);
            click_every_item(&mut app, &format!("only {region:?}"));
        }

        let mut app = app_with([
            item_at("a", 5_000.0, 0.0, 5_000.0),
            item_at("b", -5_000.0, 0.0, 0.0),
        ]);
        app.state.selected_id = Some(ItemId::from("a"));
        app.state.focus_on_selected();
        finish_camera_transition(&mut app);
        assert!(click_every_item(&mut app, "focused") > 0);
    }

    #[test]
    fn typing_a_negative_number_keeps_the_settings_of_its_property() {
        let mut app = app_with([
            item_at("a", 0.0, 0.0, 0.0).with_property("n", "10"),
            item_at("b", 1.0, 0.0, 0.0).with_property("n", "50"),
        ]);
        let bucket = &app.state.derived.numeric_property_buckets["n"][0];
        let bounds = (bucket.low, bucket.high);
        type_into(
            &mut app,
            [
                UiMessage::GradientContrast("n".to_owned(), 2.0),
                UiMessage::PropertyChoice(PropertyRole::SizeBy, KeyChoice::Key("n".to_owned())),
                UiMessage::BucketCountStep("n".to_owned(), 3),
                UiMessage::BucketHiddenToggled("n".to_owned(), bounds),
            ],
        );
        let settings = |app: &App| {
            let state = &app.state;
            (
                state.gradient_styles.clone(),
                state.size_by_property.clone(),
                state.numeric_bucket_counts.clone(),
                state.hidden_numeric_buckets.clone(),
            )
        };
        let before = settings(&app);
        assert!(before.0.len() == 1 && before.1.is_some() && before.2.len() == 1);
        assert_eq!(before.3.len(), 1);

        app.state.selected_id = Some(ItemId::from("a"));
        for text in ["1", "", "-", "-5"] {
            type_into(
                &mut app,
                [UiMessage::ItemPropertyChanged(
                    "n".to_owned(),
                    text.to_owned(),
                )],
            );
            assert!(settings(&app) == before, "lost after typing {text:?}");
        }

        // Another property of the same name later starts afresh, but undoing
        // the removal brings everything back.
        type_into(&mut app, [UiMessage::RemovePropertyKey("n".to_owned())]);
        let removed = settings(&app);
        assert!(removed.0.is_empty() && removed.1.is_none());
        assert!(removed.2.is_empty() && removed.3.is_empty());
        type_into(&mut app, [UiMessage::Undo]);
        assert!(settings(&app) == before);
        type_into(&mut app, [UiMessage::Redo]);
        assert!(settings(&app) == removed);
    }

    #[test]
    fn a_new_item_does_not_inherit_links_to_a_deleted_one() {
        let mut linked = item_at("a", 0.0, 0.0, 0.0);
        linked
            .links_mut()
            .extend(["added-1", "added-2"].map(ItemId::from));
        let mut app = app_with([linked]);
        type_into(
            &mut app,
            [
                UiMessage::NewItemName("New".to_owned()),
                UiMessage::NewItemTag("T".to_owned()),
                UiMessage::AddItem,
            ],
        );
        assert_eq!(app.state.items.len(), 2);
        assert!(app.state.geometry.connections.len() == 0);
    }

    #[test]
    fn a_blank_offset_or_coordinate_is_zero_and_an_unreadable_one_blocks() {
        let mut app = app_with([item_at("a", 1.0, 2.0, 3.0)]);
        app.state.multi_selected.insert(ItemId::from("a"));
        let offset = NumField::BulkMove(0);
        type_into(
            &mut app,
            [
                number(&offset, "15"),
                number(&offset, ""),
                UiMessage::BulkMove,
            ],
        );
        assert_eq!(app.state.items[0].position(), Position::new(1.0, 2.0, 3.0));
        type_into(
            &mut app,
            [
                number(&offset, "15"),
                number(&offset, "15-"),
                UiMessage::NumberSubmitted(offset.clone()),
                UiMessage::BulkMove,
            ],
        );
        assert_eq!(app.state.items[0].position(), Position::new(1.0, 2.0, 3.0));
        assert_eq!(app.ui.number_drafts[&offset], "15-");
        type_into(&mut app, [number(&offset, "4"), UiMessage::BulkMove]);
        assert_eq!(app.state.items[0].position(), Position::new(5.0, 2.0, 3.0));

        let coordinate = NumField::NewItem(1);
        type_into(
            &mut app,
            [
                UiMessage::NewItemName("New".to_owned()),
                UiMessage::NewItemTag("T".to_owned()),
                number(&coordinate, "7"),
                number(&coordinate, "7x"),
                UiMessage::AddItem,
            ],
        );
        assert_eq!(app.state.items.len(), 1);
        type_into(&mut app, [number(&coordinate, ""), UiMessage::AddItem]);
        assert_eq!(app.state.items[1].position().y, 0.0);
    }

    #[test]
    fn a_position_field_shows_the_position_again_after_undo() {
        let mut app = app_with_selected_item();
        let x = NumField::ItemPosition(0);
        type_into(&mut app, [number(&x, "5"), number(&x, "5.")]);
        assert_eq!(app.ui.number_drafts[&x], "5.");
        type_into(&mut app, [UiMessage::Undo]);
        assert_eq!(app.state.items[0].position().x, 0.0);
        assert!(!app.ui.number_drafts.contains_key(&x));
    }

    #[test]
    fn small_ranges_have_distinct_labels_and_group_boxes() {
        let mut app = app_with((1..=5).flat_map(|n| {
            (0..2).map(move |k| {
                item_at(&format!("i{n}{k}"), n as f32 * 10.0, k as f32, 0.0)
                    .with_property("err", format!("0.0{n}"))
            })
        }));
        type_into(
            &mut app,
            [UiMessage::PropertyChoice(
                PropertyRole::GroupBy,
                KeyChoice::Key("err".to_owned()),
            )],
        );
        let buckets = &app.state.derived.numeric_property_buckets["err"];
        let labels: HashSet<String> = buckets
            .iter()
            .map(super::super::state::bucket_label)
            .collect();
        assert_eq!(labels.len(), buckets.len(), "{labels:?}");
        let used = buckets.iter().filter(|bucket| bucket.count > 0).count();
        // 12 edges of 2 vertices each.
        assert_eq!(app.state.geometry.groups.len(), used * 24);
    }

    #[test]
    fn undoing_a_rename_moves_colors_and_hidden_state_back() {
        let item = |id: &str, team: &str| item_at(id, 0.0, 0.0, 0.0).with_property("team", team);
        let mut app = app_with([item("a", "core"), item("b", "").with_property("n", "1")]);
        let color = [1.0, 0.0, 0.0];
        let value = ColorTarget::PropertyValue("team".to_owned(), "core".to_owned());
        type_into(
            &mut app,
            [
                UiMessage::ColorEdited(ColorTarget::Tag("T".to_owned()), color),
                UiMessage::TagHiddenToggled("T".to_owned()),
                UiMessage::ColorEdited(value, color),
                UiMessage::PropertyValueHiddenToggled("team".to_owned(), "core".to_owned()),
                UiMessage::PropertyChoice(PropertyRole::ColorBy, KeyChoice::Key("team".to_owned())),
            ],
        );
        let settings = |app: &App| {
            let state = &app.state;
            let colors: std::collections::BTreeMap<_, _> = state
                .property_value_colors
                .iter()
                .filter(|(_, colors)| !colors.is_empty())
                .map(|(key, colors)| (key.clone(), colors.clone()))
                .collect();
            let hidden: std::collections::BTreeMap<_, _> = state
                .hidden_property_values
                .iter()
                .filter(|(_, hidden)| !hidden.is_empty())
                .map(|(key, hidden)| (key.clone(), hidden.clone()))
                .collect();
            (
                state.custom_colors.clone(),
                state.hidden_tags.clone(),
                colors,
                hidden,
                state.color_by_property.clone(),
            )
        };
        let start = settings(&app);
        assert!(!app.state.derived.is_dirty);

        let text = str::to_owned;
        let renames = [
            [
                UiMessage::TagDraftChanged(text("T"), text("U")),
                UiMessage::TagRenameSubmitted(text("T")),
            ],
            [
                UiMessage::PropertyValueDraftChanged(text("team"), text("core"), text("main")),
                UiMessage::PropertyValueRenameSubmitted(text("team"), text("core")),
            ],
            [
                UiMessage::PropertyKeyDraftChanged(text("team"), text("group")),
                UiMessage::PropertyKeyRenameSubmitted(text("team")),
            ],
        ];
        let mut history = vec![start];
        for rename in renames {
            type_into(&mut app, rename);
            history.push(settings(&app));
            assert!(app.state.derived.is_dirty);
        }
        assert_eq!(history[3].0["U"], color);
        assert_eq!(history[3].2["group"]["main"], color);
        assert_eq!(history[3].4.as_deref(), Some("group"));

        for _ in 0..2 {
            for step in (0..3).rev() {
                type_into(&mut app, [UiMessage::Undo]);
                assert!(settings(&app) == history[step], "undo to {step}");
            }
            assert!(!app.state.derived.is_dirty);
            for (step, expected) in history.iter().enumerate().skip(1) {
                type_into(&mut app, [UiMessage::Redo]);
                assert!(settings(&app) == *expected, "redo to {step}");
            }
        }

        // A color changed after the rename stays with the tag.
        let green = [0.0, 1.0, 0.0];
        type_into(
            &mut app,
            [
                UiMessage::ColorEdited(ColorTarget::Tag("U".to_owned()), green),
                UiMessage::UndoTo(3),
            ],
        );
        assert_eq!(app.state.custom_colors, [("T".to_owned(), green)].into());
    }

    #[test]
    fn undoing_every_kind_of_property_edit_leaves_nothing_unsaved() {
        let mut app = app_with([
            item_at("a", 0.0, 0.0, 0.0).with_property("note", ""),
            item_at("b", 1.0, 0.0, 0.0).with_property("note", "hi"),
        ]);
        let edits = [
            vec![
                UiMessage::PropertyKeyDraftChanged("note".to_owned(), "memo".to_owned()),
                UiMessage::PropertyKeyRenameSubmitted("note".to_owned()),
            ],
            vec![UiMessage::RemovePropertyKey("note".to_owned())],
        ];
        for edit in edits {
            type_into(&mut app, edit);
            assert!(app.state.derived.is_dirty);
            type_into(&mut app, [UiMessage::Undo]);
            assert!(!app.state.derived.is_dirty);
            type_into(&mut app, [UiMessage::Redo]);
            assert!(app.state.derived.is_dirty);
            type_into(&mut app, [UiMessage::Undo]);
        }
        let map = app.state.item_map();
        let a = map.get(&ItemId::from("a")).unwrap();
        assert_eq!(a.properties()["note"], "");
    }

    #[test]
    fn a_move_out_of_range_moves_nothing_and_says_so() {
        let mut app = app_with([item_at("a", 3e38, 0.0, 0.0), item_at("b", 0.0, 0.0, 0.0)]);
        let ids = ["a", "b"].map(ItemId::from);
        app.state.multi_selected.extend(ids);
        type_into(
            &mut app,
            [number(&NumField::BulkMove(0), "3e38"), UiMessage::BulkMove],
        );
        let sum: f32 = app.state.items.iter().map(|item| item.position().x).sum();
        assert_eq!(sum, 3e38);
        assert!(app.state.bulk_edit_form.move_error.is_some());
        assert_eq!(app.ui.number_drafts[&NumField::BulkMove(0)], "3e38");
        type_into(&mut app, [number(&NumField::BulkMove(0), "1")]);
        assert!(app.state.bulk_edit_form.move_error.is_none());
    }

    #[test]
    fn an_import_past_the_item_limit_is_refused() {
        let limit = crate::model::MAX_ITEMS;
        let mut app = app_with([item_at("a", 0.0, 0.0, 0.0), item_at("b", 0.0, 0.0, 0.0)]);
        let many = |n: usize| -> ItemMap {
            (0..n)
                .map(|n| item_at(&n.to_string(), 0.0, 0.0, 0.0))
                .collect()
        };
        app.state
            .finish_import(Ok((many(limit - 1), Default::default())));
        assert_eq!(app.state.items.len(), 2);
        assert!(matches!(app.state.import_status, SaveStatus::Error(_)));
        app.state
            .finish_import(Ok((many(limit - 2), Default::default())));
        assert_eq!(app.state.items.len(), limit);
    }

    #[test]
    fn undoing_an_items_creation_deselects_it() {
        let mut app = app_with_selected_item();
        type_into(&mut app, [UiMessage::Duplicate]);
        let copy = app.state.selected_id.clone().unwrap();
        assert_ne!(copy, ItemId::from("a"));
        app.state.multi_selected.insert(copy);
        type_into(&mut app, [UiMessage::Undo]);
        assert!(app.state.selected_id.is_none());
        assert!(app.state.multi_selected.is_empty());
    }

    fn press(app: &mut App, character: &str, code: key::Code, modifiers: keyboard::Modifiers) {
        let key = keyboard::Key::Character(character.into());
        let baseline = app.state.begin_change();
        let _ = app.handle_keyboard(keyboard::Event::KeyPressed {
            key: key.clone(),
            modified_key: key,
            physical_key: key::Physical::Code(code),
            location: keyboard::Location::Standard,
            modifiers,
            text: None,
            repeat: false,
        });
        app.state.finish_change(baseline, None);
    }

    #[test]
    fn letter_shortcuts_follow_the_layout() {
        let ctrl = keyboard::Modifiers::CTRL;
        let mut app = app_with_selected_item();
        type_into(&mut app, [UiMessage::DeleteSelected]);
        // On a German keyboard, Z is where Y is on a US one.
        press(&mut app, "z", key::Code::KeyY, ctrl);
        assert_eq!(app.state.items.len(), 1);
        press(&mut app, "y", key::Code::KeyZ, ctrl);
        assert_eq!(app.state.items.len(), 0);
        // A Russian keyboard has no Latin letters.
        press(&mut app, "\u{44f}", key::Code::KeyZ, ctrl);
        assert_eq!(app.state.items.len(), 1);
        press(
            &mut app,
            "\u{440}",
            key::Code::KeyH,
            keyboard::Modifiers::empty(),
        );
        assert!(app.state.show_help);
    }

    #[test]
    fn tab_and_ctrl_d_do_nothing_while_typing() {
        let mut app = app_with_selected_item();
        app.state.items.push(item_at("b", 1.0, 0.0, 0.0));
        app.state.refresh();
        // The key alone does nothing before the focus is known.
        press(&mut app, "d", key::Code::KeyD, keyboard::Modifiers::CTRL);
        press(&mut app, "\t", key::Code::Tab, keyboard::Modifiers::empty());
        for shortcut in [
            Shortcut::Duplicate,
            Shortcut::CycleSelection { forward: true },
        ] {
            let _ = app.update(Message::Shortcut(shortcut, true));
            assert_eq!(app.state.items.len(), 2);
            assert_eq!(app.state.selected_id, Some(ItemId::from("a")));
        }
        let _ = app.update(Message::Shortcut(
            Shortcut::CycleSelection { forward: true },
            false,
        ));
        assert_eq!(app.state.selected_id, Some(ItemId::from("b")));
        let _ = app.update(Message::Shortcut(Shortcut::Duplicate, false));
        assert_eq!(app.state.items.len(), 3);
    }

    #[test]
    fn without_files_nothing_is_written_and_the_edits_stay() {
        let mut app = app_with_selected_item();
        app.state.files_available = false;
        type_into(
            &mut app,
            [
                UiMessage::ItemNameChanged("Beta".to_owned()),
                UiMessage::ExportPath("no-such-dir/out.json".to_owned()),
                UiMessage::Export,
                UiMessage::ImportPath("no-such-dir/in.json".to_owned()),
                UiMessage::Import,
                UiMessage::ScreenshotPath("no-such-dir/shot.png".to_owned()),
                UiMessage::Screenshot,
            ],
        );
        for status in [
            &app.state.export_status,
            &app.state.import_status,
            &app.state.screenshot_status,
        ] {
            assert!(matches!(status, SaveStatus::Error(_)));
        }
        assert!(app.state.prompt.is_none() && app.state.derived.is_dirty);
        assert_eq!(app.state.items[0].name(), "Beta");
    }

    #[test]
    fn closing_waits_for_a_screenshot_being_written() {
        let mut app = app_with_selected_item();
        type_into(
            &mut app,
            [
                UiMessage::ItemNameChanged("Beta".to_owned()),
                UiMessage::ScreenshotPath("no-such-dir/shot.png".to_owned()),
            ],
        );
        let pixels = window::Screenshot::new(vec![0; 4], Size::new(1, 1), 1.0);
        let _ = app.update(Message::ScreenshotCaptured(pixels.clone()));
        let _ = app.update(Message::CloseRequested(window::Id::unique()));
        assert!(app.state.prompt.is_none());
        let _ = app.update(Message::ScreenshotSaved(Ok(4)));
        assert!(app.state.prompt.is_some());

        // Also when the changes are discarded while it's being written.
        type_into(&mut app, [UiMessage::PromptCancel]);
        let _ = app.update(Message::CloseRequested(window::Id::unique()));
        let _ = app.update(Message::ScreenshotCaptured(pixels));
        type_into(&mut app, [UiMessage::PromptDiscard]);
        assert!(app.exit_slot.lock().unwrap().is_none());
        let _ = app.update(Message::ScreenshotSaved(Ok(4)));
        assert!(app.exit_slot.lock().unwrap().is_some());
    }

    #[test]
    fn replace_existing_counts_as_it_was_when_generate_was_pressed() {
        for replace in [false, true] {
            let mut app = app_with_selected_item();
            // Not a URL, so that nothing is contacted.
            type_into(
                &mut app,
                [
                    UiMessage::OllamaHost("not a url".to_owned()),
                    UiMessage::ReplaceExisting(replace),
                    UiMessage::Generate,
                    UiMessage::ReplaceExisting(!replace),
                ],
            );
            let id = app.state.generation_request.unwrap();
            let graph = crate::ollama::GeneratedGraph {
                items: Vec::new(),
                skipped: 0,
            };
            app.state.finish_generation(id, Ok(graph));
            assert_eq!(app.state.items.is_empty(), replace);
        }
    }

    fn send_touch(app: &mut App, event: touch::Event, over_scene: bool) {
        let viewport = Size::new(app.state.viewport.0, app.state.viewport.1);
        let _ = app.update(Message::Scene(SceneInput {
            event: Event::Touch(event),
            position: None,
            over_scene,
            viewport,
        }));
    }

    #[test]
    fn touch_one_finger_orbits_and_ignores_press_off_scene() {
        let mut app = app_with_selected_item();
        let before = app.state.camera.position();
        let f1 = touch::Finger(1);

        send_touch(
            &mut app,
            touch::Event::FingerPressed {
                id: f1,
                position: Point::new(100.0, 100.0),
            },
            false,
        );
        send_touch(
            &mut app,
            touch::Event::FingerMoved {
                id: f1,
                position: Point::new(150.0, 120.0),
            },
            true,
        );
        assert_eq!(app.state.camera.position(), before);

        send_touch(
            &mut app,
            touch::Event::FingerPressed {
                id: f1,
                position: Point::new(100.0, 100.0),
            },
            true,
        );
        send_touch(
            &mut app,
            touch::Event::FingerMoved {
                id: f1,
                position: Point::new(160.0, 130.0),
            },
            true,
        );
        assert_ne!(app.state.camera.position(), before);
    }

    #[test]
    fn touch_tap_selects_but_drag_does_not() {
        let mut app = app_with_selected_item();
        let item_pos = app
            .state
            .camera
            .project_to_screen(glam::Vec3::ZERO, app.state.viewport)
            .unwrap();
        let p = Point::new(item_pos.0, item_pos.1);
        let f1 = touch::Finger(1);

        app.state.selected_id = None;
        send_touch(
            &mut app,
            touch::Event::FingerPressed {
                id: f1,
                position: p,
            },
            true,
        );
        send_touch(
            &mut app,
            touch::Event::FingerMoved {
                id: f1,
                position: Point::new(p.x + 1.0, p.y),
            },
            true,
        );
        send_touch(
            &mut app,
            touch::Event::FingerLifted {
                id: f1,
                position: p,
            },
            true,
        );
        assert_eq!(app.state.selected_id, Some(ItemId::from("a")));

        app.state.selected_id = None;
        send_touch(
            &mut app,
            touch::Event::FingerPressed {
                id: f1,
                position: p,
            },
            true,
        );
        send_touch(
            &mut app,
            touch::Event::FingerMoved {
                id: f1,
                position: Point::new(p.x + CLICK_MAX_DRAG_PX + 10.0, p.y),
            },
            true,
        );
        send_touch(
            &mut app,
            touch::Event::FingerLifted {
                id: f1,
                position: p,
            },
            true,
        );
        assert_eq!(app.state.selected_id, None);
    }

    #[test]
    fn touch_pinch_zooms_and_pans_and_handles_two_to_one_transition() {
        let mut app = app_with_selected_item();
        let f1 = touch::Finger(1);
        let f2 = touch::Finger(2);
        let target0 = app.state.camera.target();
        let dist0 = app.state.camera.position().distance(target0);

        send_touch(
            &mut app,
            touch::Event::FingerPressed {
                id: f1,
                position: Point::new(200.0, 200.0),
            },
            true,
        );
        send_touch(
            &mut app,
            touch::Event::FingerPressed {
                id: f2,
                position: Point::new(300.0, 200.0),
            },
            true,
        );
        // Move f2 outward (pinch open -> zoom in) and shift midpoint right.
        send_touch(
            &mut app,
            touch::Event::FingerMoved {
                id: f2,
                position: Point::new(400.0, 200.0),
            },
            true,
        );
        let target1 = app.state.camera.target();
        let dist1 = app.state.camera.position().distance(target1);
        assert!(dist1 < dist0, "pinch open should zoom in");
        assert_ne!(target1, target0, "midpoint shift should pan");

        // Move f2 inward (pinch close -> zoom out).
        send_touch(
            &mut app,
            touch::Event::FingerMoved {
                id: f2,
                position: Point::new(250.0, 200.0),
            },
            true,
        );
        let dist2 = app
            .state
            .camera
            .position()
            .distance(app.state.camera.target());
        assert!(dist2 > dist1, "pinch close should zoom out");

        // Lift f1; moving f2 with zero delta must not jump the camera.
        send_touch(
            &mut app,
            touch::Event::FingerLifted {
                id: f1,
                position: Point::new(200.0, 200.0),
            },
            true,
        );
        let pos_before = app.state.camera.position();
        send_touch(
            &mut app,
            touch::Event::FingerMoved {
                id: f2,
                position: Point::new(250.0, 200.0),
            },
            true,
        );
        assert_eq!(app.state.camera.position(), pos_before);
        // Multi-touch release must not trigger tap selection.
        send_touch(
            &mut app,
            touch::Event::FingerLifted {
                id: f2,
                position: Point::new(250.0, 200.0),
            },
            true,
        );
        assert_eq!(app.input.touch.count, 0);
    }

    #[test]
    fn touch_lost_and_focus_loss_clear_tracked_fingers() {
        let mut app = app_with_selected_item();
        let f1 = touch::Finger(1);
        app.state.selected_id = None;

        send_touch(
            &mut app,
            touch::Event::FingerPressed {
                id: f1,
                position: Point::new(100.0, 100.0),
            },
            true,
        );
        assert_eq!(app.input.touch.count, 1);
        send_touch(
            &mut app,
            touch::Event::FingerLost {
                id: f1,
                position: Point::new(100.0, 100.0),
            },
            true,
        );
        assert_eq!(app.input.touch.count, 0);
        assert_eq!(app.state.selected_id, None);

        send_touch(
            &mut app,
            touch::Event::FingerPressed {
                id: f1,
                position: Point::new(100.0, 100.0),
            },
            true,
        );
        assert_eq!(app.input.touch.count, 1);
        let _ = app.update(Message::WindowUnfocused);
        assert_eq!(app.input.touch.count, 0);
    }
}
