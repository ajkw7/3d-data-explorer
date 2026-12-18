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
use std::time::{Duration, Instant};

use iced::keyboard::{self, key};
use iced::mouse;
use iced::widget::{shader, stack};
use iced::{Element, Event, Length, Point, Size, Subscription, Task, Theme, event, window};

use crate::error::RendererError;
use crate::model::{ItemMap, RegionFilter};

use super::config::RenderConfig;
use super::geometry::{DEFAULT_GRADIENT_HIGH, DEFAULT_GRADIENT_LOW};
use super::message::{
    Axis, ColorTarget, Message, NumField, PropertyRole, Region, SceneInput, UiMessage,
};
use super::overlay;
use super::scene::SceneProgram;
use super::state::{MAX_CUBE_SCALE, MIN_CUBE_SCALE, State};
use super::ui::{self, UiState};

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

/// A left-click that moved the cursor less than this many pixels between
/// press and release is treated as a pick, not an orbit drag.
const CLICK_MAX_DRAG_PX: f32 = 4.0;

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
/// "Save" button and the platform's primary shortcut during the session.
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

    iced::application(boot, App::update, App::view)
        .title(App::title)
        .theme(App::theme)
        .default_font(iced::Font::with_name("Segoe UI Variable"))
        .subscription(App::subscription)
        .window_size(window_size)
        .exit_on_close_request(false)
        .antialiasing(true)
        .run()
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

/// Raw input bookkeeping: drags, clicks, held keys.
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
}

/// Scroll input as "lines", whichever unit the device reports in.
fn scroll_lines(delta: mouse::ScrollDelta) -> f32 {
    match delta {
        mouse::ScrollDelta::Lines { y, .. } => y,
        mouse::ScrollDelta::Pixels { y, .. } => y / SCROLL_PIXELS_PER_LINE,
    }
}

/// Parses a numeric field's text, rejecting non-finite values.
fn parse_number(text: &str) -> Option<f32> {
    text.trim()
        .parse::<f32>()
        .ok()
        .filter(|value| value.is_finite())
}

/// Messages that only move the camera, hover, or track input — handled
/// without the undo snapshot/diff and the derived-data refresh every
/// other message gets.
fn is_light(message: &Message) -> bool {
    match message {
        Message::Tick(_)
        | Message::ModifiersChanged(_)
        | Message::WindowResized(_)
        | Message::WindowUnfocused => true,
        Message::Scene(input) => matches!(
            input.event,
            Event::Mouse(
                mouse::Event::CursorMoved { .. }
                    | mouse::Event::CursorEntered
                    | mouse::Event::WheelScrolled { .. }
            ) | Event::Keyboard(
                keyboard::Event::KeyReleased { .. } | keyboard::Event::ModifiersChanged(_)
            )
        ),
        _ => false,
    }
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
        let mut slot = self
            .exit_slot
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if slot.is_none() {
            *slot = Some(self.state.item_map());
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
        let baseline = self.state.begin_change();
        let task = self.handle(message);
        self.state.finish_change(baseline);
        if self.state.selected_id != selected_before {
            // Position drafts belong to whichever item was selected.
            self.ui
                .clear_number_drafts(|field| matches!(field, NumField::ItemPosition(_)));
        }
        task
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
                *self
                    .exit_slot
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(self.state.item_map());
                return window::close(id);
            }
            Message::Tick(now) => self.tick(now),
            Message::Ui(message) => return self.handle_ui(message),
            Message::GenerationFinished(id, result) => self.state.finish_generation(id, result),
            Message::SuggestionFinished(id, result) => self.state.finish_suggestion(id, result),
            Message::SaveFinished(result) => self.state.finish_save(result),
            Message::ExportFinished(result) => self.state.finish_export(result),
            Message::ImportFinished(result) => self.state.finish_import(result),
            Message::ScreenshotCaptured(screenshot) => {
                return self.state.save_screenshot(screenshot);
            }
            Message::ScreenshotSaved(result) => self.state.finish_screenshot(result),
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

    fn handle_keyboard(&mut self, event: keyboard::Event) -> Task<Message> {
        let (physical_key, modifiers, repeat) = match event {
            keyboard::Event::KeyPressed {
                physical_key,
                modifiers,
                repeat,
                ..
            } => (physical_key, modifiers, repeat),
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

        if self.input.camera_mode == CameraMode::FreeFly && code == key::Code::Escape && !repeat {
            self.exit_free_fly();
            return Task::none();
        }

        if modifiers.command() {
            match code {
                key::Code::KeyS if !repeat => return self.state.save_to_disk(),
                key::Code::KeyZ if modifiers.shift() => self.state.redo(),
                key::Code::KeyZ => self.state.undo(),
                key::Code::KeyY => self.state.redo(),
                key::Code::KeyA if !repeat => self.state.select_all_visible_items(),
                key::Code::KeyD if !repeat => self.state.duplicate_selected(),
                _ => {}
            }
            return Task::none();
        }

        let blocked = has_shortcut_blocker(modifiers);
        if !blocked && !repeat {
            match code {
                key::Code::KeyF => {
                    self.toggle_camera_mode();
                    return Task::none();
                }
                key::Code::KeyR => {
                    self.state.reset_camera();
                    return Task::none();
                }
                key::Code::F11 => {
                    self.fullscreen = !self.fullscreen;
                    let mode = if self.fullscreen {
                        window::Mode::Fullscreen
                    } else {
                        window::Mode::Windowed
                    };
                    return window::latest().and_then(move |id| window::set_mode(id, mode));
                }
                key::Code::KeyH => {
                    self.state.toggle_help();
                    return Task::none();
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
                    self.state.cycle_selection(!modifiers.shift());
                    return Task::none();
                }
                _ => {}
            }
            if let Some(index) = bookmark_index_for_key(code) {
                self.state.goto_bookmark(index);
                return Task::none();
            }
        }

        if matches!(
            code,
            key::Code::KeyW
                | key::Code::KeyA
                | key::Code::KeyS
                | key::Code::KeyD
                | key::Code::Space
                | key::Code::ShiftLeft
                | key::Code::ShiftRight
        ) {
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
        let state = &mut self.state;
        match message {
            UiMessage::TogglePanel(panel) => self.ui.toggle_panel(panel),
            UiMessage::ToggleSection(section) => self.ui.toggle_section(section),
            UiMessage::ToggleHelp => state.toggle_help(),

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
                state.apply_bulk_move();
                self.ui
                    .clear_number_drafts(|field| matches!(field, NumField::BulkMove(_)));
            }
            UiMessage::NumberEdited(field, text) => {
                if let Some(value) = parse_number(&text) {
                    self.set_number(&field, value);
                }
                self.ui.number_drafts.insert(field, text);
            }
            UiMessage::NumberSubmitted(field) => {
                self.ui.number_drafts.remove(&field);
            }
            UiMessage::NewItemName(name) => state.new_item_form.name = name,
            UiMessage::NewItemTag(tag) => state.new_item_form.tag = tag,
            UiMessage::AddItem => {
                state.add_item_from_form();
                self.ui
                    .clear_number_drafts(|field| matches!(field, NumField::NewItem(_)));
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

    #[test]
    fn light_messages_skip_the_change_baseline() {
        assert!(is_light(&Message::Tick(Instant::now())));
        assert!(!is_light(&Message::Ui(UiMessage::Undo)));
    }
}
