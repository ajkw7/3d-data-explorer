//! The winit application: window/event loop, orbit and free-fly camera
//! input, and click-to-select / Shift-click-to-compare item picking (a
//! Ctrl-held left-drag box-selects into the multi-selection instead).
//! Adapted from `net_rf_mapper`'s `App` — the camera controls are
//! unchanged; the live-sensor polling is dropped (this map's data is
//! loaded once, not streamed), and mouse-click handling is added for
//! picking, gated on whether egui's interactive panels claimed the event.

use std::collections::HashSet;
use std::sync::Arc;
use std::time::{Duration, Instant};

use winit::{
    application::ApplicationHandler,
    dpi::PhysicalPosition,
    event::{
        DeviceEvent, DeviceId, ElementState, KeyEvent, MouseButton, MouseScrollDelta, WindowEvent,
    },
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{CursorGrabMode, Window, WindowId},
};

use crate::error::RendererError;
use crate::model::ItemMap;

use super::config::RenderConfig;
use super::state::State;

/// Degrees the camera turns per pixel of raw mouse motion — shared by
/// orbit drag and free-fly look so switching modes doesn't change feel.
const LOOK_SENSITIVITY_DEG_PER_PX: f32 = 0.3;

/// Fraction the camera zooms per "line" of scroll input, in orbit mode.
const ZOOM_SENSITIVITY: f32 = 0.1;

/// Default free-fly movement speed, in world units per second.
const DEFAULT_FLY_SPEED: f32 = 5.0;

const MIN_FLY_SPEED: f32 = 0.25;
const MAX_FLY_SPEED: f32 = 200.0;

const FLY_SPEED_SCROLL_FACTOR: f32 = 1.1;

/// A left-click that moved the cursor less than this many pixels between
/// press and release is treated as a pick, not an orbit drag.
const CLICK_MAX_DRAG_PX: f32 = 4.0;

/// The most time that can elapse between two clicks, and the most either
/// can have moved from the other, for the second to count as a
/// double-click (focus the camera on whatever was just picked) rather
/// than two unrelated single clicks.
const DOUBLE_CLICK_MAX_INTERVAL: Duration = Duration::from_millis(400);
const DOUBLE_CLICK_MAX_DISTANCE_PX: f64 = CLICK_MAX_DRAG_PX as f64;

/// Opens a window and runs the renderer until it's closed, then returns
/// the final items — including any live edits (add/delete/duplicate/
/// property changes, generated items) made during the session, since
/// those only ever mutate `State`'s own in-memory copy otherwise. A
/// caller that wants them to outlive the process should persist this
/// itself (e.g. `final_items.save_to_file(path)`) — or, for the common
/// case of writing back to the file `items` was loaded from, set
/// [`RenderConfig::save_path`] instead, which also wires up a live
/// "Save" button and `Ctrl+S` during the session.
///
/// `render_config` controls clear color and antialiasing; pass
/// [`RenderConfig::default`] for sane defaults.
pub fn run(
    items: ItemMap,
    window_title: &str,
    render_config: RenderConfig,
) -> Result<ItemMap, RendererError> {
    let event_loop = EventLoop::new()?;

    let mut app = App {
        items,
        window_title: window_title.to_owned(),
        render_config,
        running: None,
        dragging: false,
        cursor_confined: false,
        last_cursor: None,
        drag_distance_px: 0.0,
        box_selecting: false,
        last_click: None,
        camera_mode: CameraMode::default(),
        pressed_keys: HashSet::new(),
        fly_speed: DEFAULT_FLY_SPEED,
        last_frame: Instant::now(),
        redraw_count: 0,
        last_heartbeat: Instant::now(),
        ui_settle_until: None,
        render_error_reported: false,
    };

    event_loop.run_app(&mut app)?;

    // Falls back to the original, never-rendered `app.items` if the
    // window/GPU never actually initialized (see `resumed`'s error
    // path) — there's no `State` to have edited anything in that case.
    Ok(app
        .running
        .as_ref()
        .map(|running| running.state.item_map())
        .unwrap_or(app.items))
}

/// A window paired with its renderer state, as one `Option` since
/// neither is meaningful without the other.
struct Running {
    window: Arc<Window>,
    state: State,
}

/// Which control scheme camera input is currently routed through.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum CameraMode {
    /// Left-click-drag orbits around the loaded data; scroll zooms; a
    /// left-click that doesn't drag picks an item instead.
    #[default]
    Orbit,
    /// The cursor is grabbed; raw mouse motion looks around and
    /// WASD/Space/Left-Shift fly through the scene; scroll adjusts fly
    /// speed instead of zooming.
    FreeFly,
}

/// Maps held movement keys to free-fly axes.
fn fly_input_axes(pressed_keys: &HashSet<KeyCode>) -> (f32, f32, f32) {
    let axis = |negative: KeyCode, positive: KeyCode| -> f32 {
        let mut value = 0.0;
        if pressed_keys.contains(&positive) {
            value += 1.0;
        }
        if pressed_keys.contains(&negative) {
            value -= 1.0;
        }
        value
    };

    (
        axis(KeyCode::KeyS, KeyCode::KeyW),       // forward
        axis(KeyCode::KeyA, KeyCode::KeyD),       // right
        axis(KeyCode::ShiftLeft, KeyCode::Space), // up
    )
}

/// The `State::goto_bookmark` index a top-row digit key jumps to (`1`
/// selects bookmark 0, ..., `9` selects bookmark 8), or `None` for any
/// other key. A free function (not inlined into `handle_keyboard_input`)
/// so the digit-to-index mapping is independently testable without a
/// running `State`.
fn bookmark_index_for_key(code: KeyCode) -> Option<usize> {
    match code {
        KeyCode::Digit1 => Some(0),
        KeyCode::Digit2 => Some(1),
        KeyCode::Digit3 => Some(2),
        KeyCode::Digit4 => Some(3),
        KeyCode::Digit5 => Some(4),
        KeyCode::Digit6 => Some(5),
        KeyCode::Digit7 => Some(6),
        KeyCode::Digit8 => Some(7),
        KeyCode::Digit9 => Some(8),
        _ => None,
    }
}

/// Whether a pick-click landing at `position` at time `now` counts as a
/// double-click on `last` (the previous pick-click, if any) — close
/// enough in both time and screen distance. A free function so the
/// close-enough thresholds are independently testable without a running
/// `App`/window.
fn is_double_click(
    now: Instant,
    position: PhysicalPosition<f64>,
    last: Option<(Instant, PhysicalPosition<f64>)>,
) -> bool {
    last.is_some_and(|(time, previous)| {
        now.duration_since(time) <= DOUBLE_CLICK_MAX_INTERVAL
            && (position.x - previous.x).hypot(position.y - previous.y)
                <= DOUBLE_CLICK_MAX_DISTANCE_PX
    })
}

/// Converts an orbit drag's raw cursor delta into `Camera::orbit`'s
/// `(delta_yaw_deg, delta_pitch_deg)`. Both axes keep `dx`/`dy`'s own
/// sign so content tracks the cursor — drag right, the model turns
/// right — the standard trackball feel.
fn orbit_delta_deg(dx: f32, dy: f32) -> (f32, f32) {
    (
        dx * LOOK_SENSITIVITY_DEG_PER_PX,
        dy * LOOK_SENSITIVITY_DEG_PER_PX,
    )
}

/// Clears input that would otherwise get stuck on focus loss (e.g.
/// Alt-Tab) mid-drag or mid-flight.
fn clear_stuck_input_on_focus_loss(
    pressed_keys: &mut HashSet<KeyCode>,
    camera_mode: CameraMode,
    dragging: &mut bool,
    last_cursor: &mut Option<PhysicalPosition<f64>>,
) {
    pressed_keys.clear();

    if camera_mode == CameraMode::Orbit {
        *dragging = false;
        *last_cursor = None;
    }
}

/// Snaps the cursor back to center — for the `Confined` grab-mode
/// fallback, which (unlike `Locked`) can still hit the window edge.
fn recenter_cursor(window: &Window) {
    let size = window.inner_size();
    let center = PhysicalPosition::new(size.width as f64 / 2.0, size.height as f64 / 2.0);
    let _ = window.set_cursor_position(center);
}

struct App {
    items: ItemMap,

    window_title: String,
    render_config: RenderConfig,

    running: Option<Running>,

    /// Left mouse button held over the window; only meaningful in Orbit.
    dragging: bool,

    /// Whether the FreeFly cursor grab fell back to `Confined` (no true
    /// `Locked` support), meaning it needs recentering after each motion.
    cursor_confined: bool,

    last_cursor: Option<PhysicalPosition<f64>>,

    /// Total cursor movement since the current drag started — used to
    /// tell an orbit drag apart from a click-to-pick.
    drag_distance_px: f32,

    /// Whether the current left-button drag is a Ctrl+drag box-select
    /// (see `State::start_box_select`) rather than an orbit drag —
    /// decided at press time by whether Ctrl was held, and routes
    /// `CursorMoved`/release to `State`'s box-select methods instead of
    /// `orbit_camera`/`handle_click_release` for the rest of that drag.
    box_selecting: bool,

    /// When and where the most recent pick-click landed — compared
    /// against the *next* one to detect a double-click (focus on the
    /// item under the cursor) without winit's raw events carrying a
    /// click-count of their own.
    last_click: Option<(Instant, PhysicalPosition<f64>)>,

    camera_mode: CameraMode,

    /// Movement keys held, for continuous per-frame free-fly movement.
    pressed_keys: HashSet<KeyCode>,

    /// Free-fly speed in world units/second; adjustable via scroll.
    fly_speed: f32,

    last_frame: Instant,

    /// Diagnostics only (see `handle_redraw`'s heartbeat log): total
    /// `RedrawRequested` events handled, and when the last heartbeat
    /// line was printed.
    redraw_count: u64,
    last_heartbeat: Instant,

    /// While `Some`, keep requesting redraws until this instant even
    /// with nothing else going on — extended by [`UI_SETTLE_DURATION`]
    /// every time an event egui actually reacted to comes through (see
    /// `window_event`'s use of this). Covers egui's own collapsible-panel
    /// open/close animation (`Style::animation_time`, ~0.2s): egui
    /// requests exactly one immediate repaint the instant a "▼"/"▶" is
    /// toggled, but the animation itself only advances by *elapsed
    /// wall-clock time* between calls into egui and never re-requests a
    /// repaint for the rest of its own duration (see `State::
    /// egui_wants_repaint`'s doc comment for why that method alone can't
    /// carry it) — without this, the event-driven (`ControlFlow::Wait`)
    /// loop would render one frame barely past the click and then freeze
    /// there until some unrelated event happened to wake it back up, at
    /// which point the panel would jump most of the way to its final
    /// state in that one frame instead of visibly easing into it.
    /// Deliberately not narrowed to *which* event or *which* widget
    /// caused it — egui doesn't expose "a collapse animation specifically
    /// just started", and a plain timed window after any egui-consumed
    /// event is simpler and safer than trying to infer that (egui's own
    /// equivalent blanket option, `repaint_on_widget_change`, is
    /// deliberately left off elsewhere in this file for exactly the
    /// reason its own docs give: "may lead to endless repaints for an
    /// unknown reason").
    ui_settle_until: Option<Instant>,

    /// Whether a `render()` failure has already been printed to stderr
    /// once this session — see `handle_redraw`'s use of this. Caps an
    /// otherwise-persistent GPU/surface failure to a single `eprintln!`
    /// instead of one per redraw, while `log::error!` still fires every
    /// time (for anyone who *does* have a logger configured to show it).
    render_error_reported: bool,
}

/// How long [`App::ui_settle_until`] keeps forcing redraws past the last
/// egui-consumed event — matches [`egui::Style::animation_time`]'s
/// default (~0.2s) plus a small margin, so a collapse animation started
/// right at the end of that window still gets to finish rather than
/// being cut off a few frames early.
const UI_SETTLE_DURATION: Duration = Duration::from_millis(250);

impl App {
    /// Switches [`CameraMode`] and grabs/releases the cursor to match.
    fn toggle_camera_mode(&mut self, window: &Window) {
        self.camera_mode = match self.camera_mode {
            CameraMode::Orbit => CameraMode::FreeFly,
            CameraMode::FreeFly => CameraMode::Orbit,
        };

        match self.camera_mode {
            CameraMode::FreeFly => {
                let locked = window.set_cursor_grab(CursorGrabMode::Locked).is_ok();
                self.cursor_confined =
                    !locked && window.set_cursor_grab(CursorGrabMode::Confined).is_ok();
                window.set_cursor_visible(false);

                if self.cursor_confined {
                    recenter_cursor(window);
                }

                self.dragging = false;
                self.last_cursor = None;
                self.pressed_keys.clear();
            }
            CameraMode::Orbit => {
                let _ = window.set_cursor_grab(CursorGrabMode::None);
                window.set_cursor_visible(true);
                self.cursor_confined = false;
                self.pressed_keys.clear();
            }
        }
    }

    fn handle_mouse_wheel(&mut self, delta: MouseScrollDelta) {
        let scroll_lines = match delta {
            MouseScrollDelta::LineDelta(_, y) => y,
            MouseScrollDelta::PixelDelta(pos) => (pos.y / 100.0) as f32,
        };

        match self.camera_mode {
            CameraMode::Orbit => {
                let factor = (1.0 - scroll_lines * ZOOM_SENSITIVITY).max(0.1);
                let Some(running) = &mut self.running else {
                    return;
                };
                running.state.zoom_camera(factor);
            }
            CameraMode::FreeFly => {
                self.fly_speed = (self.fly_speed * FLY_SPEED_SCROLL_FACTOR.powf(scroll_lines))
                    .clamp(MIN_FLY_SPEED, MAX_FLY_SPEED);
            }
        }
    }

    /// `wants_keyboard` is `true` while an egui text field (a region/axis
    /// label, or the add-item form) has focus — in that case every key
    /// here is left alone so typing "f" or "r" doesn't also toggle
    /// free-fly or reframe the camera out from under the field. The
    /// character itself still reaches the field regardless, via the
    /// unconditional `handle_egui_event` call in `window_event`.
    fn handle_keyboard_input(&mut self, event: KeyEvent, wants_keyboard: bool) {
        if wants_keyboard {
            return;
        }

        if event.state == ElementState::Pressed
            && !event.repeat
            && event.physical_key == PhysicalKey::Code(KeyCode::KeyF)
        {
            let Some(window) = self.running.as_ref().map(|r| r.window.clone()) else {
                return;
            };
            self.toggle_camera_mode(&window);
            return;
        }

        if event.state == ElementState::Pressed
            && !event.repeat
            && event.physical_key == PhysicalKey::Code(KeyCode::KeyR)
        {
            let Some(running) = &mut self.running else {
                return;
            };
            running.state.reset_camera();
            return;
        }

        if event.state == ElementState::Pressed
            && !event.repeat
            && event.physical_key == PhysicalKey::Code(KeyCode::F11)
        {
            let Some(running) = &mut self.running else {
                return;
            };
            // Borderless fullscreen on the window's current monitor. This
            // goes through the same winit fullscreen path every other
            // wgpu/winit app relies on, which is a more consistent way to
            // fill the screen than trusting the OS's own maximize/snap
            // gesture to always deliver a timely, correctly-sized
            // `Resized` event.
            let fullscreen = match running.window.fullscreen() {
                Some(_) => None,
                None => Some(winit::window::Fullscreen::Borderless(None)),
            };
            running.window.set_fullscreen(fullscreen);
            return;
        }

        if event.state == ElementState::Pressed
            && !event.repeat
            && event.physical_key == PhysicalKey::Code(KeyCode::KeyH)
        {
            let Some(running) = &mut self.running else {
                return;
            };
            running.state.toggle_help();
            return;
        }

        if event.state == ElementState::Pressed
            && !event.repeat
            && matches!(
                event.physical_key,
                PhysicalKey::Code(KeyCode::Delete) | PhysicalKey::Code(KeyCode::Backspace)
            )
        {
            let Some(running) = &mut self.running else {
                return;
            };
            running.state.delete_selected();
            return;
        }

        if event.state == ElementState::Pressed
            && !event.repeat
            && event.physical_key == PhysicalKey::Code(KeyCode::Escape)
        {
            let Some(running) = &mut self.running else {
                return;
            };
            running.state.clear_selection();
            return;
        }

        if event.state == ElementState::Pressed
            && !event.repeat
            && event.physical_key == PhysicalKey::Code(KeyCode::Tab)
        {
            let Some(running) = &mut self.running else {
                return;
            };
            let forward = !(self.pressed_keys.contains(&KeyCode::ShiftLeft)
                || self.pressed_keys.contains(&KeyCode::ShiftRight));
            running.state.cycle_selection(forward);
            return;
        }

        if event.state == ElementState::Pressed
            && !event.repeat
            && let PhysicalKey::Code(code) = event.physical_key
            && let Some(index) = bookmark_index_for_key(code)
        {
            let Some(running) = &mut self.running else {
                return;
            };
            running.state.goto_bookmark(index);
            return;
        }

        if let PhysicalKey::Code(code) = event.physical_key {
            match event.state {
                ElementState::Pressed => {
                    self.pressed_keys.insert(code);
                }
                ElementState::Released => {
                    self.pressed_keys.remove(&code);
                }
            }
        }
    }

    /// Handles a left-click release in Orbit mode: if the cursor barely
    /// moved since the press, it's a pick rather than an orbit drag.
    /// Shift held picks the comparison item instead of the primary one.
    fn handle_click_release(&mut self) {
        if self.drag_distance_px > CLICK_MAX_DRAG_PX {
            return;
        }

        let Some(position) = self.last_cursor else {
            return;
        };
        let Some(running) = &mut self.running else {
            return;
        };

        let shift_held = self.pressed_keys.contains(&KeyCode::ShiftLeft)
            || self.pressed_keys.contains(&KeyCode::ShiftRight);

        running
            .state
            .pick_and_select(position.x as f32, position.y as f32, shift_held);

        // A second plain (non-Shift) pick-click landing close to, and
        // soon after, the previous one focuses the camera tightly on
        // whatever just got (re-)selected — winit's `MouseInput` carries
        // no click-count of its own, so this is tracked by hand.
        // Shift-clicks are excluded: that's the compare gesture, which
        // doesn't have an obvious "focus on which of the two" meaning.
        let now = Instant::now();
        let is_double_click = is_double_click(now, position, self.last_click);
        self.last_click = Some((now, position));

        if is_double_click && !shift_held {
            running.state.focus_on_selected();
        }
    }

    fn handle_redraw(&mut self) {
        let now = Instant::now();
        let dt = now.duration_since(self.last_frame).as_secs_f32().min(0.1);
        self.last_frame = now;
        self.redraw_count += 1;

        // Diagnostic heartbeat (run with `RUST_LOG=dcv=debug` to see it):
        // proves whether `RedrawRequested` is still firing during a
        // "freeze" (a render-loop/present stall) or has stopped
        // altogether (an input-routing problem upstream of here, e.g.
        // nothing calling `request_redraw` anymore).
        if now.duration_since(self.last_heartbeat).as_secs_f32() >= 2.0 {
            log::debug!(
                "heartbeat: {} redraws so far, dragging={}, camera_mode={:?}",
                self.redraw_count,
                self.dragging,
                self.camera_mode
            );
            self.last_heartbeat = now;
        }

        let mut moving = false;

        let Some(running) = &mut self.running else {
            return;
        };

        if self.camera_mode == CameraMode::FreeFly {
            let (forward, right, up) = fly_input_axes(&self.pressed_keys);
            if forward != 0.0 || right != 0.0 || up != 0.0 {
                let distance = self.fly_speed * dt;
                running
                    .state
                    .fly_camera(forward * distance, right * distance, up * distance);
                moving = true;
            }
        }

        // `render()` uploads the current camera to the GPU itself
        // (after applying any filter-triggered reframe that only
        // happens inside it), so no separate `update()` call is needed
        // here beforehand.
        if let Err(err) = running.state.render() {
            log::error!("render failed: {err:?}");
            // Same "guarantee visibility even with no logger configured"
            // rationale as the two fatal-startup sites in `resumed`, but
            // capped to once per session (`render_error_reported`) since,
            // unlike those, a broken surface can keep failing on every
            // subsequent redraw instead of exiting outright.
            if !self.render_error_reported {
                self.render_error_reported = true;
                eprintln!("dcv: render failed: {err:?}");
            }
        }

        // A smooth camera transition (bookmark jump, reframe, focus —
        // see `State::start_camera_transition`) is a purely time-driven
        // animation — nothing about it generates its own input events,
        // so without this the (event-driven, `ControlFlow::Wait`) event
        // loop would only redraw once (whatever triggered the jump) and
        // then sit idle mid-transition until some unrelated event
        // happened to wake it back up. Checked *after* `render()`, which
        // is what just advanced (and, on the final frame, cleared) it.
        //
        // `egui_wants_repaint()` and `ui_settle_until` cover the same
        // problem for egui's own internal animations — most visibly,
        // every collapsible panel and section here easing open/closed
        // over `Style::animation_time` when its "▼"/"▶" is clicked (see
        // each one's own doc comment for why *both* are needed) — which
        // would otherwise freeze mid-collapse the exact same way a
        // camera transition would.
        let settling = self
            .ui_settle_until
            .is_some_and(|deadline| Instant::now() < deadline);
        if moving
            || running.state.is_transitioning_camera()
            || running.state.egui_wants_repaint()
            || settling
        {
            running.window.request_redraw();
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.running.is_some() {
            return;
        }

        let (width, height) = self
            .render_config
            .initial_window_size
            .unwrap_or((1280, 800));
        let attributes = Window::default_attributes()
            .with_title(self.window_title.as_str())
            .with_inner_size(winit::dpi::LogicalSize::new(width as f64, height as f64));

        let window = match event_loop.create_window(attributes) {
            Ok(window) => Arc::new(window),
            Err(err) => {
                // `log::error!` alone prints nothing unless a logger's
                // been initialized with a level that shows it (e.g.
                // `RUST_LOG=warn`, `examples/viewer.rs`'s own default) —
                // a caller that skipped that setup entirely would
                // otherwise see the window just silently never appear.
                // `eprintln!` guarantees this fatal failure is visible
                // either way.
                log::error!("window creation failed: {err}");
                eprintln!("dcv: window creation failed: {err}");
                event_loop.exit();
                return;
            }
        };

        match pollster::block_on(State::with_config(
            window.clone(),
            &self.items,
            self.render_config.clone(),
        )) {
            Ok(state) => {
                window.request_redraw();
                self.running = Some(Running { window, state });
            }
            Err(err) => {
                // Same rationale as the window-creation failure above.
                log::error!("renderer initialization failed: {err:?}");
                eprintln!("dcv: renderer initialization failed: {err:?}");
                event_loop.exit();
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, id: WindowId, event: WindowEvent) {
        let Some(running) = &mut self.running else {
            return;
        };

        if running.window.id() != id {
            return;
        }

        // Still fed to egui unconditionally (it needs every event for its
        // own widget hover/click/focus handling), but its `consumed`
        // return value is intentionally *not* used below to gate our own
        // camera controls — see `over_ui` for why.
        let _ = running.state.handle_egui_event(&event);

        // Whether the last known cursor position sits over one of our
        // floating panels, from `State::point_is_over_ui`'s precise rect
        // test — computed once per event so the press/wheel arms below
        // agree. Unlike `egui_winit`'s per-event `consumed` flag (which
        // reflects state as of the *previous* completed frame and was
        // observed misreporting an in-viewport press as "consumed"),
        // this checks the actual panel rects from the last frame drawn.
        // No known cursor position defaults to "not over UI", favoring a
        // working camera over a falsely-blocked one.
        let over_ui = self
            .last_cursor
            .is_some_and(|pos| running.state.point_is_over_ui(pos.x as f32, pos.y as f32));

        // Whether an egui text field currently has keyboard focus (a
        // region/axis label being edited, or the add-item form) — see
        // `handle_keyboard_input`.
        let wants_keyboard = running.state.wants_keyboard_input();

        // Almost any event reaching this point reflects something the
        // user just did that some part of the UI may need to redraw
        // for — egui in particular only *applies* queued input (typing
        // a character, toggling a checkbox) the next time a frame
        // actually runs, it doesn't act on `on_window_event` alone. This
        // is deliberately unconditional rather than threaded through
        // each arm below: three separate rounds of "the UI feels
        // delayed" bug reports each turned out to be one more specific
        // interaction that had been missed. `RedrawRequested` itself is
        // excluded so this can't loop forever requesting its own redraw.
        let is_redraw_request = matches!(event, WindowEvent::RedrawRequested);

        // Extends the "keep redrawing a little longer" window on every
        // real input event, same unconditional-rather-than-per-arm
        // reasoning as the redraw request just above — see
        // `ui_settle_until`'s own doc comment for exactly what this
        // covers (egui's own collapsible-panel open/close animation,
        // which needs several more frames past whichever single event
        // triggered it to actually finish easing open or closed).
        if !is_redraw_request {
            self.ui_settle_until = Some(Instant::now() + UI_SETTLE_DURATION);
        }

        match event {
            WindowEvent::CloseRequested => {
                event_loop.exit();
            }

            WindowEvent::Resized(size) => {
                running.state.resize(size);
            }

            WindowEvent::Focused(false) => {
                clear_stuck_input_on_focus_loss(
                    &mut self.pressed_keys,
                    self.camera_mode,
                    &mut self.dragging,
                    &mut self.last_cursor,
                );
                if self.box_selecting {
                    self.box_selecting = false;
                    running.state.cancel_box_select();
                }
            }

            WindowEvent::CursorLeft { .. } if self.camera_mode == CameraMode::Orbit => {
                self.dragging = false;
                self.last_cursor = None;
                if self.box_selecting {
                    self.box_selecting = false;
                    running.state.cancel_box_select();
                }
            }

            // `over_ui` only gates *starting* a drag (so clicking a panel
            // button doesn't also orbit the camera underneath it) — once
            // `self.dragging` is true, movement/release keep applying
            // regardless of where the cursor currently is. Gating every
            // step on it (or, previously, on egui's own `consumed` flag)
            // let a drag that merely passed under a floating panel
            // silently drop its release, leaving `dragging` stuck `true`
            // and the camera reacting to every future mouse move even
            // with the button no longer held.
            WindowEvent::MouseInput {
                state,
                button: MouseButton::Left,
                ..
            } if self.camera_mode == CameraMode::Orbit => match state {
                ElementState::Pressed if !over_ui => {
                    let ctrl_held = self.pressed_keys.contains(&KeyCode::ControlLeft)
                        || self.pressed_keys.contains(&KeyCode::ControlRight);
                    if ctrl_held && let Some(position) = self.last_cursor {
                        self.box_selecting = true;
                        running
                            .state
                            .start_box_select(position.x as f32, position.y as f32);
                        log::debug!("left-press: box-select started");
                    } else {
                        self.dragging = true;
                        self.drag_distance_px = 0.0;
                        log::debug!("left-press: drag started");
                    }
                }
                ElementState::Pressed => {
                    log::debug!("left-press ignored: cursor is over a UI panel");
                }
                ElementState::Released if self.box_selecting => {
                    self.box_selecting = false;
                    running.state.finish_box_select();
                    self.last_cursor = None;
                    log::debug!("left-release: box-select finished");
                }
                ElementState::Released if self.dragging => {
                    self.dragging = false;
                    self.handle_click_release();
                    self.last_cursor = None;
                    log::debug!(
                        "left-release: drag ended, distance={:.1}px",
                        self.drag_distance_px
                    );
                }
                ElementState::Released => {
                    log::debug!("left-release ignored: not currently dragging");
                }
            },

            WindowEvent::CursorMoved { position, .. } if self.camera_mode == CameraMode::Orbit => {
                if self.box_selecting {
                    running
                        .state
                        .update_box_select(position.x as f32, position.y as f32);
                } else if self.dragging
                    && let Some(last) = self.last_cursor
                {
                    let dx = (position.x - last.x) as f32;
                    let dy = (position.y - last.y) as f32;
                    self.drag_distance_px += dx.hypot(dy);

                    let (delta_yaw, delta_pitch) = orbit_delta_deg(dx, dy);
                    running.state.orbit_camera(delta_yaw, delta_pitch);
                }

                self.last_cursor = Some(position);
            }

            WindowEvent::MouseWheel { delta, .. } if !over_ui => {
                self.handle_mouse_wheel(delta);
            }

            WindowEvent::KeyboardInput { event, .. } => {
                self.handle_keyboard_input(event, wants_keyboard);
            }

            WindowEvent::RedrawRequested => {
                self.handle_redraw();
            }

            _ => {}
        }

        if !is_redraw_request && let Some(running) = &self.running {
            running.window.request_redraw();
        }
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: DeviceId,
        event: DeviceEvent,
    ) {
        let DeviceEvent::MouseMotion { delta: (dx, dy) } = event else {
            return;
        };

        if self.camera_mode != CameraMode::FreeFly {
            return;
        }

        let Some(running) = &mut self.running else {
            return;
        };

        running.state.look_camera(
            dx as f32 * LOOK_SENSITIVITY_DEG_PER_PX,
            dy as f32 * LOOK_SENSITIVITY_DEG_PER_PX,
        );
        running.window.request_redraw();

        if self.cursor_confined {
            recenter_cursor(&running.window);
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        event_loop.set_control_flow(ControlFlow::Wait);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fly_input_axes_are_zero_with_nothing_held() {
        let pressed = HashSet::new();
        assert_eq!(fly_input_axes(&pressed), (0.0, 0.0, 0.0));
    }

    #[test]
    fn fly_input_axes_map_w_to_forward_and_d_to_right() {
        let mut pressed = HashSet::new();
        pressed.insert(KeyCode::KeyW);
        pressed.insert(KeyCode::KeyD);

        let (forward, right, up) = fly_input_axes(&pressed);
        assert_eq!(forward, 1.0);
        assert_eq!(right, 1.0);
        assert_eq!(up, 0.0);
    }

    #[test]
    fn fly_input_axes_cancel_when_opposite_keys_are_both_held() {
        let mut pressed = HashSet::new();
        pressed.insert(KeyCode::KeyW);
        pressed.insert(KeyCode::KeyS);
        pressed.insert(KeyCode::KeyA);
        pressed.insert(KeyCode::KeyD);
        pressed.insert(KeyCode::Space);
        pressed.insert(KeyCode::ShiftLeft);

        assert_eq!(fly_input_axes(&pressed), (0.0, 0.0, 0.0));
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
        assert_eq!(bookmark_index_for_key(KeyCode::Digit1), Some(0));
        assert_eq!(bookmark_index_for_key(KeyCode::Digit5), Some(4));
        assert_eq!(bookmark_index_for_key(KeyCode::Digit9), Some(8));
    }

    #[test]
    fn bookmark_index_for_key_ignores_non_digit_keys() {
        assert_eq!(bookmark_index_for_key(KeyCode::Digit0), None);
        assert_eq!(bookmark_index_for_key(KeyCode::KeyW), None);
    }

    #[test]
    fn is_double_click_is_false_with_no_previous_click() {
        assert!(!is_double_click(
            Instant::now(),
            PhysicalPosition::new(100.0, 100.0),
            None
        ));
    }

    #[test]
    fn is_double_click_is_true_within_the_time_and_distance_thresholds() {
        let first = Instant::now();
        let position = PhysicalPosition::new(100.0, 100.0);
        let second_position = PhysicalPosition::new(101.0, 99.0);

        assert!(is_double_click(
            first + Duration::from_millis(200),
            second_position,
            Some((first, position)),
        ));
    }

    #[test]
    fn is_double_click_is_false_once_the_time_threshold_is_exceeded() {
        let first = Instant::now();
        let position = PhysicalPosition::new(100.0, 100.0);

        assert!(!is_double_click(
            first + DOUBLE_CLICK_MAX_INTERVAL + Duration::from_millis(1),
            position,
            Some((first, position)),
        ));
    }

    #[test]
    fn is_double_click_is_false_once_the_distance_threshold_is_exceeded() {
        let first = Instant::now();
        let position = PhysicalPosition::new(100.0, 100.0);
        let far_position = PhysicalPosition::new(100.0 + DOUBLE_CLICK_MAX_DISTANCE_PX + 1.0, 100.0);

        assert!(!is_double_click(
            first + Duration::from_millis(50),
            far_position,
            Some((first, position)),
        ));
    }

    #[test]
    fn focus_loss_in_free_fly_clears_stuck_movement_keys() {
        let mut pressed = HashSet::new();
        pressed.insert(KeyCode::KeyW);
        let mut dragging = false;
        let mut last_cursor = None;

        clear_stuck_input_on_focus_loss(
            &mut pressed,
            CameraMode::FreeFly,
            &mut dragging,
            &mut last_cursor,
        );

        assert!(pressed.is_empty());
    }

    #[test]
    fn focus_loss_in_orbit_clears_both_keys_and_drag_state() {
        let mut pressed = HashSet::new();
        pressed.insert(KeyCode::KeyW);
        let mut dragging = true;
        let mut last_cursor = Some(PhysicalPosition::new(12.0, 34.0));

        clear_stuck_input_on_focus_loss(
            &mut pressed,
            CameraMode::Orbit,
            &mut dragging,
            &mut last_cursor,
        );

        assert!(pressed.is_empty());
        assert!(!dragging);
        assert!(last_cursor.is_none());
    }
}
