//! egui overlay: the region filter panel, the language legend (doubling
//! as a per-language visibility toggle), the item inspector / compare
//! panel, and the projected compass direction labels.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::model::{
    AxisLabels, Item, ItemId, Position, Quadrant, RegionFilter, RegionLabels, language_color,
};

use super::camera::Camera;
use super::geometry::{
    CompassDirection, compass_label_points, effective_language_color, item_is_visible,
};
use super::state::{
    BulkEditForm, GenerationStatus, MAX_BOOKMARKS, MAX_CUBE_SCALE, MIN_CUBE_SCALE, NewItemForm,
    NewPropertyForm, RegionCounts, SaveStatus, SettingsForm,
};

/// What the "Inspector" panel shows this frame. Mutually exclusive by
/// construction in `State::render`: compare mode only happens when a
/// *second* item is also selected, and editing only happens when it
/// isn't — so there's never a moment where a mutable borrow of one item
/// and an immutable borrow of another, both drawn from `State::items`,
/// would need to coexist.
pub(super) enum InspectorTarget<'a> {
    /// Nothing selected.
    None,
    /// One item selected — shown as a live editor.
    Edit(&'a mut Item),
    /// Two items selected — shown as a read-only side-by-side diff.
    Compare(&'a Item, &'a Item),
}

fn color32(rgb: [f32; 3]) -> egui::Color32 {
    egui::Color32::from_rgb(
        (rgb[0].clamp(0.0, 1.0) * 255.0) as u8,
        (rgb[1].clamp(0.0, 1.0) * 255.0) as u8,
        (rgb[2].clamp(0.0, 1.0) * 255.0) as u8,
    )
}

/// Side length of the show/hide square button in [`draw_filter_row`] —
/// big enough to read as a real button (and as its own color swatch),
/// and to match the color-picker/reset buttons beside it closely enough
/// that all three read as one button group, not one prominent control
/// plus two afterthoughts.
const FILTER_BUTTON_SIZE: f32 = 20.0;

/// One show/hide + color + rename row, shared by the "Languages" panel
/// and the generic per-property "Properties" panels below it (see
/// `draw_property_filters`) — the same layout and interaction wherever a
/// set of distinct values needs to be toggle-able and (locally)
/// color-tagged: three square buttons on the left — show/hide (filled
/// with the value's actual color when visible, so it's never a separate,
/// possibly-inconsistent indicator next to the *real* color; just an
/// outline when hidden), change color, and reset color (which only takes
/// up space at all once there's actually a custom color to reset back
/// from) — then a rename field that fills whatever width is left before
/// the count on the far right, rather than a fixed width that clips a
/// longer value like "TypeScript".
///
/// Doesn't know what "hidden" or "a custom color" mean for the caller's
/// own value space (a language, or one property's value) — just renders
/// the row against the state it's handed and reports back what was
/// clicked, so callers with differently-shaped tracking maps can share
/// one implementation and look identical while doing it.
fn draw_filter_row(
    ui: &mut egui::Ui,
    count: usize,
    hidden: &mut bool,
    effective_color: [f32; 3],
    has_custom_color: bool,
    draft: &mut String,
) -> (Option<[f32; 3]>, bool) {
    ui.horizontal(|ui| {
        let (rect, response) = ui.allocate_exact_size(
            egui::vec2(FILTER_BUTTON_SIZE, FILTER_BUTTON_SIZE),
            egui::Sense::click(),
        );
        let swatch_color = color32(effective_color);
        if *hidden {
            ui.painter().rect_stroke(
                rect,
                3.0,
                egui::Stroke::new(1.5, swatch_color),
                egui::StrokeKind::Inside,
            );
        } else {
            ui.painter().rect_filled(rect, 3.0, swatch_color);
        }
        let response = response.on_hover_text(if *hidden {
            "Hidden — click to show"
        } else {
            "Visible — click to hide"
        });
        if response.clicked() {
            *hidden = !*hidden;
        }

        let mut color = effective_color;
        let color_changed = egui::widgets::color_picker::color_edit_button_rgb(ui, &mut color)
            .on_hover_text("Change color")
            .changed()
            .then_some(color);

        let mut color_reset = false;
        if has_custom_color
            && ui
                .small_button("⟲")
                .on_hover_text("Reset to the default color")
                .clicked()
        {
            color_reset = true;
        }

        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(egui::RichText::new(format!("({count})")).small().weak());
            let response = ui.add_sized(
                egui::vec2(ui.available_width(), FILTER_BUTTON_SIZE),
                egui::TextEdit::singleline(draft),
            );
            suppress_click_jitter_selection(ui, &response);
        });

        (color_changed, color_reset)
    })
    .inner
}

/// A click that moves less than this many logical points between press
/// and release still counts as a plain click, not a drag — the same
/// small dead zone `app.rs`'s own `CLICK_MAX_DRAG_PX` gives the 3D
/// view's orbit-vs-pick distinction, applied here to text selection
/// instead (see [`suppress_click_jitter_selection`]).
const CLICK_MAX_DRAG_POINTS: f32 = 4.0;

/// Keeps a plain click into a text field from leaving behind an
/// accidental selection. `egui::TextEdit`'s own default behavior treats
/// *any* movement between press and release as a drag, continuously
/// extending the selection to wherever the pointer currently is — so
/// even the sub-pixel jitter that's unavoidable on a trackpad or a
/// sensitive mouse turns an ordinary click into a stray one-or-few-
/// character highlight, one that then has to be clicked away elsewhere
/// to clear (an earlier attempt at fixing this, forcing a fresh focus to
/// select *all* the field's text, didn't actually help: it only ran once,
/// on the frame focus was gained, and got overwritten by egui's own
/// per-frame drag handling on the very next frame the button was still
/// down — the click itself was never the one-frame event that fix
/// assumed).
///
/// While the primary button is down on this field and the total
/// movement since press is still under [`CLICK_MAX_DRAG_POINTS`], this
/// collapses the selection down to a plain cursor at the current
/// position *every frame*, continuously undoing whatever partial
/// selection egui's own per-frame handling just computed for that
/// (still tiny) movement. The instant real, deliberate dragging crosses
/// the threshold, this stops touching anything at all — click-and-drag
/// text selection keeps working completely normally when it's actually
/// wanted. Call right after adding any `TextEdit` (singleline or
/// multiline alike — both share the same underlying cursor/selection
/// state).
fn suppress_click_jitter_selection(ui: &egui::Ui, response: &egui::Response) {
    if !response.is_pointer_button_down_on() {
        return;
    }

    let total_drag = ui
        .input(|i| i.pointer.total_drag_delta())
        .unwrap_or_default();
    if total_drag.length() > CLICK_MAX_DRAG_POINTS {
        return;
    }

    let Some(mut state) = egui::TextEdit::load_state(ui.ctx(), response.id) else {
        return;
    };
    if let Some(range) = state.cursor.char_range()
        && !range.is_empty()
    {
        state
            .cursor
            .set_char_range(Some(egui::text::CCursorRange::one(range.primary)));
        state.store(ui.ctx(), response.id);
    }
}

/// Draws every interactive panel for one frame and returns each
/// floating panel's actual screen-space rect (in egui points, not
/// physical pixels). The caller uses these for its own pointer-over-UI
/// hit test rather than trusting `egui_winit`'s per-event `consumed`
/// flag, which is computed from state as of the *previous* completed
/// frame and can misreport a press over the bare 3D view as "consumed"
/// — see `State::point_is_over_ui`.
///
/// *Not* the compass labels, which need the frame's *final* camera (see
/// [`draw_compass_labels`] and its call site in `State::render`): this
/// function is what may itself change the camera, by mutating `filter`,
/// which `State::render` reacts to by reframing *after* this returns.
/// Calling both from the same camera snapshot would project labels from
/// the camera as it was *before* that reframe.
///
/// Many arguments by design — this is the one place per frame that
/// threads the render loop's otherwise-disjoint pieces (filters, labels,
/// the add-item draft, selection) into the UI; splitting it into a
/// struct would just move the same fields one level down without
/// reducing what the caller assembles.
#[allow(clippy::too_many_arguments)]
pub fn draw_panels(
    ctx: &egui::Context,
    search_query: &mut String,
    show_item_labels: &mut bool,
    show_compass: &mut bool,
    show_connections: &mut bool,
    cube_scale: &mut f32,
    show_help: &mut bool,
    language_counts: &BTreeMap<String, usize>,
    region_counts: &RegionCounts,
    filter: &mut RegionFilter,
    region_labels: &mut RegionLabels,
    axis_labels: &mut AxisLabels,
    show_axis_labels_panel: &mut bool,
    hidden_languages: &mut HashSet<String>,
    language_name_drafts: &mut HashMap<String, String>,
    language_rename_requested: &mut Option<(String, String)>,
    custom_colors: &HashMap<String, [f32; 3]>,
    color_override_requested: &mut Option<(String, [f32; 3])>,
    color_reset_requested: &mut Option<String>,
    property_value_counts: &BTreeMap<String, BTreeMap<String, usize>>,
    hidden_property_values: &mut HashMap<String, HashSet<String>>,
    property_value_colors: &HashMap<String, HashMap<String, [f32; 3]>>,
    property_color_override_requested: &mut Option<(String, String, [f32; 3])>,
    property_color_reset_requested: &mut Option<(String, String)>,
    property_value_drafts: &mut HashMap<String, HashMap<String, String>>,
    property_rename_requested: &mut Option<(String, String, String)>,
    visible_items: &[(ItemId, String, String)],
    selected_id: Option<&ItemId>,
    compare_id: Option<&ItemId>,
    list_selection_requested: &mut Option<(ItemId, bool)>,
    multi_selected: &HashSet<ItemId>,
    multi_toggle_requested: &mut Option<ItemId>,
    range_select_requested: &mut Option<ItemId>,
    bulk_delete_requested: &mut bool,
    multi_select_clear_requested: &mut bool,
    bulk_edit_form: &mut BulkEditForm,
    bulk_move_requested: &mut bool,
    bulk_set_language_requested: &mut bool,
    multi_focus_requested: &mut bool,
    inspector_target: InspectorTarget<'_>,
    other_items: &[(ItemId, String)],
    editing_selected: &mut bool,
    clear_selection: &mut bool,
    delete_requested: &mut bool,
    duplicate_requested: &mut bool,
    focus_requested: &mut bool,
    remove_property_key: &mut Option<String>,
    all_property_keys: &BTreeSet<String>,
    new_property_form: &mut NewPropertyForm,
    new_item_form: &mut NewItemForm,
    item_submitted: &mut bool,
    settings: &mut SettingsForm,
    generation_status: &GenerationStatus,
    generation_in_progress: bool,
    generate_clicked: &mut bool,
    save_available: bool,
    save_status: &SaveStatus,
    save_clicked: &mut bool,
    undo_available: bool,
    redo_available: bool,
    undo_clicked: &mut bool,
    redo_clicked: &mut bool,
    undo_labels: &[String],
    redo_labels: &[String],
    undo_to_requested: &mut Option<usize>,
    redo_to_requested: &mut Option<usize>,
    export_path_draft: &mut String,
    export_status: &SaveStatus,
    export_clicked: &mut bool,
    import_path_draft: &mut String,
    import_status: &SaveStatus,
    import_clicked: &mut bool,
    bookmark_names: &[String],
    bookmark_name_draft: &mut String,
    bookmark_save_clicked: &mut bool,
    bookmark_goto_requested: &mut Option<usize>,
    bookmark_remove_requested: &mut Option<usize>,
    total_item_count: usize,
    clear_all_clicked: &mut bool,
) -> Vec<egui::Rect> {
    let mut panel_rects = Vec::new();

    // Left stack: Search -> Regions -> Axis Labels -> Inspector, each
    // positioned below the previous using its *just-computed* rect
    // rather than a bottom-anchor. A bottom-anchor needs to know its own
    // height before layout, which egui only knows *after* — lagging a
    // frame behind whenever that content's size changes (this bit
    // Inspector before: its hint text growing into a full item's
    // properties on the first click used the *previous*, smaller, size
    // to position it). Rect-chaining doesn't have that problem regardless
    // of how much a panel's own height varies from one frame to the next
    // — every panel here is collapsible (so its rect shrinks to just its
    // title bar when the user tucks it away, decluttering on request —
    // every window shares the same collapse-arrow convention for exactly
    // this reason, not just some of them), and the chain still can't lag
    // since each `top` is computed from the *actual* rect the previous
    // call just returned, in this same pass.
    //
    // Axis Labels, Languages, Add Item, Settings, and Bookmarks all start
    // *collapsed* (`default_open(false)`) — that first-run choice, not
    // whether a panel is collapsible at all, is what actually keeps the
    // initial view from being wall-to-wall floating windows; after that,
    // egui remembers each one's open/closed state per its own title, so
    // a user's choice to (un)collapse anything sticks across frames with
    // no bookkeeping needed here.
    let search_rect = draw_search(
        ctx,
        search_query,
        show_item_labels,
        show_compass,
        show_connections,
        cube_scale,
    );
    panel_rects.extend(search_rect);

    // Its own corner (center-top), unrelated to any stack — shown only
    // on demand (`H`), so there's no positioning to coordinate with.
    panel_rects.extend(draw_help(ctx, show_help));

    let region_top = search_rect.map_or(12.0, |rect| rect.max.y + 12.0);
    let region_rect = draw_region_filter(
        ctx,
        filter,
        region_labels,
        region_counts,
        show_axis_labels_panel,
        region_top,
    );
    panel_rects.extend(region_rect);

    let axis_labels_top = region_rect.map_or(region_top, |rect| rect.max.y + 12.0);
    let axis_labels_rect =
        draw_axis_labels(ctx, axis_labels, *show_axis_labels_panel, axis_labels_top);
    panel_rects.extend(axis_labels_rect);

    let inspector_top = axis_labels_rect.map_or(axis_labels_top, |rect| rect.max.y + 12.0);
    panel_rects.extend(draw_inspector(
        ctx,
        inspector_target,
        editing_selected,
        clear_selection,
        delete_requested,
        duplicate_requested,
        focus_requested,
        remove_property_key,
        new_property_form,
        all_property_keys,
        custom_colors,
        other_items,
        inspector_top,
    ));

    // Right stack: Items (which also hosts "Add item" — see
    // `draw_item_list`'s doc comment) -> Languages -> Properties. "Items"
    // comes first since it (like Search) is about finding/selecting a
    // specific item by name rather than editing the map's structure,
    // which is what Languages/Properties are about; Languages before
    // Properties since every item has a language but properties are
    // optional, and Properties (see `draw_property_filters`) is just
    // Languages' same show/hide/color/rename idea generalized to every
    // other property key in use.
    let (item_list_rect, submitted) = draw_item_list(
        ctx,
        visible_items,
        selected_id,
        compare_id,
        list_selection_requested,
        multi_selected,
        multi_toggle_requested,
        range_select_requested,
        bulk_delete_requested,
        multi_select_clear_requested,
        bulk_edit_form,
        bulk_move_requested,
        bulk_set_language_requested,
        multi_focus_requested,
        new_item_form,
    );
    panel_rects.extend(item_list_rect);
    *item_submitted = submitted;

    let legend_top = item_list_rect.map_or(12.0, |rect| rect.max.y + 12.0);
    let legend_rect = draw_legend(
        ctx,
        language_counts,
        hidden_languages,
        language_name_drafts,
        language_rename_requested,
        custom_colors,
        color_override_requested,
        color_reset_requested,
        legend_top,
    );
    panel_rects.extend(legend_rect);

    let properties_top = legend_rect.map_or(legend_top, |rect| rect.max.y + 12.0);
    let properties_rect = draw_property_filters(
        ctx,
        property_value_counts,
        hidden_property_values,
        property_value_colors,
        property_color_override_requested,
        property_color_reset_requested,
        property_value_drafts,
        property_rename_requested,
        properties_top,
    );
    panel_rects.extend(properties_rect);

    // Its own corner (bottom-right), independent of both stacks above —
    // nothing else is positioned relative to it, so it doesn't matter
    // that it's collapsible/variable-size.
    let (settings_rect, generate, save, undo, redo, export, import, clear_all) = draw_settings(
        ctx,
        settings,
        generation_status,
        generation_in_progress,
        save_available,
        save_status,
        undo_available,
        redo_available,
        undo_labels,
        redo_labels,
        undo_to_requested,
        redo_to_requested,
        export_path_draft,
        export_status,
        import_path_draft,
        import_status,
        total_item_count,
    );
    panel_rects.extend(settings_rect);
    *generate_clicked = generate;
    *save_clicked = save;
    *undo_clicked = undo;
    *redo_clicked = redo;
    *export_clicked = export;
    *import_clicked = import;
    *clear_all_clicked = clear_all;

    // Its own corner too (bottom-left), for the same reason.
    let bookmarks_rect = draw_bookmarks(
        ctx,
        bookmark_names,
        bookmark_name_draft,
        bookmark_save_clicked,
        bookmark_goto_requested,
        bookmark_remove_requested,
    );
    panel_rects.extend(bookmarks_rect);

    panel_rects
}

/// A live text filter, in addition to the region/language filters: an
/// item must also match `query` (see `geometry::item_matches_search`,
/// case-insensitive against name, language, and property keys/values) to
/// be drawn, pickable, or labeled. Deliberately doesn't reframe the
/// camera as it narrows down (unlike the region filter — see
/// `State::render`'s reasoning), since that would mean jerking the
/// camera around on every keystroke rather than a deliberate discrete
/// toggle; press `R` to reframe on the filtered set once done typing.
///
/// Also hosts "Show item name labels", "Show compass rose", and "Show
/// connections" — grouped here rather than in their own panel since all
/// three are about managing what the 3D view shows, not about the item
/// *data* itself the way the other panels are.
fn draw_search(
    ctx: &egui::Context,
    query: &mut String,
    show_item_labels: &mut bool,
    show_compass: &mut bool,
    show_connections: &mut bool,
    cube_scale: &mut f32,
) -> Option<egui::Rect> {
    egui::Window::new("Search")
        .anchor(egui::Align2::LEFT_TOP, egui::vec2(12.0, 12.0))
        .resizable(false)
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                let response = ui.add(
                    egui::TextEdit::singleline(query)
                        .hint_text("name, language, or property...")
                        .desired_width(200.0),
                );
                suppress_click_jitter_selection(ui, &response);
                if !query.is_empty() && ui.small_button("×").clicked() {
                    query.clear();
                }
            });
            ui.checkbox(show_item_labels, "Show item name labels");
            ui.checkbox(show_compass, "Show compass rose");
            ui.checkbox(show_connections, "Show connections");
            ui.add(
                egui::Slider::new(cube_scale, MIN_CUBE_SCALE..=MAX_CUBE_SCALE).text("Cube size"),
            );
            ui.label(
                egui::RichText::new("Press H for keyboard shortcuts")
                    .small()
                    .weak(),
            );
        })
        .map(|response| response.response.rect)
}

/// The "Help" panel: a static reference for every keyboard shortcut,
/// toggled by `H` (bound in `app.rs`) — `show` is that toggle's state,
/// flipped there, just read (and reset via the "×") here. `None` (drawn
/// at all) while hidden, same as every other conditionally-shown panel
/// in this file, so a hidden Help contributes nothing to `panel_rects`.
fn draw_help(ctx: &egui::Context, show: &mut bool) -> Option<egui::Rect> {
    if !*show {
        return None;
    }

    egui::Window::new("Help")
        .anchor(egui::Align2::CENTER_TOP, egui::vec2(0.0, 12.0))
        .resizable(false)
        .collapsible(false)
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Keyboard shortcuts").strong());
                if ui.small_button("×").clicked() {
                    *show = false;
                }
            });
            ui.separator();

            const SHORTCUTS: [(&str, &str); 18] = [
                ("H", "Toggle this help"),
                ("F", "Toggle free-fly camera"),
                ("R", "Reframe camera on visible items"),
                ("F11", "Toggle fullscreen"),
                ("Ctrl+S", "Save (if a save path is configured)"),
                ("Ctrl+Z", "Undo"),
                ("Ctrl+Shift+Z", "Redo"),
                ("1-9", "Jump to a saved camera bookmark"),
                ("Tab / Shift+Tab", "Cycle selection forward / backward"),
                ("Delete / Backspace", "Delete the selected item"),
                ("Escape", "Clear the selection"),
                ("Click", "Select the item under the cursor"),
                ("Shift+Click", "Compare with the current selection"),
                ("Double-click", "Focus the camera on that item"),
                ("Ctrl+Drag", "Box-select items into the multi-selection"),
                ("Ctrl+A", "Add every visible item to the multi-selection"),
                ("WASD / Space / Shift", "Move (free-fly mode)"),
                ("Scroll", "Zoom (orbit) / fly speed (free-fly)"),
            ];

            egui::Grid::new("help_grid")
                .num_columns(2)
                .striped(true)
                .show(ui, |ui| {
                    for (key, description) in SHORTCUTS {
                        ui.strong(key);
                        ui.label(description);
                        ui.end_row();
                    }
                });

            ui.separator();
            ui.label(
                egui::RichText::new("Ignored while a text field has focus")
                    .small()
                    .weak(),
            );
        })
        .map(|response| response.response.rect)
}

/// Sets `only` true and every other quadrant false, leaving the
/// vertical half untouched — a one-click way to isolate a single
/// quadrant instead of manually unchecking the other three.
fn isolate_quadrant(filter: &mut RegionFilter, only: Quadrant) {
    filter.north_east = only == Quadrant::NorthEast;
    filter.north_west = only == Quadrant::NorthWest;
    filter.south_east = only == Quadrant::SouthEast;
    filter.south_west = only == Quadrant::SouthWest;
}

/// One quadrant's checkbox + editable name + item count + isolate
/// button, in a row. The name field edits `region_labels` (purely
/// cosmetic — see its own doc comment) independently of the checkbox,
/// which edits `filter`.
fn quadrant_cell(
    ui: &mut egui::Ui,
    filter: &mut RegionFilter,
    region_labels: &mut RegionLabels,
    quadrant: Quadrant,
    count: usize,
) {
    ui.horizontal(|ui| {
        let (checked, name) = match quadrant {
            Quadrant::NorthEast => (&mut filter.north_east, &mut region_labels.north_east),
            Quadrant::NorthWest => (&mut filter.north_west, &mut region_labels.north_west),
            Quadrant::SouthEast => (&mut filter.south_east, &mut region_labels.south_east),
            Quadrant::SouthWest => (&mut filter.south_west, &mut region_labels.south_west),
        };
        ui.checkbox(checked, "");
        let response = ui.add(egui::TextEdit::singleline(name).desired_width(70.0));
        suppress_click_jitter_selection(ui, &response);
        ui.label(egui::RichText::new(format!("({count})")).small().weak());
        if ui.small_button("only").clicked() {
            isolate_quadrant(filter, quadrant);
        }
    });
}

fn draw_region_filter(
    ctx: &egui::Context,
    filter: &mut RegionFilter,
    region_labels: &mut RegionLabels,
    region_counts: &RegionCounts,
    show_axis_labels_panel: &mut bool,
    top: f32,
) -> Option<egui::Rect> {
    egui::Window::new("Regions")
        .anchor(egui::Align2::LEFT_TOP, egui::vec2(12.0, top))
        .resizable(false)
        .show(ctx, |ui| {
            ui.label("Horizontal quadrant");
            // `num_columns` isn't just cosmetic: without it, `egui::Grid`
            // never learns which column is "last" and so never gives a
            // width-hungry widget (like a `TextEdit`) more than its
            // ~40px interact-size floor — every field in this file was
            // stuck at that floor, permanently, regardless of its own
            // `desired_width`, until this was added to every grid below.
            egui::Grid::new("quadrant_grid")
                .num_columns(2)
                .show(ui, |ui| {
                    quadrant_cell(
                        ui,
                        filter,
                        region_labels,
                        Quadrant::NorthWest,
                        region_counts.north_west,
                    );
                    quadrant_cell(
                        ui,
                        filter,
                        region_labels,
                        Quadrant::NorthEast,
                        region_counts.north_east,
                    );
                    ui.end_row();
                    quadrant_cell(
                        ui,
                        filter,
                        region_labels,
                        Quadrant::SouthWest,
                        region_counts.south_west,
                    );
                    quadrant_cell(
                        ui,
                        filter,
                        region_labels,
                        Quadrant::SouthEast,
                        region_counts.south_east,
                    );
                    ui.end_row();
                });

            ui.separator();

            ui.label("Vertical half");
            ui.horizontal(|ui| {
                ui.checkbox(&mut filter.up, "");
                let up_response =
                    ui.add(egui::TextEdit::singleline(&mut region_labels.up).desired_width(70.0));
                suppress_click_jitter_selection(ui, &up_response);
                ui.label(
                    egui::RichText::new(format!("({})", region_counts.up))
                        .small()
                        .weak(),
                );
                ui.checkbox(&mut filter.down, "");
                let down_response =
                    ui.add(egui::TextEdit::singleline(&mut region_labels.down).desired_width(70.0));
                suppress_click_jitter_selection(ui, &down_response);
                ui.label(
                    egui::RichText::new(format!("({})", region_counts.down))
                        .small()
                        .weak(),
                );
            });

            ui.separator();

            if ui.button("Show all regions").clicked() {
                *filter = RegionFilter::default();
            }
            ui.label(
                egui::RichText::new("Camera reframes on the visible set")
                    .small()
                    .weak(),
            );

            ui.separator();
            ui.checkbox(show_axis_labels_panel, "Show axis label editor");
        })
        .map(|response| response.response.rect)
}

/// Editable text for the 6 directions the 3D compass rose labels —
/// purely cosmetic, same as the region names above. `top` positions
/// this panel below "Regions"; see `draw_panels`' left-stack comment.
/// Hidden entirely (not just collapsed) unless `show` — "Regions"'
/// "Show axis label editor" checkbox — since renaming the compass
/// directions is a rare, one-off cosmetic tweak most sessions never
/// touch, not something worth a permanent panel (even a collapsed one)
/// competing for space with the panels actually in use every session.
///
/// A `Grid` (not 6 independent `ui.horizontal` rows, which is what this
/// used to be) so every caption shares one column width and the 6 text
/// fields line up under each other instead of each starting wherever
/// its own ("+X" vs "+Y" etc.) caption happened to end.
fn draw_axis_labels(
    ctx: &egui::Context,
    axis_labels: &mut AxisLabels,
    show: bool,
    top: f32,
) -> Option<egui::Rect> {
    if !show {
        return None;
    }

    let field = |ui: &mut egui::Ui, caption: &str, value: &mut String| {
        ui.label(caption);
        let response = ui.add(egui::TextEdit::singleline(value).desired_width(100.0));
        suppress_click_jitter_selection(ui, &response);
        ui.end_row();
    };

    egui::Window::new("Axis Labels")
        .anchor(egui::Align2::LEFT_TOP, egui::vec2(12.0, top))
        .resizable(false)
        .show(ctx, |ui| {
            egui::Grid::new("axis_labels_grid")
                .num_columns(2)
                .show(ui, |ui| {
                    field(ui, "+X", &mut axis_labels.east);
                    field(ui, "-X", &mut axis_labels.west);
                    field(ui, "+Z", &mut axis_labels.north);
                    field(ui, "-Z", &mut axis_labels.south);
                    field(ui, "+Y", &mut axis_labels.up);
                    field(ui, "-Y", &mut axis_labels.down);
                });
        })
        .map(|response| response.response.rect)
}

/// Sanity cap on rows shown in the "Items" list — same rationale as
/// [`MAX_ITEM_LABELS`]: keeps a very large (filtered) item set from
/// making the panel an unusable, ever-growing scroll rather than
/// something actually browsable by hand. Narrowing the Search box is the
/// intended way to get under this, not scrolling past it.
const MAX_ITEM_LIST_ROWS: usize = 500;

/// A scrollable list of every item passing the region/language/search
/// filters (`visible_items`, precomputed by the caller — see
/// `geometry::item_is_visible`, the same predicate that decides what's
/// drawn and pickable in 3D), so an item can be selected by name instead
/// of clicking its cube, which gets hard once several are close together
/// or occluded. Clicking a row selects it as the primary selection, same
/// as a plain click on its cube; Shift-clicking a row picks it as the
/// comparison item instead, same as Shift-click in 3D.
///
/// Ctrl+click and Ctrl+Shift+click drive a *separate* selection —
/// `multi_selected`, checkbox-marked (`☑`) in the row text — for the
/// bulk-delete row (and the bulk-edit section below it) that appear once
/// it's non-empty. Deliberately not the same gesture as Shift-click
/// (compare): overloading Shift further would make "select a range" and
/// "pick a comparison item" ambiguous on the exact same click. Ctrl+drag
/// in the 3D view (see `app.rs`) builds up the same selection without
/// going through this list at all, row by row.
///
/// Also hosts the "Add item" section (see `draw_add_item_fields`) — this
/// window is therefore never skipped just because `visible_items` is
/// currently empty (unlike most other panels here), or there'd be no way
/// to add a first item back once every item is filtered out or deleted.
#[allow(clippy::too_many_arguments)]
fn draw_item_list(
    ctx: &egui::Context,
    visible_items: &[(ItemId, String, String)],
    selected_id: Option<&ItemId>,
    compare_id: Option<&ItemId>,
    selection_requested: &mut Option<(ItemId, bool)>,
    multi_selected: &HashSet<ItemId>,
    multi_toggle_requested: &mut Option<ItemId>,
    range_select_requested: &mut Option<ItemId>,
    bulk_delete_requested: &mut bool,
    multi_select_clear_requested: &mut bool,
    bulk_edit_form: &mut BulkEditForm,
    bulk_move_requested: &mut bool,
    bulk_set_language_requested: &mut bool,
    multi_focus_requested: &mut bool,
    new_item_form: &mut NewItemForm,
) -> (Option<egui::Rect>, bool) {
    let mut item_submitted = false;

    let rect = egui::Window::new("Items")
        .anchor(egui::Align2::RIGHT_TOP, egui::vec2(-12.0, 12.0))
        .resizable(false)
        .show(ctx, |ui| {
            if visible_items.is_empty() {
                ui.label(
                    egui::RichText::new("No items match the current filters")
                        .small()
                        .weak(),
                );
            } else {
                ui.label(
                    egui::RichText::new(format!(
                        "{} item(s) — click to select, Shift-click to compare",
                        visible_items.len()
                    ))
                    .small()
                    .weak(),
                );
                ui.label(
                    egui::RichText::new(
                        "Ctrl+click to multi-select, Ctrl+Shift+click for a range, Ctrl+A for all",
                    )
                    .small()
                    .weak(),
                );
                ui.label(
                    egui::RichText::new("Ctrl+drag in the 3D view also multi-selects")
                        .small()
                        .weak(),
                );
                ui.separator();

                let shift_held = ui.input(|i| i.modifiers.shift);
                let ctrl_held = ui.input(|i| i.modifiers.command);

                egui::ScrollArea::vertical()
                    .max_height(220.0)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        for (id, name, language) in visible_items.iter().take(MAX_ITEM_LIST_ROWS) {
                            let is_shown = Some(id) == selected_id || Some(id) == compare_id;
                            let marker = if multi_selected.contains(id) {
                                "☑ "
                            } else {
                                ""
                            };
                            let text = format!("{marker}{name}  ({language})");
                            let row = ui.add_sized(
                                egui::vec2(ui.available_width(), ui.spacing().interact_size.y),
                                egui::Button::selectable(is_shown, text),
                            );
                            if row.clicked() {
                                if ctrl_held && shift_held {
                                    *range_select_requested = Some(id.clone());
                                } else if ctrl_held {
                                    *multi_toggle_requested = Some(id.clone());
                                } else {
                                    *selection_requested = Some((id.clone(), shift_held));
                                }
                            }
                        }
                    });

                if visible_items.len() > MAX_ITEM_LIST_ROWS {
                    ui.label(
                        egui::RichText::new(format!(
                            "...and {} more — narrow the Search box to see them",
                            visible_items.len() - MAX_ITEM_LIST_ROWS
                        ))
                        .small()
                        .weak(),
                    );
                }

                if !multi_selected.is_empty() {
                    ui.separator();
                    ui.horizontal(|ui| {
                        let delete_button = egui::Button::new(
                            egui::RichText::new(format!(
                                "Delete {} selected",
                                multi_selected.len()
                            ))
                            .color(egui::Color32::from_rgb(235, 100, 100)),
                        );
                        if ui.add(delete_button).clicked() {
                            *bulk_delete_requested = true;
                        }
                        if ui.button("Focus").clicked() {
                            *multi_focus_requested = true;
                        }
                        if ui.small_button("Clear").clicked() {
                            *multi_select_clear_requested = true;
                        }
                    });

                    ui.separator();
                    ui.label(
                        egui::RichText::new(format!("Bulk edit {} selected", multi_selected.len()))
                            .strong(),
                    );
                    ui.horizontal(|ui| {
                        ui.add(
                            egui::DragValue::new(&mut bulk_edit_form.dx)
                                .prefix("dx: ")
                                .speed(0.1),
                        );
                        ui.add(
                            egui::DragValue::new(&mut bulk_edit_form.dy)
                                .prefix("dy: ")
                                .speed(0.1),
                        );
                        ui.add(
                            egui::DragValue::new(&mut bulk_edit_form.dz)
                                .prefix("dz: ")
                                .speed(0.1),
                        );
                        if ui.button("Move").clicked() {
                            *bulk_move_requested = true;
                        }
                    });
                    ui.horizontal(|ui| {
                        let response = ui.add(
                            egui::TextEdit::singleline(&mut bulk_edit_form.language)
                                .hint_text("language")
                                .desired_width(100.0),
                        );
                        suppress_click_jitter_selection(ui, &response);
                        let can_set = !bulk_edit_form.language.trim().is_empty();
                        ui.add_enabled_ui(can_set, |ui| {
                            if ui.button("Set language").clicked() {
                                *bulk_set_language_requested = true;
                            }
                        });
                    });
                }
            }

            ui.separator();
            ui.collapsing("Add item", |ui| {
                item_submitted = draw_add_item_fields(ui, new_item_form);
            });
        })
        .map(|response| response.response.rect);

    (rect, item_submitted)
}

/// `language_counts` maps every distinct language currently in the item
/// list to how many items have it, precomputed by the caller rather than
/// derived from `&[Item]` here — `State::render` needs to hand out a
/// mutable borrow of one specific item (for the Inspector's editor) in
/// the same pass, which the borrow checker won't allow alongside a
/// borrow of the whole item list.
///
/// `language_name_drafts` holds one text-edit draft per language,
/// seeded from its current name the first time it's shown — persisted
/// here (not frame-local) for the same reason every other draft in this
/// module is, and because typing into one draft shouldn't be attributed
/// to a *different* language if the set changes mid-edit. A rename
/// applies live, the instant the draft becomes a valid distinct name
/// (reported via `rename_requested`, applied by `State::render`) — no
/// separate commit step; the only thing that blocks it is the draft
/// being empty or exactly matching some *other* existing language
/// (which would silently merge two distinct language groups). Entries
/// for languages no longer in `language_counts` are pruned on entry (see
/// below), so a language's draft always starts fresh if it disappears
/// and later reappears under the same name.
#[allow(clippy::too_many_arguments)]
fn draw_legend(
    ctx: &egui::Context,
    language_counts: &BTreeMap<String, usize>,
    hidden_languages: &mut HashSet<String>,
    language_name_drafts: &mut HashMap<String, String>,
    rename_requested: &mut Option<(String, String)>,
    custom_colors: &HashMap<String, [f32; 3]>,
    color_override_requested: &mut Option<(String, [f32; 3])>,
    color_reset_requested: &mut Option<String>,
    top: f32,
) -> Option<egui::Rect> {
    if language_counts.is_empty() {
        return None;
    }

    // Drops drafts for languages no longer in the current item list —
    // otherwise a stale, possibly never-committed draft (e.g. left over
    // from an abandoned rename, or from a language that briefly vanished
    // between edits) sits in the map and gets silently reattached, as
    // this language's *new* draft text, if the same name ever reappears
    // — which could fire an unintended rename with text the user never
    // typed this time around. Cheap: bounded by the number of distinct
    // languages, not the item count.
    language_name_drafts.retain(|language, _| language_counts.contains_key(language));

    egui::Window::new("Languages")
        .anchor(egui::Align2::RIGHT_TOP, egui::vec2(-12.0, top))
        .resizable(false)
        .default_open(false)
        .show(ctx, |ui| {
            ui.label(
                egui::RichText::new("Click the left square to toggle visibility")
                    .small()
                    .weak(),
            );
            ui.label(
                egui::RichText::new("Click the color square to customize a language's color")
                    .small()
                    .weak(),
            );
            ui.label(
                egui::RichText::new("Edit a name to relabel every item with it, live")
                    .small()
                    .weak(),
            );
            ui.separator();

            for (language, count) in language_counts {
                let mut hidden = hidden_languages.contains(language);
                let effective_color = effective_language_color(language, custom_colors);
                let has_custom_color = custom_colors.contains_key(language);
                let draft = language_name_drafts
                    .entry(language.clone())
                    .or_insert_with(|| language.clone());

                let (color_changed, color_reset) = draw_filter_row(
                    ui,
                    *count,
                    &mut hidden,
                    effective_color,
                    has_custom_color,
                    draft,
                );

                if hidden {
                    hidden_languages.insert(language.clone());
                } else {
                    hidden_languages.remove(language);
                }
                if let Some(color) = color_changed {
                    *color_override_requested = Some((language.clone(), color));
                }
                if color_reset {
                    *color_reset_requested = Some(language.clone());
                }

                let new_name = draft.trim();
                if !new_name.is_empty()
                    && new_name != language
                    && !language_counts.contains_key(new_name)
                {
                    *rename_requested = Some((language.clone(), new_name.to_owned()));
                }
            }
        })
        .map(|response| response.response.rect)
}

/// Generalizes the "Languages" panel's show/hide + color + rename
/// pattern (see [`draw_filter_row`]) to every other free-form property
/// items carry (`role`, `team`, `loc`, ...), not just the built-in
/// `language` field — one collapsing section per property key actually
/// in use, each listing that key's own distinct values the same way
/// Languages lists distinct languages. Colors picked here are purely a
/// local visual aid for scanning this panel: unlike Languages' colors,
/// they never touch the 3D view — nothing here decides what color a
/// cube renders, only Language does that.
///
/// `property_value_drafts` mirrors `language_name_drafts` one level
/// deeper (keyed by property key, then by value) for the same reason:
/// a rename applies live the instant a draft becomes a valid distinct
/// value for that key, and stale drafts for a key or value that's
/// disappeared are pruned on entry so they can't silently reattach to
/// something unrelated that reuses the same text later.
#[allow(clippy::too_many_arguments)]
fn draw_property_filters(
    ctx: &egui::Context,
    property_value_counts: &BTreeMap<String, BTreeMap<String, usize>>,
    hidden_property_values: &mut HashMap<String, HashSet<String>>,
    property_value_colors: &HashMap<String, HashMap<String, [f32; 3]>>,
    color_override_requested: &mut Option<(String, String, [f32; 3])>,
    color_reset_requested: &mut Option<(String, String)>,
    property_value_drafts: &mut HashMap<String, HashMap<String, String>>,
    rename_requested: &mut Option<(String, String, String)>,
    top: f32,
) -> Option<egui::Rect> {
    if property_value_counts.is_empty() {
        return None;
    }

    property_value_drafts.retain(|key, drafts| {
        let Some(values) = property_value_counts.get(key) else {
            return false;
        };
        drafts.retain(|value, _| values.contains_key(value));
        true
    });

    egui::Window::new("Properties")
        .anchor(egui::Align2::RIGHT_TOP, egui::vec2(-12.0, top))
        .resizable(false)
        .default_open(false)
        .show(ctx, |ui| {
            ui.label(
                egui::RichText::new("Filter items by any property's value, same as Languages")
                    .small()
                    .weak(),
            );
            ui.separator();

            for (key, values) in property_value_counts {
                egui::CollapsingHeader::new(key.as_str())
                    .id_salt(("property_filter", key))
                    .default_open(false)
                    .show(ui, |ui| {
                        let hidden_set = hidden_property_values.entry(key.clone()).or_default();
                        let colors = property_value_colors.get(key);
                        let drafts = property_value_drafts.entry(key.clone()).or_default();

                        egui::ScrollArea::vertical()
                            .id_salt(("property_filter_scroll", key))
                            .max_height(180.0)
                            .auto_shrink([false, true])
                            .show(ui, |ui| {
                                for (value, count) in values {
                                    let mut hidden = hidden_set.contains(value);
                                    let custom_color =
                                        colors.and_then(|colors| colors.get(value)).copied();
                                    // Reuses the same deterministic
                                    // hash-based color every unstyled
                                    // language gets, just seeded by this
                                    // property's value instead — a
                                    // stable, distinct-looking default
                                    // with no meaning beyond "a color to
                                    // tell this value's rows apart at a
                                    // glance".
                                    let effective_color =
                                        custom_color.unwrap_or_else(|| language_color(value));
                                    let draft = drafts
                                        .entry(value.clone())
                                        .or_insert_with(|| value.clone());

                                    let (color_changed, color_reset) = draw_filter_row(
                                        ui,
                                        *count,
                                        &mut hidden,
                                        effective_color,
                                        custom_color.is_some(),
                                        draft,
                                    );

                                    if hidden {
                                        hidden_set.insert(value.clone());
                                    } else {
                                        hidden_set.remove(value);
                                    }
                                    if let Some(color) = color_changed {
                                        *color_override_requested =
                                            Some((key.clone(), value.clone(), color));
                                    }
                                    if color_reset {
                                        *color_reset_requested = Some((key.clone(), value.clone()));
                                    }

                                    let new_value = draft.trim();
                                    if !new_value.is_empty()
                                        && new_value != value
                                        && !values.contains_key(new_value)
                                    {
                                        *rename_requested = Some((
                                            key.clone(),
                                            value.clone(),
                                            new_value.to_owned(),
                                        ));
                                    }
                                }
                            });
                    });
            }
        })
        .map(|response| response.response.rect)
}

/// Draft form for adding a new item at runtime — a nested section inside
/// the "Items" window (see `draw_item_list`'s "Add item" collapsing
/// header) rather than its own floating window, since adding an item is
/// squarely about the same item list that window already shows/manages.
/// Returns whether "Add Item" was clicked this frame — this module has
/// no access to the item list or id generation, so `State::render` is
/// what actually constructs and pushes the `Item` when told to.
fn draw_add_item_fields(ui: &mut egui::Ui, form: &mut NewItemForm) -> bool {
    let mut submitted = false;

    egui::Grid::new("add_item_grid")
        .num_columns(2)
        .show(ui, |ui| {
            ui.label("Name");
            let name_response =
                ui.add(egui::TextEdit::singleline(&mut form.name).desired_width(140.0));
            suppress_click_jitter_selection(ui, &name_response);
            ui.end_row();

            ui.label("Language");
            let language_response =
                ui.add(egui::TextEdit::singleline(&mut form.language).desired_width(140.0));
            suppress_click_jitter_selection(ui, &language_response);
            ui.end_row();

            ui.label("Position");
            ui.horizontal(|ui| {
                ui.add(egui::DragValue::new(&mut form.x).prefix("x: ").speed(0.1));
                ui.add(egui::DragValue::new(&mut form.y).prefix("y: ").speed(0.1));
                ui.add(egui::DragValue::new(&mut form.z).prefix("z: ").speed(0.1));
            });
            ui.end_row();
        });

    let can_submit = !form.name.trim().is_empty() && !form.language.trim().is_empty();
    ui.add_enabled_ui(can_submit, |ui| {
        if ui.button("Add Item").clicked() {
            submitted = true;
        }
    });
    if !can_submit {
        ui.label(
            egui::RichText::new("Name and language are required")
                .small()
                .weak(),
        );
    }

    submitted
}

/// The "Settings" menu: connection details for a local Ollama server
/// and a prompt describing a graph to generate from it. Returns its
/// rect and whether "Generate 3D Graph" was clicked — this module has
/// no access to the item list or a background thread to run the
/// (blocking, network) request on, so `State::render` is what actually
/// starts and later applies a generation.
///
/// A plain `egui::Window`, left collapsible (unlike every other panel
/// here) since nothing else needs to position itself relative to this
/// one's rect, so there's no lagged-position risk in letting its size
/// change freely — collapsing it is a reasonable "menu" interaction to
/// get for free.
#[allow(clippy::too_many_arguments)]
fn draw_settings(
    ctx: &egui::Context,
    settings: &mut SettingsForm,
    status: &GenerationStatus,
    generation_in_progress: bool,
    save_available: bool,
    save_status: &SaveStatus,
    undo_available: bool,
    redo_available: bool,
    undo_labels: &[String],
    redo_labels: &[String],
    undo_to_requested: &mut Option<usize>,
    redo_to_requested: &mut Option<usize>,
    export_path_draft: &mut String,
    export_status: &SaveStatus,
    import_path_draft: &mut String,
    import_status: &SaveStatus,
    total_item_count: usize,
) -> (Option<egui::Rect>, bool, bool, bool, bool, bool, bool, bool) {
    let mut generate_clicked = false;
    let mut save_clicked = false;
    let mut undo_clicked = false;
    let mut redo_clicked = false;
    let mut export_clicked = false;
    let mut import_clicked = false;
    let mut clear_all_clicked = false;

    let rect = egui::Window::new("Settings")
        .anchor(egui::Align2::RIGHT_BOTTOM, egui::vec2(-12.0, -12.0))
        .resizable(false)
        .default_open(false)
        .show(ctx, |ui| {
            if save_available {
                ui.label(egui::RichText::new("File").strong());
                ui.horizontal(|ui| {
                    if ui.button("Save").clicked() {
                        save_clicked = true;
                    }
                    ui.label(egui::RichText::new("Ctrl+S also saves").small().weak());
                });
                match save_status {
                    SaveStatus::Idle => {}
                    SaveStatus::Success(count) => {
                        ui.colored_label(
                            egui::Color32::from_rgb(120, 200, 120),
                            format!("Saved {count} item(s)"),
                        );
                    }
                    SaveStatus::Error(message) => {
                        ui.colored_label(egui::Color32::from_rgb(235, 100, 100), message);
                    }
                }
                ui.separator();
            }

            ui.label(egui::RichText::new("Edit history").strong());
            ui.horizontal(|ui| {
                ui.add_enabled_ui(undo_available, |ui| {
                    if ui.button("Undo").clicked() {
                        undo_clicked = true;
                    }
                });
                ui.add_enabled_ui(redo_available, |ui| {
                    if ui.button("Redo").clicked() {
                        redo_clicked = true;
                    }
                });
                ui.label(egui::RichText::new("Ctrl+Z / Ctrl+Shift+Z").small().weak());
            });
            if !undo_labels.is_empty() || !redo_labels.is_empty() {
                ui.collapsing("History", |ui| {
                    ui.label(
                        egui::RichText::new("Click a step to jump straight to it")
                            .small()
                            .weak(),
                    );
                    egui::ScrollArea::vertical()
                        .max_height(150.0)
                        .show(ui, |ui| {
                            // Redo steps, furthest-forward first, so the
                            // whole list reads top-to-bottom as one
                            // timeline (oldest at the top) with "now" in
                            // the middle — matches how `undo_labels`/
                            // `redo_labels` are each already ordered
                            // nearest-to-`current`-first (see their own
                            // doc comments), just walked in reverse here.
                            for (index, label) in redo_labels.iter().enumerate().rev() {
                                if ui.button(format!("↷ {label}")).clicked() {
                                    *redo_to_requested = Some(index + 1);
                                }
                            }
                            ui.label(egui::RichText::new("— current —").small().weak());
                            for (index, label) in undo_labels.iter().enumerate() {
                                if ui.button(format!("↶ {label}")).clicked() {
                                    *undo_to_requested = Some(index + 1);
                                }
                            }
                        });
                });
            }
            ui.separator();

            ui.label(egui::RichText::new("Export visible items").strong());
            ui.horizontal(|ui| {
                let response = ui.add(
                    egui::TextEdit::singleline(export_path_draft)
                        .hint_text("export.json")
                        .desired_width(140.0),
                );
                suppress_click_jitter_selection(ui, &response);
                let can_export = !export_path_draft.trim().is_empty();
                ui.add_enabled_ui(can_export, |ui| {
                    if ui.button("Export").clicked() {
                        export_clicked = true;
                    }
                });
            });
            match export_status {
                SaveStatus::Idle => {}
                SaveStatus::Success(count) => {
                    ui.colored_label(
                        egui::Color32::from_rgb(120, 200, 120),
                        format!("Exported {count} item(s)"),
                    );
                }
                SaveStatus::Error(message) => {
                    ui.colored_label(egui::Color32::from_rgb(235, 100, 100), message);
                }
            }
            ui.separator();

            ui.label(egui::RichText::new("Import from...").strong());
            ui.label(
                egui::RichText::new("Merges into the current map by id, doesn't replace it")
                    .small()
                    .weak(),
            );
            ui.horizontal(|ui| {
                let response = ui.add(
                    egui::TextEdit::singleline(import_path_draft)
                        .hint_text("items.json")
                        .desired_width(140.0),
                );
                suppress_click_jitter_selection(ui, &response);
                let can_import = !import_path_draft.trim().is_empty();
                ui.add_enabled_ui(can_import, |ui| {
                    if ui.button("Import").clicked() {
                        import_clicked = true;
                    }
                });
            });
            match import_status {
                SaveStatus::Idle => {}
                SaveStatus::Success(count) => {
                    ui.colored_label(
                        egui::Color32::from_rgb(120, 200, 120),
                        format!("Imported {count} item(s)"),
                    );
                }
                SaveStatus::Error(message) => {
                    ui.colored_label(egui::Color32::from_rgb(235, 100, 100), message);
                }
            }
            ui.separator();

            ui.horizontal(|ui| {
                let clear_button = egui::Button::new(
                    egui::RichText::new(format!("Clear all {total_item_count} items"))
                        .color(egui::Color32::from_rgb(235, 100, 100)),
                );
                ui.add_enabled_ui(total_item_count > 0, |ui| {
                    if ui.add(clear_button).clicked() {
                        clear_all_clicked = true;
                    }
                });
                ui.label(egui::RichText::new("Ctrl+Z undoes this").small().weak());
            });
            ui.separator();

            ui.label(egui::RichText::new("Generate a graph with Ollama").strong());
            ui.label(
                egui::RichText::new("Requires a local Ollama server with the model already pulled")
                    .small()
                    .weak(),
            );

            egui::Grid::new("settings_grid")
                .num_columns(2)
                .show(ui, |ui| {
                    ui.label("Host");
                    let host_response = ui.text_edit_singleline(&mut settings.ollama_host);
                    suppress_click_jitter_selection(ui, &host_response);
                    ui.end_row();

                    ui.label("Model");
                    let model_response = ui.text_edit_singleline(&mut settings.ollama_model);
                    suppress_click_jitter_selection(ui, &model_response);
                    ui.end_row();
                });

            ui.label("Describe the graph to generate:");
            let prompt_response = ui.add(
                egui::TextEdit::multiline(&mut settings.graph_prompt)
                    .desired_rows(3)
                    .desired_width(240.0),
            );
            suppress_click_jitter_selection(ui, &prompt_response);
            ui.checkbox(
                &mut settings.replace_existing,
                "Replace existing items (otherwise adds to them)",
            );

            let can_generate = !generation_in_progress
                && !settings.ollama_host.trim().is_empty()
                && !settings.ollama_model.trim().is_empty()
                && !settings.graph_prompt.trim().is_empty();
            ui.add_enabled_ui(can_generate, |ui| {
                let label = if generation_in_progress {
                    "Generating..."
                } else {
                    "Generate 3D Graph"
                };
                if ui.button(label).clicked() {
                    generate_clicked = true;
                }
            });

            match status {
                GenerationStatus::Idle => {}
                GenerationStatus::InProgress => {
                    ui.label(
                        egui::RichText::new(
                            "Waiting on Ollama — this can take a while for larger models",
                        )
                        .small()
                        .weak(),
                    );
                }
                GenerationStatus::Error(message) => {
                    ui.colored_label(egui::Color32::from_rgb(235, 100, 100), message);
                }
                GenerationStatus::Success(count) => {
                    ui.colored_label(
                        egui::Color32::from_rgb(120, 200, 120),
                        format!("Added {count} generated item(s)"),
                    );
                }
            }
        })
        .map(|response| response.response.rect);

    (
        rect,
        generate_clicked,
        save_clicked,
        undo_clicked,
        redo_clicked,
        export_clicked,
        import_clicked,
        clear_all_clicked,
    )
}

/// The "Bookmarks" panel: save the current camera view under a name (up
/// to `MAX_BOOKMARKS`, shown in the caption so the cap doesn't come as a
/// surprise once hit), and jump back to a saved one via its "Go" button
/// or its number key (`1`-`9`, bound in `app.rs`) — for returning to a
/// useful viewpoint in a large map without re-orbiting by hand.
/// Collapsible, like "Settings", for the same reason: its own corner,
/// nothing positioned relative to it.
fn draw_bookmarks(
    ctx: &egui::Context,
    bookmark_names: &[String],
    name_draft: &mut String,
    save_clicked: &mut bool,
    goto_requested: &mut Option<usize>,
    remove_requested: &mut Option<usize>,
) -> Option<egui::Rect> {
    egui::Window::new("Bookmarks")
        .anchor(egui::Align2::LEFT_BOTTOM, egui::vec2(12.0, -12.0))
        .resizable(false)
        .default_open(false)
        .show(ctx, |ui| {
            let can_save = bookmark_names.len() < MAX_BOOKMARKS;

            ui.horizontal(|ui| {
                let response = ui.add_enabled(
                    can_save,
                    egui::TextEdit::singleline(name_draft)
                        .hint_text("name (optional)")
                        .desired_width(110.0),
                );
                suppress_click_jitter_selection(ui, &response);
                ui.add_enabled_ui(can_save, |ui| {
                    if ui.button("Save current view").clicked() {
                        *save_clicked = true;
                    }
                });
            });
            if !can_save {
                ui.label(
                    egui::RichText::new(format!("Up to {MAX_BOOKMARKS} bookmarks"))
                        .small()
                        .weak(),
                );
            }

            if !bookmark_names.is_empty() {
                ui.separator();
                for (index, name) in bookmark_names.iter().enumerate() {
                    ui.horizontal(|ui| {
                        ui.label(format!("{}. {name}", index + 1));
                        if ui.small_button("Go").clicked() {
                            *goto_requested = Some(index);
                        }
                        if ui.small_button("x").clicked() {
                            *remove_requested = Some(index);
                        }
                    });
                }
            }
        })
        .map(|response| response.response.rect)
}

/// Read-only summary of one item: name, language, position, and any
/// properties it actually has a value for. Universal keys the item
/// hasn't been given a value for are skipped here (unlike the editor,
/// which shows all of them) so a mostly-empty shared schema doesn't
/// clutter a plain "what is this" glance.
fn draw_item_readonly(
    ui: &mut egui::Ui,
    item: &Item,
    custom_colors: &HashMap<String, [f32; 3]>,
    other_items: &[(ItemId, String)],
) {
    ui.heading(item.name());

    egui::Grid::new(("item_view", item.id().as_str())).show(ui, |ui| {
        ui.label("Language");
        ui.colored_label(
            color32(effective_language_color(item.language(), custom_colors)),
            item.language(),
        );
        ui.end_row();

        let p = item.position();
        ui.label("Position");
        ui.label(format!("({:.1}, {:.1}, {:.1})", p.x, p.y, p.z));
        ui.end_row();

        if !item.links().is_empty() {
            let names: Vec<&str> = item
                .links()
                .iter()
                .map(|link_id| {
                    other_items
                        .iter()
                        .find(|(id, _)| id == link_id)
                        .map(|(_, name)| name.as_str())
                        .unwrap_or("(deleted item)")
                })
                .collect();
            ui.label("Connections");
            ui.label(names.join(", "));
            ui.end_row();
        }

        for (key, value) in item.properties() {
            if value.is_empty() {
                continue;
            }
            ui.label(key.as_str());
            ui.label(value.as_str());
            ui.end_row();
        }
    });
}

/// A live editor for one item: name, language, position, and its
/// properties. `all_property_keys` is the set shared across *every*
/// item (see `State::render`'s per-frame normalization pass) — property
/// keys are a schema shared by the whole map, not private to one item,
/// so every universal key gets a row here (this item's own value, or
/// blank if it's never been given one) rather than just whatever keys
/// happen to already be on this specific item. Removing a key (`x`) is
/// therefore reported back via `remove_key_globally` rather than done
/// here directly — it has to come off every item, which needs `&mut`
/// access to the whole list this function doesn't have.
fn draw_item_editor(
    ui: &mut egui::Ui,
    item: &mut Item,
    new_property_form: &mut NewPropertyForm,
    all_property_keys: &BTreeSet<String>,
    remove_key_globally: &mut Option<String>,
    other_items: &[(ItemId, String)],
) {
    let name_response = ui.add(
        egui::TextEdit::singleline(item.name_mut())
            .desired_width(180.0)
            .hint_text("Name"),
    );
    suppress_click_jitter_selection(ui, &name_response);

    egui::Grid::new(("item_editor", item.id().as_str())).show(ui, |ui| {
        ui.label("Language");
        let language_response =
            ui.add(egui::TextEdit::singleline(item.language_mut()).desired_width(120.0));
        suppress_click_jitter_selection(ui, &language_response);
        ui.end_row();

        ui.label("Position");
        ui.horizontal(|ui| {
            let position = item.position_mut();
            ui.add(
                egui::DragValue::new(&mut position.x)
                    .prefix("x: ")
                    .speed(0.1),
            );
            ui.add(
                egui::DragValue::new(&mut position.y)
                    .prefix("y: ")
                    .speed(0.1),
            );
            ui.add(
                egui::DragValue::new(&mut position.z)
                    .prefix("z: ")
                    .speed(0.1),
            );
        });
        ui.end_row();
    });

    ui.separator();
    ui.label(egui::RichText::new("Properties").strong());
    ui.label(
        egui::RichText::new("keys are shared across every item")
            .small()
            .weak(),
    );

    egui::Grid::new(("item_editor_props", item.id().as_str())).show(ui, |ui| {
        for key in all_property_keys {
            // Always present after the per-frame normalization pass in
            // `State::render` — `or_insert_with` here is just a fallback
            // so this function stays correct even called on its own.
            let value = item.properties_mut().entry(key.clone()).or_default();
            ui.label(key.as_str());
            let response = ui.add(egui::TextEdit::singleline(value).desired_width(140.0));
            suppress_click_jitter_selection(ui, &response);
            if ui.small_button("x").clicked() {
                *remove_key_globally = Some(key.clone());
            }
            ui.end_row();
        }
    });

    ui.horizontal(|ui| {
        let key_response = ui.add(
            egui::TextEdit::singleline(&mut new_property_form.key)
                .hint_text("new key")
                .desired_width(80.0),
        );
        suppress_click_jitter_selection(ui, &key_response);
        let value_response = ui.add(
            egui::TextEdit::singleline(&mut new_property_form.value)
                .hint_text("value")
                .desired_width(100.0),
        );
        suppress_click_jitter_selection(ui, &value_response);

        let key = new_property_form.key.trim();
        let can_add = !key.is_empty() && !all_property_keys.contains(key);
        ui.add_enabled_ui(can_add, |ui| {
            if ui.button("Add property").clicked() {
                item.properties_mut().insert(
                    new_property_form.key.trim().to_owned(),
                    new_property_form.value.trim().to_owned(),
                );
                new_property_form.key.clear();
                new_property_form.value.clear();
            }
        });
    });
    if !new_property_form.key.trim().is_empty()
        && all_property_keys.contains(new_property_form.key.trim())
    {
        ui.label(
            egui::RichText::new("That key already exists — edit its row above instead")
                .small()
                .weak(),
        );
    }

    ui.separator();
    ui.label(egui::RichText::new("Connections").strong());
    ui.label(
        egui::RichText::new("Lines to other items in the 3D view")
            .small()
            .weak(),
    );

    // Links are edited directly on `item` here (`Vec::push`/`Vec::remove`
    // via `links_mut`), not reported back through a `*_requested` flag
    // like removing a property *key* is — a link only ever touches the
    // one item it's added to or removed from, never any other item, so
    // there's nothing else that needs `&mut` access to resolve it.
    let mut remove_index: Option<usize> = None;
    for (index, link_id) in item.links().iter().enumerate() {
        let label = other_items
            .iter()
            .find(|(id, _)| id == link_id)
            .map(|(_, name)| name.as_str())
            .unwrap_or("(deleted item)");
        ui.horizontal(|ui| {
            ui.label(label);
            if ui.small_button("x").clicked() {
                remove_index = Some(index);
            }
        });
    }
    if let Some(index) = remove_index {
        item.links_mut().remove(index);
    }

    let candidates: Vec<&(ItemId, String)> = other_items
        .iter()
        .filter(|(id, _)| id != item.id() && !item.links().contains(id))
        .collect();
    if candidates.is_empty() {
        if !other_items.is_empty() {
            ui.label(
                egui::RichText::new("Already connected to every other item")
                    .small()
                    .weak(),
            );
        }
    } else {
        let mut add_id: Option<ItemId> = None;
        egui::ScrollArea::vertical()
            .id_salt(("connect_scroll", item.id().as_str()))
            .max_height(80.0)
            .show(ui, |ui| {
                for (id, name) in &candidates {
                    if ui.small_button(format!("+ {name}")).clicked() {
                        add_id = Some((*id).clone());
                    }
                }
            });
        if let Some(id) = add_id {
            item.links_mut().push(id);
        }
    }
}

/// `top` is a top-left-anchor Y offset (see `draw`'s call site), not a
/// bottom anchor — bottom-anchoring would need this window's own height
/// before laying it out, which egui only knows *after* that same pass,
/// causing a one-frame-stale position exactly when content size changes
/// (e.g. the hint text growing into a full item's properties).
///
/// `editing` gates whether a selected (not compared) item shows as the
/// read-only summary or the live editor — selecting an item never opens
/// it for editing by itself; only pressing "Edit" does, so casually
/// clicking around to look at items can't accidentally change one.
#[allow(clippy::too_many_arguments)]
fn draw_inspector(
    ctx: &egui::Context,
    target: InspectorTarget<'_>,
    editing: &mut bool,
    clear_selection: &mut bool,
    delete_requested: &mut bool,
    duplicate_requested: &mut bool,
    focus_requested: &mut bool,
    remove_property_key: &mut Option<String>,
    new_property_form: &mut NewPropertyForm,
    all_property_keys: &BTreeSet<String>,
    custom_colors: &HashMap<String, [f32; 3]>,
    other_items: &[(ItemId, String)],
    top: f32,
) -> Option<egui::Rect> {
    if matches!(target, InspectorTarget::None) {
        return egui::Window::new("Inspector")
            .anchor(egui::Align2::LEFT_TOP, egui::vec2(12.0, top))
            .resizable(false)
            .show(ctx, |ui| {
                ui.label("Click an item to inspect it.");
                ui.label("Shift-click a second item to compare.");
                ui.label(
                    egui::RichText::new("Ctrl+Z undoes any edit, including a delete")
                        .small()
                        .weak(),
                );
            })
            .map(|response| response.response.rect);
    }

    egui::Window::new("Inspector")
        .anchor(egui::Align2::LEFT_TOP, egui::vec2(12.0, top))
        .resizable(false)
        .show(ctx, |ui| match target {
            InspectorTarget::None => unreachable!("handled by the early return above"),
            InspectorTarget::Compare(a, b) => {
                draw_comparison(ui, a, b);
                ui.separator();
                ui.horizontal(|ui| {
                    // Focuses on `a` — the primary selection — since
                    // that's the one `State::focus_on_selected` (and the
                    // equivalent button elsewhere) always acts on.
                    if ui.button("Focus").clicked() {
                        *focus_requested = true;
                    }
                    if ui.button("Clear selection").clicked() {
                        *clear_selection = true;
                    }
                });
            }
            InspectorTarget::Edit(item) if *editing => {
                draw_item_editor(
                    ui,
                    item,
                    new_property_form,
                    all_property_keys,
                    remove_property_key,
                    other_items,
                );
                ui.separator();
                ui.horizontal(|ui| {
                    if ui.button("Done editing").clicked() {
                        *editing = false;
                    }
                    if ui.button("Duplicate").clicked() {
                        *duplicate_requested = true;
                    }
                    if ui.button("Focus").clicked() {
                        *focus_requested = true;
                    }
                    if ui.button("Clear selection").clicked() {
                        *clear_selection = true;
                    }
                    let delete_button = egui::Button::new(
                        egui::RichText::new("Delete item")
                            .color(egui::Color32::from_rgb(235, 100, 100)),
                    );
                    if ui.add(delete_button).clicked() {
                        *delete_requested = true;
                    }
                });
            }
            InspectorTarget::Edit(item) => {
                draw_item_readonly(ui, item, custom_colors, other_items);
                ui.separator();
                ui.horizontal(|ui| {
                    if ui.button("Edit").clicked() {
                        *editing = true;
                    }
                    if ui.button("Focus").clicked() {
                        *focus_requested = true;
                    }
                    if ui.button("Clear selection").clicked() {
                        *clear_selection = true;
                    }
                });
            }
        })
        .map(|response| response.response.rect)
}

/// Straight-line distance between two positions — the "Inspector"
/// comparison view's "Distance" line. A free function (not inlined at
/// its one call site) so it's independently unit-testable without
/// building a whole `Item`.
fn position_distance(a: Position, b: Position) -> f32 {
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let dz = b.z - a.z;
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn draw_comparison(ui: &mut egui::Ui, a: &Item, b: &Item) {
    ui.horizontal(|ui| {
        ui.strong(a.name());
        ui.label("vs");
        ui.strong(b.name());
    });

    let (pa, pb) = (a.position(), b.position());
    ui.label(format!(
        "Distance: {:.2}  (\u{394}x {:+.2}, \u{394}y {:+.2}, \u{394}z {:+.2})",
        position_distance(pa, pb),
        pb.x - pa.x,
        pb.y - pa.y,
        pb.z - pa.z,
    ));
    ui.separator();

    let mut keys: BTreeSet<&str> = a.properties().keys().map(String::as_str).collect();
    keys.extend(b.properties().keys().map(String::as_str));

    egui::Grid::new("compare_grid")
        .striped(true)
        .show(ui, |ui| {
            ui.label("");
            ui.label(a.name());
            ui.label(b.name());
            ui.end_row();

            let language_differs = a.language() != b.language();
            ui.label("Language");
            row_value(ui, Some(a.language()), language_differs);
            row_value(ui, Some(b.language()), language_differs);
            ui.end_row();

            for key in keys {
                let va = a.properties().get(key).map(String::as_str);
                let vb = b.properties().get(key).map(String::as_str);
                let differs = va != vb;

                ui.label(key);
                row_value(ui, va, differs);
                row_value(ui, vb, differs);
                ui.end_row();
            }
        });
}

fn row_value(ui: &mut egui::Ui, value: Option<&str>, differs: bool) {
    let text = value.unwrap_or("—");
    if differs {
        ui.colored_label(egui::Color32::from_rgb(255, 200, 90), text);
    } else {
        ui.label(text);
    }
}

/// Projects `world` to *logical* (not physical-pixel) screen
/// coordinates, or `None` if it's behind the camera or outside the
/// viewport. `project_to_screen` itself works in the same physical-pixel
/// space as `viewport_size` (it matches the wgpu surface, correct for
/// the 3D projection math) — but egui's painter positions everything in
/// logical points, so callers painting its result need this conversion.
/// On any display with scaling enabled (125%/150% are common Windows
/// defaults), skipping it puts screen-projected content well outside
/// the actual window.
fn project_to_logical(
    camera: &Camera,
    world: glam::Vec3,
    viewport_size: (f32, f32),
    pixels_per_point: f32,
) -> Option<egui::Pos2> {
    let (x, y) = camera.project_to_screen(world, viewport_size)?;
    let (x, y) = (x / pixels_per_point, y / pixels_per_point);

    let logical_viewport = (
        viewport_size.0 / pixels_per_point,
        viewport_size.1 / pixels_per_point,
    );
    if x < 0.0 || y < 0.0 || x > logical_viewport.0 || y > logical_viewport.1 {
        return None;
    }

    Some(egui::pos2(x, y))
}

/// Projects and paints `axis_labels`' 6 direction names using `camera`
/// — call this with the frame's *final* camera (after any
/// filter-triggered reframe), not the one `draw_panels` was called
/// with, or the labels will visibly lag a reframe by one frame.
pub(super) fn draw_compass_labels(
    ctx: &egui::Context,
    camera: &Camera,
    viewport_size: (f32, f32),
    reach: f32,
    axis_labels: &AxisLabels,
) {
    let painter = ctx.layer_painter(egui::LayerId::background());
    let pixels_per_point = ctx.pixels_per_point();

    for (direction, world) in compass_label_points(reach) {
        let Some(pos) = project_to_logical(
            camera,
            glam::Vec3::from(world),
            viewport_size,
            pixels_per_point,
        ) else {
            continue;
        };

        let label = match direction {
            CompassDirection::East => axis_labels.east.as_str(),
            CompassDirection::West => axis_labels.west.as_str(),
            CompassDirection::North => axis_labels.north.as_str(),
            CompassDirection::South => axis_labels.south.as_str(),
            CompassDirection::Up => axis_labels.up.as_str(),
            CompassDirection::Down => axis_labels.down.as_str(),
        };

        painter.text(
            pos,
            egui::Align2::CENTER_CENTER,
            label,
            egui::FontId::proportional(16.0),
            egui::Color32::WHITE,
        );
    }
}

/// Sanity cap on how many name bubbles get drawn in one frame — cheap
/// insurance against a very large item set making the view an
/// unreadable wall of text (and against the per-label text-layout cost
/// scaling with it); the cubes themselves still render normally past
/// this, only their labels stop.
const MAX_ITEM_LABELS: usize = 500;

/// Floats a small name "bubble" above every currently-visible item —
/// same camera-freshness requirement as [`draw_compass_labels`]. A no-op
/// when `show` is `false` (the "Search" panel's "Show item name labels"
/// checkbox) — the cubes and legend stay exactly as they are either way,
/// only this per-item text overlay is affected.
#[allow(clippy::too_many_arguments)]
pub(super) fn draw_item_labels(
    ctx: &egui::Context,
    items: &[Item],
    filter: RegionFilter,
    hidden_languages: &HashSet<String>,
    hidden_property_values: &HashMap<String, HashSet<String>>,
    search_query: &str,
    show: bool,
    camera: &Camera,
    viewport_size: (f32, f32),
) {
    if !show {
        return;
    }

    let painter = ctx.layer_painter(egui::LayerId::background());
    let pixels_per_point = ctx.pixels_per_point();
    let font = egui::FontId::proportional(12.0);

    let visible = items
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
        .take(MAX_ITEM_LABELS);

    for item in visible {
        // Floated above the cube (world-space, half a cube-height plus a
        // gap) rather than centered on it, so the bubble doesn't sit on
        // top of / get confused with the cube's own color.
        let mut anchor = glam::Vec3::from(item.position().as_array());
        anchor.y += 0.85;
        let Some(bubble_pos) = project_to_logical(camera, anchor, viewport_size, pixels_per_point)
        else {
            continue;
        };

        let galley = ctx.fonts_mut(|fonts| {
            fonts.layout_no_wrap(item.name().to_owned(), font.clone(), egui::Color32::WHITE)
        });

        let padding = egui::vec2(6.0, 3.0);
        let bubble_rect = egui::Rect::from_center_size(bubble_pos, galley.size() + padding * 2.0);

        // A short stem down to the item itself completes the
        // speech-bubble look and visually ties the label to its cube
        // when several are close together.
        let cube_center = glam::Vec3::from(item.position().as_array());
        if let Some(cube_pos) =
            project_to_logical(camera, cube_center, viewport_size, pixels_per_point)
        {
            painter.line_segment(
                [bubble_rect.center_bottom(), cube_pos],
                egui::Stroke::new(1.0, egui::Color32::from_gray(160)),
            );
        }

        painter.rect_filled(
            bubble_rect,
            5.0,
            egui::Color32::from_rgba_unmultiplied(18, 18, 22, 235),
        );
        painter.rect_stroke(
            bubble_rect,
            5.0,
            egui::Stroke::new(1.0, egui::Color32::from_gray(90)),
            egui::StrokeKind::Outside,
        );
        painter.galley(bubble_rect.min + padding, galley, egui::Color32::WHITE);
    }
}

/// Paints the in-progress Ctrl+drag box-select rectangle (see
/// `State::start_box_select`) — `start`/`end` are physical-pixel screen
/// coordinates (matching winit's cursor events, the same space they were
/// captured in), converted to logical points here the same way
/// `project_to_logical` does for projected world geometry. Translucent
/// blue, matching the multi-select wireframe color used elsewhere (see
/// `State::build_highlight_lines`), so it reads as "this is what
/// Ctrl-drag selects" at a glance.
pub(super) fn draw_box_select(ctx: &egui::Context, start: (f32, f32), end: (f32, f32)) {
    let pixels_per_point = ctx.pixels_per_point();
    let to_logical = |p: (f32, f32)| egui::pos2(p.0 / pixels_per_point, p.1 / pixels_per_point);

    let rect = egui::Rect::from_two_pos(to_logical(start), to_logical(end));
    let painter = ctx.layer_painter(egui::LayerId::background());
    painter.rect_filled(
        rect,
        0.0,
        egui::Color32::from_rgba_unmultiplied(60, 140, 255, 40),
    );
    painter.rect_stroke(
        rect,
        0.0,
        egui::Stroke::new(1.0, egui::Color32::from_rgb(80, 160, 255)),
        egui::StrokeKind::Outside,
    );
}

#[cfg(test)]
mod tests {
    use super::super::camera::{AspectRatio, Camera};
    use super::*;

    #[test]
    fn position_distance_computes_straight_line_distance() {
        let a = Position::new(0.0, 0.0, 0.0);
        let b = Position::new(3.0, 4.0, 0.0);
        assert!((position_distance(a, b) - 5.0).abs() < 1e-4);
    }

    #[test]
    fn position_distance_is_zero_for_the_same_position() {
        let p = Position::new(1.0, 2.0, 3.0);
        assert_eq!(position_distance(p, p), 0.0);
    }

    #[test]
    fn isolate_quadrant_enables_only_the_chosen_quadrant() {
        let mut filter = RegionFilter::default();
        isolate_quadrant(&mut filter, Quadrant::SouthWest);

        assert!(!filter.north_east);
        assert!(!filter.north_west);
        assert!(!filter.south_east);
        assert!(filter.south_west);
    }

    #[test]
    fn isolate_quadrant_leaves_the_vertical_half_untouched() {
        let mut filter = RegionFilter {
            up: true,
            down: false,
            ..RegionFilter::default()
        };
        isolate_quadrant(&mut filter, Quadrant::NorthEast);

        assert!(filter.up);
        assert!(!filter.down);
    }

    #[test]
    fn color32_clamps_out_of_unit_range_components() {
        let clamped = color32([1.5, -0.5, 0.5]);
        assert_eq!(clamped, egui::Color32::from_rgb(255, 0, 127));
    }

    #[test]
    fn project_to_logical_scales_screen_pixels_by_pixels_per_point() {
        let camera = Camera::new(AspectRatio::new(800.0, 600.0));

        // The default camera looks at the origin, which projects to the
        // exact viewport center in physical pixels (see the equivalent
        // `camera` module test) — at 2x scale that's half as many
        // logical points in each dimension.
        let pos = project_to_logical(&camera, glam::Vec3::ZERO, (800.0, 600.0), 2.0)
            .expect("the origin is in front of the default camera");

        assert!((pos.x - 200.0).abs() < 1.0);
        assert!((pos.y - 150.0).abs() < 1.0);
    }

    #[test]
    fn project_to_logical_returns_none_behind_the_camera() {
        let camera = Camera::new(AspectRatio::new(800.0, 600.0));

        // Far behind the eye along its own look direction (see the
        // equivalent `camera::project_to_screen` test).
        let behind = glam::Vec3::new(20.0, 20.0, 20.0);
        assert!(project_to_logical(&camera, behind, (800.0, 600.0), 1.0).is_none());
    }
}
