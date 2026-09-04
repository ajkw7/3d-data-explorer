//! egui overlay: the region filter panel, the tag legend (doubling
//! as a per-tag visibility toggle), the item inspector / compare
//! panel, and the projected compass direction labels.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::model::{
    AxisLabels, Item, ItemId, Position, Quadrant, RegionFilter, RegionLabels, tag_color,
};

use super::camera::Camera;
use super::geometry::{
    CompassDirection, apply_contrast, compass_label_points, effective_tag_color, gradient_color,
    item_is_visible,
};
use super::state::{
    BulkEditForm, DEFAULT_NUMERIC_BUCKET_COUNT, GRADIENT_CONTRAST_RANGE, GenerationStatus,
    GradientStyle, MAX_BOOKMARKS, MAX_CUBE_SCALE, MAX_FILTER_PRESETS, MIN_CUBE_SCALE,
    NUMERIC_BUCKET_COUNT_RANGE, NewItemForm, NewPropertyForm, NumericBucket, RegionCounts,
    SaveStatus, SettingsForm,
};

/// What the "Inspector" panel shows this frame. Mutually exclusive by
/// construction in `State::render`: editing only ever happens when
/// nothing is being compared, and *some* compare variant only happens
/// when a second item (or a multi-selection past a pair) makes one
/// apply — so there's never a moment where a mutable borrow of one item
/// and an immutable borrow of another, both drawn from `State::items`,
/// would need to coexist.
pub(super) enum InspectorTarget<'a> {
    /// Nothing selected.
    None,
    /// One item selected — shown as a live editor.
    Edit(&'a mut Item),
    /// Two items selected via Shift-click — shown as a read-only
    /// side-by-side diff, including the straight-line distance between
    /// them (which doesn't generalize cleanly past a pair, unlike
    /// [`InspectorTarget::CompareMany`]'s per-field table).
    Compare(&'a Item, &'a Item),
    /// More than two items multi-selected (Ctrl+click/Ctrl+drag) — shown
    /// as a read-only table, one column per item, capped at
    /// `MAX_COMPARE_ITEMS`. Takes priority over `Compare` when both
    /// could apply, since building up a multi-selection past a pair is
    /// the more deliberate, more recent-feeling action.
    CompareMany(Vec<&'a Item>),
}

/// Converts a stored color to what to actually paint. `rgb` is treated
/// as *linear* RGB, matching `egui::Rgba`'s own convention (and, via it,
/// [`egui::widgets::color_picker::color_edit_button_rgb`]'s) — not as
/// already-gamma-encoded display values. Doing the naive thing instead
/// (scaling straight to `u8` with no gamma curve) is what made a
/// hand-painted swatch and a `color_edit_button_rgb` preview next to it
/// render as two visibly different colors for the exact same `[f32; 3]`
/// value: this is the one, shared conversion every custom-painted swatch
/// in this module goes through, so it always matches what egui's own
/// color-picker button shows for the same value.
fn color32(rgb: [f32; 3]) -> egui::Color32 {
    egui::Rgba::from_rgb(
        rgb[0].clamp(0.0, 1.0),
        rgb[1].clamp(0.0, 1.0),
        rgb[2].clamp(0.0, 1.0),
    )
    .into()
}

/// Side length of the show/hide square button in [`draw_filter_row`] —
/// big enough to read as a real button (and as its own color swatch),
/// and to match the color-picker/reset buttons beside it closely enough
/// that all three read as one button group, not one prominent control
/// plus two afterthoughts.
const FILTER_BUTTON_SIZE: f32 = 20.0;

/// Shared minimum width for every window in the right-hand stack
/// ("Items", "Properties" — see `draw_panels`'s doc comment) — without
/// this, each auto-sizes to its own widest row and the stack's left edge
/// zig-zags between them even though they're all anchored to the same
/// right edge.
const RIGHT_STACK_PANEL_WIDTH: f32 = 300.0;

/// One show/hide + color + rename row, shared by the "Tags" panel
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
/// own value space (a tag, or one property's value) — just renders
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

/// One [`draw_filter_row`] per entry in `counts`, wiring each row's
/// hidden/color/rename interactions back through `hidden_set`, `drafts`,
/// and the three callbacks — the loop scaffolding shared by the
/// "Tag" section (`draw_tag_rows`) and each categorical
/// "Properties" section (`draw_property_filters`), which otherwise both
/// hand-rolled it. `colors` is the caller's custom-color overrides (if
/// any); a value missing from it falls back to `default_color`, the same
/// two-step lookup `effective_tag_color` already does for tags
/// specifically — this generalizes it to any value space.
#[allow(clippy::too_many_arguments)]
fn draw_categorical_rows(
    ui: &mut egui::Ui,
    counts: &BTreeMap<String, usize>,
    hidden_set: &mut HashSet<String>,
    colors: Option<&HashMap<String, [f32; 3]>>,
    default_color: impl Fn(&str) -> [f32; 3],
    drafts: &mut HashMap<String, String>,
    mut on_color_changed: impl FnMut(String, [f32; 3]),
    mut on_color_reset: impl FnMut(String),
    mut on_rename: impl FnMut(String, String),
) {
    for (value, count) in counts {
        let mut hidden = hidden_set.contains(value);
        let custom_color = colors.and_then(|colors| colors.get(value)).copied();
        let effective_color = custom_color.unwrap_or_else(|| default_color(value));
        let draft = drafts.entry(value.clone()).or_insert_with(|| value.clone());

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
            on_color_changed(value.clone(), color);
        }
        if color_reset {
            on_color_reset(value.clone());
        }

        let new_value = draft.trim();
        if !new_value.is_empty() && new_value != value && !counts.contains_key(new_value) {
            on_rename(value.clone(), new_value.to_owned());
        }
    }
}

/// Formats one end of a numeric bucket's range for display — as a plain
/// integer when it happens to land on one (the common case for
/// something like `loc`), otherwise with a single decimal rather than
/// `f64`'s full precision. `pub(super)` (not private) since `State::
/// render`'s "Group boxes by" handling reuses it too, for the same
/// bucket-range labels this module's own bucket rows already show.
pub(super) fn format_range_bound(value: f64) -> String {
    if value.fract() == 0.0 {
        format!("{value:.0}")
    } else {
        format!("{value:.1}")
    }
}

/// One show/hide row for a numeric property's bucket (see
/// `state::numeric_buckets_for`) — simpler than [`draw_filter_row`]: no
/// color picker (the color is this bucket's spot in the gradient, not
/// something to assign) and no rename field (there's no single name for
/// a range the way there is for a category's exact value) — just the
/// toggle square, the range as a label, and the count.
fn draw_bucket_row(
    ui: &mut egui::Ui,
    label: &str,
    count: usize,
    hidden: &mut bool,
    color: [f32; 3],
) {
    ui.horizontal(|ui| {
        let (rect, response) = ui.allocate_exact_size(
            egui::vec2(FILTER_BUTTON_SIZE, FILTER_BUTTON_SIZE),
            egui::Sense::click(),
        );
        let swatch_color = color32(color);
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

        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(egui::RichText::new(format!("({count})")).small().weak());
            ui.label(label);
        });
    });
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
    filter_preset_names: &[String],
    filter_preset_name_draft: &mut String,
    filter_preset_save_clicked: &mut bool,
    filter_preset_apply_requested: &mut Option<usize>,
    filter_preset_remove_requested: &mut Option<usize>,
    show_help: &mut bool,
    tag_counts: &BTreeMap<String, usize>,
    region_counts: &RegionCounts,
    filter: &mut RegionFilter,
    region_labels: &mut RegionLabels,
    axis_labels: &mut AxisLabels,
    show_axis_labels_panel: &mut bool,
    hidden_tags: &mut HashSet<String>,
    tag_name_drafts: &mut HashMap<String, String>,
    tag_rename_requested: &mut Option<(String, String)>,
    custom_colors: &HashMap<String, [f32; 3]>,
    color_override_requested: &mut Option<(String, [f32; 3])>,
    color_reset_requested: &mut Option<String>,
    property_value_counts: &BTreeMap<String, BTreeMap<String, usize>>,
    numeric_property_buckets: &BTreeMap<String, Vec<NumericBucket>>,
    numeric_averages: &BTreeMap<String, f64>,
    hidden_numeric_buckets: &HashMap<String, HashSet<(u64, u64)>>,
    bucket_hidden_requested: &mut Option<(String, (f64, f64), bool)>,
    numeric_bucket_counts: &HashMap<String, usize>,
    bucket_count_requested: &mut Option<(String, usize)>,
    gradient_styles: &HashMap<String, GradientStyle>,
    gradient_style_requested: &mut Option<(String, GradientStyle)>,
    gradient_reset_requested: &mut Option<String>,
    hidden_property_values: &mut HashMap<String, HashSet<String>>,
    property_value_colors: &HashMap<String, HashMap<String, [f32; 3]>>,
    color_by_property: &mut Option<String>,
    size_by_property: &mut Option<String>,
    group_by_property: &mut Option<String>,
    property_color_override_requested: &mut Option<(String, String, [f32; 3])>,
    property_color_reset_requested: &mut Option<(String, String)>,
    property_value_drafts: &mut HashMap<String, HashMap<String, String>>,
    property_rename_requested: &mut Option<(String, String, String)>,
    property_key_drafts: &mut HashMap<String, String>,
    property_key_rename_requested: &mut Option<(String, String)>,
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
    bulk_set_tag_requested: &mut bool,
    bulk_set_property_requested: &mut bool,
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
    generate_cancel_clicked: &mut bool,
    suggest_property_key: &mut String,
    suggest_missing_count: Option<usize>,
    suggestion_status: &GenerationStatus,
    suggestion_in_progress: bool,
    suggest_property_clicked: &mut bool,
    suggest_cancel_clicked: &mut bool,
    save_available: bool,
    save_status: &SaveStatus,
    save_in_progress: bool,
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
    export_in_progress: bool,
    export_clicked: &mut bool,
    import_path_draft: &mut String,
    import_status: &SaveStatus,
    import_in_progress: bool,
    import_clicked: &mut bool,
    screenshot_path_draft: &mut String,
    screenshot_status: &SaveStatus,
    screenshot_clicked: &mut bool,
    dark_mode: &mut bool,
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
    // Axis Labels, Tags, Add Item, Settings, and Bookmarks all start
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
        filter_preset_names,
        filter_preset_name_draft,
        filter_preset_save_clicked,
        filter_preset_apply_requested,
        filter_preset_remove_requested,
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
        multi_focus_requested,
        multi_select_clear_requested,
        remove_property_key,
        new_property_form,
        all_property_keys,
        other_items,
        inspector_top,
    ));

    // Right stack: Items (which also hosts "Add item" — see
    // `draw_item_list`'s doc comment) -> Properties. "Items" comes first
    // since it (like Search) is about finding/selecting a specific item
    // by name rather than editing the map's structure, which is what
    // Properties is about; Properties itself hosts a "Tag" section
    // (every item has exactly one, so it leads) alongside one section
    // per other property key in use (`role`, `team`, `loc`, ...) — the
    // same show/hide/color/rename idea, generalized, rather than
    // Tag getting its own separate window (see
    // `draw_property_filters`).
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
        bulk_set_tag_requested,
        bulk_set_property_requested,
        multi_focus_requested,
        new_item_form,
    );
    panel_rects.extend(item_list_rect);
    *item_submitted = submitted;

    let properties_top = item_list_rect.map_or(12.0, |rect| rect.max.y + 12.0);
    let properties_rect = draw_property_filters(
        ctx,
        tag_counts,
        hidden_tags,
        tag_name_drafts,
        tag_rename_requested,
        custom_colors,
        color_override_requested,
        color_reset_requested,
        property_value_counts,
        numeric_property_buckets,
        hidden_numeric_buckets,
        bucket_hidden_requested,
        numeric_bucket_counts,
        bucket_count_requested,
        gradient_styles,
        gradient_style_requested,
        gradient_reset_requested,
        hidden_property_values,
        property_value_colors,
        color_by_property,
        size_by_property,
        group_by_property,
        property_color_override_requested,
        property_color_reset_requested,
        property_value_drafts,
        property_rename_requested,
        property_key_drafts,
        property_key_rename_requested,
        properties_top,
    );
    panel_rects.extend(properties_rect);

    let stats_top = properties_rect.map_or(properties_top, |rect| rect.max.y + 12.0);
    let stats_rect = draw_stats(
        ctx,
        total_item_count,
        tag_counts,
        region_counts,
        property_value_counts,
        numeric_property_buckets,
        numeric_averages,
        stats_top,
    );
    panel_rects.extend(stats_rect);

    // Its own corner (bottom-right), independent of both stacks above —
    // nothing else is positioned relative to it, so it doesn't matter
    // that it's collapsible/variable-size.
    let (
        settings_rect,
        generate,
        generate_cancel,
        save,
        undo,
        redo,
        export,
        import,
        clear_all,
        suggest,
        suggest_cancel,
        screenshot,
    ) = draw_settings(
        ctx,
        settings,
        generation_status,
        generation_in_progress,
        suggest_property_key,
        suggest_missing_count,
        suggestion_status,
        suggestion_in_progress,
        save_available,
        save_status,
        save_in_progress,
        undo_available,
        redo_available,
        undo_labels,
        redo_labels,
        undo_to_requested,
        redo_to_requested,
        export_path_draft,
        export_status,
        export_in_progress,
        import_path_draft,
        import_status,
        import_in_progress,
        screenshot_path_draft,
        screenshot_status,
        dark_mode,
        total_item_count,
    );
    panel_rects.extend(settings_rect);
    *generate_clicked = generate;
    *generate_cancel_clicked = generate_cancel;
    *save_clicked = save;
    *undo_clicked = undo;
    *redo_clicked = redo;
    *export_clicked = export;
    *import_clicked = import;
    *clear_all_clicked = clear_all;
    *suggest_property_clicked = suggest;
    *suggest_cancel_clicked = suggest_cancel;
    *screenshot_clicked = screenshot;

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

/// A live text filter, in addition to the region/tag filters: an
/// item must also match `query` (see `geometry::item_matches_search`,
/// case-insensitive against name, tag, and property keys/values) to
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
#[allow(clippy::too_many_arguments)]
fn draw_search(
    ctx: &egui::Context,
    query: &mut String,
    show_item_labels: &mut bool,
    show_compass: &mut bool,
    show_connections: &mut bool,
    cube_scale: &mut f32,
    filter_preset_names: &[String],
    filter_preset_name_draft: &mut String,
    filter_preset_save_clicked: &mut bool,
    filter_preset_apply_requested: &mut Option<usize>,
    filter_preset_remove_requested: &mut Option<usize>,
) -> Option<egui::Rect> {
    egui::Window::new("Search")
        .anchor(egui::Align2::LEFT_TOP, egui::vec2(12.0, 12.0))
        .resizable(false)
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                let response = ui.add(
                    egui::TextEdit::singleline(query)
                        .hint_text("name, tag, or property...")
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

            ui.separator();
            ui.collapsing("Filter presets", |ui| {
                draw_filter_presets(
                    ui,
                    filter_preset_names,
                    filter_preset_name_draft,
                    filter_preset_save_clicked,
                    filter_preset_apply_requested,
                    filter_preset_remove_requested,
                );
            });
        })
        .map(|response| response.response.rect)
}

/// Save/apply/remove a named snapshot of every current filter — region,
/// hidden tags, hidden property values/buckets, search query, and
/// "color boxes by" (see `state::FilterPreset`'s own doc comment for
/// exactly what's captured) — the same "save a view, come back to it
/// later" idea `draw_bookmarks` gives the camera, applied to *what's
/// currently shown* instead of *where the camera is*. Nested inside
/// "Search" (see `draw_search`'s doc comment) rather than its own
/// floating window, since every filter it snapshots either lives in
/// "Search" itself or is reachable from it, and a new top-level window
/// would need its own place in the corner layout for no real benefit.
fn draw_filter_presets(
    ui: &mut egui::Ui,
    preset_names: &[String],
    name_draft: &mut String,
    save_clicked: &mut bool,
    apply_requested: &mut Option<usize>,
    remove_requested: &mut Option<usize>,
) {
    ui.label(
        egui::RichText::new("Save the region/tag/property/search filters currently in effect")
            .small()
            .weak(),
    );

    let can_save = preset_names.len() < MAX_FILTER_PRESETS;
    ui.horizontal(|ui| {
        let response = ui.add_enabled(
            can_save,
            egui::TextEdit::singleline(name_draft)
                .hint_text("name (optional)")
                .desired_width(110.0),
        );
        suppress_click_jitter_selection(ui, &response);
        ui.add_enabled_ui(can_save, |ui| {
            if ui.button("Save current filters").clicked() {
                *save_clicked = true;
            }
        });
    });
    if !can_save {
        ui.label(
            egui::RichText::new(format!("Up to {MAX_FILTER_PRESETS} presets"))
                .small()
                .weak(),
        );
    }

    if !preset_names.is_empty() {
        ui.separator();
        for (index, name) in preset_names.iter().enumerate() {
            ui.horizontal(|ui| {
                ui.label(name);
                if ui.small_button("Apply").clicked() {
                    *apply_requested = Some(index);
                }
                if ui.small_button("x").clicked() {
                    *remove_requested = Some(index);
                }
            });
        }
    }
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

            const SHORTCUTS: [(&str, &str); 21] = [
                ("H", "Toggle this help"),
                ("F", "Toggle free-fly camera"),
                ("R", "Reframe camera on visible items"),
                ("F11", "Toggle fullscreen"),
                ("Ctrl+S", "Save (if a save path is configured)"),
                ("Ctrl+Z", "Undo"),
                ("Ctrl+Shift+Z / Ctrl+Y", "Redo"),
                ("Ctrl+D", "Duplicate the selected item"),
                ("1-9", "Jump to a saved camera bookmark"),
                ("Tab / Shift+Tab", "Cycle selection forward / backward"),
                ("Delete / Backspace", "Delete the selected item"),
                ("Escape", "Clear the selection"),
                ("Click", "Select the item under the cursor"),
                ("Shift+Click", "Compare with the current selection"),
                ("Double-click", "Focus the camera on that item"),
                ("Ctrl+Drag", "Box-select items into the multi-selection"),
                ("Ctrl+A", "Add every visible item to the multi-selection"),
                (
                    "Ctrl+Click (Items list)",
                    "Add/remove that row in the multi-selection",
                ),
                (
                    "Ctrl+Shift+Click (Items list)",
                    "Extend the multi-selection as a range",
                ),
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

/// A scrollable list of every item passing the region/tag/search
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
    bulk_set_tag_requested: &mut bool,
    bulk_set_property_requested: &mut bool,
    multi_focus_requested: &mut bool,
    new_item_form: &mut NewItemForm,
) -> (Option<egui::Rect>, bool) {
    let mut item_submitted = false;

    let rect = egui::Window::new("Items")
        .anchor(egui::Align2::RIGHT_TOP, egui::vec2(-12.0, 12.0))
        .resizable(false)
        .show(ctx, |ui| {
            ui.set_min_width(RIGHT_STACK_PANEL_WIDTH);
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
                        for (id, name, tag) in visible_items.iter().take(MAX_ITEM_LIST_ROWS) {
                            let is_shown = Some(id) == selected_id || Some(id) == compare_id;
                            let marker = if multi_selected.contains(id) {
                                "☑ "
                            } else {
                                ""
                            };
                            let text = format!("{marker}{name}  ({tag})");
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
                            egui::TextEdit::singleline(&mut bulk_edit_form.tag)
                                .hint_text("tag")
                                .desired_width(100.0),
                        );
                        suppress_click_jitter_selection(ui, &response);
                        let can_set = !bulk_edit_form.tag.trim().is_empty();
                        ui.add_enabled_ui(can_set, |ui| {
                            if ui.button("Set tag").clicked() {
                                *bulk_set_tag_requested = true;
                            }
                        });
                    });
                    ui.horizontal(|ui| {
                        let key_response = ui.add(
                            egui::TextEdit::singleline(&mut bulk_edit_form.property_key)
                                .hint_text("property key")
                                .desired_width(90.0),
                        );
                        suppress_click_jitter_selection(ui, &key_response);
                        let value_response = ui.add(
                            egui::TextEdit::singleline(&mut bulk_edit_form.property_value)
                                .hint_text("value")
                                .desired_width(80.0),
                        );
                        suppress_click_jitter_selection(ui, &value_response);
                        let can_set = !bulk_edit_form.property_key.trim().is_empty();
                        ui.add_enabled_ui(can_set, |ui| {
                            if ui.button("Set property").clicked() {
                                *bulk_set_property_requested = true;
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

/// `tag_counts` maps every distinct tag currently in the item
/// list to how many items have it, precomputed by the caller rather than
/// derived from `&[Item]` here — `State::render` needs to hand out a
/// mutable borrow of one specific item (for the Inspector's editor) in
/// the same pass, which the borrow checker won't allow alongside a
/// borrow of the whole item list.
///
/// `tag_name_drafts` holds one text-edit draft per tag,
/// seeded from its current name the first time it's shown — persisted
/// here (not frame-local) for the same reason every other draft in this
/// module is, and because typing into one draft shouldn't be attributed
/// to a *different* tag if the set changes mid-edit. A rename
/// applies live, the instant the draft becomes a valid distinct name
/// (reported via `rename_requested`, applied by `State::render`) — no
/// separate commit step; the only thing that blocks it is the draft
/// being empty or exactly matching some *other* existing tag
/// (which would silently merge two distinct tag groups). Entries
/// for tags no longer in `tag_counts` are pruned on entry (see
/// below), so a tag's draft always starts fresh if it disappears
/// and later reappears under the same name.
///
/// Just the rows — no window, no header — since "Tag" is a section
/// inside the "Properties" panel (see `draw_property_filters`), not its
/// own floating window: every item has exactly one tag, the same
/// way every item (that sets it at all) has exactly one value for a
/// given property key, so treating it as one more section there — first,
/// since it's the one every item actually has — is more consistent than
/// carving it out on its own.
#[allow(clippy::too_many_arguments)]
fn draw_tag_rows(
    ui: &mut egui::Ui,
    tag_counts: &BTreeMap<String, usize>,
    hidden_tags: &mut HashSet<String>,
    tag_name_drafts: &mut HashMap<String, String>,
    rename_requested: &mut Option<(String, String)>,
    custom_colors: &HashMap<String, [f32; 3]>,
    color_override_requested: &mut Option<(String, [f32; 3])>,
    color_reset_requested: &mut Option<String>,
) {
    // Drops drafts for tags no longer in the current item list —
    // otherwise a stale, possibly never-committed draft (e.g. left over
    // from an abandoned rename, or from a tag that briefly vanished
    // between edits) sits in the map and gets silently reattached, as
    // this tag's *new* draft text, if the same name ever reappears
    // — which could fire an unintended rename with text the user never
    // typed this time around. Cheap: bounded by the number of distinct
    // tags, not the item count.
    tag_name_drafts.retain(|tag, _| tag_counts.contains_key(tag));

    ui.label(
        egui::RichText::new("Click the left square to toggle visibility")
            .small()
            .weak(),
    );
    ui.label(
        egui::RichText::new("Click the color square to customize a tag's color")
            .small()
            .weak(),
    );
    ui.label(
        egui::RichText::new("Edit a name to relabel every item with it, live")
            .small()
            .weak(),
    );
    ui.separator();

    draw_categorical_rows(
        ui,
        tag_counts,
        hidden_tags,
        Some(custom_colors),
        tag_color,
        tag_name_drafts,
        |tag, color| *color_override_requested = Some((tag, color)),
        |tag| *color_reset_requested = Some(tag),
        |old_name, new_name| *rename_requested = Some((old_name, new_name)),
    );
}

/// Generalizes the "Tags" panel's show/hide + color + rename
/// pattern (see [`draw_filter_row`]) to every other free-form property
/// items carry (`role`, `team`, `loc`, ...), not just the built-in
/// `tag` field — one collapsing section per property key actually
/// in use, each listing that key's own distinct values the same way
/// Tags lists distinct tags. Colors picked here are purely a
/// local visual aid for scanning this panel *unless* their key is also
/// the "Color boxes by" selector's current choice (`color_by_property`),
/// in which case they're exactly what colors the 3D view's cubes too —
/// see `state::render`'s `color_by_colors` and
/// `geometry::build_visible_instances`'s `color_by`. That selector
/// defaults to Tag (`color_by_property` starts `None`), so the 3D
/// view's coloring doesn't change until a user deliberately picks a
/// different filter to color by.
///
/// `property_value_drafts` mirrors `tag_name_drafts` one level
/// deeper (keyed by property key, then by value) for the same reason:
/// a rename applies live the instant a draft becomes a valid distinct
/// value for that key, and stale drafts for a key or value that's
/// disappeared are pruned on entry so they can't silently reattach to
/// something unrelated that reuses the same text later.
///
/// A property in `numeric_property_buckets` (every value across items a
/// plain number, e.g. `loc` — see `state::numeric_buckets_for`) renders
/// differently from a categorical one: a handful of range buckets
/// (`draw_bucket_row`) instead of one row per exact value, colored by a
/// low-to-high gradient instead of an assignable per-value color, and no
/// rename field — none of those make sense for a range the way they do
/// for a category's exact value. Toggling a bucket doesn't touch
/// `hidden_property_values` directly (see `bucket_hidden_requested`);
/// `State::render` is what actually translates a hidden bucket into the
/// exact values it currently covers.
#[allow(clippy::too_many_arguments)]
fn draw_property_filters(
    ctx: &egui::Context,
    tag_counts: &BTreeMap<String, usize>,
    hidden_tags: &mut HashSet<String>,
    tag_name_drafts: &mut HashMap<String, String>,
    tag_rename_requested: &mut Option<(String, String)>,
    custom_colors: &HashMap<String, [f32; 3]>,
    tag_color_override_requested: &mut Option<(String, [f32; 3])>,
    tag_color_reset_requested: &mut Option<String>,
    property_value_counts: &BTreeMap<String, BTreeMap<String, usize>>,
    numeric_property_buckets: &BTreeMap<String, Vec<NumericBucket>>,
    hidden_numeric_buckets: &HashMap<String, HashSet<(u64, u64)>>,
    bucket_hidden_requested: &mut Option<(String, (f64, f64), bool)>,
    numeric_bucket_counts: &HashMap<String, usize>,
    bucket_count_requested: &mut Option<(String, usize)>,
    gradient_styles: &HashMap<String, GradientStyle>,
    gradient_style_requested: &mut Option<(String, GradientStyle)>,
    gradient_reset_requested: &mut Option<String>,
    hidden_property_values: &mut HashMap<String, HashSet<String>>,
    property_value_colors: &HashMap<String, HashMap<String, [f32; 3]>>,
    color_by_property: &mut Option<String>,
    size_by_property: &mut Option<String>,
    group_by_property: &mut Option<String>,
    color_override_requested: &mut Option<(String, String, [f32; 3])>,
    color_reset_requested: &mut Option<(String, String)>,
    property_value_drafts: &mut HashMap<String, HashMap<String, String>>,
    rename_requested: &mut Option<(String, String, String)>,
    property_key_drafts: &mut HashMap<String, String>,
    key_rename_requested: &mut Option<(String, String)>,
    top: f32,
) -> Option<egui::Rect> {
    if tag_counts.is_empty() && property_value_counts.is_empty() {
        return None;
    }

    property_key_drafts.retain(|key, _| property_value_counts.contains_key(key));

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
            // Same fixed width as "Items" — see `RIGHT_STACK_PANEL_WIDTH`
            // — so the two windows' left edges line up instead of each
            // auto-sizing to its own widest row and drifting independently.
            ui.set_min_width(RIGHT_STACK_PANEL_WIDTH);

            ui.label(
                egui::RichText::new("Filter items by any field's value")
                    .small()
                    .weak(),
            );
            ui.separator();

            // Which field's values color the 3D view's cubes this frame
            // — Tag by default (`color_by_property == None`, the
            // original always-by-tag behavior), or any other field
            // in use, so a filter like `loc` can be *seen* as well as
            // applied: low values one color, high values another (see
            // `gradient_color`) for a numeric field, or that field's own
            // per-value colors (just below, in each section's rows) for
            // a categorical one.
            ui.horizontal(|ui| {
                ui.label("Color boxes by")
                    .on_hover_text("Which field colors the 3D view's cubes");
                egui::ComboBox::from_id_salt("color_by_property")
                    .selected_text(color_by_property.as_deref().unwrap_or("Tag"))
                    .show_ui(ui, |ui| {
                        ui.selectable_value(color_by_property, None, "Tag");
                        for key in property_value_counts.keys() {
                            ui.selectable_value(color_by_property, Some(key.clone()), key.as_str());
                        }
                    });
            });
            // Numeric properties only — restricted to
            // `numeric_property_buckets`'s keys, since a plain category
            // has no "small vs. large" ordering to map to a cube's size
            // the way it does to a color.
            ui.horizontal(|ui| {
                ui.label("Scale boxes by").on_hover_text(
                    "Which numeric field sizes the 3D view's cubes, on top of the Cube size slider",
                );
                egui::ComboBox::from_id_salt("size_by_property")
                    .selected_text(size_by_property.as_deref().unwrap_or("(uniform)"))
                    .show_ui(ui, |ui| {
                        ui.selectable_value(size_by_property, None, "(uniform)");
                        for key in numeric_property_buckets.keys() {
                            ui.selectable_value(size_by_property, Some(key.clone()), key.as_str());
                        }
                    });
            });
            // Any property, numeric or not — grouping only needs a
            // partition, not an ordering, unlike "Scale boxes by".
            ui.horizontal(|ui| {
                ui.label("Group boxes by").on_hover_text(
                    "Draws a wireframe box around each cluster of visible items sharing a value",
                );
                egui::ComboBox::from_id_salt("group_by_property")
                    .selected_text(group_by_property.as_deref().unwrap_or("(none)"))
                    .show_ui(ui, |ui| {
                        ui.selectable_value(group_by_property, None, "(none)");
                        for key in property_value_counts.keys() {
                            ui.selectable_value(group_by_property, Some(key.clone()), key.as_str());
                        }
                    });
            });
            ui.separator();

            if !tag_counts.is_empty() {
                // First, and not folded into the loop below: every item
                // has exactly one tag (it's a required field, not a
                // free-form property — see `Item::tag`), so it's
                // the one section guaranteed to be here, the same reason
                // it led the old standalone "Tags" panel.
                egui::CollapsingHeader::new("Tag")
                    .id_salt("tag_filter")
                    .default_open(false)
                    .show(ui, |ui| {
                        draw_tag_rows(
                            ui,
                            tag_counts,
                            hidden_tags,
                            tag_name_drafts,
                            tag_rename_requested,
                            custom_colors,
                            tag_color_override_requested,
                            tag_color_reset_requested,
                        );
                    });
            }

            for (key, values) in property_value_counts {
                egui::CollapsingHeader::new(key.as_str())
                    .id_salt(("property_filter", key))
                    .default_open(false)
                    .show(ui, |ui| {
                        let draft = property_key_drafts
                            .entry(key.clone())
                            .or_insert_with(|| key.clone());
                        ui.horizontal(|ui| {
                            ui.label("Rename key to").on_hover_text(
                                "Renames this property across every item, keeping each item's existing value",
                            );
                            let response =
                                ui.add(egui::TextEdit::singleline(draft).desired_width(120.0));
                            suppress_click_jitter_selection(ui, &response);
                        });
                        let new_key = draft.trim();
                        if !new_key.is_empty()
                            && new_key != key
                            && new_key != "Tag"
                            && !property_value_counts.contains_key(new_key)
                        {
                            *key_rename_requested = Some((key.clone(), new_key.to_owned()));
                        }
                        ui.separator();

                        if let Some(buckets) = numeric_property_buckets.get(key) {
                            let mut target_bucket_count = numeric_bucket_counts
                                .get(key)
                                .copied()
                                .unwrap_or(DEFAULT_NUMERIC_BUCKET_COUNT);
                            ui.horizontal(|ui| {
                                ui.label("Buckets");
                                // A `DragValue`, not a `Slider`: click-
                                // dragging still works, but so does
                                // clicking straight in and typing an
                                // exact number — the same interaction
                                // every other numeric field in this app
                                // (position, cube size drafts) already
                                // uses, and a `Slider`'s drag-only bar
                                // doesn't offer.
                                if ui
                                    .add(
                                        egui::DragValue::new(&mut target_bucket_count)
                                            .range(NUMERIC_BUCKET_COUNT_RANGE)
                                            .speed(0.1),
                                    )
                                    .changed()
                                {
                                    *bucket_count_requested =
                                        Some((key.clone(), target_bucket_count));
                                }
                            });

                            // The gradient's own customization — how
                            // sharply it spreads between its two ends
                            // (`GRADIENT_CONTRAST_RANGE`'s doc comment),
                            // and which colors those ends actually are.
                            // Read fresh each frame from `gradient_styles`
                            // (falling back to `GradientStyle::default()`
                            // — the original hardcoded blue-to-red, even
                            // spread — for a property nobody's touched
                            // yet) into a local copy the three widgets
                            // below edit directly; any of them changing
                            // is what gets sent back as one combined
                            // request rather than three separate ones, so
                            // `State::render` only ever sees a single,
                            // already-complete style to apply.
                            let style = gradient_styles.get(key).copied().unwrap_or_default();
                            let mut edited_style = style;
                            let mut style_changed = false;

                            ui.horizontal(|ui| {
                                ui.label("Contrast").on_hover_text(
                                    "Below 1 pulls colors toward the middle; above 1 pushes them toward the extremes",
                                );
                                style_changed |= ui
                                    .add(egui::Slider::new(
                                        &mut edited_style.contrast,
                                        GRADIENT_CONTRAST_RANGE,
                                    ))
                                    .changed();
                            });
                            ui.horizontal(|ui| {
                                ui.label("Low color")
                                    .on_hover_text("Color for this property's lowest observed value");
                                style_changed |=
                                    egui::widgets::color_picker::color_edit_button_rgb(
                                        ui,
                                        &mut edited_style.low,
                                    )
                                    .changed();
                                ui.label("High color")
                                    .on_hover_text("Color for this property's highest observed value");
                                style_changed |=
                                    egui::widgets::color_picker::color_edit_button_rgb(
                                        ui,
                                        &mut edited_style.high,
                                    )
                                    .changed();
                                if style != GradientStyle::default()
                                    && ui
                                        .small_button("⟲")
                                        .on_hover_text("Reset to the default gradient")
                                        .clicked()
                                {
                                    *gradient_reset_requested = Some(key.clone());
                                }
                            });
                            if style_changed {
                                *gradient_style_requested = Some((key.clone(), edited_style));
                            }
                            ui.separator();

                            let hidden_bounds = hidden_numeric_buckets.get(key);
                            // The observed range's true low/high — always
                            // covered by the first/last surviving bucket
                            // (each is guaranteed non-empty: they're the
                            // ones containing the property's actual min
                            // and max value — see `numeric_buckets_for`),
                            // even after empty *middle* buckets have been
                            // dropped. Positioning each bucket's color by
                            // where its own range actually falls in
                            // `[overall_low, overall_high]`, rather than
                            // by its rank among only the buckets that
                            // survived, is what makes this an actual
                            // gradient: a dropped bucket in between two
                            // sparse, far-apart survivors no longer
                            // compresses their colors together as if
                            // they were adjacent.
                            let overall_low = buckets.first().map_or(0.0, |bucket| bucket.low);
                            let overall_high = buckets.last().map_or(0.0, |bucket| bucket.high);
                            let overall_span = overall_high - overall_low;
                            for bucket in buckets {
                                let bits = (bucket.low.to_bits(), bucket.high.to_bits());
                                let mut hidden =
                                    hidden_bounds.is_some_and(|bounds| bounds.contains(&bits));
                                let label = format!(
                                    "{} – {}",
                                    format_range_bound(bucket.low),
                                    format_range_bound(bucket.high)
                                );
                                let gradient_position = if overall_span <= 0.0 {
                                    0.0
                                } else {
                                    let midpoint = f64::midpoint(bucket.low, bucket.high);
                                    ((midpoint - overall_low) / overall_span) as f32
                                };
                                draw_bucket_row(
                                    ui,
                                    &label,
                                    bucket.count,
                                    &mut hidden,
                                    gradient_color(
                                        apply_contrast(gradient_position, edited_style.contrast),
                                        edited_style.low,
                                        edited_style.high,
                                    ),
                                );
                                if hidden
                                    != hidden_bounds.is_some_and(|bounds| bounds.contains(&bits))
                                {
                                    *bucket_hidden_requested =
                                        Some((key.clone(), (bucket.low, bucket.high), hidden));
                                }
                            }
                            return;
                        }

                        let hidden_set = hidden_property_values.entry(key.clone()).or_default();
                        let colors = property_value_colors.get(key);
                        let drafts = property_value_drafts.entry(key.clone()).or_default();

                        egui::ScrollArea::vertical()
                            .id_salt(("property_filter_scroll", key))
                            .max_height(180.0)
                            .auto_shrink([false, true])
                            .show(ui, |ui| {
                                // Same deterministic hash-based default
                                // color every unstyled tag gets
                                // (`tag_color`), just seeded by this
                                // property's value instead — a stable,
                                // distinct-looking default with no
                                // meaning beyond "a color to tell this
                                // value's rows apart at a glance".
                                draw_categorical_rows(
                                    ui,
                                    values,
                                    hidden_set,
                                    colors,
                                    tag_color,
                                    drafts,
                                    |value, color| {
                                        *color_override_requested =
                                            Some((key.clone(), value, color));
                                    },
                                    |value| {
                                        *color_reset_requested = Some((key.clone(), value));
                                    },
                                    |old_value, new_value| {
                                        *rename_requested =
                                            Some((key.clone(), old_value, new_value));
                                    },
                                );
                            });
                    });
            }
        })
        .map(|response| response.response.rect)
}

/// The "Stats" panel: read-only aggregate breakdowns — total item count,
/// counts by tag and by region (the same tallies "Properties" and
/// "Regions" already show per-row, gathered here in one place instead of
/// having to open each panel and add them up by eye), and one line per
/// property key (a numeric one's observed range and mean — see
/// `state::numeric_average` — or a categorical one's distinct value
/// count). Collapsed by default, chained below "Properties" in the right
/// stack, since a full breakdown is reached for occasionally rather than
/// kept an eye on constantly, same as "Properties" itself.
#[allow(clippy::too_many_arguments)]
fn draw_stats(
    ctx: &egui::Context,
    total_item_count: usize,
    tag_counts: &BTreeMap<String, usize>,
    region_counts: &RegionCounts,
    property_value_counts: &BTreeMap<String, BTreeMap<String, usize>>,
    numeric_property_buckets: &BTreeMap<String, Vec<NumericBucket>>,
    numeric_averages: &BTreeMap<String, f64>,
    top: f32,
) -> Option<egui::Rect> {
    egui::Window::new("Stats")
        .anchor(egui::Align2::RIGHT_TOP, egui::vec2(-12.0, top))
        .resizable(false)
        .default_open(false)
        .show(ctx, |ui| {
            ui.set_min_width(RIGHT_STACK_PANEL_WIDTH);
            ui.label(egui::RichText::new(format!("{total_item_count} item(s) total")).strong());

            if !tag_counts.is_empty() {
                ui.separator();
                ui.label(egui::RichText::new("By tag").strong());
                egui::Grid::new("stats_tag_grid")
                    .num_columns(2)
                    .show(ui, |ui| {
                        for (tag, count) in tag_counts {
                            ui.label(tag.as_str());
                            ui.label(format!("{count}"));
                            ui.end_row();
                        }
                    });
            }

            ui.separator();
            ui.label(egui::RichText::new("By region").strong());
            egui::Grid::new("stats_region_grid")
                .num_columns(2)
                .show(ui, |ui| {
                    for (label, count) in [
                        ("North-East", region_counts.north_east),
                        ("North-West", region_counts.north_west),
                        ("South-East", region_counts.south_east),
                        ("South-West", region_counts.south_west),
                        ("Up", region_counts.up),
                        ("Down", region_counts.down),
                    ] {
                        ui.label(label);
                        ui.label(format!("{count}"));
                        ui.end_row();
                    }
                });

            if !property_value_counts.is_empty() {
                ui.separator();
                ui.label(egui::RichText::new("By property").strong());
                egui::Grid::new("stats_property_grid")
                    .num_columns(2)
                    .show(ui, |ui| {
                        for (key, values) in property_value_counts {
                            ui.label(key.as_str());
                            if let Some(buckets) = numeric_property_buckets.get(key) {
                                let low = buckets.first().map_or(0.0, |bucket| bucket.low);
                                let high = buckets.last().map_or(0.0, |bucket| bucket.high);
                                let range = format!(
                                    "{} – {}",
                                    format_range_bound(low),
                                    format_range_bound(high)
                                );
                                let text = match numeric_averages.get(key) {
                                    Some(average) => {
                                        format!("{range}, avg {}", format_range_bound(*average))
                                    }
                                    None => range,
                                };
                                ui.label(text);
                            } else {
                                let distinct =
                                    values.keys().filter(|value| !value.is_empty()).count();
                                ui.label(format!("{distinct} distinct value(s)"));
                            }
                            ui.end_row();
                        }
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

            ui.label("Tag");
            let tag_response =
                ui.add(egui::TextEdit::singleline(&mut form.tag).desired_width(140.0));
            suppress_click_jitter_selection(ui, &tag_response);
            ui.end_row();

            ui.label("Position");
            ui.horizontal(|ui| {
                ui.add(egui::DragValue::new(&mut form.x).prefix("x: ").speed(0.1));
                ui.add(egui::DragValue::new(&mut form.y).prefix("y: ").speed(0.1));
                ui.add(egui::DragValue::new(&mut form.z).prefix("z: ").speed(0.1));
            });
            ui.end_row();
        });

    let can_submit = !form.name.trim().is_empty() && !form.tag.trim().is_empty();
    ui.add_enabled_ui(can_submit, |ui| {
        if ui.button("Add Item").clicked() {
            submitted = true;
        }
    });
    if !can_submit {
        ui.label(
            egui::RichText::new("Name and tag are required")
                .small()
                .weak(),
        );
    }

    submitted
}

/// [`draw_settings`]'s return value: its own panel rect, then one bool
/// per button it can report clicked, in the same order the panel draws
/// them (generate, cancel generate, save, undo, redo, export, import,
/// clear-all, suggest, cancel suggest, screenshot) — a named alias since
/// the bare tuple otherwise trips `clippy::type_complexity`.
type SettingsOutcome = (
    Option<egui::Rect>,
    bool,
    bool,
    bool,
    bool,
    bool,
    bool,
    bool,
    bool,
    bool,
    bool,
    bool,
);

/// The "Settings" menu: connection details for a local Ollama server, a
/// prompt describing a graph to generate from it, and a property key to
/// suggest values for on existing items. Returns its rect and whether
/// "Generate 3D Graph"/"Suggest values" was clicked — this module has no
/// access to the item list or a background thread to run either
/// (blocking, network) request on, so `State::render` is what actually
/// starts and later applies one.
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
    suggest_property_key: &mut String,
    suggest_missing_count: Option<usize>,
    suggestion_status: &GenerationStatus,
    suggestion_in_progress: bool,
    save_available: bool,
    save_status: &SaveStatus,
    save_in_progress: bool,
    undo_available: bool,
    redo_available: bool,
    undo_labels: &[String],
    redo_labels: &[String],
    undo_to_requested: &mut Option<usize>,
    redo_to_requested: &mut Option<usize>,
    export_path_draft: &mut String,
    export_status: &SaveStatus,
    export_in_progress: bool,
    import_path_draft: &mut String,
    import_status: &SaveStatus,
    import_in_progress: bool,
    screenshot_path_draft: &mut String,
    screenshot_status: &SaveStatus,
    dark_mode: &mut bool,
    total_item_count: usize,
) -> SettingsOutcome {
    let mut generate_clicked = false;
    let mut generate_cancel_clicked = false;
    let mut save_clicked = false;
    let mut undo_clicked = false;
    let mut redo_clicked = false;
    let mut export_clicked = false;
    let mut import_clicked = false;
    let mut clear_all_clicked = false;
    let mut suggest_clicked = false;
    let mut suggest_cancel_clicked = false;
    let mut screenshot_clicked = false;

    let rect = egui::Window::new("Settings")
        .anchor(egui::Align2::RIGHT_BOTTOM, egui::vec2(-12.0, -12.0))
        .resizable(false)
        .default_open(false)
        .show(ctx, |ui| {
            ui.label(egui::RichText::new("Appearance").strong());
            ui.checkbox(dark_mode, "Dark mode");
            ui.label(
                egui::RichText::new("Only the panels — the 3D view keeps its own fixed colors")
                    .small()
                    .weak(),
            );
            ui.separator();

            if save_available {
                ui.label(egui::RichText::new("File").strong());
                ui.horizontal(|ui| {
                    ui.add_enabled_ui(!save_in_progress, |ui| {
                        if ui.button(if save_in_progress { "Saving..." } else { "Save" }).clicked() {
                            save_clicked = true;
                        }
                    });
                    ui.label(egui::RichText::new("Ctrl+S also saves").small().weak());
                });
                match save_status {
                    SaveStatus::Idle | SaveStatus::InProgress => {}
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
            ui.label(
                egui::RichText::new("A \".csv\" path exports CSV, anything else JSON")
                    .small()
                    .weak(),
            );
            ui.horizontal(|ui| {
                let response = ui.add(
                    egui::TextEdit::singleline(export_path_draft)
                        .hint_text("export.json or export.csv")
                        .desired_width(140.0),
                );
                suppress_click_jitter_selection(ui, &response);
                let can_export = !export_in_progress && !export_path_draft.trim().is_empty();
                ui.add_enabled_ui(can_export, |ui| {
                    let label = if export_in_progress { "Exporting..." } else { "Export" };
                    if ui.button(label).clicked() {
                        export_clicked = true;
                    }
                });
            });
            match export_status {
                SaveStatus::Idle | SaveStatus::InProgress => {}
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
                egui::RichText::new(
                    "Merges into the current map by id, doesn't replace it — reads \".csv\" as CSV, anything else as JSON",
                )
                .small()
                .weak(),
            );
            ui.horizontal(|ui| {
                let response = ui.add(
                    egui::TextEdit::singleline(import_path_draft)
                        .hint_text("items.json or items.csv")
                        .desired_width(140.0),
                );
                suppress_click_jitter_selection(ui, &response);
                let can_import = !import_in_progress && !import_path_draft.trim().is_empty();
                ui.add_enabled_ui(can_import, |ui| {
                    let label = if import_in_progress { "Importing..." } else { "Import" };
                    if ui.button(label).clicked() {
                        import_clicked = true;
                    }
                });
            });
            match import_status {
                SaveStatus::Idle | SaveStatus::InProgress => {}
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

            ui.label(egui::RichText::new("Screenshot").strong());
            ui.label(
                egui::RichText::new("Saves the current 3D view, as currently framed/filtered")
                    .small()
                    .weak(),
            );
            ui.horizontal(|ui| {
                let response = ui.add(
                    egui::TextEdit::singleline(screenshot_path_draft)
                        .hint_text("screenshot.png")
                        .desired_width(140.0),
                );
                suppress_click_jitter_selection(ui, &response);
                let can_save = !screenshot_path_draft.trim().is_empty();
                ui.add_enabled_ui(can_save, |ui| {
                    if ui.button("Save Screenshot").clicked() {
                        screenshot_clicked = true;
                    }
                });
            });
            match screenshot_status {
                // `capture_screenshot` stays synchronous (see its own doc
                // comment for why), so this status never actually reaches
                // `InProgress` — the arm's only here for exhaustiveness,
                // since `SaveStatus` is shared with the now-backgrounded
                // save/export/import above.
                SaveStatus::Idle | SaveStatus::InProgress => {}
                SaveStatus::Success(bytes) => {
                    ui.colored_label(
                        egui::Color32::from_rgb(120, 200, 120),
                        format!("Saved screenshot ({bytes} bytes)"),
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
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new(
                                "Waiting on Ollama — this can take a while for larger models",
                            )
                            .small()
                            .weak(),
                        );
                        if ui.small_button("Cancel").clicked() {
                            generate_cancel_clicked = true;
                        }
                    });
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
            ui.separator();

            ui.label(egui::RichText::new("Suggest a property with Ollama").strong());
            ui.label(
                egui::RichText::new(
                    "Guesses a value for whichever current items are missing it (uses the same server/model above)",
                )
                .small()
                .weak(),
            );
            ui.horizontal(|ui| {
                let response = ui.add(
                    egui::TextEdit::singleline(suggest_property_key)
                        .hint_text("property key, e.g. team")
                        .desired_width(140.0),
                );
                suppress_click_jitter_selection(ui, &response);
            });
            if let Some(missing) = suggest_missing_count {
                ui.label(
                    egui::RichText::new(format!(
                        "{missing} of {total_item_count} item(s) are missing it"
                    ))
                    .small()
                    .weak(),
                );
            }

            let can_suggest = !suggestion_in_progress
                && !settings.ollama_host.trim().is_empty()
                && !settings.ollama_model.trim().is_empty()
                && suggest_missing_count.is_some_and(|missing| missing > 0);
            ui.add_enabled_ui(can_suggest, |ui| {
                let label = if suggestion_in_progress {
                    "Suggesting..."
                } else {
                    "Suggest values"
                };
                if ui.button(label).clicked() {
                    suggest_clicked = true;
                }
            });

            match suggestion_status {
                GenerationStatus::Idle => {}
                GenerationStatus::InProgress => {
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new(
                                "Waiting on Ollama — this can take a while for larger models",
                            )
                            .small()
                            .weak(),
                        );
                        if ui.small_button("Cancel").clicked() {
                            suggest_cancel_clicked = true;
                        }
                    });
                }
                GenerationStatus::Error(message) => {
                    ui.colored_label(egui::Color32::from_rgb(235, 100, 100), message);
                }
                GenerationStatus::Success(count) => {
                    ui.colored_label(
                        egui::Color32::from_rgb(120, 200, 120),
                        format!("Filled in {count} item(s)"),
                    );
                }
            }
        })
        .map(|response| response.response.rect);

    (
        rect,
        generate_clicked,
        generate_cancel_clicked,
        save_clicked,
        undo_clicked,
        redo_clicked,
        export_clicked,
        import_clicked,
        clear_all_clicked,
        suggest_clicked,
        suggest_cancel_clicked,
        screenshot_clicked,
    )
}

/// Side length, in egui points, of the minimap's square canvas.
const MINIMAP_SIZE: f32 = 160.0;

/// A dot within this many points of the pointer counts as "clicked" —
/// generous relative to the dot's own drawn radius so a slightly
/// imprecise click still lands, the same reasoning `PICK_RADIUS` gives
/// the 3D view's own picking.
const MINIMAP_CLICK_RADIUS: f32 = 6.0;

/// The "Minimap" panel: a fixed-size top-down (X/Z) canvas plotting every
/// currently-visible item (same set as `draw_item_labels`/picking — see
/// `geometry::item_is_visible`) as a dot in its tag color, the
/// camera's own position and facing as a second marker, and a faint
/// crosshair through the origin for orientation — for keeping a sense of
/// where things are, and where the camera is looking from, in a large or
/// dense map where the 3D orbit view alone can lose that context.
/// World positions are mapped through `reach` (`State::compass_reach`,
/// the same scale the compass rose itself uses) and clamped to the
/// canvas edge rather than allowed to run off it, so an item or a
/// zoomed-far-out camera pins to the border instead of just vanishing.
/// Clicking a dot selects that item, the same gesture as clicking its
/// cube in 3D or a row in "Items" — returned as the second element
/// rather than applied here, since this module never touches `State`
/// directly.
#[allow(clippy::too_many_arguments)]
pub(super) fn draw_minimap(
    ctx: &egui::Context,
    items: &[Item],
    filter: RegionFilter,
    hidden_tags: &HashSet<String>,
    hidden_property_values: &HashMap<String, HashSet<String>>,
    search_query: &str,
    custom_colors: &HashMap<String, [f32; 3]>,
    reach: f32,
    camera: &Camera,
    selected_id: Option<&ItemId>,
) -> (Option<egui::Rect>, Option<ItemId>) {
    let mut clicked_id = None;

    let rect = egui::Window::new("Minimap")
        .anchor(egui::Align2::CENTER_BOTTOM, egui::vec2(0.0, -12.0))
        .resizable(false)
        .show(ctx, |ui| {
            // Centered explicitly: left to the default top-down layout,
            // the fixed-size canvas below stays left-aligned once the
            // caption above widens the window past `MINIMAP_SIZE`,
            // leaving it visibly off-center under its own label.
            ui.vertical_centered(|ui| {
                ui.label(
                    egui::RichText::new("Top-down — North up, East right")
                        .small()
                        .weak(),
                );

                let (response, painter) = ui
                    .allocate_painter(egui::vec2(MINIMAP_SIZE, MINIMAP_SIZE), egui::Sense::click());
                let canvas = response.rect;
                let reach = reach.max(1.0);

                // `z` flips (`+z`/North reads as "up" on screen, matching
                // standard map convention) — screen `y` grows downward,
                // world `z` grows "into" a top-down view's up direction.
                // Both axes clamp to `[0, 1]` so a position beyond `reach`
                // (or a camera zoomed out past it) pins to the canvas edge
                // instead of projecting outside it.
                let to_canvas = |x: f32, z: f32| -> egui::Pos2 {
                    let u = ((x / reach) * 0.5 + 0.5).clamp(0.0, 1.0);
                    let v = (1.0 - ((z / reach) * 0.5 + 0.5)).clamp(0.0, 1.0);
                    egui::pos2(
                        canvas.min.x + u * canvas.width(),
                        canvas.min.y + v * canvas.height(),
                    )
                };

                painter.rect_filled(canvas, 4.0, egui::Color32::from_rgb(18, 18, 22));
                painter.rect_stroke(
                    canvas,
                    4.0,
                    egui::Stroke::new(1.0, egui::Color32::from_gray(90)),
                    egui::StrokeKind::Inside,
                );

                let center = canvas.center();
                let crosshair = egui::Stroke::new(1.0, egui::Color32::from_gray(45));
                painter.line_segment(
                    [
                        egui::pos2(canvas.min.x, center.y),
                        egui::pos2(canvas.max.x, center.y),
                    ],
                    crosshair,
                );
                painter.line_segment(
                    [
                        egui::pos2(center.x, canvas.min.y),
                        egui::pos2(center.x, canvas.max.y),
                    ],
                    crosshair,
                );

                let visible: Vec<&Item> = items
                    .iter()
                    .filter(|item| {
                        item_is_visible(
                            item,
                            filter,
                            hidden_tags,
                            hidden_property_values,
                            search_query,
                        )
                    })
                    .collect();

                const DOT_RADIUS: f32 = 2.5;
                for item in &visible {
                    let position = item.position();
                    let point = to_canvas(position.x, position.z);
                    if selected_id == Some(item.id()) {
                        painter.circle_stroke(
                            point,
                            DOT_RADIUS + 2.5,
                            egui::Stroke::new(1.5, egui::Color32::WHITE),
                        );
                    }
                    let color = effective_tag_color(item.tag(), custom_colors);
                    painter.circle_filled(point, DOT_RADIUS, color32(color));
                }

                if response.clicked()
                    && let Some(pointer) = response.interact_pointer_pos()
                {
                    let mut nearest: Option<(f32, &Item)> = None;
                    for item in &visible {
                        let position = item.position();
                        let distance = pointer.distance(to_canvas(position.x, position.z));
                        if distance <= MINIMAP_CLICK_RADIUS
                            && nearest.is_none_or(|(best, _)| distance < best)
                        {
                            nearest = Some((distance, item));
                        }
                    }
                    if let Some((_, item)) = nearest {
                        clicked_id = Some(item.id().clone());
                    }
                }

                let camera_position = camera.position();
                let camera_point = to_canvas(camera_position.x, camera_position.z);
                let facing = glam::Vec2::new(
                    camera.target().x - camera_position.x,
                    camera.target().z - camera_position.z,
                )
                .normalize_or_zero();
                if facing != glam::Vec2::ZERO {
                    let tip = egui::pos2(
                        camera_point.x + facing.x * 10.0,
                        camera_point.y - facing.y * 10.0,
                    );
                    painter.line_segment(
                        [camera_point, tip],
                        egui::Stroke::new(1.5, egui::Color32::from_rgb(255, 220, 120)),
                    );
                }
                painter.circle_filled(camera_point, 3.0, egui::Color32::from_rgb(255, 220, 120));
            });
        })
        .map(|response| response.response.rect);

    (rect, clicked_id)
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

/// Read-only summary of one item: name, tag, position, and any
/// properties it actually has a value for. Universal keys the item
/// hasn't been given a value for are skipped here (unlike the editor,
/// which shows all of them) so a mostly-empty shared schema doesn't
/// clutter a plain "what is this" glance.
fn draw_item_readonly(ui: &mut egui::Ui, item: &mut Item, other_items: &[(ItemId, String)]) {
    ui.heading(item.name());

    egui::Grid::new(("item_view", item.id().as_str())).show(ui, |ui| {
        ui.label("Tag");
        // Editable inline, unlike the rest of this otherwise read-only
        // summary (see `draw_inspector`'s doc comment on why the rest
        // requires "Edit" first) — tag is the one field the
        // "Tags" legend already lets you rename live with no
        // edit-mode gate at all, so gating just *this* item's copy of it
        // behind "Edit" would be the odd one out, not the safe default.
        let tag_response = ui.add(egui::TextEdit::singleline(item.tag_mut()).desired_width(120.0));
        suppress_click_jitter_selection(ui, &tag_response);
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
                        .map_or("(deleted item)", |(_, name)| name.as_str())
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

/// A live editor for one item: name, tag, position, and its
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
        ui.label("Tag");
        let tag_response = ui.add(egui::TextEdit::singleline(item.tag_mut()).desired_width(120.0));
        suppress_click_jitter_selection(ui, &tag_response);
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
            if ui
                .small_button("x")
                .on_hover_text("Remove this property from every item, not just this one")
                .clicked()
            {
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
            .map_or("(deleted item)", |(_, name)| name.as_str());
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
    multi_focus_requested: &mut bool,
    multi_select_clear_requested: &mut bool,
    remove_property_key: &mut Option<String>,
    new_property_form: &mut NewPropertyForm,
    all_property_keys: &BTreeSet<String>,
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
                ui.label("Ctrl+click three or more to compare all of them at once.");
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
            InspectorTarget::CompareMany(items) => {
                draw_comparison_many(ui, &items);
                ui.separator();
                ui.horizontal(|ui| {
                    // Both act on the whole multi-selection (not
                    // `selected_id`/`compare_id`, which this view doesn't
                    // use at all) — the same "Focus"/"Clear" pair the
                    // "Items" panel's own bulk-selection section offers.
                    if ui.button("Focus").clicked() {
                        *multi_focus_requested = true;
                    }
                    if ui.button("Clear selection").clicked() {
                        *multi_select_clear_requested = true;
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
                draw_item_readonly(ui, item, other_items);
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

            let tag_differs = a.tag() != b.tag();
            ui.label("Tag");
            row_value(ui, Some(a.tag()), tag_differs);
            row_value(ui, Some(b.tag()), tag_differs);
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

/// Sanity cap on how many items [`InspectorTarget::CompareMany`] puts
/// side by side — beyond this the table would run wider than any
/// reasonable panel width usefully shows at once. Narrowing the
/// multi-selection is the intended way to get under this, same
/// rationale as `MAX_ITEM_LIST_ROWS`/`MAX_ITEM_LABELS` elsewhere in this
/// module.
const MAX_COMPARE_ITEMS: usize = 6;

/// The read-only table behind [`InspectorTarget::CompareMany`]: one
/// column per item (capped at [`MAX_COMPARE_ITEMS`]), one row per field
/// (Tag, then every property key any shown item has a value for) —
/// the same "highlight a row's cells if they don't all agree" idea
/// [`draw_comparison`]'s pair view uses, generalized from "differs
/// between the two" to "not all identical across every shown item". No
/// "Distance" line here (unlike the pair view) — a single scalar
/// distance doesn't generalize past two points the way a per-field diff
/// does.
fn draw_comparison_many(ui: &mut egui::Ui, items: &[&Item]) {
    let Some(&first) = items.first() else {
        return;
    };
    let shown = &items[..items.len().min(MAX_COMPARE_ITEMS)];

    if items.len() > MAX_COMPARE_ITEMS {
        ui.label(
            egui::RichText::new(format!(
                "Showing the first {MAX_COMPARE_ITEMS} of {} selected — narrow the \
                selection to compare the rest",
                items.len()
            ))
            .small()
            .weak(),
        );
    }

    let mut keys: BTreeSet<&str> = BTreeSet::new();
    for item in shown {
        keys.extend(item.properties().keys().map(String::as_str));
    }

    egui::ScrollArea::horizontal()
        .id_salt("compare_many_scroll")
        .show(ui, |ui| {
            egui::Grid::new("compare_many_grid")
                .striped(true)
                .show(ui, |ui| {
                    ui.label("");
                    for item in shown {
                        ui.strong(item.name());
                    }
                    ui.end_row();

                    let tags_differ = shown.iter().any(|item| item.tag() != first.tag());
                    ui.label("Tag");
                    for item in shown {
                        row_value(ui, Some(item.tag()), tags_differ);
                    }
                    ui.end_row();

                    for key in &keys {
                        let first_value = first.properties().get(*key).map(String::as_str);
                        let differs = shown.iter().any(|item| {
                            item.properties().get(*key).map(String::as_str) != first_value
                        });

                        ui.label(*key);
                        for item in shown {
                            row_value(ui, item.properties().get(*key).map(String::as_str), differs);
                        }
                        ui.end_row();
                    }
                });
        });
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
    hidden_tags: &HashSet<String>,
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
                hidden_tags,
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
        let expected: egui::Color32 = egui::Rgba::from_rgb(1.0, 0.0, 0.5).into();
        assert_eq!(clamped, expected);
    }

    #[test]
    fn color32_matches_eguis_own_linear_to_srgb_conversion() {
        // The whole point of `color32` is to agree with whatever
        // `color_edit_button_rgb` (and anything else built on
        // `egui::Rgba`) shows for the same value — verified directly
        // against that conversion rather than a hard-coded byte value,
        // so this doesn't quietly drift from egui's own behavior again.
        let rgb = [0.2_f32, 0.6, 0.9];
        let expected: egui::Color32 = egui::Rgba::from_rgb(rgb[0], rgb[1], rgb[2]).into();
        assert_eq!(color32(rgb), expected);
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
