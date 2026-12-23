//! Every message the `iced` application reacts to — the Elm-style
//! replacement for the per-frame `*_requested` flags the immediate-mode
//! overlay used to report back through.

use crate::time::Instant;

use iced::widget::text_editor;
use iced::{Point, Size, keyboard, window};

use crate::model::{ItemId, ItemMap, LoadReport};
use crate::ollama::{GeneratedGraph, PropertySuggestion};

/// One raw input event that reached the 3D viewport (see
/// `scene::SceneProgram::update`).
#[derive(Clone, Debug)]
pub struct SceneInput {
    pub event: iced::Event,
    /// Cursor position relative to the viewport's top-left corner, even
    /// while a panel covers it — `None` once the cursor leaves the window.
    pub position: Option<Point>,
    /// Whether the cursor is over the bare scene (not over a panel).
    pub over_scene: bool,
    /// The viewport's current logical size.
    pub viewport: Size,
}

#[derive(Clone, Debug)]
pub enum Message {
    Scene(SceneInput),
    ModifiersChanged(keyboard::Modifiers),
    WindowUnfocused,
    WindowResized(Size),
    CloseRequested(window::Id),
    /// One animation frame — only subscribed to while the camera is
    /// moving on its own (a transition, or held free-fly keys).
    Tick(Instant),
    /// Time to write changed view settings — only subscribed to while
    /// there are any.
    SaveViewSettings,
    Ui(UiMessage),
    /// A shortcut that text fields leave alone was pressed, and whether one
    /// has the focus.
    Shortcut(Shortcut, bool),

    GenerationFinished(u64, Result<GeneratedGraph, String>),
    SuggestionFinished(u64, Result<(String, Vec<PropertySuggestion>), String>),
    SaveFinished(Result<usize, String>),
    ExportFinished(Result<usize, String>),
    ImportFinished(Result<(ItemMap, LoadReport), String>),
    ScreenshotCaptured(window::Screenshot),
    ScreenshotSaved(Result<usize, String>),
}

impl From<UiMessage> for Message {
    fn from(message: UiMessage) -> Self {
        Message::Ui(message)
    }
}

/// A shortcut to skip while typing. Text fields keep the keys they use to
/// themselves, but not these.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shortcut {
    CycleSelection { forward: bool },
    Duplicate,
}

/// The floating panels, each collapsible from its header.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Panel {
    Search,
    Regions,
    AxisLabels,
    Inspector,
    Bookmarks,
    Items,
    Properties,
    Stats,
    Settings,
    Minimap,
}

/// One of the region filter's 6 toggles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Region {
    NorthEast,
    NorthWest,
    SouthEast,
    SouthWest,
    Up,
    Down,
}

/// One of the compass rose's 6 direction labels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    East,
    West,
    North,
    South,
    Up,
    Down,
}

/// Which numeric field a [`UiMessage::NumberEdited`] is for.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum NumField {
    NewItem(usize),
    BulkMove(usize),
    /// A component of the selected item's position.
    ItemPosition(usize),
}

/// Whose color an inline color editor is changing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ColorTarget {
    Tag(String),
    PropertyValue(String, String),
    GradientLow(String),
    GradientHigh(String),
}

/// Which property selector a [`UiMessage::PropertyChoice`] is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(clippy::enum_variant_names)]
pub enum PropertyRole {
    ColorBy,
    SizeBy,
    GroupBy,
}

/// A pick-list entry for a property selector: either its "nothing
/// chosen" default (shown under a selector-specific name) or one key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KeyChoice {
    Default(&'static str),
    Key(String),
}

impl KeyChoice {
    pub fn key(self) -> Option<String> {
        match self {
            KeyChoice::Default(_) => None,
            KeyChoice::Key(key) => Some(key),
        }
    }
}

impl std::fmt::Display for KeyChoice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            KeyChoice::Default(label) => f.write_str(label),
            KeyChoice::Key(key) => f.write_str(key),
        }
    }
}

#[derive(Clone, Debug)]
pub enum UiMessage {
    DismissViewNotice,
    DismissDesktopNote,
    TogglePanel(Panel),
    ToggleSection(String),
    ToggleHelp,

    // Search
    SearchChanged(String),
    ShowItemLabels(bool),
    ShowCompass(bool),
    ShowConnections(bool),
    CubeScale(f32),
    ResetAllFilters,
    PresetNameChanged(String),
    SavePreset,
    ApplyPreset(usize),
    RemovePreset(usize),

    // Regions / axis labels
    RegionToggled(Region, bool),
    RegionOnly(Region),
    RegionLabelChanged(Region, String),
    ShowAllRegions,
    ShowAxisLabelEditor(bool),
    AxisLabelChanged(Axis, String),

    // Items list, bulk edit, add item
    ItemRowClicked(ItemId),
    BulkDelete,
    MultiFocus,
    MultiClear,
    BulkTagChanged(String),
    BulkSetTag,
    BulkPropertyKeyChanged(String),
    BulkPropertyValueChanged(String),
    BulkSetProperty,
    BulkMove,
    NumberEdited(NumField, String),
    NumberSubmitted(NumField),
    NewItemName(String),
    NewItemTag(String),
    AddItem,

    // Properties
    PropertyChoice(PropertyRole, KeyChoice),
    TagHiddenToggled(String),
    TagDraftChanged(String, String),
    TagRenameSubmitted(String),
    ToggleColorEditor(ColorTarget),
    ColorEdited(ColorTarget, [f32; 3]),
    ColorReset(ColorTarget),
    PropertyValueHiddenToggled(String, String),
    PropertyValueDraftChanged(String, String, String),
    PropertyValueRenameSubmitted(String, String),
    PropertyKeyDraftChanged(String, String),
    PropertyKeyRenameSubmitted(String),
    BucketHiddenToggled(String, (f64, f64)),
    BucketCountStep(String, i32),
    GradientContrast(String, f32),
    GradientReset(String),

    // Inspector
    EditSelected(bool),
    Focus,
    Duplicate,
    ClearSelection,
    DeleteSelected,
    ItemNameChanged(String),
    ItemTagChanged(String),
    ItemPropertyChanged(String, String),
    RemovePropertyKey(String),
    NewPropertyKey(String),
    NewPropertyValue(String),
    AddProperty,
    RemoveLink(usize),
    AddLink(ItemId),

    // Settings
    DarkMode(bool),
    Save,
    Undo,
    Redo,
    UndoTo(usize),
    RedoTo(usize),
    ExportPath(String),
    Export,
    ImportPath(String),
    Import,
    ScreenshotPath(String),
    Screenshot,
    ClearAll,
    OllamaHost(String),
    OllamaModel(String),
    PromptAction(text_editor::Action),
    ReplaceExisting(bool),
    Generate,
    CancelGenerate,
    SuggestKey(String),
    Suggest,
    CancelSuggest,

    // Bookmarks
    BookmarkName(String),
    SaveBookmark,
    GotoBookmark(usize),
    RemoveBookmark(usize),

    // Minimap
    MinimapClicked(ItemId),

    // The open prompt — see `state::Prompt`
    PromptConfirm,
    PromptDiscard,
    PromptCancel,
}
