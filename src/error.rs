//! Centralized error types for the crate's public API, so callers don't
//! need to depend on `anyhow` themselves to handle failures.

use thiserror::Error;

/// Errors from saving or loading an [`ItemMap`](crate::model::ItemMap).
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum ItemMapError {
    /// The underlying file couldn't be read or written.
    #[error("failed to read or write the item map file")]
    Io(#[from] std::io::Error),

    /// The item map couldn't be serialized to JSON.
    #[error("failed to serialize the item map: {0}")]
    Encode(serde_json::Error),

    /// The on-disk data isn't a valid item map.
    #[error("failed to deserialize the item map: {0}")]
    Decode(serde_json::Error),

    /// The item map couldn't be encoded as CSV — see
    /// [`ItemMap::save_to_csv_file`](crate::model::ItemMap::save_to_csv_file).
    #[error("failed to encode the item map as CSV: {0}")]
    EncodeCsv(csv::Error),

    /// The on-disk data isn't a valid CSV item map — see
    /// [`ItemMap::load_from_csv_file`](crate::model::ItemMap::load_from_csv_file).
    #[error("failed to decode the item map from CSV: {0}")]
    DecodeCsv(csv::Error),

    /// A CSV file was missing a column
    /// [`ItemMap::load_from_csv_file`](crate::model::ItemMap::load_from_csv_file)
    /// can't proceed without.
    #[error("CSV file is missing a required \"{0}\" column")]
    CsvMissingColumn(&'static str),

    /// The file exceeded the sanity size cap, so it wasn't parsed.
    #[error("item map file too large ({0} bytes)")]
    TooLarge(u64),

    /// The parsed file held more items than the sanity cap allows.
    #[error("item map file holds too many items ({0})")]
    TooManyItems(usize),
}

/// Errors from initializing or running the GPU renderer.
///
/// `#[non_exhaustive]`: GPU failure modes vary by backend/driver and
/// aren't meant to be exhaustively matched. Variants carry a rendered
/// message rather than a `wgpu`/`anyhow` type, so callers can log them
/// without depending on either crate.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum RendererError {
    /// The OS windowing system rejected window creation.
    #[error("failed to create window")]
    WindowCreation(#[from] winit::error::OsError),

    /// The `winit` event loop couldn't be started or exited abnormally.
    #[error("failed to start or run the event loop")]
    EventLoop(#[from] winit::error::EventLoopError),

    /// The GPU surface couldn't be created for the window.
    #[error("failed to create rendering surface: {0}")]
    SurfaceCreation(String),

    /// No GPU adapter met the renderer's requirements.
    #[error("no compatible GPU adapter found: {0}")]
    AdapterNotFound(String),

    /// The adapter was found but device/queue creation failed.
    #[error("failed to acquire GPU device: {0}")]
    DeviceRequestFailed(String),

    /// The surface reported no usable format/present-mode capabilities.
    #[error("surface reported no supported capabilities: {0}")]
    SurfaceCapabilitiesUnavailable(String),

    /// The acquired surface texture failed validation and was discarded.
    #[error("surface texture validation failed")]
    SurfaceValidationFailed,

    /// Reading the just-rendered frame back off the GPU, or encoding it
    /// as a PNG, failed — "Save Screenshot" in the "Settings" panel.
    #[error("screenshot failed: {0}")]
    Screenshot(String),
}
