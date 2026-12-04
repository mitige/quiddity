#![forbid(unsafe_code)]

//! Sober zero-chroma `OKLab` lowercase Rune UI (`anomalyco/rune @ 4525bf1`) for quiddity.
//!
//! Chrome, tokens, layout mechanics, shortcuts, and transport are a verbatim port of
//! `thrive-ui` (frozen at `104e92e`); panel payloads are rebound to marrow v2 per
//! `/home/yes/ui-unified-contract.md` and `/home/yes/ui-port-spec.md §4`. Twelve panels:
//! thrive's nine (`arena`, `choice`, `population`, `mind`, `league`, `system`, `sandbox`,
//! `events`, `view`) plus `train`, `eval`, `research`. The full-bleed viewport is a 2D
//! monochrome live trace canvas (`rune::Shape`), not a 3D stadium.
//!
//! Pure presentation + transport: zero CUDA, zero filesystem, zero network I/O in
//! `view` / `state` / `tokens`. All process/fs/GPU contact lives in the harness job
//! runner and bridge (option B: subprocess + file polling, zero marrow changes).

pub mod adapter;
pub mod host;
pub mod state;
pub mod telemetry;
pub mod tokens;
pub mod view;

pub use host::{
    DesktopShell, build_desktop_app, coalesce_intents, default_layout_path, load_layout,
    run_desktop_ui, save_layout, write_png,
};
pub use state::{
    CAMERA_FOV_DEFAULT, CAMERA_FOV_RANGE, EVENT_FILTER_ALL, FloatingPanel, LeagueSort,
    ORBIT_DIST_RANGE, PanelKind, PanelLayout, PopulationSort, QuiddityUiState, UiLayout,
    WORKSPACE_NAMES,
};
pub use telemetry::{
    ArenaTelemetry, AttentionRay, BoundedLatestSlot, ChoiceTelemetry, ControlPolicy,
    DecodeTrace, DEFAULT_FUEL, DriveReading, EntityAttention, EvalTelemetry, ExecRow,
    FUEL_RANGE, GenerationMode, InspectorCameraMode, JobKind, JobStatus, KillSwitchEntry,
    LeagueBotEntry, LeagueTelemetry, MindSummary, MindTelemetry, MotorProfileMode,
    PlantedTrap, PopulationTelemetry, ProbePreset, ResearchTelemetry, SPEED_RANGE,
    SandboxTelemetry, Suite, SystemTelemetry, TraceCamera, TraceLane, TraceSample,
    TraceScene, TraceView, TrainTelemetry, UiEventEntry, UiEventKind, UiIntent,
    UiIntentQueue, UiSnapshot,
};
pub use tokens::{
    FONT_BODY, FONT_LABEL, FONT_MICRO, FONT_MONO, FONT_PANEL, FONT_STAT, MIN_H, MIN_W, MonoTheme,
    PANEL_HEADER_H, PANEL_PADDING, PANEL_RADIUS, TOP_BAR_H, VIEWPORT_H, VIEWPORT_W, lc,
};
pub use view::{UiHostState, view_for, view_for_state};

#[cfg(test)]
mod tests;
