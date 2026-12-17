#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

//! `cs-wf-ctscan` — Disk-only Weight CT-Scan (`ct_scan`), Thai `U+0E00..=U+0E7F`
//! Dead-Token X-Ray (`thai_xray`), cross-script `\p{M}` reachability (`script_xray`),
//! and checkpoint lineage diff (`lineage_diff`).

pub mod ct_scan;
pub mod lineage_diff;
mod pretok_regex;
pub mod rsi_watch;
pub mod script_registry;
pub mod script_xray;
pub mod thai_xray;
mod tokenizer_codec;
pub mod tokenizer_reachability;
pub mod tokenizer_report;
mod unicode_nfc;
mod unicode_nfc_tables;
mod unicode_tables;

pub use ct_scan::{run_ct_scan, CtScanReport, LayerCtScan, SpectralHealth};
pub use lineage_diff::{run_lineage_diff, LineageDiffReport, LineageVerdict, TensorDiffEntry};
pub use rsi_watch::{
    run_rsi_watch, LayerRsiDrift, RsiEarlyWarningVerdict, RsiWatchOptions, RsiWatchReport,
};
pub use script_registry::{ScriptCategory, ScriptId, SCRIPT_BENCHMARK_CORPUS};
pub use script_xray::{
    run_script_xray, ScriptFertilityRow, ScriptReachabilityRow, ScriptXrayReport,
};
pub use thai_xray::{run_thai_xray, run_thai_xray_with_traces, ThaiTokenSample, ThaiXrayReport};
pub use tokenizer_reachability::run_thai_reachability;
pub use tokenizer_report::{
    EmittedTokenRef, ReachabilityConfusionMatrix, ThaiReachabilityExample, ThaiReachabilitySummary,
    ThaiTextTrace, ThaiTokenizerOnlyReport, TokenReachabilityStatus,
};
