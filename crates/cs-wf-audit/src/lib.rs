#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

//! `cs-wf-audit` — Pre-ingest SafeTensors safety gate (`audit_safety`) and CUDA Philox
//! SM-grid vs CPU `ChaCha20` init forensics (`inspect_init`).

pub mod init_scan;
pub mod safety;

pub use init_scan::{inspect_init, inspect_init_shard_set, InspectInitReport, TensorInitFinding};
pub use safety::{
    audit_safety, audit_safety_shards, audit_safety_shards_with_threads, audit_safety_with_threads,
    classify_metadata_leak, HeaderLeakDetail, Rank1AnomalyDetail, RowSpikeDetail,
    SafetyAuditReport,
};
