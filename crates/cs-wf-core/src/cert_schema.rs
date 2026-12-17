//! Canonical `SanitizerCertV1` schemas matching `CS-WeightForensics Spec §6` byte-for-byte for Phase `p2`.

use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

/// Canonical schema tag for `SanitizerCertV1`.
pub const SANITIZER_CERT_SCHEMA_V1: &str = "cswrld.weight_sanitizer_cert.v1";

/// Honest three-tier drift guarantee (`CS-WeightForensics Spec §2 / §6`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DriftTier {
    StrictZeroUlpZeroKl,
    ExactActivePreSoftmaxZeroUlp,
    BoundedKlVerified,
}

/// Philox SM grid detection verdict.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PhiloxSmSignature {
    NotDetected,
    CandidateDetected,
    ConfirmedGrid,
}

/// Signature algorithm scheme (`wf-pqc` compatible).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CertSignatureScheme {
    #[serde(rename = "ed25519")]
    Ed25519,
    #[serde(rename = "ed25519+ml-dsa-65")]
    HybridEd25519MlDsa65,
}

/// Per-shard pre/post SHA-256 digest record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShardDigestV1 {
    pub filename: Box<str>,
    pub pre_sha256: Box<str>,
    pub post_sha256: Box<str>,
    pub bytes: u64,
}

/// Active logit & KL divergence verification telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DriftMetricsV1 {
    pub max_active_logit_diff: f64,
    pub softmax_kl_div: f64,
    pub top1_agreement_bps: u16,
    pub frobenius_retention_bps: u16,
}

/// Independent post-sanitization safety & Philox audit summary.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PostAuditV1 {
    pub philox_sm_signature: PhiloxSmSignature,
    pub max_sm_z_score: f64,
    pub header_leaks: u32,
    pub unsafe_pickle_files: u32,
    pub nan_inf_count: u32,
}

/// Cryptographic signature block.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CertSignatureV1 {
    pub scheme: CertSignatureScheme,
    pub ed25519_vk_b64: Box<str>,
    pub ed25519_sig_b64: Box<str>,
    pub ml_dsa_65_sig_b64: Option<Box<str>>,
}

/// Signed Clean-Room Weight Sanitizer proof certificate (`CS-WeightForensics Spec §6`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SanitizerCertV1 {
    pub schema: Box<str>,
    pub cert_version: u16,
    pub auto_deploy: bool,
    pub drift_tier: DriftTier,
    pub issued_at_utc: Box<str>,
    pub pre_sanitize_merkle_root: Box<str>,
    pub post_sanitize_merkle_root: Box<str>,
    pub shards: Box<[ShardDigestV1]>,
    pub sanitized_vocab_count: u64,
    pub active_params_unchanged_bps: u16,
    pub drift_metrics: DriftMetricsV1,
    pub post_audit: PostAuditV1,
    pub signature: CertSignatureV1,
}

/// Formats a Unix epoch timestamp (seconds) as UTC ISO-8601 `YYYY-MM-DDTHH:MM:SSZ`
/// using pure `std` integer civil-calendar arithmetic (zero external date crates).
#[must_use]
pub fn format_utc_iso8601(unix_secs: u64) -> Box<str> {
    let days = (unix_secs / 86_400) as i64;
    let secs_of_day = unix_secs % 86_400;
    let hour = secs_of_day / 3_600;
    let minute = (secs_of_day % 3_600) / 60;
    let second = secs_of_day % 60;

    // Howard Hinnant's civil_from_days algorithm (exact proleptic Gregorian).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if month <= 2 { 1 } else { 0 };

    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z").into_boxed_str()
}

/// Returns current wall-clock UTC time formatted as `YYYY-MM-DDTHH:MM:SSZ`.
#[must_use]
pub fn current_utc_iso8601() -> Box<str> {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    format_utc_iso8601(secs)
}
