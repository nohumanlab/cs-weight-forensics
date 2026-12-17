//! Single-Source-of-Truth limits and invariants for `CS-WeightForensics` (`CS-WeightForensics Spec`).
//!
//! Imports metrology scale and Privacy Firewall markers directly from `wf-metrology`
//! to prevent split-constants across Fleet crates.

pub use wf_metrology::{
    find_forbidden_path_marker, BPS_SCALE, FORBIDDEN_DIR_PREFIXES, FORBIDDEN_PATH_MARKERS,
};

/// Bounded streaming slab window (`16 MiB`, caps RSS `< 512 MiB`).
pub const SLAB_WINDOW_BYTES: usize = 16 * 1024 * 1024;

/// Total concurrent raw + decoded `f64` slab memory budget across Rayon workers (`160 MiB`).
pub const CONCURRENT_SLAB_MEMORY_BUDGET_BYTES: usize = 160 * 1024 * 1024;

/// Computes a bounded per-thread raw slab byte cap so `threads` concurrent workers stay
/// safely within [`CONCURRENT_SLAB_MEMORY_BUDGET_BYTES`] even after decoding to `f64`.
#[must_use]
pub fn bounded_per_thread_raw_slab_bytes(threads: usize, elem_bytes: usize) -> usize {
    let t = threads.clamp(1, MAX_CLI_THREADS);
    let eb = elem_bytes.max(1);
    let per_thread_budget = CONCURRENT_SLAB_MEMORY_BUDGET_BYTES / t;
    // Account for raw buffer + decoded f64 buffer (8 bytes per element).
    let raw_cap = (per_thread_budget.saturating_mul(eb)) / (eb + 8);
    let clamped = raw_cap.clamp(256 * 1024, SLAB_WINDOW_BYTES);
    (clamped / eb).max(1) * eb
}

/// Maximum duration per slab I/O operation before fail-closed abort (`ExitCode 1`).
pub const SLAB_IO_TIMEOUT_SECS: u64 = 30;

/// SafeTensors binary header length ceiling (`100 MiB` per wire spec / `upstream spectral benchmark`).
pub const MAX_SAFETENSORS_HEADER_BYTES: u64 = 100 * 1024 * 1024;

/// Auxiliary JSON file ceiling (`tokenizer.json`, `model.safetensors.index.json`, `64 MiB`).
pub const MAX_AUX_JSON_BYTES: u64 = 64 * 1024 * 1024;

/// Host resident memory ceiling target (`512 MiB`).
pub const MAX_HOST_RSS_MIB: u64 = 512;

/// Maximum bounded Rayon worker threads configurable via `--threads`.
pub const MAX_CLI_THREADS: usize = 16;

/// Maximum redacted CLI error text length (`CS-WeightForensics Spec §5.4`).
pub const MAX_ERROR_TEXT_BYTES: usize = 512;

/// `p3` probe TCP connect timeout SSOT (`1,000 ms`).
pub const PROBE_CONNECT_TIMEOUT_MS: u64 = 1_000;

/// `p3` probe HTTP request timeout SSOT (`3,000 ms`).
pub const PROBE_REQUEST_TIMEOUT_MS: u64 = 3_000;

/// `p3` GPU attestation probe end-to-end cap SSOT (`5 s`).
pub const PROBE_TIMEOUT_SECS: u64 = 5;

/// `p3` HTTP probe bounded response payload ceiling (`256 KiB`).
pub const PROBE_MAX_RESPONSE_BYTES: usize = 256 * 1024;

/// `p3` micro-probe bank prompt cap (`<= 5` forced-choice prompts).
pub const PROBE_MAX_BANK_PROMPTS: usize = 5;

/// `p3` probe circuit breaker consecutive failure threshold (aligned with `standard circuit-breaker policy`).
pub const PROBE_CIRCUIT_FAILURE_THRESHOLD: u32 = 3;

/// `p3` probe circuit breaker default cooldown (`30 s`, aligned with `standard circuit-breaker policy`).
pub const PROBE_CIRCUIT_COOLDOWN_SECS: u64 = 30;

/// `p3` MoE sibling cosine threshold identifying near-duplicate prune candidates.
pub const MOE_PRUNE_DUP_COSINE_THRESHOLD: f64 = 0.985;

/// `p3` GPU attestation deterministic matmul square matrix dimension (`32x32`).
pub const GPU_ATTEST_MATMUL_DIM: usize = 32;

/// Forbidden Python pickle / serialized weight extensions (`ExitCode 4`).
pub const FORBIDDEN_PICKLE_EXTENSIONS: &[&str] = &[".pt", ".bin", ".pkl", ".pth", ".ckpt", ".pickle", ".joblib"];

/// Threads per streaming multiprocessor in NVIDIA cuRAND/PyTorch Philox grid init.
pub const PHILOX_THREADS_PER_SM: usize = 2_048;

/// Target GPU SM geometries for Philox grid detection (`Hopper=132`, `B200/B300=148`, `GB200/GB300=152`).
pub const PHILOX_CANDIDATE_SM_COUNTS: &[usize] = &[132, 148, 152];

/// Healthy HTSR heavy-tail spectral alpha lower bound (`2.0 * 1000`).
pub const HTSR_HEALTHY_ALPHA_MIN_X1000: u32 = 2_000;

/// Healthy HTSR heavy-tail spectral alpha upper bound (`4.0 * 1000`).
pub const HTSR_HEALTHY_ALPHA_MAX_X1000: u32 = 4_000;

/// Maximum Softmax KL divergence ceiling permitted for `Tier A1` (`strict-active`, `CS-WeightForensics Spec §6.2`).
pub const MAX_STRICT_ACTIVE_KL: f64 = 1e-7;

/// Minimum Frobenius retention (in bps, out of `10_000`) enforced for `Tier B` (`bounded-nullspace`).
pub const MIN_TIER_B_FROBENIUS_BPS: u16 = 9_990;

/// Minimum `sigma1 / sigma2` spectral dominance ratio identifying a rank-1 trojan anomaly.
pub const RANK1_TROJAN_MIN_SIGMA_RATIO: f64 = 25.0;

/// Minimum fraction of tensor Frobenius energy carried by `sigma1^2` for a rank-1 trojan anomaly.
pub const RANK1_TROJAN_MIN_ENERGY_RATIO: f64 = 0.90;

/// `p4` air-gapped enterprise license file ceiling (`64 KiB`, `ExitCode 3` above limit).
pub const MAX_LICENSE_FILE_BYTES: usize = 64 * 1024;

/// `p4` maximum future-issue clock-skew tolerance for offline license verification (`300s`).
pub const LICENSE_CLOCK_SKEW_SECS: u64 = 300;

/// `p4` release bundle manifest JSON file ceiling (`256 KiB`, `ExitCode 3` above limit).
pub const MAX_BUNDLE_MANIFEST_BYTES: usize = 256 * 1024;

/// Canonical public organization name for open-core releases and documentation.
pub const PUBLIC_ORG_NAME: &str = "NoHuman Lab";

/// Canonical public bare domain name for `cs-weight-forensics`.
pub const PUBLIC_WEBSITE_DOMAIN: &str = "nohumanlab.com";

/// Canonical public website URL for `cs-weight-forensics`.
pub const PUBLIC_WEBSITE_URL: &str = "https://nohumanlab.com";

/// Canonical public contact email for research and commercial inquiries.
pub const PUBLIC_CONTACT_EMAIL: &str = "hello@nohumanlab.com";

/// Canonical security advisory reporting email.
pub const PUBLIC_SECURITY_EMAIL: &str = "security@nohumanlab.com";
