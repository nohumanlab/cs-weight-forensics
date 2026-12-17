#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

//! `cs-wf-core` — Safe bounded-slab `.safetensors` streaming parser, `O_NOFOLLOW` I/O,
//! error redaction, Pure-Rust Philox4x32-10 & ChaCha20 RNG forensics, and `SanitizerCertV1`
//! schemas (`CS-WeightForensics Spec`).

pub mod cert_schema;
pub mod error;
pub mod fs_safe;
pub mod gpu_attest;
mod gpu_attest_policy;
mod gpu_nvidia_smi;
mod gpu_nvidia_smi_csv;
mod gpu_watchdog;
mod gpu_watchdog_stderr;
pub mod limits;
pub mod philox;
pub mod safetensors;
pub mod safetensors_decode;
pub mod shard_set;
pub mod spectral;

pub use cert_schema::{
    CertSignatureScheme, CertSignatureV1, DriftMetricsV1, DriftTier, PhiloxSmSignature,
    PostAuditV1, SanitizerCertV1, ShardDigestV1, SANITIZER_CERT_SCHEMA_V1,
};
pub use error::{redact_error_text, WfError, WfExitCode};
pub use limits::{
    BPS_SCALE, FORBIDDEN_PATH_MARKERS, FORBIDDEN_PICKLE_EXTENSIONS, LICENSE_CLOCK_SKEW_SECS,
    MAX_BUNDLE_MANIFEST_BYTES, MAX_CLI_THREADS, MAX_ERROR_TEXT_BYTES, MAX_HOST_RSS_MIB,
    MAX_LICENSE_FILE_BYTES, MAX_SAFETENSORS_HEADER_BYTES, SLAB_IO_TIMEOUT_SECS, SLAB_WINDOW_BYTES,
};
