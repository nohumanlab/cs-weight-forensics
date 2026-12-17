use thiserror::Error;

/// Canonical error type for Hybrid Ed25519 + ML-DSA-65 provenance checks.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum PqcProtoError {
    #[error("invalid base64 encoding for {field}: {detail}")]
    InvalidBase64 { field: &'static str, detail: String },

    #[error("invalid {kind} length: expected {expected} bytes, got {actual}")]
    InvalidLength {
        kind: &'static str,
        expected: usize,
        actual: usize,
    },

    #[error("malformed Ed25519 verifying key: {0}")]
    InvalidEd25519Key(String),

    #[error("malformed ML-DSA-65 verifying key")]
    InvalidMlDsaKey,

    #[error("Ed25519 signature verification failed")]
    Ed25519SignatureInvalid,

    #[error("ML-DSA-65 FIPS 204 signature verification failed")]
    MlDsaSignatureInvalid,

    #[error("ML-DSA-65 signing failed: {0}")]
    MlDsaSigningFailed(&'static str),

    #[error("incomplete PQC signature metadata: pqc_scheme, pqc_pubkey_fp, and pqc_signature_b64 must all be present or all absent")]
    IncompletePqcMetadata,

    #[error("unsupported PQC signature scheme '{0}' (expected 'ml-dsa-65-fips204')")]
    UnsupportedPqcScheme(String),

    #[error("PQC public key fingerprint mismatch: expected {expected}, got {actual}")]
    PqcPubkeyFingerprintMismatch { expected: String, actual: String },

    #[error("hybrid PQC signature required by policy, but manifest contains Ed25519 only")]
    PqcRequiredButMissing,

    #[error("manifest carries PQC signature metadata, but no trusted ML-DSA-65 verifying key was configured")]
    PqcPubkeyNotConfigured,

    #[error("OS CSPRNG entropy source failed: {0}")]
    RngFailed(String),
}
