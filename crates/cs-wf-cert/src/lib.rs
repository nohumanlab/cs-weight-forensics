#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

//! `cs-wf-cert` — Air-gapped Merkle shard proof engine and Hybrid `Ed25519 + ML-DSA-65`
//! (`FIPS 204` via `wf-pqc`) certificate generation & fail-closed verification (`CS-WeightForensics Spec`).

pub mod cert;
pub mod keys;
pub mod merkle;

pub use cert::{
    canonical_cert_payload, sign_canonical_bytes, sign_certificate, verify_canonical_bytes,
    verify_certificate, verify_certificate_with_policy, SanitizerCertDraft, VerifiedCertReport,
    VerifiedSignatureMeta, CERT_SIGN_DOMAIN_V1,
};
pub use wf_pqc::provenance::{PqcVerifyPolicy, VerifiedSignatureKind};
pub use keys::{
    generate_and_save_keypair, load_signing_key, load_verifying_key, load_verifying_key_config,
    parse_verifying_key_bytes, GeneratedKeyInfo, SigningKeyMaterial, VerifyingKeyBundle,
};
pub use merkle::{
    compute_checkpoint_digests, compute_merkle_root_hex, decode_hex_32, stream_file_sha256,
    StreamedShardDigest,
};
