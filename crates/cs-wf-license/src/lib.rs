#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

//! `cs-wf-license` — Air-gapped offline enterprise license issuance, inspection,
//! and fail-closed Hybrid `Ed25519 + ML-DSA-65` verification (`CS-WeightForensics Spec` Phase `p4`).

pub mod license;

pub use license::{
    canonical_entitlements_for_tier, canonical_license_payload, current_unix_secs,
    inspect_license_file, issue_license, required_tier_for_command, verify_license,
    verify_license_at, verify_license_bytes_at, write_license_atomic, LicenseDraft,
    LicenseInspectReport, LicenseTier, LicenseV1, VerifiedLicenseReport, LICENSE_SCHEMA_V1,
    LICENSE_SIGN_DOMAIN_V1,
};
