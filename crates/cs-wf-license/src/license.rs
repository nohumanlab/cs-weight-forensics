//! Air-gapped `LicenseV1` schema, canonical signing, and fail-closed verification.

use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use wf_pqc::provenance::{ed25519_pubkey_fingerprint_16, PqcVerifyPolicy, VerifiedSignatureKind};
use cs_wf_cert::{
    load_verifying_key_config, sign_canonical_bytes, verify_canonical_bytes, SigningKeyMaterial,
    VerifyingKeyBundle,
};
use cs_wf_core::cert_schema::{format_utc_iso8601, CertSignatureScheme, CertSignatureV1};
use cs_wf_core::error::WfError;
use cs_wf_core::fs_safe::{read_config_bytes_nofollow, write_bytes_atomic_nofollow};
use cs_wf_core::limits::{LICENSE_CLOCK_SKEW_SECS, MAX_LICENSE_FILE_BYTES};

/// Canonical schema tag for `LicenseV1`.
pub const LICENSE_SCHEMA_V1: &str = "cswrld.weight_forensics_license.v1";

/// Domain separation prefix for `LicenseV1` cryptographic signatures (`CS-WeightForensics Spec` Phase `p4`).
pub const LICENSE_SIGN_DOMAIN_V1: &[u8] = b"CSWRLD-WEIGHT-FORENSICS-LICENSE-V1\n";

/// Commercial & Open-Core license tiers ordered strictly by capability precedence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LicenseTier {
    Community,
    WeightSealEnterprise,
    SovereignPack,
}

impl LicenseTier {
    /// Canonical `snake_case` tier identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Community => "community",
            Self::WeightSealEnterprise => "weight_seal_enterprise",
            Self::SovereignPack => "sovereign_pack",
        }
    }

    /// Parses a CLI `--tier` flag value (`community`, `weight_seal_enterprise`, `sovereign_pack`).
    pub fn from_cli_str(raw: &str) -> Result<Self, WfError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "community" => Ok(Self::Community),
            "weight_seal_enterprise" | "weight-seal-enterprise" | "enterprise" => {
                Ok(Self::WeightSealEnterprise)
            }
            "sovereign_pack" | "sovereign-pack" | "sovereign" => Ok(Self::SovereignPack),
            other => Err(WfError::InvalidArgs(
                format!(
                    "invalid --tier '{other}' (expected community, weight_seal_enterprise, or sovereign_pack)"
                )
                .into_boxed_str(),
            )),
        }
    }

    /// Returns `true` for commercial editions requiring offline `air_gapped_only = true`.
    #[must_use]
    pub const fn requires_air_gapped_only(self) -> bool {
        !matches!(self, Self::Community)
    }
}

/// Returns the sorted, deduplicated capability list unlocked by `tier`.
#[must_use]
pub fn canonical_entitlements_for_tier(tier: LicenseTier) -> Box<[Box<str>]> {
    let list: &[&str] = match tier {
        LicenseTier::Community => &[
            "audit-safety",
            "ct-scan",
            "inspect-init",
            "license-inspect",
            "license-verify",
            "lineage-diff",
            "script-xray",
            "thai-xray",
            "verify-cert",
        ],
        LicenseTier::WeightSealEnterprise => &[
            "audit-safety",
            "ct-scan",
            "inspect-init",
            "keygen",
            "license-inspect",
            "license-verify",
            "lineage-diff",
            "moe-audit",
            "rsi-watch",
            "sanitize",
            "script-xray",
            "thai-xray",
            "verify-cert",
        ],
        LicenseTier::SovereignPack => &[
            "audit-safety",
            "ct-scan",
            "gpu-attest",
            "inspect-init",
            "keygen",
            "license-inspect",
            "license-verify",
            "lineage-diff",
            "moe-audit",
            "probe-api",
            "rsi-watch",
            "sanitize",
            "script-xray",
            "thai-xray",
            "verify-cert",
        ],
    };
    list.iter().map(|s| Box::from(*s)).collect()
}

/// Maps a CLI subcommand name to the minimum [`LicenseTier`] required in commercial builds.
#[must_use]
pub fn required_tier_for_command(cmd: &str) -> Option<LicenseTier> {
    match cmd {
        "inspect-init" | "audit-safety" | "ct-scan" | "thai-xray" | "script-xray"
        | "lineage-diff" | "verify-cert" | "license-inspect" | "license-verify" => {
            Some(LicenseTier::Community)
        }
        "sanitize" | "keygen" | "moe-audit" | "rsi-watch" => {
            Some(LicenseTier::WeightSealEnterprise)
        }
        "probe-api" | "gpu-attest" => Some(LicenseTier::SovereignPack),
        _ => None,
    }
}

/// Air-gapped offline enterprise license document (`cswrld.weight_forensics_license.v1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LicenseV1 {
    pub schema: Box<str>,
    pub license_version: u16,
    pub auto_deploy: bool,
    pub license_id: Box<str>,
    pub customer_org: Box<str>,
    pub tier: LicenseTier,
    pub issued_at_unix: u64,
    pub expires_at_unix: u64,
    pub max_seats: u32,
    pub air_gapped_only: bool,
    pub entitlements: Box<[Box<str>]>,
    pub signature: CertSignatureV1,
}

/// Unsigned input parameters used to mint a [`LicenseV1`].
#[derive(Debug, Clone)]
pub struct LicenseDraft {
    pub license_id: Box<str>,
    pub customer_org: Box<str>,
    pub tier: LicenseTier,
    pub issued_at_unix: u64,
    pub expires_at_unix: u64,
    pub max_seats: u32,
    pub air_gapped_only: bool,
}

/// Verified offline license summary returned by [`verify_license_at`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct VerifiedLicenseReport {
    pub verified: bool,
    pub schema: Box<str>,
    pub license_id: Box<str>,
    pub customer_org: Box<str>,
    pub tier: LicenseTier,
    pub issued_at_unix: u64,
    pub issued_at_utc: Box<str>,
    pub expires_at_unix: u64,
    pub expires_at_utc: Box<str>,
    pub max_seats: u32,
    pub air_gapped_only: bool,
    pub signature_scheme: CertSignatureScheme,
    pub signature_kind: &'static str,
    pub ed25519_fp_16: Box<str>,
    pub ml_dsa_65_fp_16: Option<Box<str>>,
    pub entitlements: Box<[Box<str>]>,
}

/// Read-only inspection report emitted by [`inspect_license_file`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct LicenseInspectReport {
    pub compiled_edition: &'static str,
    pub cli_version: &'static str,
    pub compiled_subcommands: &'static [&'static str],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub license_file: Option<LicenseInspectEntry>,
}

/// Parsed fields for an inspected license file (either verified or unverified summary).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct LicenseInspectEntry {
    pub verified: bool,
    pub schema: Box<str>,
    pub license_version: u16,
    pub auto_deploy: bool,
    pub license_id: Box<str>,
    pub customer_org: Box<str>,
    pub tier: LicenseTier,
    pub issued_at_unix: u64,
    pub issued_at_utc: Box<str>,
    pub expires_at_unix: u64,
    pub expires_at_utc: Box<str>,
    pub max_seats: u32,
    pub air_gapped_only: bool,
    pub signature_scheme: CertSignatureScheme,
    pub ed25519_fp_16: Option<Box<str>>,
    pub ml_dsa_65_fp_16: Option<Box<str>>,
    pub entitlements: Box<[Box<str>]>,
}

#[derive(Serialize)]
struct CanonicalLicenseUnsigned<'a> {
    schema: &'a str,
    license_version: u16,
    auto_deploy: bool,
    license_id: &'a str,
    customer_org: &'a str,
    tier: LicenseTier,
    issued_at_unix: u64,
    expires_at_unix: u64,
    max_seats: u32,
    air_gapped_only: bool,
    entitlements: &'a [Box<str>],
    signature_scheme: CertSignatureScheme,
}

/// Returns current wall-clock Unix epoch seconds.
#[must_use]
pub fn current_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn validate_license_id(id: &str) -> Result<(), WfError> {
    if id.is_empty()
        || id.len() > 64
        || !id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(WfError::CertTamper(
            "license_id must be 1..=64 ASCII [A-Za-z0-9_-] characters".into(),
        ));
    }
    Ok(())
}

fn validate_customer_org(org: &str) -> Result<(), WfError> {
    let char_count = org.chars().count();
    if char_count == 0
        || char_count > 128
        || org.trim().is_empty()
        || org.chars().any(char::is_control)
    {
        return Err(WfError::CertTamper(
            "customer_org must be 1..=128 printable UTF-8 characters with zero control chars"
                .into(),
        ));
    }
    Ok(())
}

/// Builds the domain-separated canonical byte payload bound into `LicenseV1.signature`.
pub fn canonical_license_payload(license: &LicenseV1) -> Result<Vec<u8>, WfError> {
    let unsigned = CanonicalLicenseUnsigned {
        schema: &license.schema,
        license_version: license.license_version,
        auto_deploy: license.auto_deploy,
        license_id: &license.license_id,
        customer_org: &license.customer_org,
        tier: license.tier,
        issued_at_unix: license.issued_at_unix,
        expires_at_unix: license.expires_at_unix,
        max_seats: license.max_seats,
        air_gapped_only: license.air_gapped_only,
        entitlements: &license.entitlements,
        signature_scheme: license.signature.scheme,
    };
    let json = serde_json::to_vec(&unsigned).map_err(|e| {
        WfError::CertTamper(format!("failed serializing canonical license payload: {e}").into_boxed_str())
    })?;
    let mut out = Vec::with_capacity(LICENSE_SIGN_DOMAIN_V1.len() + json.len());
    out.extend_from_slice(LICENSE_SIGN_DOMAIN_V1);
    out.extend_from_slice(&json);
    Ok(out)
}

fn validate_license_tamper_fields(license: &LicenseV1) -> Result<(), WfError> {
    if license.schema.as_ref() != LICENSE_SCHEMA_V1 {
        return Err(WfError::CertTamper(
            format!("unexpected license schema '{}'", license.schema).into_boxed_str(),
        ));
    }
    if license.license_version != 1 {
        return Err(WfError::CertTamper(
            format!(
                "unsupported license_version {} (expected 1)",
                license.license_version
            )
            .into_boxed_str(),
        ));
    }
    validate_license_id(&license.license_id)?;
    validate_customer_org(&license.customer_org)?;

    let strictly_sorted = license
        .entitlements
        .windows(2)
        .all(|w| w[0].as_ref() < w[1].as_ref());
    let expected = canonical_entitlements_for_tier(license.tier);
    if !strictly_sorted || license.entitlements.as_ref() != expected.as_ref() {
        return Err(WfError::CertTamper(
            "license entitlements do not match canonical sorted tier capabilities".into(),
        ));
    }
    Ok(())
}

fn validate_license_policy(
    license: &LicenseV1,
    required_tier: LicenseTier,
    now_unix: u64,
) -> Result<(), WfError> {
    if license.auto_deploy {
        return Err(WfError::PolicyBlocked(
            "license auto_deploy must be false (sovereign invariant violated)".into(),
        ));
    }
    if license.max_seats == 0 {
        return Err(WfError::PolicyBlocked(
            "license max_seats must be >= 1".into(),
        ));
    }
    if license.tier.requires_air_gapped_only() && !license.air_gapped_only {
        return Err(WfError::PolicyBlocked(
            "commercial license tiers require air_gapped_only=true".into(),
        ));
    }
    if license.expires_at_unix <= license.issued_at_unix {
        return Err(WfError::PolicyBlocked(
            "license expires_at_unix must be strictly greater than issued_at_unix".into(),
        ));
    }
    if now_unix >= license.expires_at_unix {
        return Err(WfError::PolicyBlocked(
            format!(
                "license '{}' expired at {}",
                license.license_id,
                format_utc_iso8601(license.expires_at_unix)
            )
            .into_boxed_str(),
        ));
    }
    if now_unix.saturating_add(LICENSE_CLOCK_SKEW_SECS) < license.issued_at_unix {
        return Err(WfError::PolicyBlocked(
            format!(
                "license '{}' is not yet valid (issued_at {} exceeds clock skew tolerance)",
                license.license_id,
                format_utc_iso8601(license.issued_at_unix)
            )
            .into_boxed_str(),
        ));
    }
    if license.tier < required_tier {
        return Err(WfError::PolicyBlocked(
            format!(
                "license tier '{}' does not cover required tier '{}'",
                license.tier.as_str(),
                required_tier.as_str()
            )
            .into_boxed_str(),
        ));
    }
    Ok(())
}

/// Mints and cryptographically signs a new [`LicenseV1`] using `key`.
pub fn issue_license(
    draft: LicenseDraft,
    key: &SigningKeyMaterial,
) -> Result<LicenseV1, WfError> {
    validate_license_id(&draft.license_id).map_err(|e| WfError::InvalidArgs(e.to_string().into()))?;
    validate_customer_org(&draft.customer_org)
        .map_err(|e| WfError::InvalidArgs(e.to_string().into()))?;
    if draft.max_seats == 0 {
        return Err(WfError::InvalidArgs(
            "license max_seats must be >= 1".into(),
        ));
    }
    if draft.expires_at_unix <= draft.issued_at_unix {
        return Err(WfError::InvalidArgs(
            "expires_at_unix must be strictly greater than issued_at_unix".into(),
        ));
    }
    if draft.tier.requires_air_gapped_only() && !draft.air_gapped_only {
        return Err(WfError::PolicyBlocked(
            "commercial tiers must set air_gapped_only=true".into(),
        ));
    }

    let mut lic = LicenseV1 {
        schema: LICENSE_SCHEMA_V1.into(),
        license_version: 1,
        auto_deploy: false,
        license_id: draft.license_id,
        customer_org: draft.customer_org,
        tier: draft.tier,
        issued_at_unix: draft.issued_at_unix,
        expires_at_unix: draft.expires_at_unix,
        max_seats: draft.max_seats,
        air_gapped_only: draft.air_gapped_only,
        entitlements: canonical_entitlements_for_tier(draft.tier),
        signature: CertSignatureV1 {
            scheme: key.scheme(),
            ed25519_vk_b64: "".into(),
            ed25519_sig_b64: "".into(),
            ml_dsa_65_sig_b64: None,
        },
    };
    let canonical = canonical_license_payload(&lic)?;
    lic.signature = sign_canonical_bytes(&canonical, key)?;
    Ok(lic)
}

/// Atomically writes a signed [`LicenseV1`] JSON file via `.part.<pid>` (`O_NOFOLLOW`, `0o644`).
pub fn write_license_atomic(path: &Path, license: &LicenseV1) -> Result<(), WfError> {
    let bytes = serde_json::to_vec_pretty(license).map_err(|e| {
        WfError::IoRuntime(format!("failed serializing license JSON: {e}").into_boxed_str())
    })?;
    write_bytes_atomic_nofollow(path, &bytes, 0o644)
}

/// Verifies raw license JSON bytes against `expected_vk`, `required_tier`, `policy`, and `now_unix`.
pub fn verify_license_bytes_at(
    raw: &[u8],
    expected_vk: &VerifyingKeyBundle,
    required_tier: LicenseTier,
    policy: PqcVerifyPolicy,
    now_unix: u64,
) -> Result<VerifiedLicenseReport, WfError> {
    let license: LicenseV1 = serde_json::from_slice(raw).map_err(|e| {
        WfError::CertTamper(format!("malformed license JSON: {e}").into_boxed_str())
    })?;
    validate_license_tamper_fields(&license)?;

    let canonical = canonical_license_payload(&license)?;
    let sig_meta =
        verify_canonical_bytes(&canonical, &license.signature, Some(expected_vk), policy)?;

    validate_license_policy(&license, required_tier, now_unix)?;

    let sig_kind_str = match sig_meta.verified_kind {
        VerifiedSignatureKind::Ed25519Only => "ed25519",
        VerifiedSignatureKind::HybridEd25519MlDsa65 => "ed25519+ml-dsa-65",
    };

    Ok(VerifiedLicenseReport {
        verified: true,
        schema: license.schema,
        license_id: license.license_id,
        customer_org: license.customer_org,
        tier: license.tier,
        issued_at_unix: license.issued_at_unix,
        issued_at_utc: format_utc_iso8601(license.issued_at_unix),
        expires_at_unix: license.expires_at_unix,
        expires_at_utc: format_utc_iso8601(license.expires_at_unix),
        max_seats: license.max_seats,
        air_gapped_only: license.air_gapped_only,
        signature_scheme: license.signature.scheme,
        signature_kind: sig_kind_str,
        ed25519_fp_16: ed25519_pubkey_fingerprint_16(&sig_meta.ed25519_vk),
        ml_dsa_65_fp_16: sig_meta.ml_dsa_65_vk.as_ref().map(|k| k.fingerprint_16()),
        entitlements: license.entitlements,
    })
}

/// Fail-closed air-gapped license verification from disk at explicit `now_unix` timestamp.
///
/// - Missing path / symlink / `O_NOFOLLOW` / `> MAX_LICENSE_FILE_BYTES` -> `ExitCode 3`
/// - Malformed JSON / unknown field / schema or signature tamper / missing PQC -> `ExitCode 5`
/// - `policy_flag != false` / invalid window / expired / future / tier shortfall -> `ExitCode 4`
pub fn verify_license_at(
    license_path: &Path,
    expected_vk: &VerifyingKeyBundle,
    required_tier: LicenseTier,
    policy: PqcVerifyPolicy,
    now_unix: u64,
) -> Result<VerifiedLicenseReport, WfError> {
    let raw = read_config_bytes_nofollow(license_path, MAX_LICENSE_FILE_BYTES)?;
    verify_license_bytes_at(&raw, expected_vk, required_tier, policy, now_unix)
}

/// Fail-closed air-gapped license verification against current wall-clock time.
pub fn verify_license(
    license_path: &Path,
    expected_vk: &VerifyingKeyBundle,
    required_tier: LicenseTier,
    policy: PqcVerifyPolicy,
) -> Result<VerifiedLicenseReport, WfError> {
    verify_license_at(
        license_path,
        expected_vk,
        required_tier,
        policy,
        current_unix_secs(),
    )
}

/// Reads and inspects a license file read-only (`O_NOFOLLOW`, `<= 64 KiB`), optionally
/// authenticating it when `expected_vk_path` is provided.
pub fn inspect_license_file(
    license_path: &Path,
    expected_vk_path: Option<&Path>,
    policy: PqcVerifyPolicy,
    now_unix: u64,
) -> Result<LicenseInspectEntry, WfError> {
    let raw = read_config_bytes_nofollow(license_path, MAX_LICENSE_FILE_BYTES)?;
    let license: LicenseV1 = serde_json::from_slice(&raw).map_err(|e| {
        WfError::CertTamper(format!("malformed license JSON: {e}").into_boxed_str())
    })?;
    validate_license_tamper_fields(&license)?;

    let (verified, ed_fp, pq_fp) = if let Some(vk_path) = expected_vk_path {
        let vk = load_verifying_key_config(vk_path)?;
        let rep = verify_license_bytes_at(&raw, &vk, LicenseTier::Community, policy, now_unix)?;
        (true, Some(rep.ed25519_fp_16), rep.ml_dsa_65_fp_16)
    } else {
        (false, None, None)
    };

    Ok(LicenseInspectEntry {
        verified,
        schema: license.schema,
        license_version: license.license_version,
        auto_deploy: license.auto_deploy,
        license_id: license.license_id,
        customer_org: license.customer_org,
        tier: license.tier,
        issued_at_unix: license.issued_at_unix,
        issued_at_utc: format_utc_iso8601(license.issued_at_unix),
        expires_at_unix: license.expires_at_unix,
        expires_at_utc: format_utc_iso8601(license.expires_at_unix),
        max_seats: license.max_seats,
        air_gapped_only: license.air_gapped_only,
        signature_scheme: license.signature.scheme,
        ed25519_fp_16: ed_fp,
        ml_dsa_65_fp_16: pq_fp,
        entitlements: license.entitlements,
    })
}
