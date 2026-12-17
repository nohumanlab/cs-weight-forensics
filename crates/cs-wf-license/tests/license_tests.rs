use std::error::Error;
use std::fs;
use std::os::unix::fs::symlink;

use tempfile::TempDir;

use cs_wf_cert::{
    load_verifying_key_config, sign_canonical_bytes, SigningKeyMaterial, PqcVerifyPolicy,
};
use cs_wf_core::cert_schema::{CertSignatureScheme, CertSignatureV1};
use cs_wf_core::error::WfExitCode;
use cs_wf_core::limits::{LICENSE_CLOCK_SKEW_SECS, MAX_LICENSE_FILE_BYTES};
use cs_wf_license::{
    canonical_entitlements_for_tier, canonical_license_payload, inspect_license_file,
    issue_license, required_tier_for_command, verify_license_at, verify_license_bytes_at,
    write_license_atomic, LicenseDraft, LicenseTier, LicenseV1, LICENSE_SCHEMA_V1,
};

fn sign_unchecked_for_policy_tests(
    mut license: LicenseV1,
    key: &SigningKeyMaterial,
) -> Result<LicenseV1, Box<dyn Error>> {
    license.signature.scheme = key.scheme();
    let canonical = canonical_license_payload(&license)?;
    license.signature = sign_canonical_bytes(&canonical, key)?;
    Ok(license)
}

#[test]
fn license_hybrid_pqc_issuance_tier_hierarchy_and_skew_pass() -> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;
    let issuer_key_path = tmp.path().join("issuer.key");
    let info = cs_wf_cert::generate_and_save_keypair(
        &issuer_key_path,
        None,
        CertSignatureScheme::HybridEd25519MlDsa65,
    )?;
    let sk = cs_wf_cert::load_signing_key(&issuer_key_path)?;
    let vk = load_verifying_key_config(&info.verifying_key_path)?;

    let ent_lic = issue_license(
        LicenseDraft {
            license_id: "ENT-2026-001".into(),
            customer_org: "Acme AI Labs Pte Ltd".into(),
            tier: LicenseTier::WeightSealEnterprise,
            issued_at_unix: 1_700_000_000,
            expires_at_unix: 1_700_086_400,
            max_seats: 8,
            air_gapped_only: true,
        },
        &sk,
    )?;
    let ent_path = tmp.path().join("enterprise.license.json");
    write_license_atomic(&ent_path, &ent_lic)?;

    // Valid at issuance and within 300s clock skew tolerance.
    let rep = verify_license_at(
        &ent_path,
        &vk,
        LicenseTier::WeightSealEnterprise,
        PqcVerifyPolicy::RequireHybridPqc,
        1_700_000_000 - LICENSE_CLOCK_SKEW_SECS,
    )?;
    assert!(rep.verified);
    assert_eq!(rep.tier, LicenseTier::WeightSealEnterprise);
    assert_eq!(rep.signature_kind, "ed25519+ml-dsa-65");
    assert!(rep.ml_dsa_65_fp_16.is_some());
    assert!(rep.entitlements.iter().any(|e| e.as_ref() == "sanitize"));
    assert!(!rep.entitlements.iter().any(|e| e.as_ref() == "gpu-attest"));

    // Insufficient tier for SovereignPack command -> ExitCode 4.
    let err_tier = verify_license_at(
        &ent_path,
        &vk,
        LicenseTier::SovereignPack,
        PqcVerifyPolicy::RequireHybridPqc,
        1_700_000_100,
    );
    assert_eq!(
        err_tier.err().map(|e| e.exit_code()),
        Some(WfExitCode::PolicyGateBlocked)
    );

    // SovereignPack covers all subcommands.
    let sov_lic = issue_license(
        LicenseDraft {
            license_id: "SOV-2026-001".into(),
            customer_org: "Sovereign Bank Bangkok".into(),
            tier: LicenseTier::SovereignPack,
            issued_at_unix: 1_700_000_000,
            expires_at_unix: 1_800_000_000,
            max_seats: 64,
            air_gapped_only: true,
        },
        &sk,
    )?;
    let sov_path = tmp.path().join("sovereign.license.json");
    write_license_atomic(&sov_path, &sov_lic)?;

    let rep_sov = verify_license_at(
        &sov_path,
        &vk,
        LicenseTier::SovereignPack,
        PqcVerifyPolicy::RequireHybridPqc,
        1_700_000_100,
    )?;
    assert_eq!(rep_sov.tier, LicenseTier::SovereignPack);
    assert!(rep_sov.entitlements.iter().any(|e| e.as_ref() == "gpu-attest"));
    assert!(rep_sov.entitlements.iter().any(|e| e.as_ref() == "probe-api"));

    let insp = inspect_license_file(
        &sov_path,
        Some(&info.verifying_key_path),
        PqcVerifyPolicy::RequireHybridPqc,
        1_700_000_100,
    )?;
    assert!(insp.verified);
    assert_eq!(
        required_tier_for_command("gpu-attest"),
        Some(LicenseTier::SovereignPack)
    );
    assert_eq!(
        required_tier_for_command("sanitize"),
        Some(LicenseTier::WeightSealEnterprise)
    );
    assert_eq!(
        required_tier_for_command("audit-safety"),
        Some(LicenseTier::Community)
    );
    Ok(())
}

#[test]
fn license_fail_closed_policy_tamper_pqc_and_nofollow_matrix() -> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;
    let k1 = tmp.path().join("k1.key");
    let k2 = tmp.path().join("k2.key");
    let info1 = cs_wf_cert::generate_and_save_keypair(
        &k1,
        None,
        CertSignatureScheme::HybridEd25519MlDsa65,
    )?;
    let _info2 = cs_wf_cert::generate_and_save_keypair(
        &k2,
        None,
        CertSignatureScheme::HybridEd25519MlDsa65,
    )?;
    let k_ed = tmp.path().join("ed.key");
    let info_ed =
        cs_wf_cert::generate_and_save_keypair(&k_ed, None, CertSignatureScheme::Ed25519)?;

    let sk1 = cs_wf_cert::load_signing_key(&k1)?;
    let sk2 = cs_wf_cert::load_signing_key(&k2)?;
    let sk_ed = cs_wf_cert::load_signing_key(&k_ed)?;
    let vk1 = load_verifying_key_config(&info1.verifying_key_path)?;
    let vk_ed = load_verifying_key_config(&info_ed.verifying_key_path)?;

    let valid = issue_license(
        LicenseDraft {
            license_id: "LIC-FAIL-TEST".into(),
            customer_org: "Test Corp".into(),
            tier: LicenseTier::SovereignPack,
            issued_at_unix: 1_700_000_000,
            expires_at_unix: 1_700_010_000,
            max_seats: 2,
            air_gapped_only: true,
        },
        &sk1,
    )?;
    let lic_path = tmp.path().join("valid.license.json");
    write_license_atomic(&lic_path, &valid)?;

    // 1. Symlink / missing / oversized / privacy -> ExitCode 3.
    let sym = tmp.path().join("sym.license.json");
    symlink(&lic_path, &sym)?;
    assert_eq!(
        verify_license_at(
            &sym,
            &vk1,
            LicenseTier::Community,
            PqcVerifyPolicy::RequireHybridPqc,
            1_700_000_500
        )
        .err()
        .map(|e| e.exit_code()),
        Some(WfExitCode::ConfigOrONofollowRefused)
    );
    assert_eq!(
        verify_license_at(
            &tmp.path().join("missing.license.json"),
            &vk1,
            LicenseTier::Community,
            PqcVerifyPolicy::RequireHybridPqc,
            1_700_000_500
        )
        .err()
        .map(|e| e.exit_code()),
        Some(WfExitCode::ConfigOrONofollowRefused)
    );
    let huge = tmp.path().join("huge.license.json");
    fs::write(&huge, vec![b' '; MAX_LICENSE_FILE_BYTES + 1])?;
    assert_eq!(
        verify_license_at(
            &huge,
            &vk1,
            LicenseTier::Community,
            PqcVerifyPolicy::RequireHybridPqc,
            1_700_000_500
        )
        .err()
        .map(|e| e.exit_code()),
        Some(WfExitCode::ConfigOrONofollowRefused)
    );

    // 2. Expired and not-yet-valid -> ExitCode 4.
    assert_eq!(
        verify_license_at(
            &lic_path,
            &vk1,
            LicenseTier::SovereignPack,
            PqcVerifyPolicy::RequireHybridPqc,
            1_700_010_000
        )
        .err()
        .map(|e| e.exit_code()),
        Some(WfExitCode::PolicyGateBlocked)
    );
    assert_eq!(
        verify_license_at(
            &lic_path,
            &vk1,
            LicenseTier::SovereignPack,
            PqcVerifyPolicy::RequireHybridPqc,
            1_700_000_000 - LICENSE_CLOCK_SKEW_SECS - 1
        )
        .err()
        .map(|e| e.exit_code()),
        Some(WfExitCode::PolicyGateBlocked)
    );

    // 3. Authentically signed policy violations (policy_flag=true, expires<=issued, air_gapped=false, max_seats=0) -> ExitCode 4.
    let base_bad = LicenseV1 {
        schema: LICENSE_SCHEMA_V1.into(),
        license_version: 1,
        auto_deploy: true,
        license_id: "BAD-AUTO".into(),
        customer_org: "Bad Org".into(),
        tier: LicenseTier::WeightSealEnterprise,
        issued_at_unix: 1_700_000_000,
        expires_at_unix: 1_700_010_000,
        max_seats: 1,
        air_gapped_only: true,
        entitlements: canonical_entitlements_for_tier(LicenseTier::WeightSealEnterprise),
        signature: CertSignatureV1 {
            scheme: CertSignatureScheme::HybridEd25519MlDsa65,
            ed25519_vk_b64: "".into(),
            ed25519_sig_b64: "".into(),
            ml_dsa_65_sig_b64: None,
        },
    };
    let signed_auto = sign_unchecked_for_policy_tests(base_bad.clone(), &sk1)?;
    let raw_auto = serde_json::to_vec(&signed_auto)?;
    assert_eq!(
        verify_license_bytes_at(
            &raw_auto,
            &vk1,
            LicenseTier::WeightSealEnterprise,
            PqcVerifyPolicy::RequireHybridPqc,
            1_700_000_100
        )
        .err()
        .map(|e| e.exit_code()),
        Some(WfExitCode::PolicyGateBlocked)
    );

    let mut bad_window = base_bad.clone();
    bad_window.auto_deploy = false;
    bad_window.expires_at_unix = bad_window.issued_at_unix;
    let signed_win = sign_unchecked_for_policy_tests(bad_window, &sk1)?;
    assert_eq!(
        verify_license_bytes_at(
            &serde_json::to_vec(&signed_win)?,
            &vk1,
            LicenseTier::WeightSealEnterprise,
            PqcVerifyPolicy::RequireHybridPqc,
            1_700_000_100
        )
        .err()
        .map(|e| e.exit_code()),
        Some(WfExitCode::PolicyGateBlocked)
    );

    let mut bad_air = base_bad;
    bad_air.auto_deploy = false;
    bad_air.air_gapped_only = false;
    let signed_air = sign_unchecked_for_policy_tests(bad_air, &sk1)?;
    assert_eq!(
        verify_license_bytes_at(
            &serde_json::to_vec(&signed_air)?,
            &vk1,
            LicenseTier::WeightSealEnterprise,
            PqcVerifyPolicy::RequireHybridPqc,
            1_700_000_100
        )
        .err()
        .map(|e| e.exit_code()),
        Some(WfExitCode::PolicyGateBlocked)
    );

    // 4. Tamper, unknown field, wrong VK, and missing PQC -> ExitCode 5.
    let raw_valid = fs::read(&lic_path)?;
    let mut val: serde_json::Value = serde_json::from_slice(&raw_valid)?;
    val["rogue_field"] = serde_json::json!(123);
    assert_eq!(
        verify_license_bytes_at(
            &serde_json::to_vec(&val)?,
            &vk1,
            LicenseTier::Community,
            PqcVerifyPolicy::RequireHybridPqc,
            1_700_000_500
        )
        .err()
        .map(|e| e.exit_code()),
        Some(WfExitCode::CertOrMerkleTamper)
    );

    let mut tampered = valid.clone();
    tampered.max_seats = 999;
    assert_eq!(
        verify_license_bytes_at(
            &serde_json::to_vec(&tampered)?,
            &vk1,
            LicenseTier::Community,
            PqcVerifyPolicy::RequireHybridPqc,
            1_700_000_500
        )
        .err()
        .map(|e| e.exit_code()),
        Some(WfExitCode::CertOrMerkleTamper)
    );

    let wrong_vk = sk2.verifying_bundle();
    assert_eq!(
        verify_license_at(
            &lic_path,
            &wrong_vk,
            LicenseTier::Community,
            PqcVerifyPolicy::RequireHybridPqc,
            1_700_000_500
        )
        .err()
        .map(|e| e.exit_code()),
        Some(WfExitCode::CertOrMerkleTamper)
    );

    // Ed25519-only license rejected under RequireHybridPqc -> ExitCode 5.
    let ed_lic = issue_license(
        LicenseDraft {
            license_id: "ED-ONLY".into(),
            customer_org: "Ed Org".into(),
            tier: LicenseTier::SovereignPack,
            issued_at_unix: 1_700_000_000,
            expires_at_unix: 1_700_010_000,
            max_seats: 1,
            air_gapped_only: true,
        },
        &sk_ed,
    )?;
    assert_eq!(
        verify_license_bytes_at(
            &serde_json::to_vec(&ed_lic)?,
            &vk_ed,
            LicenseTier::SovereignPack,
            PqcVerifyPolicy::RequireHybridPqc,
            1_700_000_500
        )
        .err()
        .map(|e| e.exit_code()),
        Some(WfExitCode::CertOrMerkleTamper)
    );

    Ok(())
}
