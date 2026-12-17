use std::collections::BTreeMap;
use std::error::Error;
use std::fs;
use std::os::unix::fs::{symlink, PermissionsExt};

use tempfile::TempDir;

use cs_wf_cert::{
    canonical_cert_payload, compute_checkpoint_digests, generate_and_save_keypair,
    load_signing_key, load_verifying_key, sign_certificate, verify_certificate,
    verify_certificate_with_policy, PqcVerifyPolicy, SanitizerCertDraft, SigningKeyMaterial,
};
use cs_wf_core::cert_schema::{
    format_utc_iso8601, CertSignatureScheme, DriftMetricsV1, DriftTier, PhiloxSmSignature,
    PostAuditV1, SanitizerCertV1, ShardDigestV1,
};
use cs_wf_core::error::WfExitCode;
use cs_wf_core::safetensors::{write_safetensors_fixture, ModelShardSet};
use cs_wf_core::safetensors_decode::Dtype;

#[test]
fn utc_iso8601_formats_known_epochs_and_leap_day() {
    assert_eq!(format_utc_iso8601(0).as_ref(), "1970-01-01T00:00:00Z");
    assert_eq!(
        format_utc_iso8601(1_700_000_000).as_ref(),
        "2023-11-14T22:13:20Z"
    );
    assert_eq!(
        format_utc_iso8601(1_709_164_800).as_ref(),
        "2024-02-29T00:00:00Z"
    );
}

#[test]
fn keygen_permissions_redaction_and_hybrid_cert_tamper_suite() -> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;

    // Colliding priv_out == pub_out must be rejected fail-closed (ExitCode 2).
    let collide_k = tmp.path().join("same_key_and_pub.key");
    let err_same = generate_and_save_keypair(&collide_k, Some(&tmp.path().join("./same_key_and_pub.key")), CertSignatureScheme::Ed25519);
    assert_eq!(err_same.err().map(|e| e.exit_code()), Some(WfExitCode::CliInvalidArgs));

    let priv_path = tmp.path().join("enterprise.key");
    let info = generate_and_save_keypair(&priv_path, None, CertSignatureScheme::HybridEd25519MlDsa65)?;
    let mode = fs::metadata(&priv_path)?.permissions().mode() & 0o777;
    assert_eq!(mode, 0o600, "private key must have strict 0600 mode");

    let sk = load_signing_key(&priv_path)?;
    let dbg_str = format!("{sk:?}");
    assert!(dbg_str.contains("[REDACTED]"));
    let vk = load_verifying_key(&info.verifying_key_path)?;

    // Attempting to load private key as verifying key must fail closed.
    let err_priv_as_vk = load_verifying_key(&priv_path);
    assert!(err_priv_as_vk.is_err());

    // Multi-shard model fixture.
    let model_dir = tmp.path().join("sharded_model");
    fs::create_dir_all(&model_dir)?;
    let s1 = model_dir.join("model-00001-of-00002.safetensors");
    let s2 = model_dir.join("model-00002-of-00002.safetensors");
    write_safetensors_fixture(&s1, &[("a", Dtype::F32, &[2], &[1_u8; 8])], &BTreeMap::new())?;
    write_safetensors_fixture(&s2, &[("b", Dtype::F32, &[2], &[2_u8; 8])], &BTreeMap::new())?;
    fs::write(
        model_dir.join("model.safetensors.index.json"),
        r#"{"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}"#,
    )?;

    let shards = ModelShardSet::open(&model_dir)?;
    let (digests, merkle_root) = compute_checkpoint_digests(&shards)?;
    let shard_records: Box<[ShardDigestV1]> = digests
        .iter()
        .map(|d| ShardDigestV1 {
            filename: Box::from(d.filename.as_ref()),
            pre_sha256: Box::from(d.sha256_hex.as_ref()),
            post_sha256: Box::from(d.sha256_hex.as_ref()),
            bytes: d.bytes,
        })
        .collect();

    let draft = SanitizerCertDraft {
        drift_tier: DriftTier::ExactActivePreSoftmaxZeroUlp,
        pre_sanitize_merkle_root: merkle_root.clone(),
        post_sanitize_merkle_root: merkle_root,
        shards: shard_records,
        sanitized_vocab_count: 512,
        active_params_unchanged_bps: 10_000,
        drift_metrics: DriftMetricsV1 {
            max_active_logit_diff: 0.0,
            softmax_kl_div: 1e-10,
            top1_agreement_bps: 10_000,
            frobenius_retention_bps: 10_000,
        },
        post_audit: PostAuditV1 {
            philox_sm_signature: PhiloxSmSignature::NotDetected,
            max_sm_z_score: 1.15,
            header_leaks: 0,
            unsafe_pickle_files: 0,
            nan_inf_count: 0,
        },
    };
    let cert = sign_certificate(draft, Some(&sk))?;
    let cert_json = serde_json::to_vec_pretty(&cert)?;
    let parsed_back: SanitizerCertV1 = serde_json::from_slice(&cert_json)?;
    assert_eq!(
        canonical_cert_payload(&cert)?,
        canonical_cert_payload(&parsed_back)?,
        "JSON roundtrip must preserve canonical payload bits"
    );

    let cert_path = tmp.path().join("cert.v1.json");
    fs::write(&cert_path, &cert_json)?;

    // Clean hybrid verification passes.
    let rep = verify_certificate_with_policy(
        &model_dir,
        &cert_path,
        Some(&vk),
        PqcVerifyPolicy::RequireHybridPqc,
    )?;
    assert!(rep.verified);
    assert_eq!(rep.signature_kind, "ed25519+ml-dsa-65");
    assert_eq!(rep.shards_verified, 2);

    // Hybrid cert without --vk must fail closed (ExitCode 5).
    let err_no_vk = verify_certificate(&model_dir, &cert_path, None);
    assert_eq!(err_no_vk.err().map(|e| e.exit_code()), Some(WfExitCode::CertOrMerkleTamper));

    // Symlink cert refused (ExitCode 3).
    let sym_cert = tmp.path().join("sym.cert.json");
    symlink(&cert_path, &sym_cert)?;
    let err_sym = verify_certificate(&model_dir, &sym_cert, Some(&vk));
    assert_eq!(
        err_sym.err().map(|e| e.exit_code()),
        Some(WfExitCode::ConfigOrONofollowRefused)
    );

    // Unknown field rejected (ExitCode 5).
    let mut v_unknown: serde_json::Value = serde_json::from_slice(&cert_json)?;
    v_unknown["rogue"] = serde_json::json!(1);
    let p_unknown = tmp.path().join("unknown.json");
    fs::write(&p_unknown, serde_json::to_vec(&v_unknown)?)?;
    assert_eq!(
        verify_certificate(&model_dir, &p_unknown, Some(&vk))
            .err()
            .map(|e| e.exit_code()),
        Some(WfExitCode::CertOrMerkleTamper)
    );

    // Forged policy_flag: true rejected (ExitCode 5).
    let mut c_auto: SanitizerCertV1 = serde_json::from_slice(&cert_json)?;
    c_auto.auto_deploy = true;
    let p_auto = tmp.path().join("auto.json");
    fs::write(&p_auto, serde_json::to_vec(&c_auto)?)?;
    assert_eq!(
        verify_certificate(&model_dir, &p_auto, Some(&vk))
            .err()
            .map(|e| e.exit_code()),
        Some(WfExitCode::CertOrMerkleTamper)
    );

    // Flip 1 character in ML-DSA-65 signature -> ExitCode 5.
    let mut c_pq_flip: SanitizerCertV1 = serde_json::from_slice(&cert_json)?;
    let pq_sig = c_pq_flip
        .signature
        .ml_dsa_65_sig_b64
        .as_ref()
        .ok_or("missing pq sig")?;
    let mut pq_chars: Vec<u8> = pq_sig.as_bytes().to_vec();
    pq_chars[10] = if pq_chars[10] == b'A' { b'B' } else { b'A' };
    c_pq_flip.signature.ml_dsa_65_sig_b64 = Some(String::from_utf8(pq_chars)?.into_boxed_str());
    let p_pq = tmp.path().join("pq_flip.json");
    fs::write(&p_pq, serde_json::to_vec(&c_pq_flip)?)?;
    assert_eq!(
        verify_certificate(&model_dir, &p_pq, Some(&vk))
            .err()
            .map(|e| e.exit_code()),
        Some(WfExitCode::CertOrMerkleTamper)
    );

    // Flip 1 character in Ed25519 signature -> ExitCode 5.
    let mut c_ed_flip: SanitizerCertV1 = serde_json::from_slice(&cert_json)?;
    let mut ed_chars = c_ed_flip.signature.ed25519_sig_b64.as_bytes().to_vec();
    ed_chars[5] = if ed_chars[5] == b'A' { b'B' } else { b'A' };
    c_ed_flip.signature.ed25519_sig_b64 = String::from_utf8(ed_chars)?.into_boxed_str();
    let p_ed = tmp.path().join("ed_flip.json");
    fs::write(&p_ed, serde_json::to_vec(&c_ed_flip)?)?;
    assert_eq!(
        verify_certificate(&model_dir, &p_ed, Some(&vk))
            .err()
            .map(|e| e.exit_code()),
        Some(WfExitCode::CertOrMerkleTamper)
    );

    // Hybrid-to-Ed25519 downgrade attack: stripping ML-DSA-65 sig & flipping scheme fails
    // BOTH with expected Hybrid --vk (even LegacyOrHybrid) AND standalone (--vk None)!
    let mut c_downgrade: SanitizerCertV1 = serde_json::from_slice(&cert_json)?;
    c_downgrade.signature.scheme = CertSignatureScheme::Ed25519;
    c_downgrade.signature.ml_dsa_65_sig_b64 = None;
    let p_dg = tmp.path().join("downgrade.json");
    fs::write(&p_dg, serde_json::to_vec(&c_downgrade)?)?;
    assert_eq!(
        verify_certificate(&model_dir, &p_dg, Some(&vk))
            .err()
            .map(|e| e.exit_code()),
        Some(WfExitCode::CertOrMerkleTamper)
    );
    assert_eq!(
        verify_certificate(&model_dir, &p_dg, None)
            .err()
            .map(|e| e.exit_code()),
        Some(WfExitCode::CertOrMerkleTamper)
    );

    // Same-Ed25519-subkey Ed25519-only cert verified against Hybrid --vk (LegacyOrHybrid) MUST fail!
    if let SigningKeyMaterial::Hybrid { ed25519_seed, .. } = &sk {
        let ed_only_sk = SigningKeyMaterial::Ed25519 {
            ed25519_seed: ed25519_seed.clone(),
        };
        let (dg2, mr2) = compute_checkpoint_digests(&shards)?;
        let ed_cert = sign_certificate(
            SanitizerCertDraft {
                drift_tier: DriftTier::ExactActivePreSoftmaxZeroUlp,
                pre_sanitize_merkle_root: mr2.clone(),
                post_sanitize_merkle_root: mr2,
                shards: dg2
                    .iter()
                    .map(|d| ShardDigestV1 {
                        filename: Box::from(d.filename.as_ref()),
                        pre_sha256: Box::from(d.sha256_hex.as_ref()),
                        post_sha256: Box::from(d.sha256_hex.as_ref()),
                        bytes: d.bytes,
                    })
                    .collect(),
                sanitized_vocab_count: 512,
                active_params_unchanged_bps: 10_000,
                drift_metrics: DriftMetricsV1 {
                    max_active_logit_diff: 0.0,
                    softmax_kl_div: 1e-10,
                    top1_agreement_bps: 10_000,
                    frobenius_retention_bps: 10_000,
                },
                post_audit: PostAuditV1 {
                    philox_sm_signature: PhiloxSmSignature::NotDetected,
                    max_sm_z_score: 1.15,
                    header_leaks: 0,
                    unsafe_pickle_files: 0,
                    nan_inf_count: 0,
                },
            },
            Some(&ed_only_sk),
        )?;
        let p_ed_sub = tmp.path().join("ed_sub_downgrade.json");
        fs::write(&p_ed_sub, serde_json::to_vec(&ed_cert)?)?;
        assert_eq!(
            verify_certificate(&model_dir, &p_ed_sub, Some(&vk))
                .err()
                .map(|e| e.exit_code()),
            Some(WfExitCode::CertOrMerkleTamper)
        );
    }

    // Permissive 0o644 private signing key must be rejected fail-closed (ExitCode 3).
    let mut perm = fs::metadata(&priv_path)?.permissions();
    perm.set_mode(0o644);
    fs::set_permissions(&priv_path, perm)?;
    assert_eq!(
        load_signing_key(&priv_path)
            .err()
            .map(|e| e.exit_code()),
        Some(WfExitCode::ConfigOrONofollowRefused)
    );

    // Flip 1 byte in shard file -> ExitCode 5.
    let mut shard_bytes = fs::read(&s2)?;
    let last_idx = shard_bytes.len() - 1;
    shard_bytes[last_idx] ^= 0x01;
    fs::write(&s2, &shard_bytes)?;
    assert_eq!(
        verify_certificate(&model_dir, &cert_path, Some(&vk))
            .err()
            .map(|e| e.exit_code()),
        Some(WfExitCode::CertOrMerkleTamper)
    );

    Ok(())
}

#[test]
fn ed25519_cert_verifies_standalone_and_fails_require_pqc_policy() -> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;
    let shard = tmp.path().join("model.safetensors");
    write_safetensors_fixture(&shard, &[("w", Dtype::F32, &[2], &[0_u8; 8])], &BTreeMap::new())?;
    let shards = ModelShardSet::open(&shard)?;
    let (digests, root) = compute_checkpoint_digests(&shards)?;
    let draft = SanitizerCertDraft {
        drift_tier: DriftTier::StrictZeroUlpZeroKl,
        pre_sanitize_merkle_root: Box::from(root.as_ref()),
        post_sanitize_merkle_root: root,
        shards: vec![ShardDigestV1 {
            filename: Box::from(digests[0].filename.as_ref()),
            pre_sha256: Box::from(digests[0].sha256_hex.as_ref()),
            post_sha256: Box::from(digests[0].sha256_hex.as_ref()),
            bytes: digests[0].bytes,
        }]
        .into_boxed_slice(),
        sanitized_vocab_count: 0,
        active_params_unchanged_bps: 10_000,
        drift_metrics: DriftMetricsV1 {
            max_active_logit_diff: 0.0,
            softmax_kl_div: 0.0,
            top1_agreement_bps: 10_000,
            frobenius_retention_bps: 10_000,
        },
        post_audit: PostAuditV1 {
            philox_sm_signature: PhiloxSmSignature::NotDetected,
            max_sm_z_score: 0.5,
            header_leaks: 0,
            unsafe_pickle_files: 0,
            nan_inf_count: 0,
        },
    };
    let cert = sign_certificate(draft, None)?;
    let cert_path = tmp.path().join("cert.json");
    fs::write(&cert_path, serde_json::to_vec(&cert)?)?;

    let ok_rep = verify_certificate(&shard, &cert_path, None)?;
    assert!(ok_rep.verified);
    assert_eq!(ok_rep.signature_kind, "ed25519");

    let err_pqc = verify_certificate_with_policy(
        &shard,
        &cert_path,
        None,
        PqcVerifyPolicy::RequireHybridPqc,
    );
    assert_eq!(
        err_pqc.err().map(|e| e.exit_code()),
        Some(WfExitCode::CertOrMerkleTamper)
    );
    Ok(())
}

#[test]
fn canonical_cert_signing_survives_tricky_sub_1e13_json_floats() -> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;
    let shard = tmp.path().join("model.safetensors");
    write_safetensors_fixture(&shard, &[("w", Dtype::F32, &[2], &[0_u8; 8])], &BTreeMap::new())?;
    let shards = ModelShardSet::open(&shard)?;
    let (digests, root) = compute_checkpoint_digests(&shards)?;
    let sk = SigningKeyMaterial::generate(CertSignatureScheme::HybridEd25519MlDsa65)?;
    let vk = sk.verifying_bundle();

    for (idx, (kl, z)) in [
        (3.8187696499385604e-14_f64, 1.3593092526166304_f64),
        (3.812854509456136e-14_f64, 2.766651182809922_f64),
        (4.923591407010527e-10_f64, 0.9734875562084998_f64),
        (1e-16_f64, 2.9999999999999996_f64),
    ]
    .into_iter()
    .enumerate()
    {
        let cert = sign_certificate(
            SanitizerCertDraft {
                drift_tier: DriftTier::ExactActivePreSoftmaxZeroUlp,
                pre_sanitize_merkle_root: Box::from(root.as_ref()),
                post_sanitize_merkle_root: Box::from(root.as_ref()),
                shards: vec![ShardDigestV1 {
                    filename: Box::from(digests[0].filename.as_ref()),
                    pre_sha256: Box::from(digests[0].sha256_hex.as_ref()),
                    post_sha256: Box::from(digests[0].sha256_hex.as_ref()),
                    bytes: digests[0].bytes,
                }]
                .into_boxed_slice(),
                sanitized_vocab_count: 16,
                active_params_unchanged_bps: 10_000,
                drift_metrics: DriftMetricsV1 {
                    max_active_logit_diff: 0.0,
                    softmax_kl_div: kl,
                    top1_agreement_bps: 10_000,
                    frobenius_retention_bps: 9_999,
                },
                post_audit: PostAuditV1 {
                    philox_sm_signature: PhiloxSmSignature::NotDetected,
                    max_sm_z_score: z,
                    header_leaks: 0,
                    unsafe_pickle_files: 0,
                    nan_inf_count: 0,
                },
            },
            Some(&sk),
        )?;
        let cp = tmp.path().join(format!("cert_{idx}.json"));
        fs::write(&cp, serde_json::to_vec_pretty(&cert)?)?;
        let rep = verify_certificate_with_policy(&shard, &cp, Some(&vk), PqcVerifyPolicy::RequireHybridPqc)?;
        assert!(rep.verified, "failed hybrid verify on idx {idx}");
    }
    Ok(())
}
