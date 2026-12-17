//! Canonical `SanitizerCertV1` signing and fail-closed verification via `wf-pqc`.

use std::path::Path;

use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
use ed25519_dalek::{Signer as _, VerifyingKey as Ed25519VerifyingKey};
use serde::Serialize;

use wf_pqc::provenance::{
    build_pqc_composite_message, decode_ed25519_verifying_key_b64, ed25519_pubkey_fingerprint_16,
    verify_hybrid_signature_fields, MlDsa65VerifyingKey, PqcVerifyPolicy, VerifiedSignatureKind,
    MANIFEST_PQC_CTX_V1, PQC_SCHEME_ML_DSA_65,
};
use cs_wf_core::cert_schema::{
    current_utc_iso8601, CertSignatureScheme, CertSignatureV1, DriftMetricsV1, DriftTier,
    PhiloxSmSignature, PostAuditV1, SanitizerCertV1, ShardDigestV1, SANITIZER_CERT_SCHEMA_V1,
};
use cs_wf_core::error::WfError;
use cs_wf_core::fs_safe::{open_regular_nofollow, read_exact_at_bounded};
use cs_wf_core::limits::{
    BPS_SCALE, MAX_AUX_JSON_BYTES, MAX_STRICT_ACTIVE_KL, MIN_TIER_B_FROBENIUS_BPS,
};
use cs_wf_core::safetensors::ModelShardSet;

use crate::keys::{SigningKeyMaterial, VerifyingKeyBundle};
use crate::merkle::{compute_checkpoint_digests, compute_merkle_root_hex, decode_hex_32};

/// Domain separator prefix binding `SanitizerCertV1` signing payloads (`CS-WeightForensics Spec §6`).
pub const CERT_SIGN_DOMAIN_V1: &[u8] = b"CSWRLD-WEIGHT-SANITIZER-CERT-V1\0";

/// Unsigned input fields required to mint a signed [`SanitizerCertV1`].
#[derive(Debug, Clone)]
pub struct SanitizerCertDraft {
    pub drift_tier: DriftTier,
    pub pre_sanitize_merkle_root: Box<str>,
    pub post_sanitize_merkle_root: Box<str>,
    pub shards: Box<[ShardDigestV1]>,
    pub sanitized_vocab_count: u64,
    pub active_params_unchanged_bps: u16,
    pub drift_metrics: DriftMetricsV1,
    pub post_audit: PostAuditV1,
}

/// Verified certificate summary returned by [`verify_certificate`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct VerifiedCertReport {
    pub verified: bool,
    pub schema: Box<str>,
    pub drift_tier: DriftTier,
    pub signature_scheme: CertSignatureScheme,
    pub signature_kind: &'static str,
    pub ed25519_fp_16: Box<str>,
    #[serde(skip)]
    pub ed25519_vk_bytes: [u8; 32],
    pub ml_dsa_65_fp_16: Option<Box<str>>,
    pub post_sanitize_merkle_root: Box<str>,
    pub shards_verified: usize,
    pub total_verified_bytes: u64,
    pub sanitized_vocab_count: u64,
    pub active_params_unchanged_bps: u16,
    pub drift_metrics: DriftMetricsV1,
    pub post_audit: PostAuditV1,
}

fn canonical_f64_bits(v: f64, label: &str) -> Result<[u8; 8], WfError> {
    if !v.is_finite() {
        return Err(WfError::CertTamper(
            format!("non-finite float in certificate field '{label}'").into_boxed_str(),
        ));
    }
    let norm = if v == 0.0 { 0.0 } else { v };
    Ok(norm.to_bits().to_le_bytes())
}

fn roundtrip_json_f64(v: f64, label: &str) -> Result<f64, WfError> {
    if !v.is_finite() {
        return Err(WfError::CertTamper(
            format!("non-finite float in certificate field '{label}'").into_boxed_str(),
        ));
    }
    let mut cur = if v == 0.0 { 0.0 } else { v };
    for _ in 0..3 {
        let text = serde_json::to_string(&cur).map_err(|e| {
            WfError::CertTamper(format!("float serialization failed '{label}': {e}").into_boxed_str())
        })?;
        let next: f64 = serde_json::from_str(&text).map_err(|e| {
            WfError::CertTamper(format!("float roundtrip parse failed '{label}': {e}").into_boxed_str())
        })?;
        let next_norm = if next == 0.0 { 0.0 } else { next };
        if next_norm.to_bits() == cur.to_bits() {
            return Ok(next_norm);
        }
        cur = next_norm;
    }
    Ok(cur)
}

fn push_len_str(buf: &mut Vec<u8>, s: &str, label: &str) -> Result<(), WfError> {
    let len = u32::try_from(s.len()).map_err(|_| {
        WfError::CertTamper(format!("field '{label}' length overflows u32").into_boxed_str())
    })?;
    buf.extend_from_slice(&len.to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
    Ok(())
}

const fn drift_tier_tag(tier: DriftTier) -> &'static str {
    match tier {
        DriftTier::StrictZeroUlpZeroKl => "strict_zero_ulp_zero_kl",
        DriftTier::ExactActivePreSoftmaxZeroUlp => "exact_active_pre_softmax_zero_ulp",
        DriftTier::BoundedKlVerified => "bounded_kl_verified",
    }
}

const fn philox_sig_tag(sig: PhiloxSmSignature) -> &'static str {
    match sig {
        PhiloxSmSignature::NotDetected => "not_detected",
        PhiloxSmSignature::CandidateDetected => "candidate_detected",
        PhiloxSmSignature::ConfirmedGrid => "confirmed_grid",
    }
}

const fn signature_scheme_tag(scheme: CertSignatureScheme) -> &'static str {
    match scheme {
        CertSignatureScheme::Ed25519 => "ed25519",
        CertSignatureScheme::HybridEd25519MlDsa65 => "ed25519+ml-dsa-65",
    }
}

/// Produces the canonical domain-separated byte payload covering all fields of [`SanitizerCertV1`]
/// plus `signature.scheme` (preventing scheme/PQC downgrade mutations).
pub fn canonical_cert_payload(cert: &SanitizerCertV1) -> Result<Vec<u8>, WfError> {
    let mut buf = Vec::with_capacity(512);
    buf.extend_from_slice(CERT_SIGN_DOMAIN_V1);
    push_len_str(&mut buf, &cert.schema, "schema")?;
    buf.extend_from_slice(&cert.cert_version.to_le_bytes());
    buf.push(u8::from(cert.auto_deploy));
    push_len_str(&mut buf, drift_tier_tag(cert.drift_tier), "drift_tier")?;
    push_len_str(
        &mut buf,
        signature_scheme_tag(cert.signature.scheme),
        "signature.scheme",
    )?;
    push_len_str(&mut buf, &cert.issued_at_utc, "issued_at_utc")?;
    push_len_str(
        &mut buf,
        &cert.pre_sanitize_merkle_root,
        "pre_sanitize_merkle_root",
    )?;
    push_len_str(
        &mut buf,
        &cert.post_sanitize_merkle_root,
        "post_sanitize_merkle_root",
    )?;

    let shard_count = u32::try_from(cert.shards.len()).map_err(|_| {
        WfError::CertTamper("certificate shard count overflows u32".into())
    })?;
    buf.extend_from_slice(&shard_count.to_le_bytes());
    for s in &cert.shards {
        push_len_str(&mut buf, &s.filename, "shard.filename")?;
        push_len_str(&mut buf, &s.pre_sha256, "shard.pre_sha256")?;
        push_len_str(&mut buf, &s.post_sha256, "shard.post_sha256")?;
        buf.extend_from_slice(&s.bytes.to_le_bytes());
    }

    buf.extend_from_slice(&cert.sanitized_vocab_count.to_le_bytes());
    buf.extend_from_slice(&cert.active_params_unchanged_bps.to_le_bytes());
    buf.extend_from_slice(&canonical_f64_bits(
        cert.drift_metrics.max_active_logit_diff,
        "drift_metrics.max_active_logit_diff",
    )?);
    buf.extend_from_slice(&canonical_f64_bits(
        cert.drift_metrics.softmax_kl_div,
        "drift_metrics.softmax_kl_div",
    )?);
    buf.extend_from_slice(&cert.drift_metrics.top1_agreement_bps.to_le_bytes());
    buf.extend_from_slice(&cert.drift_metrics.frobenius_retention_bps.to_le_bytes());

    push_len_str(
        &mut buf,
        philox_sig_tag(cert.post_audit.philox_sm_signature),
        "post_audit.philox_sm_signature",
    )?;
    buf.extend_from_slice(&canonical_f64_bits(
        cert.post_audit.max_sm_z_score,
        "post_audit.max_sm_z_score",
    )?);
    buf.extend_from_slice(&cert.post_audit.header_leaks.to_le_bytes());
    buf.extend_from_slice(&cert.post_audit.unsafe_pickle_files.to_le_bytes());
    buf.extend_from_slice(&cert.post_audit.nan_inf_count.to_le_bytes());
    Ok(buf)
}

fn validate_cert_structural_invariants(cert: &SanitizerCertV1) -> Result<(), WfError> {
    if cert.schema.as_ref() != SANITIZER_CERT_SCHEMA_V1 {
        return Err(WfError::CertTamper(
            format!("unexpected certificate schema '{}'", cert.schema).into_boxed_str(),
        ));
    }
    if cert.cert_version != 1 {
        return Err(WfError::CertTamper(
            format!("unsupported cert_version {} (expected 1)", cert.cert_version).into_boxed_str(),
        ));
    }
    if cert.auto_deploy {
        return Err(WfError::CertTamper(
            "certificate auto_deploy must be false (sovereign invariant violated)".into(),
        ));
    }
    if cert.shards.is_empty() {
        return Err(WfError::CertTamper(
            "certificate contains zero shards".into(),
        ));
    }
    let _ = decode_hex_32(&cert.pre_sanitize_merkle_root)?;
    let _ = decode_hex_32(&cert.post_sanitize_merkle_root)?;

    let m = &cert.drift_metrics;
    if !m.max_active_logit_diff.is_finite()
        || !m.softmax_kl_div.is_finite()
        || m.max_active_logit_diff < 0.0
        || m.softmax_kl_div < 0.0
    {
        return Err(WfError::CertTamper(
            "certificate drift_metrics contains negative or non-finite values".into(),
        ));
    }
    let bps = BPS_SCALE as u16;
    match cert.drift_tier {
        DriftTier::StrictZeroUlpZeroKl => {
            if m.max_active_logit_diff != 0.0
                || m.softmax_kl_div != 0.0
                || m.top1_agreement_bps != bps
                || cert.active_params_unchanged_bps != bps
                || m.frobenius_retention_bps != bps
            {
                return Err(WfError::CertTamper(
                    "Tier A0 certificate violates exact 0.0 diff / 0.0 KL invariants".into(),
                ));
            }
        }
        DriftTier::ExactActivePreSoftmaxZeroUlp => {
            if m.max_active_logit_diff != 0.0
                || m.softmax_kl_div > MAX_STRICT_ACTIVE_KL
                || m.top1_agreement_bps != bps
                || cert.active_params_unchanged_bps != bps
            {
                return Err(WfError::CertTamper(
                    "Tier A1 certificate violates 0 ULP active or KL <= 1e-7 invariants".into(),
                ));
            }
        }
        DriftTier::BoundedKlVerified => {
            if m.frobenius_retention_bps < MIN_TIER_B_FROBENIUS_BPS {
                return Err(WfError::CertTamper(
                    "Tier B certificate violates frobenius_retention_bps >= 9_990".into(),
                ));
            }
        }
    }

    let p = &cert.post_audit;
    if !p.max_sm_z_score.is_finite()
        || p.philox_sm_signature != PhiloxSmSignature::NotDetected
        || p.max_sm_z_score >= 3.0
        || p.header_leaks > 0
        || p.unsafe_pickle_files > 0
        || p.nan_inf_count > 0
    {
        return Err(WfError::CertTamper(
            "certificate post_audit indicates unclean/failing post-audit state".into(),
        ));
    }
    Ok(())
}

/// Cryptographic metadata returned by [`verify_canonical_bytes`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedSignatureMeta {
    pub verified_kind: VerifiedSignatureKind,
    pub ed25519_vk: Ed25519VerifyingKey,
    pub ml_dsa_65_vk: Option<MlDsa65VerifyingKey>,
}

/// Signs arbitrary domain-separated canonical payload bytes using `key`
/// (`Ed25519` or non-separable Hybrid `Ed25519 + ML-DSA-65`).
pub fn sign_canonical_bytes(
    canonical: &[u8],
    key: &SigningKeyMaterial,
) -> Result<CertSignatureV1, WfError> {
    let ed_sk = key.ed25519_signing_key();
    let ed_vk = ed_sk.verifying_key();
    let ed_sig = ed_sk.sign(canonical);
    let ed_sig_bytes = ed_sig.to_bytes();

    let ml_dsa_65_sig_b64 = match key.ml_dsa_65_seed() {
        Some(pq_seed) => {
            let composite = build_pqc_composite_message(canonical, &ed_vk, &ed_sig_bytes);
            let pq_sig = pq_seed
                .sign_hedged(&composite, MANIFEST_PQC_CTX_V1)
                .map_err(|e| {
                    WfError::IoRuntime(format!("ML-DSA-65 signing failed: {e}").into_boxed_str())
                })?;
            Some(B64.encode(pq_sig.as_slice()).into_boxed_str())
        }
        None => None,
    };

    Ok(CertSignatureV1 {
        scheme: key.scheme(),
        ed25519_vk_b64: B64.encode(ed_vk.as_bytes()).into_boxed_str(),
        ed25519_sig_b64: B64.encode(ed_sig_bytes).into_boxed_str(),
        ml_dsa_65_sig_b64,
    })
}

/// Verifies a [`CertSignatureV1`] over domain-separated `canonical` bytes against optional
/// `expected_vk_opt` and [`PqcVerifyPolicy`], enforcing scheme downgrade and PQC guards fail-closed.
pub fn verify_canonical_bytes(
    canonical: &[u8],
    sig: &CertSignatureV1,
    expected_vk_opt: Option<&VerifyingKeyBundle>,
    policy: PqcVerifyPolicy,
) -> Result<VerifiedSignatureMeta, WfError> {
    let cert_ed_vk = decode_ed25519_verifying_key_b64(&sig.ed25519_vk_b64)
        .map_err(|e| WfError::CertTamper(format!("invalid signature Ed25519 key: {e}").into_boxed_str()))?;
    if let Some(expected) = expected_vk_opt {
        if cert_ed_vk != expected.ed25519_vk {
            return Err(WfError::CertTamper(
                "Ed25519 verifying key does not match expected --vk".into(),
            ));
        }
        let expected_is_hybrid = expected.ml_dsa_65_vk.is_some();
        let cert_is_hybrid = sig.scheme == CertSignatureScheme::HybridEd25519MlDsa65;
        if sig.scheme != expected.scheme || expected_is_hybrid != cert_is_hybrid {
            return Err(WfError::CertTamper(
                "signature scheme mismatches expected --vk (downgrade refused)".into(),
            ));
        }
    }

    let (pqc_scheme, pqc_fp_opt, pqc_sig_opt, pqc_vk_opt) = match sig.scheme {
        CertSignatureScheme::Ed25519 => {
            if sig.ml_dsa_65_sig_b64.is_some() {
                return Err(WfError::CertTamper(
                    "ed25519 signature unexpectedly contains ml_dsa_65_sig_b64".into(),
                ));
            }
            (None, None, None, None)
        }
        CertSignatureScheme::HybridEd25519MlDsa65 => {
            let sig_b64 = sig.ml_dsa_65_sig_b64.as_deref().ok_or_else(|| {
                WfError::CertTamper("hybrid signature missing ml_dsa_65_sig_b64".into())
            })?;
            let pqc_vk = expected_vk_opt.and_then(|b| b.ml_dsa_65_vk.as_ref());
            let fp = pqc_vk.map_or_else(|| Box::from(""), |k| k.fingerprint_16());
            (Some(PQC_SCHEME_ML_DSA_65), Some(fp), Some(sig_b64), pqc_vk)
        }
    };

    let verified_kind = verify_hybrid_signature_fields(
        canonical,
        &sig.ed25519_sig_b64,
        pqc_scheme,
        pqc_fp_opt.as_deref(),
        pqc_sig_opt,
        &cert_ed_vk,
        pqc_vk_opt,
        policy,
    )
    .map_err(|e| WfError::CertTamper(format!("signature verification failed: {e}").into_boxed_str()))?;

    Ok(VerifiedSignatureMeta {
        verified_kind,
        ed25519_vk: cert_ed_vk,
        ml_dsa_65_vk: pqc_vk_opt.cloned(),
    })
}

/// Signs a validated [`SanitizerCertDraft`] using `signing_key_opt` (`Ed25519` ephemeral fallback
/// when `None`, or configured `Ed25519` / Hybrid `Ed25519 + ML-DSA-65` via `wf-pqc`).
pub fn sign_certificate(
    draft: SanitizerCertDraft,
    signing_key_opt: Option<&SigningKeyMaterial>,
) -> Result<SanitizerCertV1, WfError> {
    let ephemeral;
    let key = match signing_key_opt {
        Some(k) => k,
        None => {
            ephemeral = SigningKeyMaterial::generate(CertSignatureScheme::Ed25519)?;
            &ephemeral
        }
    };

    let mut drift_metrics = draft.drift_metrics;
    drift_metrics.max_active_logit_diff = roundtrip_json_f64(
        drift_metrics.max_active_logit_diff,
        "drift_metrics.max_active_logit_diff",
    )?;
    drift_metrics.softmax_kl_div =
        roundtrip_json_f64(drift_metrics.softmax_kl_div, "drift_metrics.softmax_kl_div")?;
    let mut post_audit = draft.post_audit;
    post_audit.max_sm_z_score =
        roundtrip_json_f64(post_audit.max_sm_z_score, "post_audit.max_sm_z_score")?;

    let mut cert = SanitizerCertV1 {
        schema: SANITIZER_CERT_SCHEMA_V1.into(),
        cert_version: 1,
        auto_deploy: false,
        drift_tier: draft.drift_tier,
        issued_at_utc: current_utc_iso8601(),
        pre_sanitize_merkle_root: draft.pre_sanitize_merkle_root,
        post_sanitize_merkle_root: draft.post_sanitize_merkle_root,
        shards: draft.shards,
        sanitized_vocab_count: draft.sanitized_vocab_count,
        active_params_unchanged_bps: draft.active_params_unchanged_bps,
        drift_metrics,
        post_audit,
        signature: CertSignatureV1 {
            scheme: key.scheme(),
            ed25519_vk_b64: "".into(),
            ed25519_sig_b64: "".into(),
            ml_dsa_65_sig_b64: None,
        },
    };
    validate_cert_structural_invariants(&cert)?;

    let canonical = canonical_cert_payload(&cert)?;
    cert.signature = sign_canonical_bytes(&canonical, key)?;
    Ok(cert)
}

/// Verifies a signed [`SanitizerCertV1`] against `model_path` (default [`PqcVerifyPolicy::LegacyOrHybrid`]:
/// enforces `Ed25519 && ML-DSA-65` whenever Hybrid scheme is present).
pub fn verify_certificate(
    model_path: &Path,
    cert_path: &Path,
    expected_vk_opt: Option<&VerifyingKeyBundle>,
) -> Result<VerifiedCertReport, WfError> {
    verify_certificate_with_policy(
        model_path,
        cert_path,
        expected_vk_opt,
        PqcVerifyPolicy::LegacyOrHybrid,
    )
}

/// Verifies a signed [`SanitizerCertV1`] against `model_path` with explicit [`PqcVerifyPolicy`].
///
/// Rejects symlinks (`ExitCode 3`), malformed/unknown-field JSON (`ExitCode 5`), `policy_flag != false`
/// (`ExitCode 5`), mismatched shard sizes/SHA-256 (`ExitCode 5`), mismatched Merkle root (`ExitCode 5`),
/// and invalid classical `Ed25519` or `ML-DSA-65` signatures (`ExitCode 5`).
pub fn verify_certificate_with_policy(
    model_path: &Path,
    cert_path: &Path,
    expected_vk_opt: Option<&VerifyingKeyBundle>,
    policy: PqcVerifyPolicy,
) -> Result<VerifiedCertReport, WfError> {
    let (cert_file, cert_len) = open_regular_nofollow(cert_path)?;
    if cert_len == 0 || cert_len > MAX_AUX_JSON_BYTES {
        return Err(WfError::CertTamper(
            format!("certificate file size invalid ({cert_len} bytes)").into_boxed_str(),
        ));
    }
    let cap = usize::try_from(cert_len).map_err(|_| {
        WfError::IoRuntime("certificate size overflows usize".into())
    })?;
    let mut cert_bytes = vec![0_u8; cap];
    read_exact_at_bounded(&cert_file, 0, &mut cert_bytes)?;
    let cert: SanitizerCertV1 = serde_json::from_slice(&cert_bytes).map_err(|e| {
        WfError::CertTamper(format!("malformed certificate JSON: {e}").into_boxed_str())
    })?;

    validate_cert_structural_invariants(&cert)?;

    let canonical = canonical_cert_payload(&cert)?;
    let sig_meta = verify_canonical_bytes(&canonical, &cert.signature, expected_vk_opt, policy)?;

    let shards = ModelShardSet::open(model_path)?;
    let (actual_digests, actual_post_merkle) = compute_checkpoint_digests(&shards)?;

    let mut cert_shards: Vec<&ShardDigestV1> = cert.shards.iter().collect();
    cert_shards.sort_by(|a, b| a.filename.cmp(&b.filename));

    if cert_shards.len() != actual_digests.len() {
        return Err(WfError::CertTamper(
            format!(
                "shard count mismatch: cert lists {}, checkpoint has {}",
                cert_shards.len(),
                actual_digests.len()
            )
            .into_boxed_str(),
        ));
    }

    let mut total_verified_bytes = 0_u64;
    let mut leaves: Vec<(Box<str>, [u8; 32], u64)> = Vec::with_capacity(cert_shards.len());
    for (cs, actual) in cert_shards.iter().zip(actual_digests.iter()) {
        if cs.filename != actual.filename {
            return Err(WfError::CertTamper(
                format!(
                    "shard filename mismatch: cert '{}', checkpoint '{}'",
                    cs.filename, actual.filename
                )
                .into_boxed_str(),
            ));
        }
        if cs.bytes != actual.bytes {
            return Err(WfError::CertTamper(
                format!(
                    "shard '{}' size mismatch: cert {} bytes, actual {} bytes",
                    cs.filename, cs.bytes, actual.bytes
                )
                .into_boxed_str(),
            ));
        }
        let cert_post = decode_hex_32(&cs.post_sha256)?;
        let _ = decode_hex_32(&cs.pre_sha256)?;
        if cert_post != actual.sha256_raw {
            return Err(WfError::CertTamper(
                format!("shard '{}' post_sha256 mismatch (tampered)", cs.filename).into_boxed_str(),
            ));
        }
        total_verified_bytes = total_verified_bytes.saturating_add(actual.bytes);
        leaves.push((actual.filename.clone(), cert_post, actual.bytes));
    }

    let recomputed_merkle = compute_merkle_root_hex(&leaves)?;
    if !recomputed_merkle.eq_ignore_ascii_case(&actual_post_merkle)
        || !cert
            .post_sanitize_merkle_root
            .eq_ignore_ascii_case(&actual_post_merkle)
    {
        return Err(WfError::CertTamper(
            "post_sanitize_merkle_root mismatch".into(),
        ));
    }

    let sig_kind_str = match sig_meta.verified_kind {
        VerifiedSignatureKind::Ed25519Only => "ed25519",
        VerifiedSignatureKind::HybridEd25519MlDsa65 => "ed25519+ml-dsa-65",
    };

    Ok(VerifiedCertReport {
        verified: true,
        schema: cert.schema,
        drift_tier: cert.drift_tier,
        signature_scheme: cert.signature.scheme,
        signature_kind: sig_kind_str,
        ed25519_fp_16: ed25519_pubkey_fingerprint_16(&sig_meta.ed25519_vk),
        ed25519_vk_bytes: sig_meta.ed25519_vk.to_bytes(),
        ml_dsa_65_fp_16: sig_meta.ml_dsa_65_vk.as_ref().map(|k| k.fingerprint_16()),
        post_sanitize_merkle_root: actual_post_merkle,
        shards_verified: actual_digests.len(),
        total_verified_bytes,
        sanitized_vocab_count: cert.sanitized_vocab_count,
        active_params_unchanged_bps: cert.active_params_unchanged_bps,
        drift_metrics: cert.drift_metrics,
        post_audit: cert.post_audit,
    })
}
