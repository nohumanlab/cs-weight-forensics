use std::collections::BTreeMap;
use std::error::Error;
use std::fs;
use std::os::unix::fs::symlink;

use tempfile::TempDir;

use cs_wf_core::cert_schema::{
    CertSignatureScheme, CertSignatureV1, DriftMetricsV1, DriftTier, PhiloxSmSignature,
    PostAuditV1, SanitizerCertV1, ShardDigestV1, SANITIZER_CERT_SCHEMA_V1,
};
use cs_wf_core::error::{redact_error_text, WfExitCode};
use cs_wf_core::fs_safe::{
    create_staged_file_nofollow, read_exact_at_with_timeout, write_all_with_timeout,
    write_bytes_atomic_nofollow,
};
use cs_wf_core::limits::{
    FORBIDDEN_DIR_PREFIXES, FORBIDDEN_PATH_MARKERS, MAX_SAFETENSORS_HEADER_BYTES,
    PHILOX_THREADS_PER_SM, SLAB_WINDOW_BYTES,
};
use cs_wf_core::spectral::{compute_streaming_spectrum, StreamingGramAccumulator};
use cs_wf_core::philox::{
    detect_philox_sm_grid, detect_philox_sm_grid_with_row_stride, generate_chacha20_normal_weights,
    generate_philox_sm_grid_weights,
};
use cs_wf_core::safetensors::{write_safetensors_fixture, ModelShardSet, SafeTensorsShard};
use cs_wf_core::safetensors_decode::{decode_slab_to_f64, encode_bf16_rne, encode_f16, Dtype};

fn assert_err_code<T: std::fmt::Debug>(
    res: Result<T, cs_wf_core::WfError>,
    expected: WfExitCode,
    label: &str,
) -> Result<(), Box<dyn Error>> {
    match res {
        Err(e) => {
            assert_eq!(e.exit_code(), expected, "{label}: {e}");
            Ok(())
        }
        Ok(v) => Err(format!("{label}: expected Err({expected:?}), got Ok({v:?})").into()),
    }
}

#[test]
fn philox_positive_132_148_152_and_wrong_sm_and_chacha20_null_control() {
    let n = 160 * PHILOX_THREADS_PER_SM + 4_096;
    for &sm in &[132_usize, 148, 152] {
        let w = generate_philox_sm_grid_weights(42, 0, sm, n, 0.02);
        let res = detect_philox_sm_grid(&w, None);
        assert_eq!(res.signature, PhiloxSmSignature::ConfirmedGrid, "sm={sm}");
        assert_eq!(res.best_sm_geometry, Some(sm), "wrong-SM check failed for {sm}");
        assert_eq!(res.matched_seed, Some(42));
        assert!(res.max_sm_z_score >= 20.0, "z={} too low for {sm}", res.max_sm_z_score);
        assert!(res.sm_disambiguated);
    }

    for &seed in &[0_u64, 42, 1337, 2026] {
        let null_w = generate_chacha20_normal_weights(seed, n, 0.02);
        let res = detect_philox_sm_grid(&null_w, Some(seed));
        assert_eq!(
            res.signature,
            PhiloxSmSignature::NotDetected,
            "ChaCha20 seed {seed} falsely triggered"
        );
        assert!(
            res.max_sm_z_score < 3.0,
            "ChaCha20 seed {seed} z={} >= 3.0",
            res.max_sm_z_score
        );
        assert_eq!(res.best_sm_geometry, None);
    }
}

#[test]
fn malformed_safetensors_suite_returns_exact_exit_codes() -> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;

    let p_empty = tmp.path().join("empty.safetensors");
    fs::write(&p_empty, b"")?;
    assert_err_code(SafeTensorsShard::open(&p_empty), WfExitCode::MalformedSafetensorsInput, "empty")?;

    let p_small_hdr = tmp.path().join("small_hdr.safetensors");
    let mut b_small = 1_u64.to_le_bytes().to_vec();
    b_small.extend_from_slice(b"{}");
    fs::write(&p_small_hdr, &b_small)?;
    assert_err_code(SafeTensorsShard::open(&p_small_hdr), WfExitCode::MalformedSafetensorsInput, "hdr<2")?;

    let p_huge_hdr = tmp.path().join("huge_hdr.safetensors");
    let mut b_huge = (MAX_SAFETENSORS_HEADER_BYTES + 8).to_le_bytes().to_vec();
    b_huge.extend_from_slice(b"{}");
    fs::write(&p_huge_hdr, &b_huge)?;
    assert_err_code(SafeTensorsShard::open(&p_huge_hdr), WfExitCode::MalformedSafetensorsInput, "hdr>100MiB")?;

    let p_trunc = tmp.path().join("trunc.safetensors");
    let mut b_trunc = 100_u64.to_le_bytes().to_vec();
    b_trunc.extend_from_slice(b"{}");
    fs::write(&p_trunc, &b_trunc)?;
    assert_err_code(SafeTensorsShard::open(&p_trunc), WfExitCode::MalformedSafetensorsInput, "trunc")?;

    let p_utf8 = tmp.path().join("bad_utf8.safetensors");
    let hdr_bad = [b'{', 0xff, 0xfe, b'}'];
    let mut b_utf8 = (hdr_bad.len() as u64).to_le_bytes().to_vec();
    b_utf8.extend_from_slice(&hdr_bad);
    fs::write(&p_utf8, &b_utf8)?;
    assert_err_code(SafeTensorsShard::open(&p_utf8), WfExitCode::MalformedSafetensorsInput, "utf8")?;

    for (tag, raw_hdr) in [
        ("nul_pad", b"{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}\0\0".as_slice()),
        ("nl_pad", b"{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}\n  ".as_slice()),
    ] {
        let p_pad = tmp.path().join(format!("{tag}.safetensors"));
        let mut b_pad = (raw_hdr.len() as u64).to_le_bytes().to_vec();
        b_pad.extend_from_slice(raw_hdr);
        b_pad.extend_from_slice(&1.0_f32.to_le_bytes());
        fs::write(&p_pad, &b_pad)?;
        assert_err_code(SafeTensorsShard::open(&p_pad), WfExitCode::MalformedSafetensorsInput, tag)?;
    }

    let p_dup = tmp.path().join("dup.safetensors");
    let hdr_dup = br#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"w":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}}"#;
    let mut b_dup = (hdr_dup.len() as u64).to_le_bytes().to_vec();
    b_dup.extend_from_slice(hdr_dup);
    b_dup.extend_from_slice(&[0_u8; 8]);
    fs::write(&p_dup, &b_dup)?;
    assert_err_code(SafeTensorsShard::open(&p_dup), WfExitCode::MalformedSafetensorsInput, "dup key")?;

    let p_overlap = tmp.path().join("overlap.safetensors");
    let hdr_ov = br#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}}"#;
    let mut b_ov = (hdr_ov.len() as u64).to_le_bytes().to_vec();
    b_ov.extend_from_slice(hdr_ov);
    b_ov.extend_from_slice(&[0_u8; 12]);
    fs::write(&p_overlap, &b_ov)?;
    assert_err_code(SafeTensorsShard::open(&p_overlap), WfExitCode::MalformedSafetensorsInput, "overlap")?;

    let p_oob = tmp.path().join("oob.safetensors");
    let hdr_oob = br#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
    let mut b_oob = (hdr_oob.len() as u64).to_le_bytes().to_vec();
    b_oob.extend_from_slice(hdr_oob);
    b_oob.extend_from_slice(&[0_u8; 4]);
    fs::write(&p_oob, &b_oob)?;
    assert_err_code(SafeTensorsShard::open(&p_oob), WfExitCode::MalformedSafetensorsInput, "oob")?;

    let p_zip = tmp.path().join("spoof_zip.safetensors");
    fs::write(&p_zip, b"PK\x03\x04\x14\x00\x00\x00\x00\x00")?;
    assert_err_code(SafeTensorsShard::open(&p_zip), WfExitCode::MalformedSafetensorsInput, "zip magic")?;

    let p_pkl_magic = tmp.path().join("spoof_pkl.safetensors");
    fs::write(&p_pkl_magic, b"\x80\x04\x95\x00\x00\x00\x00\x00\x00\x00")?;
    assert_err_code(SafeTensorsShard::open(&p_pkl_magic), WfExitCode::MalformedSafetensorsInput, "pickle magic")?;

    let p_pt = tmp.path().join("model.pt");
    fs::write(&p_pt, b"dummy")?;
    assert_err_code(SafeTensorsShard::open(&p_pt), WfExitCode::PolicyGateBlocked, "pickle ext")?;

    let p_real = tmp.path().join("real.safetensors");
    let one_f32 = 1.5_f32.to_le_bytes();
    write_safetensors_fixture(&p_real, &[("w", Dtype::F32, &[1], &one_f32)], &BTreeMap::new())?;
    let p_sym = tmp.path().join("link.safetensors");
    symlink(&p_real, &p_sym)?;
    assert_err_code(SafeTensorsShard::open(&p_sym), WfExitCode::ConfigOrONofollowRefused, "symlink")?;

    Ok(())
}

#[test]
fn multishard_index_and_traversal_refusal() -> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;
    let d_valid = tmp.path().join("sharded");
    fs::create_dir_all(&d_valid)?;
    let s1 = d_valid.join("model-00001-of-00002.safetensors");
    let s2 = d_valid.join("model-00002-of-00002.safetensors");
    write_safetensors_fixture(&s1, &[("a", Dtype::F32, &[2], &[0_u8; 8])], &BTreeMap::new())?;
    write_safetensors_fixture(&s2, &[("b", Dtype::BF16, &[2], &[0_u8; 4])], &BTreeMap::new())?;
    fs::write(
        d_valid.join("model.safetensors.index.json"),
        r#"{"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}"#,
    )?;
    let loaded = ModelShardSet::open(&d_valid)?;
    assert_eq!(loaded.shards.len(), 2);
    assert!(loaded.get_tensor("a").is_some());
    assert!(loaded.get_tensor("b").is_some());

    let d_evil = tmp.path().join("evil");
    fs::create_dir_all(&d_evil)?;
    fs::write(
        d_evil.join("model.safetensors.index.json"),
        r#"{"weight_map":{"a":"../sharded/model-00001-of-00002.safetensors"}}"#,
    )?;
    assert_err_code(ModelShardSet::open(&d_evil), WfExitCode::ConfigOrONofollowRefused, "traversal")?;
    Ok(())
}

#[test]
fn multi_dtype_decode_and_redaction_and_cert_schema() -> Result<(), Box<dyn Error>> {
    let mut out = Vec::new();
    let mut raw_f16 = Vec::new();
    raw_f16.extend_from_slice(&encode_f16(1.5).to_le_bytes());
    raw_f16.extend_from_slice(&0x0001_u16.to_le_bytes());
    raw_f16.extend_from_slice(&0x7c00_u16.to_le_bytes());
    raw_f16.extend_from_slice(&0x7e01_u16.to_le_bytes());
    let st_f16 = decode_slab_to_f64(Dtype::F16, &raw_f16, &mut out)?;
    assert_eq!(st_f16.total, 4);
    assert_eq!(st_f16.subnormal_count, 1);
    assert_eq!(st_f16.inf_count, 1);
    assert_eq!(st_f16.nan_count, 1);
    assert!((out[0] - 1.5).abs() < 1e-3);

    let mut raw_bf16 = Vec::new();
    raw_bf16.extend_from_slice(&encode_bf16_rne(-2.25).to_le_bytes());
    raw_bf16.extend_from_slice(&0x0001_u16.to_le_bytes());
    let st_bf16 = decode_slab_to_f64(Dtype::BF16, &raw_bf16, &mut out)?;
    assert_eq!(st_bf16.subnormal_count, 1);
    assert!((out[0] + 2.25).abs() < 1e-2);

    let st_e4m3 = decode_slab_to_f64(Dtype::F8E4M3, &[0x38, 0x01, 0x7f], &mut out)?;
    assert!((out[0] - 1.0).abs() < 1e-6);
    assert_eq!(st_e4m3.subnormal_count, 1);
    assert_eq!(st_e4m3.nan_count, 1);

    let st_e5m2 = decode_slab_to_f64(Dtype::F8E5M2, &[0x7c, 0x7d], &mut out)?;
    assert_eq!(st_e5m2.inf_count, 1);
    assert_eq!(st_e5m2.nan_count, 1);

    let empty_redacted = redact_error_text("", 512);
    assert_eq!(empty_redacted.as_ref(), "");
    assert_eq!(redact_error_text("abcdef", 2).as_ref(), "ab");

    let tok_a = ["sk", "-mocktest12345"].concat();
    let tok_b = ["hf", "_mocktest999"].concat();
    let pem_hdr = ["-----", "BEGIN", " OPENSSH ", "PRIVATE", " KEY-----"].concat();
    let pem_ftr = ["-----", "END", " OPENSSH ", "PRIVATE", " KEY-----"].concat();
    for marker in FORBIDDEN_PATH_MARKERS {
        let dirty_m = format!("failed opening /tmp/{marker}");
        assert!(dirty_m.contains(marker));
        let clean_m = redact_error_text(&dirty_m, 512);
        assert!(!clean_m.contains(marker), "failed redacting {marker}: {clean_m}");
        assert!(clean_m.contains("[REDACTED_FIREWALL_MARKER]"));
    }
    for prefix in FORBIDDEN_DIR_PREFIXES {
        let dirty_p = format!("blocked {prefix}/item; echo $(id) | cat");
        assert!(dirty_p.contains(prefix));
        let clean_p = redact_error_text(&dirty_p, 512);
        assert!(!clean_p.contains(prefix), "failed redacting {prefix}: {clean_p}");
        assert!(clean_p.contains("[REDACTED_FIREWALL_MARKER]"));
    }
    let dirty = format!(
        "\x1b[31mfailed\x1b[0m with {tok_a} {tok_b} Bearer topsecret {pem_hdr} ABCD {pem_ftr} ok=/tmp/respond.db"
    );
    assert!(dirty.contains(&tok_a));
    assert!(dirty.contains(&pem_hdr));
    let clean = redact_error_text(&dirty, 512);
    assert!(!clean.contains(&tok_a));
    assert!(!clean.contains(&tok_b));
    assert!(!clean.contains("topsecret"));
    assert!(!clean.contains(&pem_hdr));
    assert!(!clean.contains(&pem_ftr));
    assert!(!clean.contains("OPENSSH"));
    assert!(!clean.contains("ABCD"));
    assert!(!clean.contains('\x1b'));
    assert!(clean.contains("[REDACTED_FIREWALL_MARKER]"));
    assert!(clean.contains("respond.db"));

    let thai_long = "ก".repeat(300);
    let capped_thai = redact_error_text(&thai_long, 512);
    assert!(capped_thai.len() <= 512);
    assert!(capped_thai.ends_with("..."));
    let ascii_long = "x".repeat(600);
    let capped_ascii = redact_error_text(&ascii_long, 512);
    assert_eq!(capped_ascii.len(), 512);
    assert!(capped_ascii.ends_with("..."));

    let cert = SanitizerCertV1 {
        schema: SANITIZER_CERT_SCHEMA_V1.into(),
        cert_version: 1,
        auto_deploy: false,
        drift_tier: DriftTier::ExactActivePreSoftmaxZeroUlp,
        issued_at_utc: "2026-12-13T15:00:00Z".into(),
        pre_sanitize_merkle_root: "00".repeat(32).into_boxed_str(),
        post_sanitize_merkle_root: "11".repeat(32).into_boxed_str(),
        shards: vec![ShardDigestV1 {
            filename: "model.safetensors".into(),
            pre_sha256: "aa".repeat(32).into_boxed_str(),
            post_sha256: "bb".repeat(32).into_boxed_str(),
            bytes: 1024,
        }]
        .into_boxed_slice(),
        sanitized_vocab_count: 1200,
        active_params_unchanged_bps: 10_000,
        drift_metrics: DriftMetricsV1 {
            max_active_logit_diff: 0.0,
            softmax_kl_div: 0.0,
            top1_agreement_bps: 10_000,
            frobenius_retention_bps: 10_000,
        },
        post_audit: PostAuditV1 {
            philox_sm_signature: PhiloxSmSignature::NotDetected,
            max_sm_z_score: 1.2,
            header_leaks: 0,
            unsafe_pickle_files: 0,
            nan_inf_count: 0,
        },
        signature: CertSignatureV1 {
            scheme: CertSignatureScheme::HybridEd25519MlDsa65,
            ed25519_vk_b64: "vk".into(),
            ed25519_sig_b64: "sig".into(),
            ml_dsa_65_sig_b64: Some("pqcsig".into()),
        },
    };
    let json = serde_json::to_string(&cert)?;
    let de: SanitizerCertV1 = serde_json::from_str(&json)?;
    assert_eq!(cert, de);

    // Crash recovery & flock contention on stale `.part.<pid>` staging files.
    let stale_tmp = TempDir::new()?;
    let target = stale_tmp.path().join("atomic.bin");
    let part = stale_tmp.path().join(format!("atomic.bin.part.{}", std::process::id()));
    fs::write(&part, b"crashed_leftover")?;
    write_bytes_atomic_nofollow(&target, b"clean_payload", 0o644)?;
    assert_eq!(fs::read(&target)?, b"clean_payload");
    assert!(!part.exists(), "stale unlocked .part file must be replaced & cleaned");

    // Active flock on `.part.<pid>` causes bounded timeout failure (ExitCode 1).
    let (held_file, held_guard) = create_staged_file_nofollow(&target, 0o600)?;
    let err_lock = create_staged_file_nofollow(&target, 0o600);
    assert_err_code(err_lock, WfExitCode::InternalIoRuntimeErr, "active flock contention")?;
    drop(held_file);
    drop(held_guard);
    assert!(!part.exists(), "dropping StagedFileGuard must unlink .part.<pid>");

    // Direct bounded timeout helpers smoke check.
    let io_p = stale_tmp.path().join("io.bin");
    let mut io_f = fs::OpenOptions::new().read(true).write(true).create(true).truncate(true).open(&io_p)?;
    write_all_with_timeout(&mut io_f, b"abc", 5)?;
    let mut rb = [0_u8; 3];
    read_exact_at_with_timeout(&io_f, 0, &mut rb, 5)?;
    assert_eq!(&rb, b"abc");

    // Oversized single row (> 16 MiB and <= 64 MiB) must degrade cleanly without clamp() panic.
    let sparse_path = stale_tmp.path().join("wide_row.safetensors");
    let cols = (SLAB_WINDOW_BYTES / 4) + 1_000;
    let total_bytes = 2_u64 * (cols as u64) * 4;
    let hdr_json = serde_json::json!({
        "wide.weight": { "dtype": "F32", "shape": [2, cols], "data_offsets": [0, total_bytes] }
    });
    let hb = serde_json::to_vec(&hdr_json)?;
    let pad = (8 - (hb.len() % 8)) % 8;
    {
        let mut wf = fs::OpenOptions::new().read(true).write(true).create(true).truncate(true).open(&sparse_path)?;
        write_all_with_timeout(&mut wf, &((hb.len() + pad) as u64).to_le_bytes(), 5)?;
        write_all_with_timeout(&mut wf, &hb, 5)?;
        write_all_with_timeout(&mut wf, &vec![b' '; pad], 5)?;
        wf.set_len(8 + (hb.len() + pad) as u64 + total_bytes)?;
    }
    let wide_shard = SafeTensorsShard::open(&sparse_path)?;
    let wide_entry = wide_shard.tensors.get("wide.weight").ok_or("missing wide.weight")?;
    let wide_spec = compute_streaming_spectrum(&wide_shard, wide_entry, SLAB_WINDOW_BYTES)?;
    assert!(wide_spec.sketched);
    assert!(wide_spec.sigmas.is_empty());

    // StreamingGramAccumulator must match compute_streaming_spectrum identically on sketched matrices.
    let parity_path = stale_tmp.path().join("gram_parity.safetensors");
    let (p_rows, p_cols) = (80_usize, 128_usize);
    let mut p_vals = Vec::with_capacity(p_rows * p_cols);
    for r in 0..p_rows {
        for c in 0..p_cols {
            p_vals.push(((r * 13 + c * 7) as f32 * 0.1).sin());
        }
    }
    let p_bytes: Vec<u8> = p_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    write_safetensors_fixture(&parity_path, &[("m.weight", Dtype::F32, &[p_rows, p_cols], &p_bytes)], &BTreeMap::new())?;
    let p_shard = SafeTensorsShard::open(&parity_path)?;
    let p_entry = p_shard.tensors.get("m.weight").ok_or("missing m.weight")?;
    let spec_ref = compute_streaming_spectrum(&p_shard, p_entry, SLAB_WINDOW_BYTES)?;
    let mut acc = StreamingGramAccumulator::new(p_rows, p_cols, 4);
    let f64_vals: Vec<f64> = p_vals.iter().map(|&v| f64::from(v)).collect();
    acc.observe_slab(0, 40, &f64_vals[..40 * p_cols]);
    acc.observe_slab(40, 40, &f64_vals[40 * p_cols..]);
    let spec_acc = acc.finish();
    assert_eq!(spec_ref.htsr_alpha_x1000, spec_acc.htsr_alpha_x1000);
    assert!((spec_ref.effective_rank - spec_acc.effective_rank).abs() < 1e-9);

    // OLMo-2-style column-stride row autocorrelation (hidden_dim == 2048) must NOT trigger Philox grid.
    let olmo_rows = 200_usize;
    let olmo_cols = PHILOX_THREADS_PER_SM;
    let mut col_bias = Vec::with_capacity(olmo_cols);
    for c in 0..olmo_cols {
        col_bias.push((((c * 31) % 19) as f64 - 9.0) * 0.08);
    }
    let mut olmo_w = generate_chacha20_normal_weights(99, olmo_rows * olmo_cols, 0.1);
    for r in 0..olmo_rows {
        for c in 0..olmo_cols {
            olmo_w[r * olmo_cols + c] += col_bias[c];
        }
    }
    let olmo_res = detect_philox_sm_grid(&olmo_w, None);
    assert_eq!(olmo_res.signature, PhiloxSmSignature::NotDetected);
    assert!(olmo_res.max_sm_z_score < 3.0, "col-autocorr false positive z={}", olmo_res.max_sm_z_score);

    // 1536-dim column anisotropy aligns with SM=132*2048 = 176*1536 (unlike 130/131/133/134):
    // must NOT trigger false-positive Philox grid regardless of shape hint.
    let qwen15b_rows = 300_usize;
    let qwen15b_cols = 1536_usize;
    let mut q_bias = Vec::with_capacity(qwen15b_cols);
    for c in 0..qwen15b_cols {
        q_bias.push((((c * 29) % 23) as f64 - 11.0) * 0.08);
    }
    let mut q_w = generate_chacha20_normal_weights(77, qwen15b_rows * qwen15b_cols, 0.1);
    for r in 0..qwen15b_rows {
        for c in 0..qwen15b_cols {
            q_w[r * qwen15b_cols + c] += q_bias[c];
        }
    }
    let q_res_1d = detect_philox_sm_grid(&q_w, None);
    assert_eq!(q_res_1d.signature, PhiloxSmSignature::NotDetected);
    assert!(q_res_1d.max_sm_z_score < 3.0, "1536 1D false positive z={}", q_res_1d.max_sm_z_score);
    let q_res_2d = detect_philox_sm_grid_with_row_stride(&q_w, Some(qwen15b_cols), None);
    assert_eq!(q_res_2d.signature, PhiloxSmSignature::NotDetected);
    assert!(q_res_2d.max_sm_z_score < 3.0, "1536 2D false positive z={}", q_res_2d.max_sm_z_score);
    Ok(())
}
