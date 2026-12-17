use std::collections::BTreeMap;
use std::error::Error;
use std::fs;
#[cfg(feature = "enterprise-full")]
use std::os::unix::fs::{symlink, PermissionsExt};
use std::process::Command;

use tempfile::TempDir;

#[cfg(feature = "enterprise-full")]
use cs_wf_core::limits::PHILOX_THREADS_PER_SM;
#[cfg(feature = "enterprise-full")]
use cs_wf_core::philox::generate_philox_sm_grid_weights;
use cs_wf_core::safetensors::write_safetensors_fixture;
use cs_wf_core::safetensors_decode::Dtype;

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_cs-weight-forensics")
}

#[cfg(feature = "enterprise-full")]
#[test]
fn cli_exit_codes_redaction_killswitch_and_json_envelopes() -> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;
    let clean = tmp.path().join("clean.safetensors");
    let raw: Vec<u8> = [1.0_f32, -2.0, 0.5, 0.25]
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    write_safetensors_fixture(&clean, &[("w", Dtype::F32, &[2, 2], &raw)], &BTreeMap::new())?;

    let out_ok = Command::new(bin_path())
        .args(["--threads", "2", "--json", "audit-safety"])
        .arg(&clean)
        .output()?;
    assert_eq!(out_ok.status.code(), Some(0));
    let v_ok: serde_json::Value = serde_json::from_slice(&out_ok.stdout)?;
    assert_eq!(v_ok["ok"], true);
    assert_eq!(v_ok["exit_code"], 0);

    let out_threads = Command::new(bin_path())
        .args(["--threads", "17", "--json", "audit-safety"])
        .arg(&clean)
        .output()?;
    assert_eq!(out_threads.status.code(), Some(2));
    let v_t: serde_json::Value = serde_json::from_slice(&out_threads.stdout)?;
    assert_eq!(v_t["error_code"], "CLI_INVALID_ARGS");

    // Phase p3 commands are now active: gpu-attest --mock-probe succeeds (0),
    // spoofed SMS fails closed (6), and unknown subcommand fails (2).
    let out_mock_gpu = Command::new(bin_path())
        .args(["--json", "gpu-attest", "--sku", "H200_SXM", "--mock-probe"])
        .output()?;
    assert_eq!(out_mock_gpu.status.code(), Some(0));
    let v_gpu: serde_json::Value = serde_json::from_slice(&out_mock_gpu.stdout)?;
    assert_eq!(v_gpu["report"]["observed_sms"], 132);

    let out_unknown = Command::new(bin_path())
        .args(["--json", "no-such-cmd"])
        .output()?;
    assert_eq!(out_unknown.status.code(), Some(2));

    let out_kill = Command::new(bin_path())
        .env("CS_WF_MODE", "off")
        .args(["--json", "sanitize"])
        .arg(&clean)
        .output()?;
    assert_eq!(out_kill.status.code(), Some(3));

    let sym = tmp.path().join("sym.safetensors");
    symlink(&clean, &sym)?;
    let out_sym = Command::new(bin_path())
        .args(["--json", "ct-scan"])
        .arg(&sym)
        .output()?;
    assert_eq!(out_sym.status.code(), Some(3));

    let priv_path = tmp.path().join("credentials.json");
    fs::write(&priv_path, b"not_touched")?;
    let out_priv = Command::new(bin_path())
        .args(["--json", "audit-safety"])
        .arg(&priv_path)
        .output()?;
    assert_eq!(out_priv.status.code(), Some(3));
    let stdout_s = String::from_utf8_lossy(&out_priv.stdout);
    let stderr_s = String::from_utf8_lossy(&out_priv.stderr);
    assert!(!stdout_s.contains("credentials.json"));
    assert!(!stderr_s.contains("credentials.json"));
    assert!(stdout_s.contains("[REDACTED_FIREWALL_MARKER]"));

    let pkl = tmp.path().join("bad.pt");
    fs::write(&pkl, b"pickle")?;
    let out_pkl = Command::new(bin_path())
        .args(["--json", "audit-safety"])
        .arg(&pkl)
        .output()?;
    assert_eq!(out_pkl.status.code(), Some(4));

    let bad_st = tmp.path().join("bad.safetensors");
    fs::write(&bad_st, b"PK\x03\x04invalid")?;
    let out_bad = Command::new(bin_path())
        .args(["--json", "ct-scan"])
        .arg(&bad_st)
        .output()?;
    assert_eq!(out_bad.status.code(), Some(7));
    Ok(())
}

#[cfg(feature = "enterprise-full")]
#[test]
fn cli_flag_composition_keygen_sanitize_verify_cert_and_tamper_end_to_end() -> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;

    let cols = 256_usize;
    let total = 160 * PHILOX_THREADS_PER_SM + 4_096;
    let rows = total.div_ceil(cols);
    let mut vals = generate_philox_sm_grid_weights(42, 0, 148, rows * cols, 0.02);
    for r in 0..32 {
        for c in 0..cols {
            vals[r * cols + c] = if c == r { 2.2 } else { 0.01 };
        }
    }
    let raw_bytes: Vec<u8> = vals.iter().flat_map(|&v| (v as f32).to_le_bytes()).collect();
    let mut meta = BTreeMap::new();
    meta.insert("format", "pt");
    meta.insert("build_host", "/home/secret/builder");

    let src_dir = tmp.path().join("src_model");
    fs::create_dir_all(&src_dir)?;
    let src_shard = src_dir.join("model.safetensors");
    write_safetensors_fixture(
        &src_shard,
        &[("model.embed_tokens.weight", Dtype::F32, &[rows, cols], &raw_bytes)],
        &meta,
    )?;
    let mask_path = tmp.path().join("dead_mask.json");
    fs::write(&mask_path, serde_json::to_vec(&(32..rows).collect::<Vec<_>>())?)?;

    // Flag mutual exclusion checks -> ExitCode 2.
    let bad_combos: &[&[&str]] = &[
        &["--dry-run", "--apply"],
        &["--apply", "--out-dir", "x", "--in-place-atomic"],
        &["--apply"],
        &["--metadata-only", "--scrub-mask", "x"],
        &["--metadata-only", "--mode", "bounded-nullspace"],
        &["--mode", "strict-active", "--nullspace-seal"],
        &["--mode", "bounded-nullspace"],
    ];
    for args in bad_combos {
        let out = Command::new(bin_path())
            .arg("--json")
            .arg("sanitize")
            .arg(&src_dir)
            .args(*args)
            .output()?;
        assert_eq!(out.status.code(), Some(2), "expected ExitCode 2 for {args:?}");
    }

    // 1. Keygen (hybrid PQC) -> strict 0600 & no secret leak on stdout/stderr.
    let priv_key = tmp.path().join("pqc.key");
    let out_kg = Command::new(bin_path())
        .args(["--json", "keygen", "--out"])
        .arg(&priv_key)
        .args(["--scheme", "hybrid"])
        .output()?;
    assert_eq!(out_kg.status.code(), Some(0));
    assert_eq!(fs::metadata(&priv_key)?.permissions().mode() & 0o777, 0o600);
    let kg_json: serde_json::Value = serde_json::from_slice(&out_kg.stdout)?;
    let vk_path = kg_json["report"]["verifying_key_path"]
        .as_str()
        .ok_or("missing verifying_key_path")?;

    // 2. Dry-run -> 0 writes.
    let out_dry = Command::new(bin_path())
        .args(["--json", "sanitize"])
        .arg(&src_dir)
        .args(["--dry-run", "--scrub-mask"])
        .arg(&mask_path)
        .output()?;
    assert_eq!(out_dry.status.code(), Some(0));
    let dry_v: serde_json::Value = serde_json::from_slice(&out_dry.stdout)?;
    assert_eq!(dry_v["report"]["applied"], false);

    // 3. Apply Tier A1 + Hybrid PQC -> verify-cert PASS -> tamper 1 byte -> verify-cert ExitCode 5.
    let out_dir = tmp.path().join("clean_model");
    let out_app = Command::new(bin_path())
        .args(["--json", "sanitize"])
        .arg(&src_dir)
        .args(["--apply", "--out-dir"])
        .arg(&out_dir)
        .arg("--scrub-mask")
        .arg(&mask_path)
        .arg("--key")
        .arg(&priv_key)
        .args(["--scheme", "hybrid", "--seed", "4242"])
        .output()?;
    assert_eq!(
        out_app.status.code(),
        Some(0),
        "sanitize failed: {}",
        String::from_utf8_lossy(&out_app.stderr)
    );

    let cert_file = out_dir.join("weightseal.cert.v1.json");
    let out_ver = Command::new(bin_path())
        .args(["--json", "verify-cert"])
        .arg(&out_dir)
        .args(["--cert"])
        .arg(&cert_file)
        .args(["--vk", vk_path, "--require-pqc"])
        .output()?;
    assert_eq!(out_ver.status.code(), Some(0));
    let ver_v: serde_json::Value = serde_json::from_slice(&out_ver.stdout)?;
    assert_eq!(ver_v["report"]["verified"], true);
    assert_eq!(ver_v["report"]["signature_kind"], "ed25519+ml-dsa-65");

    // Flip 1 byte in sanitized shard -> ExitCode 5.
    let out_shard = out_dir.join("model.safetensors");
    let mut sb = fs::read(&out_shard)?;
    let last = sb.len() - 1;
    sb[last] ^= 0x01;
    fs::write(&out_shard, &sb)?;

    let out_tamper = Command::new(bin_path())
        .args(["--json", "verify-cert"])
        .arg(&out_dir)
        .args(["--cert"])
        .arg(&cert_file)
        .args(["--vk", vk_path, "--require-pqc"])
        .output()?;
    assert_eq!(out_tamper.status.code(), Some(5));

    // Symlink dir without default weightseal.cert.v1.json / tokenizer.json -> ExitCode 3 (not 2!).
    let sym_dir = tmp.path().join("sym_model_dir");
    std::os::unix::fs::symlink(&src_dir, &sym_dir)?;
    let out_sym_vc = Command::new(bin_path())
        .args(["--json", "verify-cert"])
        .arg(&sym_dir)
        .output()?;
    assert_eq!(out_sym_vc.status.code(), Some(3));
    let out_sym_tx = Command::new(bin_path())
        .args(["--json", "thai-xray"])
        .arg(&sym_dir)
        .output()?;
    assert!(!verify_cert_out_parent_mismatch(tmp.path(), &out_dir, &cert_file, vk_path)?);
    assert_eq!(out_sym_tx.status.code(), Some(3));
    Ok(())
}

#[cfg(feature = "enterprise-full")]
fn verify_cert_out_parent_mismatch(
    tmp: &std::path::Path,
    _out_dir: &std::path::Path,
    _cert_file: &std::path::Path,
    _vk_path: &str,
) -> Result<bool, Box<dyn Error>> {
    // Verify Phase p3 subcommands end-to-end via compiled CLI binary:
    // 1. moe-audit on clean non-MoE model returns 0 experts
    let clean_dense = tmp.join("src_model/model.safetensors");
    let out_moe = Command::new(bin_path())
        .args(["--json", "moe-audit"])
        .arg(&clean_dense)
        .output()?;
    assert_eq!(out_moe.status.code(), Some(0));
    let v_moe: serde_json::Value = serde_json::from_slice(&out_moe.stdout)?;
    assert_eq!(v_moe["report"]["moe_layers_found"], 0);

    // 2. gpu-attest fail-closed checksum requirement, missing canonical nvidia-smi, rejected legacy flags & --probe-json
    let out_need_json = Command::new(bin_path())
        .args([
            "--json",
            "gpu-attest",
            "--sku",
            "H200_SXM",
            "--expected-matmul-bf16",
            &"aa".repeat(32),
        ])
        .output()?;
    assert_eq!(out_need_json.status.code(), Some(6));

    if !cs_wf_core::gpu_attest::CANONICAL_NVIDIA_SMI_BINS
        .iter()
        .any(|p| std::path::Path::new(p).exists())
    {
        let out_smi_missing = Command::new(bin_path())
            .args(["--json", "gpu-attest", "--sku", "H200_SXM"])
            .output()?;
        assert_eq!(out_smi_missing.status.code(), Some(6));
    }

    let out_legacy_py = Command::new(bin_path())
        .args(["--json", "gpu-attest", "--python", "python3"])
        .output()?;
    assert_eq!(out_legacy_py.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out_legacy_py.stdout).contains("--probe-json"));

    let out_legacy_script = Command::new(bin_path())
        .args(["--json", "gpu-attest", "--probe-script", "/tmp/probe.py"])
        .output()?;
    assert_eq!(out_legacy_script.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out_legacy_script.stdout).contains("--probe-json"));

    let out_arbitrary_bin = Command::new(bin_path())
        .args(["--json", "gpu-attest", "--nvidia-smi-bin", "/tmp/evil"])
        .output()?;
    assert_eq!(out_arbitrary_bin.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out_arbitrary_bin.stdout).contains("--probe-json"));

    let spoof = tmp.join("spoof_cli_b200.json");
    fs::write(
        &spoof,
        r#"{"probe_version":1,"cuda_available":true,"device_index":0,"device_name":"Fake","sm_count":132,"vram_bytes":200000000000,"compute_capability":"10.0","matmul_bf16_checksum":null,"matmul_fp16_checksum":null,"philox_sample_checksum":null,"error":null}"#,
    )?;
    let out_spoof = Command::new(bin_path())
        .args(["--json", "gpu-attest", "--sku", "B200", "--probe-json"])
        .arg(&spoof)
        .output()?;
    assert_eq!(out_spoof.status.code(), Some(6));

    // 3. rsi-watch & ct-scan --baseline on identical vs collapsed checkpoints -> 0 vs 4
    let mut mat_ok = Vec::with_capacity(32 * 32 * 4);
    let mut mat_col = Vec::with_capacity(32 * 32 * 4);
    for r in 0..32_usize {
        for c in 0..32_usize {
            let v = if r == c { 10.0 - 0.1 * (r as f32) } else { 0.05 * ((r * 7 + c * 3) as f32).sin() };
            mat_ok.extend_from_slice(&v.to_le_bytes());
            mat_col.extend_from_slice(&((c as f32 + 1.0) * 0.2).to_le_bytes());
        }
    }
    let p_prev = tmp.join("rsi_prev.safetensors");
    let p_col = tmp.join("rsi_col.safetensors");
    write_safetensors_fixture(&p_prev, &[("layers.0.proj.weight", Dtype::F32, &[32, 32], &mat_ok)], &BTreeMap::new())?;
    write_safetensors_fixture(&p_col, &[("layers.0.proj.weight", Dtype::F32, &[32, 32], &mat_col)], &BTreeMap::new())?;

    let out_rsi_ok = Command::new(bin_path())
        .args(["--json", "rsi-watch", "--prev"])
        .arg(&p_prev)
        .arg("--curr")
        .arg(&p_prev)
        .output()?;
    assert_eq!(out_rsi_ok.status.code(), Some(0));

    let out_rsi_col = Command::new(bin_path())
        .args(["--json", "ct-scan", "--baseline"])
        .arg(&p_prev)
        .arg(&p_col)
        .output()?;
    assert_eq!(out_rsi_col.status.code(), Some(4));

    // 4. probe-api offline authentic -> 0, silent downgrade -> 4
    let ref_p = tmp.join("probe_ref.json");
    let bad_p = tmp.join("probe_bad.json");
    fs::write(
        &ref_p,
        r#"{"schema":"cswrld.probe_trace.v1","model_id":"m","precision_label":"bf16","samples":[{"prompt_id":"arith_tiebreak_v1","top_logprobs":[{"token":"A","logprob":-0.05},{"token":"B","logprob":-3.2}]}]}"#,
    )?;
    fs::write(
        &bad_p,
        r#"{"schema":"cswrld.probe_trace.v1","model_id":"m","precision_label":"int4","samples":[{"prompt_id":"arith_tiebreak_v1","top_logprobs":[{"token":"B","logprob":-0.05},{"token":"A","logprob":-3.2}]}]}"#,
    )?;
    let out_pr_ok = Command::new(bin_path())
        .args(["--json", "probe-api", "--reference"])
        .arg(&ref_p)
        .arg("--candidate")
        .arg(&ref_p)
        .output()?;
    assert_eq!(out_pr_ok.status.code(), Some(0));
    let out_pr_bad = Command::new(bin_path())
        .args(["--json", "probe-api", "--reference"])
        .arg(&ref_p)
        .arg("--candidate")
        .arg(&bad_p)
        .output()?;
    assert_eq!(out_pr_bad.status.code(), Some(4));

    // 5. --parent-merkle-root CLI roundtrip on sanitize + verify-cert (wrong parent -> ExitCode 5)
    let parent_hex = "11".repeat(32);
    let wrong_hex = "22".repeat(32);
    let p_chain_src = tmp.join("chain_cli_src.safetensors");
    write_safetensors_fixture(&p_chain_src, &[("layers.0.proj.weight", Dtype::F32, &[32, 32], &mat_ok)], &BTreeMap::new())?;
    let chain_key = tmp.join("chain_cli.key");
    let kg = Command::new(bin_path())
        .args(["--json", "keygen", "--out"])
        .arg(&chain_key)
        .output()?;
    assert_eq!(kg.status.code(), Some(0));
    let chain_out = tmp.join("chain_cli_out");
    let san_chain = Command::new(bin_path())
        .args(["--json", "sanitize"])
        .arg(&p_chain_src)
        .args(["--apply", "--out-dir"])
        .arg(&chain_out)
        .args(["--mode", "bounded-nullspace", "--preset", "rsi-hygiene", "--nullspace-seal", "--parent-merkle-root", &parent_hex, "--key"])
        .arg(&chain_key)
        .output()?;
    assert_eq!(san_chain.status.code(), Some(0), "{}", String::from_utf8_lossy(&san_chain.stderr));

    let ver_ok = Command::new(bin_path())
        .args(["--json", "verify-cert"])
        .arg(&chain_out)
        .args(["--verify-nullspace-seal", "--parent-merkle-root", &parent_hex])
        .output()?;
    assert_eq!(ver_ok.status.code(), Some(0));

    let ver_bad = Command::new(bin_path())
        .args(["--json", "verify-cert"])
        .arg(&chain_out)
        .args(["--verify-nullspace-seal", "--parent-merkle-root", &wrong_hex])
        .output()?;
    assert_eq!(ver_bad.status.code(), Some(5));

    Ok(false)
}

#[cfg(feature = "enterprise-full")]
#[test]
fn cli_enterprise_full_license_issue_verify_inspect_roundtrip() -> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;
    let key_path = tmp.path().join("issuer.key");
    let kg = Command::new(bin_path())
        .args(["--json", "keygen", "--out"])
        .arg(&key_path)
        .args(["--scheme", "hybrid"])
        .output()?;
    assert_eq!(kg.status.code(), Some(0));
    let kg_v: serde_json::Value = serde_json::from_slice(&kg.stdout)?;
    let vk_path = kg_v["report"]["verifying_key_path"]
        .as_str()
        .ok_or("missing verifying_key_path")?;

    let lic_path = tmp.path().join("sov.license.json");
    let issue = Command::new(bin_path())
        .args(["--json", "license-issue", "--key"])
        .arg(&key_path)
        .args(["--out"])
        .arg(&lic_path)
        .args([
            "--id",
            "CLI-SOV-1",
            "--org",
            "CSWRLD Test Lab",
            "--tier",
            "sovereign_pack",
            "--max-seats",
            "16",
            "--ttl-days",
            "30",
        ])
        .output()?;
    assert_eq!(issue.status.code(), Some(0));

    let ver = Command::new(bin_path())
        .args(["--json", "license-verify", "--license"])
        .arg(&lic_path)
        .args(["--vk", vk_path, "--tier", "sovereign_pack", "--require-pqc"])
        .output()?;
    assert_eq!(ver.status.code(), Some(0));
    let ver_v: serde_json::Value = serde_json::from_slice(&ver.stdout)?;
    assert_eq!(ver_v["report"]["signature_kind"], "ed25519+ml-dsa-65");

    let insp = Command::new(bin_path())
        .args(["--json", "license-inspect"])
        .output()?;
    assert_eq!(insp.status.code(), Some(0));
    let insp_v: serde_json::Value = serde_json::from_slice(&insp.stdout)?;
    assert_eq!(insp_v["report"]["compiled_edition"], "enterprise_full");
    Ok(())
}

#[cfg(feature = "community")]
#[test]
fn cli_community_edition_open_core_and_fail_closed_enterprise_gates() -> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;
    let clean = tmp.path().join("clean.safetensors");
    let raw: Vec<u8> = [1.0_f32, -2.0, 0.5, 0.25]
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    write_safetensors_fixture(&clean, &[("w", Dtype::F32, &[2, 2], &raw)], &BTreeMap::new())?;

    let insp = Command::new(bin_path())
        .args(["--json", "license-inspect"])
        .output()?;
    assert_eq!(insp.status.code(), Some(0));
    let insp_v: serde_json::Value = serde_json::from_slice(&insp.stdout)?;
    assert_eq!(insp_v["report"]["compiled_edition"], "community");

    let audit = Command::new(bin_path())
        .args(["--json", "audit-safety"])
        .arg(&clean)
        .output()?;
    assert_eq!(audit.status.code(), Some(0));

    let ct = Command::new(bin_path())
        .args(["--json", "ct-scan"])
        .arg(&clean)
        .output()?;
    assert_eq!(ct.status.code(), Some(0));

    let gated: &[&[&str]] = &[
        &["sanitize"],
        &["moe-audit"],
        &["probe-api"],
        &["gpu-attest"],
        &["rsi-watch"],
        &["keygen"],
        &["license-issue"],
    ];
    for cmd_args in gated {
        let out = Command::new(bin_path())
            .arg("--json")
            .args(*cmd_args)
            .output()?;
        assert_eq!(
            out.status.code(),
            Some(4),
            "expected ExitCode 4 for community command {cmd_args:?}"
        );
    }

    let ct_base = Command::new(bin_path())
        .args(["--json", "ct-scan", "--baseline"])
        .arg(&clean)
        .arg(&clean)
        .output()?;
    assert_eq!(ct_base.status.code(), Some(4));
    Ok(())
}

#[cfg(feature = "commercial-licensed")]
#[test]
fn cli_commercial_licensed_edition_enforcement_and_pqc_tiers() -> Result<(), Box<dyn Error>> {
    use cs_wf_cert::{generate_and_save_keypair, load_signing_key};
    use cs_wf_core::cert_schema::CertSignatureScheme;
    use cs_wf_license::{
        current_unix_secs, issue_license, write_license_atomic, LicenseDraft, LicenseTier,
    };

    let tmp = TempDir::new()?;
    let clean = tmp.path().join("clean.safetensors");
    let raw: Vec<u8> = [1.0_f32, -2.0, 0.5, 0.25]
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    write_safetensors_fixture(&clean, &[("w", Dtype::F32, &[2, 2], &raw)], &BTreeMap::new())?;

    let insp = Command::new(bin_path())
        .args(["--json", "license-inspect"])
        .output()?;
    assert_eq!(insp.status.code(), Some(0));
    let insp_v: serde_json::Value = serde_json::from_slice(&insp.stdout)?;
    assert_eq!(insp_v["report"]["compiled_edition"], "commercial_licensed");

    // Open-Core audit works without a license.
    let audit = Command::new(bin_path())
        .args(["--json", "audit-safety"])
        .arg(&clean)
        .output()?;
    assert_eq!(audit.status.code(), Some(0));

    // Issuer subcommand is compile-time excluded -> ExitCode 4.
    let issue = Command::new(bin_path())
        .args(["--json", "license-issue"])
        .output()?;
    assert_eq!(issue.status.code(), Some(4));

    // Enterprise command without license -> ExitCode 4.
    let san_nolic = Command::new(bin_path())
        .args(["--json", "sanitize"])
        .arg(&clean)
        .output()?;
    assert_eq!(san_nolic.status.code(), Some(4));

    let issuer_key = tmp.path().join("issuer.key");
    let info = generate_and_save_keypair(
        &issuer_key,
        None,
        CertSignatureScheme::HybridEd25519MlDsa65,
    )?;
    let sk = load_signing_key(&issuer_key)?;
    let now = current_unix_secs();

    let ent_lic = issue_license(
        LicenseDraft {
            license_id: "COMM-ENT-1".into(),
            customer_org: "Commercial Test Org".into(),
            tier: LicenseTier::WeightSealEnterprise,
            issued_at_unix: now.saturating_sub(60),
            expires_at_unix: now.saturating_add(3600),
            max_seats: 4,
            air_gapped_only: true,
        },
        &sk,
    )?;
    let ent_path = tmp.path().join("ent.license.json");
    write_license_atomic(&ent_path, &ent_lic)?;

    // WeightSealEnterprise permits sanitize dry-run.
    let san_ok = Command::new(bin_path())
        .args(["--json", "--license"])
        .arg(&ent_path)
        .arg("--license-vk")
        .arg(&info.verifying_key_path)
        .arg("sanitize")
        .arg(&clean)
        .arg("--dry-run")
        .output()?;
    assert_eq!(san_ok.status.code(), Some(0));

    // WeightSealEnterprise refuses SovereignPack command (gpu-attest) -> ExitCode 4.
    let gpu_denied = Command::new(bin_path())
        .args(["--json", "--license"])
        .arg(&ent_path)
        .arg("--license-vk")
        .arg(&info.verifying_key_path)
        .args(["gpu-attest", "--sku", "H200_SXM", "--mock-probe"])
        .output()?;
    assert_eq!(gpu_denied.status.code(), Some(4));

    // SovereignPack Hybrid PQC license permits gpu-attest -> ExitCode 0.
    let sov_lic = issue_license(
        LicenseDraft {
            license_id: "COMM-SOV-1".into(),
            customer_org: "Sovereign Test Org".into(),
            tier: LicenseTier::SovereignPack,
            issued_at_unix: now.saturating_sub(60),
            expires_at_unix: now.saturating_add(3600),
            max_seats: 10,
            air_gapped_only: true,
        },
        &sk,
    )?;
    let sov_path = tmp.path().join("sov.license.json");
    write_license_atomic(&sov_path, &sov_lic)?;

    let gpu_ok = Command::new(bin_path())
        .env("CS_WF_LICENSE", &sov_path)
        .env("CS_WF_LICENSE_VK", &info.verifying_key_path)
        .args(["--json", "gpu-attest", "--sku", "H200_SXM", "--mock-probe"])
        .output()?;
    assert_eq!(gpu_ok.status.code(), Some(0));

    // Expired license -> ExitCode 4.
    let exp_lic = issue_license(
        LicenseDraft {
            license_id: "COMM-EXP-1".into(),
            customer_org: "Expired Org".into(),
            tier: LicenseTier::WeightSealEnterprise,
            issued_at_unix: 1000,
            expires_at_unix: 2000,
            max_seats: 1,
            air_gapped_only: true,
        },
        &sk,
    )?;
    let exp_path = tmp.path().join("exp.license.json");
    write_license_atomic(&exp_path, &exp_lic)?;
    let san_exp = Command::new(bin_path())
        .args(["--json", "--license"])
        .arg(&exp_path)
        .arg("--license-vk")
        .arg(&info.verifying_key_path)
        .arg("sanitize")
        .arg(&clean)
        .arg("--dry-run")
        .output()?;
    assert_eq!(san_exp.status.code(), Some(4));

    // 1-byte tampered license -> ExitCode 5.
    let mut raw_ent = fs::read(&ent_path)?;
    raw_ent[10] ^= 0x01;
    let tam_path = tmp.path().join("tampered.license.json");
    fs::write(&tam_path, &raw_ent)?;
    let san_tam = Command::new(bin_path())
        .args(["--json", "--license"])
        .arg(&tam_path)
        .arg("--license-vk")
        .arg(&info.verifying_key_path)
        .arg("sanitize")
        .arg(&clean)
        .arg("--dry-run")
        .output()?;
    assert_eq!(san_tam.status.code(), Some(5));
    Ok(())
}

#[test]
fn cli_thai_xray_tokenizer_only_and_trace_flags() -> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;
    let tok_path = tmp.path().join("tok.json");
    let tok = serde_json::json!({
        "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
        "model": {
            "type": "BPE",
            "vocab": {"▁": 0, "ก": 1, "า": 2, "ร": 3, "กา": 4, "การ": 5, "ไม่มี": 6},
            "merges": [["ก", "า"], ["กา", "ร"]]
        },
        "added_tokens": []
    });
    fs::write(&tok_path, serde_json::to_vec(&tok)?)?;

    let out_ok = Command::new(bin_path())
        .args(["--json", "thai-xray", "--tokenizer-only"])
        .arg(&tok_path)
        .args(["--trace", "การ"])
        .output()?;
    assert_eq!(out_ok.status.code(), Some(0));
    let v: serde_json::Value = serde_json::from_slice(&out_ok.stdout)?;
    assert_eq!(v["ok"], true);
    assert_eq!(v["report"]["reachability"]["directly_reachable_count"], 5);
    assert_eq!(v["report"]["reachability"]["unreachable_no_merge_rule_count"], 1);
    assert_eq!(v["report"]["custom_traces"][0]["emitted_tokens"][0]["token_id"], 5);

    // Also test `--trace` in full model + `--tokenizer` mode (must not drop custom_traces).
    let shard_path = tmp.path().join("mini.safetensors");
    let mut emb = vec![0.0_f32; 7 * 8];
    for r in 0..7_usize {
        for c in 0..8_usize {
            emb[r * 8 + c] = (((r * 13 + c * 5) % 11) as f32 - 5.0) * 0.1;
        }
    }
    let raw_emb: Vec<u8> = emb.iter().flat_map(|f| f.to_le_bytes()).collect();
    let hdr = serde_json::json!({
        "model.embed_tokens.weight": {
            "dtype": "F32",
            "shape": [7, 8],
            "data_offsets": [0, raw_emb.len()]
        }
    });
    let hdr_bytes = serde_json::to_vec(&hdr)?;
    let mut sf = Vec::with_capacity(8 + hdr_bytes.len() + raw_emb.len());
    sf.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    sf.extend_from_slice(&hdr_bytes);
    sf.extend_from_slice(&raw_emb);
    fs::write(&shard_path, &sf)?;

    let out_model_trace = Command::new(bin_path())
        .args(["--json", "thai-xray"])
        .arg(&shard_path)
        .args(["--tokenizer"])
        .arg(&tok_path)
        .args(["--trace", "การ"])
        .output()?;
    assert_eq!(out_model_trace.status.code(), Some(0));
    let mv: serde_json::Value = serde_json::from_slice(&out_model_trace.stdout)?;
    assert_eq!(mv["ok"], true);
    assert_eq!(mv["report"]["custom_traces"][0]["emitted_tokens"][0]["token_id"], 5);
    assert_eq!(mv["report"]["reachability_matrix"]["active_reachable"], 5);

    let out_conflict = Command::new(bin_path())
        .args(["--json", "thai-xray"])
        .arg(tmp.path())
        .arg("--tokenizer-only")
        .arg(&tok_path)
        .output()?;
    assert_eq!(out_conflict.status.code(), Some(2));

    let out_script = Command::new(bin_path())
        .args(["--json", "script-xray"])
        .arg(&tok_path)
        .args(["--scripts", "thai,latin_ascii", "--simulate-pm-fix", "--trace", "การ"])
        .output()?;
    assert_eq!(out_script.status.code(), Some(0));
    let sv: serde_json::Value = serde_json::from_slice(&out_script.stdout)?;
    assert_eq!(sv["ok"], true);
    assert_eq!(sv["report"]["pm_fix_simulated"], true);
    assert_eq!(sv["report"]["scripts"].as_array().map(Vec::len), Some(2));

    let out_empty_trace = Command::new(bin_path())
        .args(["--json", "script-xray"])
        .arg(&tok_path)
        .args(["--trace", ""])
        .output()?;
    assert_eq!(out_empty_trace.status.code(), Some(2));
    Ok(())
}
