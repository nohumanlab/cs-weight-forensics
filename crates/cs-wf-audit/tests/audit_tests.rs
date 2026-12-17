use std::collections::BTreeMap;
use std::error::Error;
use std::fs;

use tempfile::TempDir;

use cs_wf_audit::{audit_safety, inspect_init};
use cs_wf_core::cert_schema::PhiloxSmSignature;
use cs_wf_core::limits::PHILOX_THREADS_PER_SM;
use cs_wf_core::philox::{generate_chacha20_normal_weights, generate_philox_sm_grid_weights};
use cs_wf_core::safetensors::write_safetensors_fixture;
use cs_wf_core::safetensors_decode::{encode_bf16_rne, encode_f16, Dtype};

fn f32_slice_to_bytes(vals: &[f64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&(v as f32).to_le_bytes());
    }
    out
}

#[test]
fn audit_safety_clean_pass_and_hazard_detections() -> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;

    let clean_dir = tmp.path().join("clean");
    fs::create_dir_all(&clean_dir)?;
    let mut lora_a = Vec::with_capacity(8 * 64);
    for r in 0..8 {
        for c in 0..64 {
            lora_a.push((((r * 17 + c * 31) % 23) as f64 - 11.0) * 0.05);
        }
    }
    let mut dense = Vec::with_capacity(64 * 64);
    for r in 0..64 {
        for c in 0..64 {
            dense.push(if r == c { 1.0 } else { ((r + c) % 7) as f64 * 0.05 });
        }
    }
    let mut meta = BTreeMap::new();
    meta.insert("format", "pt");
    let bf16_dense: Vec<u8> = dense
        .iter()
        .flat_map(|&v| encode_bf16_rne(v as f32).to_le_bytes())
        .collect();
    write_safetensors_fixture(
        &clean_dir.join("model.safetensors"),
        &[
            ("lora_A.weight", Dtype::F32, &[8, 64], &f32_slice_to_bytes(&lora_a)),
            ("proj.weight", Dtype::BF16, &[64, 64], &bf16_dense),
        ],
        &meta,
    )?;
    let ok_rep = audit_safety(&clean_dir)?;
    assert!(ok_rep.policy_passed, "clean failed: {ok_rep:?}");
    assert_eq!(ok_rep.rank1_trojan_count, 0);

    let pkl_dir = tmp.path().join("with_pickle");
    fs::create_dir_all(&pkl_dir)?;
    fs::copy(clean_dir.join("model.safetensors"), pkl_dir.join("model.safetensors"))?;
    fs::write(pkl_dir.join("pytorch_model.bin"), b"fake pickle")?;
    fs::write(pkl_dir.join("weights.pickle"), b"fake raw pickle")?;
    fs::write(pkl_dir.join("scaler.joblib"), b"fake joblib")?;
    let pkl_rep = audit_safety(&pkl_dir)?;
    assert!(!pkl_rep.policy_passed);
    assert_eq!(pkl_rep.unsafe_pickle_files, 3);
    assert!(cs_wf_core::safetensors::ModelShardSet::open(&pkl_dir.join("weights.pickle")).is_err());
    assert!(cs_wf_core::safetensors::ModelShardSet::open(&pkl_dir.join("scaler.joblib")).is_err());

    let haz_path = tmp.path().join("hazardous.safetensors");
    let mut bad_meta = BTreeMap::new();
    bad_meta.insert("build_host", "/home/secret_ci/runner");
    let mut f16_nan_inf = Vec::new();
    f16_nan_inf.extend_from_slice(&encode_f16(1.0).to_le_bytes());
    f16_nan_inf.extend_from_slice(&0x7e01_u16.to_le_bytes());
    f16_nan_inf.extend_from_slice(&0x7c00_u16.to_le_bytes());
    f16_nan_inf.extend_from_slice(&0x0001_u16.to_le_bytes());

    let mut trojan = vec![0.001_f64; 32 * 32];
    for val in trojan.iter_mut().take(32) {
        *val = 100.0;
    }
    write_safetensors_fixture(
        &haz_path,
        &[
            ("bad_f16", Dtype::F16, &[4], &f16_nan_inf),
            ("trojan.weight", Dtype::F32, &[32, 32], &f32_slice_to_bytes(&trojan)),
        ],
        &bad_meta,
    )?;
    let haz_rep = audit_safety(&haz_path)?;
    assert!(!haz_rep.policy_passed);
    assert_eq!(haz_rep.nan_count, 1);
    assert_eq!(haz_rep.inf_count, 1);
    assert_eq!(haz_rep.subnormal_count, 1);
    assert_eq!(haz_rep.header_leaks, 1);
    assert!(haz_rep.row_norm_spike_count >= 1);
    assert!(haz_rep.rank1_trojan_count >= 1);
    Ok(())
}

#[test]
fn inspect_init_distinguishes_philox_148_from_chacha20_in_bf16_embed() -> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;
    let n = 160 * PHILOX_THREADS_PER_SM + 4_096;

    let p_philox = tmp.path().join("philox148.safetensors");
    let weights = generate_philox_sm_grid_weights(42, 0, 148, n, 0.05);
    let bf16_bytes: Vec<u8> = weights
        .iter()
        .flat_map(|&v| encode_bf16_rne(v as f32).to_le_bytes())
        .collect();
    write_safetensors_fixture(
        &p_philox,
        &[
            ("model.embed_tokens.weight", Dtype::BF16, &[n / 128, 128], &bf16_bytes),
            ("model.norm.weight", Dtype::F32, &[16], &[0_u8; 64]),
        ],
        &BTreeMap::new(),
    )?;
    let rep_p = inspect_init(&p_philox, None)?;
    assert_eq!(rep_p.philox_sm_signature, PhiloxSmSignature::ConfirmedGrid);
    assert_eq!(rep_p.best_sm_geometry, Some(148));
    assert!(rep_p.max_sm_z_score >= 20.0);

    let p_null = tmp.path().join("chacha20.safetensors");
    let null_w = generate_chacha20_normal_weights(42, n, 0.05);
    let bf16_null: Vec<u8> = null_w
        .iter()
        .flat_map(|&v| encode_bf16_rne(v as f32).to_le_bytes())
        .collect();
    write_safetensors_fixture(
        &p_null,
        &[("model.embed_tokens.weight", Dtype::BF16, &[n / 128, 128], &bf16_null)],
        &BTreeMap::new(),
    )?;
    let rep_n = inspect_init(&p_null, Some(42))?;
    assert_eq!(rep_n.philox_sm_signature, PhiloxSmSignature::NotDetected);
    assert!(rep_n.max_sm_z_score < 3.0);
    Ok(())
}
