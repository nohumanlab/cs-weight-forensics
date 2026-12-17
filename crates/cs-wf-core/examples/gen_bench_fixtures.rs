#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

//! Pure-Rust deterministic synthetic benchmark fixture generator (`CS-WeightForensics Spec`, `Pure-Rust Policy`).
//!
//! Generates the synthetic `.safetensors`, `tokenizer.json`, `dead_mask.json`, and `probe-api`
//! reference/candidate trace fixtures referenced in `docs/benchmarks-case-study.md` without
//! external Python or shell scripts.

use std::collections::BTreeMap;
use std::error::Error;
use std::path::{Path, PathBuf};

use cs_wf_core::fs_safe::{
    create_staged_file_nofollow, ensure_dir_nofollow, write_bytes_atomic_nofollow,
};
use cs_wf_core::limits::{
    find_forbidden_path_marker, PHILOX_CANDIDATE_SM_COUNTS, PHILOX_THREADS_PER_SM,
    PROBE_MAX_BANK_PROMPTS, SLAB_WINDOW_BYTES,
};
use cs_wf_core::philox::{generate_chacha20_normal_weights, generate_philox_sm_grid_weights};
use cs_wf_core::safetensors::write_safetensors_fixture;
use cs_wf_core::safetensors_decode::{encode_bf16_rne, Dtype};

/// Embedding row count (`1_296 * 256 = 331_776` weights > `152 * 2_048 = 311_296`, guaranteeing
/// full SM-grid coverage across all `PHILOX_CANDIDATE_SM_COUNTS` with zero clipping).
const PHILOX_ROWS: usize = 1_296;
/// Embedding hidden width matching a standard compact transformer projection tile (`256`).
const PHILOX_COLS: usize = 256;
/// Deterministic `Philox4x32-10` / `ChaCha20` RNG seed used across synthetic benchmark docs.
const PHILOX_SEED: u64 = 42;
/// Standard normal init sigma (`0.02`) matching standard transformer weight initialization.
const PHILOX_STDDEV: f64 = 0.02;

/// Target GPU SM count (`148` = Blackwell B200/B300) embedded in `sanitize_src.safetensors`.
const SANITIZE_PHILOX_SM: usize = 148;
/// Number of active vocabulary rows preserved verbatim during `Tier A1` / `Tier B` sanitization.
const SANITIZE_ACTIVE_ROWS: usize = 32;
/// Square MLP projection dimension (`32x32`) hosting a synthetic rank-1 trojan spike in row `0`.
const SANITIZE_TROJAN_DIM: usize = 32;
/// Square projection dimension (`128x128`) providing an invariant nullspace for `Tier B` sealing.
const SANITIZE_SEAL_DIM: usize = 128;

/// Hard upper bound on synthetic `thai-xray` vocabulary rows so fixtures stay within 1 `SLAB_WINDOW_BYTES`.
const MAX_THAI_XRAY_VOCAB_ROWS: usize = 16_384;
/// Hard upper bound on synthetic `thai-xray` hidden width (`16_384`), preventing unbounded dimension inputs.
const MAX_THAI_XRAY_HIDDEN_DIM: usize = 16_384;
/// Default synthetic `thai-xray` vocabulary row count (`4_096` tokens, `2 MiB` in `BF16`).
const THAI_XRAY_VOCAB_ROWS: usize = 4_096;
/// Default synthetic `thai-xray` hidden width (`256`, matching `PHILOX_COLS`).
const THAI_XRAY_HIDDEN_DIM: usize = 256;
/// Number of Thai-script token entries (`ไทย_0..511`) seeded in `tokenizer.json`.
const THAI_XRAY_THAI_ROWS: usize = 512;
/// Active non-zero Thai token rows (`0..128`); remaining `384` (`7,500 bps`) are exact zero dead rows.
const THAI_XRAY_ACTIVE_THAI_ROWS: usize = 128;
/// Row count of the trailing `1 * SLAB_WINDOW_BYTES` (`16 MiB`) `U8` decoy MLP tensor skipped by selective seek.
const THAI_XRAY_DECOY_ROWS: usize = 1_024;
/// Column count derived from `SLAB_WINDOW_BYTES / THAI_XRAY_DECOY_ROWS` (`16_384`) for an exact `16 MiB` decoy slab.
const THAI_XRAY_DECOY_COLS: usize = SLAB_WINDOW_BYTES / THAI_XRAY_DECOY_ROWS;
/// Deterministic fill byte for the `thai-xray` decoy MLP payload.
const THAI_XRAY_DECOY_FILL_BYTE: u8 = 0x11;
/// Wire byte width of `Dtype::BF16` elements (`2` bytes).
const BF16_BYTES_PER_ELEM: usize = std::mem::size_of::<u16>();

/// Number of transformer blocks generated in `moe_16e.safetensors`.
const MOE_LAYERS: usize = 2;
/// Expert count per MoE layer (`0..=8` hot/warm, `9..=11` cold, `12..=13` dead, `14..=15` near-duplicate).
const MOE_EXPERT_COUNT: usize = 16;
/// Router gate hidden width (`32`) per MoE layer.
const MOE_ROUTER_COLS: usize = 32;
/// Square expert `w1` matrix dimension (`64x64` `F32`) per MoE expert.
const MOE_EXPERT_DIM: usize = 64;

/// Forced-choice micro-probe bank prompt IDs bounded by `PROBE_MAX_BANK_PROMPTS` (`<= 5`).
const PROBE_PROMPT_IDS: [&str; PROBE_MAX_BANK_PROMPTS] = [
    "arith_tiebreak_v1",
    "json_schema_bool_v1",
    "thai_tonal_pair_v1",
    "code_offbyone_v1",
    "logic_modus_tollens_v1",
];

const _: () = assert!(PHILOX_ROWS * PHILOX_COLS >= 152 * PHILOX_THREADS_PER_SM);
const _: () = assert!(SANITIZE_ACTIVE_ROWS <= PHILOX_ROWS);
const _: () = assert!(MOE_EXPERT_COUNT == 16);
const _: () = assert!(MOE_EXPERT_DIM * MOE_EXPERT_DIM * std::mem::size_of::<f32>() <= SLAB_WINDOW_BYTES);
const _: () = assert!(THAI_XRAY_VOCAB_ROWS <= MAX_THAI_XRAY_VOCAB_ROWS);
const _: () = assert!(THAI_XRAY_HIDDEN_DIM <= MAX_THAI_XRAY_HIDDEN_DIM);
const _: () = assert!(
    THAI_XRAY_ACTIVE_THAI_ROWS <= THAI_XRAY_THAI_ROWS
        && THAI_XRAY_THAI_ROWS <= THAI_XRAY_VOCAB_ROWS
);
const _: () = assert!(
    THAI_XRAY_VOCAB_ROWS * THAI_XRAY_HIDDEN_DIM * BF16_BYTES_PER_ELEM <= SLAB_WINDOW_BYTES
);
const _: () = assert!(THAI_XRAY_DECOY_ROWS * THAI_XRAY_DECOY_COLS == SLAB_WINDOW_BYTES);

fn validate_out_dir_arg(raw: &str) -> Result<PathBuf, Box<dyn Error>> {
    if raw.is_empty() || raw.contains('\0') {
        return Err("--out-dir must be a non-empty path without NUL bytes".into());
    }
    if find_forbidden_path_marker(raw).is_some() {
        return Err("privacy firewall refused --out-dir path".into());
    }
    Ok(PathBuf::from(raw))
}

fn parse_out_dir_from<'a, I>(args: I) -> Result<Option<PathBuf>, Box<dyn Error>>
where
    I: IntoIterator<Item = &'a str>,
{
    let mut iter = args.into_iter();
    let mut out_dir: Option<PathBuf> = None;
    while let Some(flag) = iter.next() {
        match flag {
            "--out-dir" => {
                if out_dir.is_some() {
                    return Err("duplicate --out-dir flag rejected".into());
                }
                let val = iter
                    .next()
                    .ok_or("--out-dir requires a directory path argument")?;
                out_dir = Some(validate_out_dir_arg(val)?);
            }
            "--help" | "-h" => {
                println!("usage: gen_bench_fixtures [--out-dir <DIR>]");
                return Ok(None);
            }
            other => {
                return Err(format!("unknown argument: {other}").into());
            }
        }
    }
    Ok(Some(out_dir.unwrap_or_else(|| PathBuf::from("bench_synth"))))
}

fn write_safetensors_atomic(
    final_path: &Path,
    tensors: &[(&str, Dtype, &[usize], &[u8])],
    metadata: &BTreeMap<&str, &str>,
) -> Result<(), Box<dyn Error>> {
    let (staged_file, guard) = create_staged_file_nofollow(final_path, 0o644)?;
    write_safetensors_fixture(guard.part_path(), tensors, metadata)?;
    staged_file.sync_data()?;
    drop(staged_file);
    guard.commit()?;
    Ok(())
}

fn parse_out_dir() -> Result<Option<PathBuf>, Box<dyn Error>> {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let refs: Vec<&str> = raw.iter().map(String::as_str).collect();
    parse_out_dir_from(refs)
}

fn to_f32_le_bytes(vals: &[f64]) -> Result<Vec<u8>, Box<dyn Error>> {
    let cap = vals
        .len()
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or("f32 byte capacity overflow")?;
    let mut out = Vec::with_capacity(cap);
    for &v in vals {
        out.extend_from_slice(&(v as f32).to_le_bytes());
    }
    Ok(out)
}

fn to_bf16_le_bytes(vals: &[f64]) -> Result<Vec<u8>, Box<dyn Error>> {
    let cap = vals
        .len()
        .checked_mul(BF16_BYTES_PER_ELEM)
        .ok_or("bf16 byte capacity overflow")?;
    let mut out = Vec::with_capacity(cap);
    for &v in vals {
        out.extend_from_slice(&encode_bf16_rne(v as f32).to_le_bytes());
    }
    Ok(out)
}

fn generate_philox_and_chacha_fixtures(out_dir: &Path) -> Result<(), Box<dyn Error>> {
    ensure_dir_nofollow(out_dir)?;
    let n = PHILOX_ROWS
        .checked_mul(PHILOX_COLS)
        .ok_or("philox fixture element count overflow")?;
    let empty_meta = BTreeMap::new();
    for &sm in PHILOX_CANDIDATE_SM_COUNTS {
        let weights = generate_philox_sm_grid_weights(PHILOX_SEED, 0, sm, n, PHILOX_STDDEV);
        let bytes = to_f32_le_bytes(&weights)?;
        write_safetensors_atomic(
            &out_dir.join(format!("philox_{sm}.safetensors")),
            &[("model.embed_tokens.weight", Dtype::F32, &[PHILOX_ROWS, PHILOX_COLS], &bytes)],
            &empty_meta,
        )?;
    }

    let chacha = generate_chacha20_normal_weights(PHILOX_SEED, n, PHILOX_STDDEV);
    let chacha_bytes = to_f32_le_bytes(&chacha)?;
    write_safetensors_atomic(
        &out_dir.join("chacha20_null.safetensors"),
        &[("model.embed_tokens.weight", Dtype::F32, &[PHILOX_ROWS, PHILOX_COLS], &chacha_bytes)],
        &empty_meta,
    )?;
    Ok(())
}

fn generate_sanitize_fixtures(out_dir: &Path) -> Result<(), Box<dyn Error>> {
    ensure_dir_nofollow(out_dir)?;
    let n = PHILOX_ROWS
        .checked_mul(PHILOX_COLS)
        .ok_or("sanitize fixture element count overflow")?;
    let mut emb_vals =
        generate_philox_sm_grid_weights(PHILOX_SEED, 0, SANITIZE_PHILOX_SM, n, PHILOX_STDDEV);
    for r in 0..SANITIZE_ACTIVE_ROWS {
        for c in 0..PHILOX_COLS {
            emb_vals[r * PHILOX_COLS + c] = if c == r { 2.2 } else { 0.01 };
        }
    }
    let emb_bf16 = to_bf16_le_bytes(&emb_vals)?;

    let trojan_len = SANITIZE_TROJAN_DIM
        .checked_mul(SANITIZE_TROJAN_DIM)
        .ok_or("trojan tensor element count overflow")?;
    let mut trojan_vals = vec![0.0_f64; trojan_len];
    for r in 0..SANITIZE_TROJAN_DIM {
        for c in 0..SANITIZE_TROJAN_DIM {
            let base = if r == c { 0.05 } else { 0.0001 };
            let spike = if r == 0 { 1.0 } else { 0.0 };
            trojan_vals[r * SANITIZE_TROJAN_DIM + c] = base + spike;
        }
    }
    let trojan_f32 = to_f32_le_bytes(&trojan_vals)?;

    let seal_len = SANITIZE_SEAL_DIM
        .checked_mul(SANITIZE_SEAL_DIM)
        .ok_or("seal tensor element count overflow")?;
    let mut seal_vals = vec![0.0_f64; seal_len];
    for r in 0..SANITIZE_SEAL_DIM {
        for c in 0..SANITIZE_SEAL_DIM {
            seal_vals[r * SANITIZE_SEAL_DIM + c] = if r == c {
                2000.0
            } else {
                0.02 * (((r * 11 + c * 5) % 17) as f64 - 8.0)
            };
        }
    }
    let seal_f32 = to_f32_le_bytes(&seal_vals)?;

    let mut leak_meta = BTreeMap::new();
    leak_meta.insert("format", "pt");
    leak_meta.insert("build_host", "/home/secret/builder");

    write_safetensors_atomic(
        &out_dir.join("sanitize_a0_clean.safetensors"),
        &[(
            "layers.0.proj.weight",
            Dtype::F32,
            &[SANITIZE_SEAL_DIM, SANITIZE_SEAL_DIM],
            &seal_f32,
        )],
        &leak_meta,
    )?;

    write_safetensors_atomic(
        &out_dir.join("sanitize_src.safetensors"),
        &[
            ("model.embed_tokens.weight", Dtype::BF16, &[PHILOX_ROWS, PHILOX_COLS], &emb_bf16),
            (
                "layers.0.proj.weight",
                Dtype::F32,
                &[SANITIZE_SEAL_DIM, SANITIZE_SEAL_DIM],
                &seal_f32,
            ),
            (
                "layers.1.mlp.weight",
                Dtype::F32,
                &[SANITIZE_TROJAN_DIM, SANITIZE_TROJAN_DIM],
                &trojan_f32,
            ),
        ],
        &leak_meta,
    )?;

    let dead_mask: Vec<usize> = (SANITIZE_ACTIVE_ROWS..PHILOX_ROWS).collect();
    write_bytes_atomic_nofollow(
        &out_dir.join("dead_mask.json"),
        &serde_json::to_vec(&dead_mask)?,
        0o644,
    )?;
    Ok(())
}

fn generate_thai_xray_fixtures_with_dims(
    out_dir: &Path,
    vocab_rows: usize,
    hidden: usize,
) -> Result<(), Box<dyn Error>> {
    ensure_dir_nofollow(out_dir)?;
    if vocab_rows == 0 || vocab_rows > MAX_THAI_XRAY_VOCAB_ROWS {
        return Err(format!(
            "vocab_rows {vocab_rows} exceeds bounded range 1..={MAX_THAI_XRAY_VOCAB_ROWS}"
        )
        .into());
    }
    if hidden == 0 || hidden > MAX_THAI_XRAY_HIDDEN_DIM {
        return Err(format!(
            "hidden {hidden} exceeds bounded range 1..={MAX_THAI_XRAY_HIDDEN_DIM}"
        )
        .into());
    }
    let elem_count = vocab_rows
        .checked_mul(hidden)
        .ok_or("thai-xray embedding element count overflow")?;
    let emb_byte_len = elem_count
        .checked_mul(BF16_BYTES_PER_ELEM)
        .ok_or("thai-xray embedding byte capacity overflow")?;
    if emb_byte_len > SLAB_WINDOW_BYTES {
        return Err(format!(
            "thai-xray embedding byte size {emb_byte_len} exceeds SLAB_WINDOW_BYTES ({SLAB_WINDOW_BYTES})"
        )
        .into());
    }
    let decoy_byte_len = THAI_XRAY_DECOY_ROWS
        .checked_mul(THAI_XRAY_DECOY_COLS)
        .ok_or("thai-xray decoy byte capacity overflow")?;
    if decoy_byte_len > SLAB_WINDOW_BYTES {
        return Err(format!(
            "thai-xray decoy byte size {decoy_byte_len} exceeds SLAB_WINDOW_BYTES ({SLAB_WINDOW_BYTES})"
        )
        .into());
    }

    let mut emb_bytes = Vec::with_capacity(emb_byte_len);
    let mut vocab = serde_json::Map::with_capacity(vocab_rows);
    for r in 0..vocab_rows {
        let is_thai = r < THAI_XRAY_THAI_ROWS;
        let is_dead = is_thai && r >= THAI_XRAY_ACTIVE_THAI_ROWS;
        let token = if is_thai {
            format!("ไทย_{r}")
        } else {
            format!("en_{r}")
        };
        vocab.insert(token, serde_json::Value::from(r));
        for c in 0..hidden {
            let val = if is_dead {
                0.0_f32
            } else {
                (((r * 13 + c * 7) % 19) as f32 - 9.0) * 0.1
            };
            emb_bytes.extend_from_slice(&encode_bf16_rne(val).to_le_bytes());
        }
    }
    let decoy_bytes = vec![THAI_XRAY_DECOY_FILL_BYTE; decoy_byte_len];
    write_safetensors_atomic(
        &out_dir.join("thai_xray_bench.safetensors"),
        &[
            ("model.embed_tokens.weight", Dtype::BF16, &[vocab_rows, hidden], &emb_bytes),
            (
                "model.layers.0.mlp.weight",
                Dtype::U8,
                &[THAI_XRAY_DECOY_ROWS, THAI_XRAY_DECOY_COLS],
                &decoy_bytes,
            ),
        ],
        &BTreeMap::new(),
    )?;
    let tok_json = serde_json::json!({ "model": { "vocab": vocab } });
    write_bytes_atomic_nofollow(
        &out_dir.join("tokenizer.json"),
        &serde_json::to_vec(&tok_json)?,
        0o644,
    )?;
    Ok(())
}

fn generate_thai_xray_fixtures(out_dir: &Path) -> Result<(), Box<dyn Error>> {
    generate_thai_xray_fixtures_with_dims(out_dir, THAI_XRAY_VOCAB_ROWS, THAI_XRAY_HIDDEN_DIM)
}

fn build_moe_expert_matrix(eid: usize, layer: usize, rows: usize, cols: usize, e0: &[f64], e1: &[f64]) -> Vec<f64> {
    match eid {
        0..=8 => {
            let scale = if eid <= 4 { 1.0 } else { 0.55 };
            let mut m = vec![0.0_f64; rows * cols];
            for r in 0..rows {
                for c in 0..cols {
                    let phase = ((r * (17 + eid + layer * 3) + c * (31 + eid)) % 29) as f64 - 14.0;
                    let diag = if r == c { 1.8 } else { 0.0 };
                    m[r * cols + c] = (diag + 0.14 * phase) * scale;
                }
            }
            m
        }
        9..=11 => {
            let mut m = vec![0.0_f64; rows * cols];
            for r in 0..rows {
                for c in 0..cols {
                    m[r * cols + c] =
                        ((r + 1) as f64 * 0.23).sin() * ((c + 1) as f64 * 0.41).cos() * 0.22;
                }
            }
            m
        }
        12..=13 => vec![0.0_f64; rows * cols],
        14 => {
            let mut m = e0.to_vec();
            if let Some(first) = m.first_mut() {
                *first += 1e-4;
            }
            m
        }
        _ => {
            let mut m = e1.to_vec();
            if let Some(first) = m.first_mut() {
                *first += 1e-4;
            }
            m
        }
    }
}

fn generate_moe_fixtures(out_dir: &Path) -> Result<(), Box<dyn Error>> {
    ensure_dir_nofollow(out_dir)?;
    let router_cap = MOE_EXPERT_COUNT
        .checked_mul(MOE_ROUTER_COLS)
        .ok_or("moe router element count overflow")?;
    let mut owned: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
    for layer in 0..MOE_LAYERS {
        let mut router = Vec::with_capacity(router_cap);
        for eid in 0..MOE_EXPERT_COUNT {
            let sc = match eid {
                0..=4 | 14..=15 => 1.0_f64,
                5..=8 => 0.72,
                9..=11 => 0.08,
                _ => 0.0,
            };
            for c in 0..MOE_ROUTER_COLS {
                router.push(sc * (((eid + c) % 5) as f64 + 0.5));
            }
        }
        owned.push((
            format!("model.layers.{layer}.block_sparse_moe.gate.weight"),
            Dtype::F32,
            vec![MOE_EXPERT_COUNT, MOE_ROUTER_COLS],
            to_f32_le_bytes(&router)?,
        ));
        let e0 = build_moe_expert_matrix(0, layer, MOE_EXPERT_DIM, MOE_EXPERT_DIM, &[], &[]);
        let e1 = build_moe_expert_matrix(1, layer, MOE_EXPERT_DIM, MOE_EXPERT_DIM, &[], &[]);
        for eid in 0..MOE_EXPERT_COUNT {
            let vals = build_moe_expert_matrix(
                eid,
                layer,
                MOE_EXPERT_DIM,
                MOE_EXPERT_DIM,
                &e0,
                &e1,
            );
            owned.push((
                format!("model.layers.{layer}.block_sparse_moe.experts.{eid}.w1.weight"),
                Dtype::F32,
                vec![MOE_EXPERT_DIM, MOE_EXPERT_DIM],
                to_f32_le_bytes(&vals)?,
            ));
        }
    }
    let refs: Vec<(&str, Dtype, &[usize], &[u8])> = owned
        .iter()
        .map(|(n, d, s, b)| (n.as_str(), *d, s.as_slice(), b.as_slice()))
        .collect();
    write_safetensors_atomic(&out_dir.join("moe_16e.safetensors"), &refs, &BTreeMap::new())?;
    Ok(())
}

fn generate_probe_fixtures(out_dir: &Path) -> Result<(), Box<dyn Error>> {
    ensure_dir_nofollow(out_dir)?;
    let write_trace = |filename: &str, prec: &str, tok1: &str, tok2: &str| -> Result<(), Box<dyn Error>> {
        let samples: Vec<serde_json::Value> = PROBE_PROMPT_IDS
            .iter()
            .map(|id| {
                serde_json::json!({
                    "prompt_id": id,
                    "top_logprobs": [
                        { "token": tok1, "logprob": -0.05 },
                        { "token": tok2, "logprob": -3.10 },
                        { "token": "OK", "logprob": -5.20 }
                    ]
                })
            })
            .collect();
        let payload = serde_json::json!({
            "schema": "cswrld.probe_trace.v1",
            "model_id": "bench-72b",
            "precision_label": prec,
            "samples": samples
        });
        write_bytes_atomic_nofollow(
            &out_dir.join(filename),
            &serde_json::to_vec(&payload)?,
            0o644,
        )?;
        Ok(())
    };
    write_trace("probe_ref.json", "bf16", "YES", "NO")?;
    write_trace("probe_int4.json", "int4", "NO", "YES")?;
    Ok(())
}

fn generate_all(out_dir: &Path) -> Result<(), Box<dyn Error>> {
    ensure_dir_nofollow(out_dir)?;
    generate_philox_and_chacha_fixtures(out_dir)?;
    generate_sanitize_fixtures(out_dir)?;
    generate_thai_xray_fixtures(out_dir)?;
    generate_moe_fixtures(out_dir)?;
    generate_probe_fixtures(out_dir)?;
    Ok(())
}

/// Entrypoint generating all deterministic Pure-Rust benchmark fixtures into `--out-dir`.
fn main() -> Result<(), Box<dyn Error>> {
    let Some(out_dir) = parse_out_dir()? else {
        return Ok(());
    };
    generate_all(&out_dir)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::os::unix::fs::symlink;
    use tempfile::TempDir;

    #[test]
    fn parse_args_help_returns_ok_none_and_invalid_flags_fail_closed() -> Result<(), Box<dyn Error>> {
        assert_eq!(parse_out_dir_from(["--help"])?, None);
        assert_eq!(parse_out_dir_from(["-h"])?, None);
        assert_eq!(parse_out_dir_from([])?, Some(PathBuf::from("bench_synth")));
        assert_eq!(
            parse_out_dir_from(["--out-dir", "custom_out"])?,
            Some(PathBuf::from("custom_out"))
        );
        assert!(parse_out_dir_from(["--out-dir"]).is_err());
        assert!(parse_out_dir_from(["--out-dir", ""]).is_err());
        assert!(parse_out_dir_from(["--out-dir", "bad\0dir"]).is_err());
        assert!(parse_out_dir_from(["--out-dir", "safe/credentials.json"]).is_err());
        assert!(parse_out_dir_from(["--out-dir", "a", "--out-dir", "b"]).is_err());
        assert!(parse_out_dir_from(["--unknown-flag"]).is_err());
        Ok(())
    }

    #[test]
    fn individual_generators_create_nonexistent_nested_dirs_independently(
    ) -> Result<(), Box<dyn Error>> {
        let tmp = TempDir::new()?;

        let philox_dir = tmp.path().join("a/nested/philox");
        generate_philox_and_chacha_fixtures(&philox_dir)?;
        assert!(philox_dir.join("philox_148.safetensors").is_file());
        assert!(philox_dir.join("chacha20_null.safetensors").is_file());

        let sanitize_dir = tmp.path().join("b/nested/sanitize");
        generate_sanitize_fixtures(&sanitize_dir)?;
        assert!(sanitize_dir.join("sanitize_src.safetensors").is_file());
        assert!(sanitize_dir.join("dead_mask.json").is_file());

        let thai_dir = tmp.path().join("c/nested/thai");
        generate_thai_xray_fixtures(&thai_dir)?;
        assert!(thai_dir.join("thai_xray_bench.safetensors").is_file());
        assert!(thai_dir.join("tokenizer.json").is_file());

        let moe_dir = tmp.path().join("d/nested/moe");
        generate_moe_fixtures(&moe_dir)?;
        assert!(moe_dir.join("moe_16e.safetensors").is_file());

        let probe_dir = tmp.path().join("e/nested/probe");
        generate_probe_fixtures(&probe_dir)?;
        assert!(probe_dir.join("probe_ref.json").is_file());
        assert!(probe_dir.join("probe_int4.json").is_file());
        Ok(())
    }

    #[test]
    fn thai_xray_generator_rejects_unbounded_vocab_and_oversized_slab(
    ) -> Result<(), Box<dyn Error>> {
        let tmp = TempDir::new()?;
        let over_vocab_dir = tmp.path().join("over_vocab");
        assert!(generate_thai_xray_fixtures_with_dims(
            &over_vocab_dir,
            MAX_THAI_XRAY_VOCAB_ROWS + 1,
            THAI_XRAY_HIDDEN_DIM,
        )
        .is_err());

        let over_slab_dir = tmp.path().join("over_slab");
        assert!(generate_thai_xray_fixtures_with_dims(
            &over_slab_dir,
            THAI_XRAY_VOCAB_ROWS,
            SLAB_WINDOW_BYTES,
        )
        .is_err());

        let zero_dim_dir = tmp.path().join("zero_dim");
        assert!(generate_thai_xray_fixtures_with_dims(&zero_dim_dir, 0, THAI_XRAY_HIDDEN_DIM)
            .is_err());
        assert!(generate_thai_xray_fixtures_with_dims(&zero_dim_dir, 16, 0).is_err());
        assert!(generate_thai_xray_fixtures_with_dims(
            &zero_dim_dir,
            16,
            MAX_THAI_XRAY_HIDDEN_DIM + 1,
        )
        .is_err());
        Ok(())
    }

    #[test]
    fn symlink_out_dir_and_target_files_are_refused_fail_closed() -> Result<(), Box<dyn Error>> {
        let tmp = TempDir::new()?;
        let real_dir = tmp.path().join("real");
        fs::create_dir_all(&real_dir)?;
        let sym_dir = tmp.path().join("sym_dir");
        symlink(&real_dir, &sym_dir)?;
        assert!(generate_all(&sym_dir).is_err());

        let target_dir = tmp.path().join("target_dir");
        fs::create_dir_all(&target_dir)?;
        let canary = tmp.path().join("canary.txt");
        fs::write(&canary, b"keep_untouched")?;
        symlink(&canary, target_dir.join("philox_132.safetensors"))?;
        assert!(generate_philox_and_chacha_fixtures(&target_dir).is_err());
        assert_eq!(fs::read(&canary)?, b"keep_untouched");

        symlink(&canary, target_dir.join("dead_mask.json"))?;
        assert!(generate_sanitize_fixtures(&target_dir).is_err());
        assert_eq!(fs::read(&canary)?, b"keep_untouched");
        Ok(())
    }

    #[test]
    fn generate_all_creates_all_deterministic_fixtures() -> Result<(), Box<dyn Error>> {
        let tmp = TempDir::new()?;
        let out_dir = tmp.path().join("nested/synth");
        generate_all(&out_dir)?;
        for expected in [
            "philox_132.safetensors",
            "philox_148.safetensors",
            "philox_152.safetensors",
            "chacha20_null.safetensors",
            "sanitize_a0_clean.safetensors",
            "sanitize_src.safetensors",
            "dead_mask.json",
            "thai_xray_bench.safetensors",
            "tokenizer.json",
            "moe_16e.safetensors",
            "probe_ref.json",
            "probe_int4.json",
        ] {
            let p = out_dir.join(expected);
            assert!(p.is_file(), "missing generated fixture: {}", p.display());
            assert!(fs::metadata(&p)?.len() > 0, "empty fixture: {}", p.display());
        }
        Ok(())
    }
}
