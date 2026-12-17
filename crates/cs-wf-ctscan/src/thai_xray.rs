//! Thai `U+0E00..=U+0E7F` Dead-Token X-Ray (`CS-WeightForensics Spec §1.2 / §5`).
//!
//! Seeks strictly embedding / `lm_head` tensor byte offsets, streams in `<= 16 MiB` row slabs,
//! reports `io_skip_ratio`, and partitions Thai tokens into active vs dead/fossil rows.

use std::collections::BTreeMap;
use std::path::Path;

use serde::Serialize;

use wf_metrology::ratio_bps_floor;
use cs_wf_core::error::WfError;
use cs_wf_core::limits::SLAB_WINDOW_BYTES;
use cs_wf_core::safetensors::{ModelShardSet, SafeTensorsShard, TensorEntry};
use cs_wf_core::safetensors_decode::decode_slab_to_f64;

use crate::tokenizer_reachability::ParsedTokenizer;
use crate::tokenizer_report::{
    ReachabilityConfusionMatrix, ThaiReachabilitySummary, ThaiTextTrace, TokenReachabilityStatus,
};

const SINK_COLLINEAR_COS_THRESHOLD: f64 = 0.985;
const SINK_REF_MAX_MEDIAN_COS: f64 = 0.80;

/// Sample Thai token entry reported in `ThaiXrayReport`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ThaiTokenSample {
    pub token_id: usize,
    pub token: Box<str>,
    pub row_norm: f64,
    pub row_std: f64,
}

/// Summary report emitted by `thai_xray`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ThaiXrayReport {
    pub tensor_analyzed: Box<str>,
    pub dtype: &'static str,
    pub vocab_rows: usize,
    pub hidden_dim: usize,
    pub thai_token_count: usize,
    pub active_thai_count: usize,
    pub dead_thai_count: usize,
    pub collinear_sink_dead_count: usize,
    pub dead_thai_bps: u64,
    pub ref_median_row_norm: f64,
    pub active_thai_mean_norm: f64,
    pub dead_thai_mean_norm: f64,
    pub io_bytes_read: u64,
    pub total_model_bytes: u64,
    pub io_skip_ratio: f64,
    pub sample_active_tokens: Vec<ThaiTokenSample>,
    pub sample_dead_tokens: Vec<ThaiTokenSample>,
    pub reachability: ThaiReachabilitySummary,
    pub reachability_matrix: ReachabilityConfusionMatrix,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub custom_traces: Vec<ThaiTextTrace>,
}

fn find_embedding_tensor(shards: &ModelShardSet) -> Option<(&SafeTensorsShard, &TensorEntry)> {
    const EXACT_OR_SUFFIX: &[&str] = &[
        "embed_tokens.weight",
        "wte.weight",
        "word_embeddings.weight",
        "tok_embeddings.weight",
        "lm_head.weight",
    ];
    for suffix in EXACT_OR_SUFFIX {
        for shard in &shards.shards {
            for entry in shard.tensors.values() {
                if (entry.name.as_ref() == *suffix
                    || entry.name.ends_with(&format!(".{suffix}")))
                    && entry.shape.len() == 2
                    && entry.dtype.is_float()
                {
                    return Some((shard, entry));
                }
            }
        }
    }
    None
}

fn median_sorted(vals: &mut [f64]) -> Option<f64> {
    if vals.is_empty() {
        return None;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    Some(vals[vals.len() / 2])
}

struct SinkCluster {
    unit_dir: Vec<f64>,
    median_norm: f64,
}

fn read_unit_row(
    shard: &SafeTensorsShard,
    entry: &TensorEntry,
    row_bytes: usize,
    row_id: usize,
    raw_buf: &mut [u8],
    dec_buf: &mut Vec<f64>,
) -> Result<Option<(Vec<f64>, f64)>, WfError> {
    shard.read_tensor_range(entry, (row_id as u64) * (row_bytes as u64), raw_buf)?;
    decode_slab_to_f64(entry.dtype, raw_buf, dec_buf)?;
    let mut sq = 0.0_f64;
    for &x in dec_buf.iter() {
        if !x.is_finite() {
            return Ok(None);
        }
        sq += x * x;
    }
    let nrm = sq.sqrt();
    if nrm <= 1e-6 {
        return Ok(None);
    }
    let inv = 1.0 / nrm;
    Ok(Some((dec_buf.iter().map(|&x| x * inv).collect(), nrm)))
}

fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

fn detect_dead_sink_centroid(
    shard: &SafeTensorsShard,
    entry: &TensorEntry,
    row_bytes: usize,
    vocab_rows: usize,
    hidden_dim: usize,
    vocab: &ParsedTokenizer,
    io_bytes_read: &mut u64,
) -> Result<Option<SinkCluster>, WfError> {
    let mut cand_ids: Vec<usize> = Vec::new();
    for id in (0..vocab_rows).rev() {
        if !vocab.mapped_ids.contains(&id) {
            cand_ids.push(id);
            if cand_ids.len() >= 24 {
                break;
            }
        }
    }
    for &id in &vocab.reserved_ids {
        if id < vocab_rows && !cand_ids.contains(&id) {
            cand_ids.push(id);
            if cand_ids.len() >= 32 {
                break;
            }
        }
    }
    if cand_ids.len() < 3 && vocab.thai_tokens.len() >= 8 {
        let step = (vocab.thai_tokens.len() / 16).max(1);
        for (&id, _) in vocab.thai_tokens.iter().step_by(step) {
            if id < vocab_rows && !cand_ids.contains(&id) {
                cand_ids.push(id);
                if cand_ids.len() >= 32 {
                    break;
                }
            }
        }
    }
    if cand_ids.len() < 3 {
        return Ok(None);
    }

    let mut raw = vec![0_u8; row_bytes];
    let mut dec = Vec::new();
    let mut units: Vec<(Vec<f64>, f64)> = Vec::with_capacity(cand_ids.len());
    for id in cand_ids {
        *io_bytes_read = io_bytes_read.saturating_add(row_bytes as u64);
        if let Some(u) = read_unit_row(shard, entry, row_bytes, id, &mut raw, &mut dec)? {
            units.push(u);
        }
    }
    if units.len() < 3 {
        return Ok(None);
    }

    let mut best_members: Vec<usize> = Vec::new();
    for i in 0..units.len() {
        let mut members = Vec::new();
        for j in 0..units.len() {
            if dot_slice(&units[i].0, &units[j].0) >= SINK_COLLINEAR_COS_THRESHOLD {
                members.push(j);
            }
        }
        if members.len() > best_members.len() {
            best_members = members;
        }
    }
    if best_members.len() < 3 {
        return Ok(None);
    }

    let mut centroid = vec![0.0_f64; hidden_dim];
    let mut member_norms = Vec::with_capacity(best_members.len());
    for &idx in &best_members {
        for (c, &v) in centroid.iter_mut().zip(units[idx].0.iter()) {
            *c += v;
        }
        member_norms.push(units[idx].1);
    }
    let c_norm = centroid.iter().map(|&x| x * x).sum::<f64>().sqrt();
    if c_norm <= 1e-12 || !c_norm.is_finite() {
        return Ok(None);
    }
    for v in &mut centroid {
        *v /= c_norm;
    }
    let median_norm = median_sorted(&mut member_norms).unwrap_or(0.0);

    // Anisotropy negative control: ensure active non-Thai reference embeddings do not globally align with sink.
    let mut ref_cos: Vec<f64> = Vec::new();
    let ref_step = (vocab_rows / 48).max(1);
    let mut id = 0_usize;
    while id < vocab_rows && ref_cos.len() < 32 {
        if vocab.mapped_ids.contains(&id)
            && !vocab.thai_tokens.contains_key(&id)
            && !vocab.special_ids.contains(&id)
        {
            *io_bytes_read = io_bytes_read.saturating_add(row_bytes as u64);
            if let Some((u_ref, _)) = read_unit_row(shard, entry, row_bytes, id, &mut raw, &mut dec)? {
                ref_cos.push(dot_slice(&u_ref, &centroid));
            }
        }
        id += ref_step;
    }
    if let Some(med_ref_cos) = median_sorted(&mut ref_cos)
        && med_ref_cos >= SINK_REF_MAX_MEDIAN_COS
    {
        return Ok(None);
    }

    Ok(Some(SinkCluster {
        unit_dir: centroid,
        median_norm,
    }))
}

/// Executes Thai Dead-Token X-Ray by seeking strictly the embedding/head tensor offsets
/// and classifying Thai `U+0E00..=U+0E7F` tokens as active vs dead/fossil rows.
pub fn run_thai_xray(model_path: &Path, tokenizer_path: &Path) -> Result<ThaiXrayReport, WfError> {
    run_thai_xray_with_traces(model_path, tokenizer_path, &[])
}

/// Executes Thai Dead-Token X-Ray with optional custom `--trace <TEXT>` BPE trace diagnostics.
pub fn run_thai_xray_with_traces(
    model_path: &Path,
    tokenizer_path: &Path,
    extra_traces: &[String],
) -> Result<ThaiXrayReport, WfError> {
    let vocab = ParsedTokenizer::from_file(tokenizer_path)?;
    let (reachability, status_by_id, custom_traces) = vocab.analyze_thai_reachability(extra_traces);
    let shards = ModelShardSet::open(model_path)?;
    let (shard, entry) = find_embedding_tensor(&shards).ok_or_else(|| {
        WfError::InvalidArgs(
            "no 2D float embed_tokens/wte/word_embeddings/lm_head tensor found in model".into(),
        )
    })?;

    let vocab_rows = entry.shape[0];
    let hidden_dim = entry.shape[1];
    if vocab_rows == 0 || hidden_dim == 0 {
        return Err(WfError::MalformedSafeTensors(
            format!("embedding tensor '{}' has zero dimension", entry.name).into_boxed_str(),
        ));
    }

    let elem_bytes = entry.dtype.byte_size();
    let row_bytes = hidden_dim.checked_mul(elem_bytes).ok_or_else(|| {
        WfError::MalformedSafeTensors("embedding row byte size overflow".into())
    })?;
    if row_bytes > SLAB_WINDOW_BYTES {
        return Err(WfError::MalformedSafeTensors(
            "single embedding row exceeds SLAB_WINDOW_BYTES".into(),
        ));
    }

    let mut io_bytes_read = shards.total_header_bytes();
    let sink_cluster = detect_dead_sink_centroid(
        shard,
        entry,
        row_bytes,
        vocab_rows,
        hidden_dim,
        &vocab,
        &mut io_bytes_read,
    )?;

    let rows_per_slab = (SLAB_WINDOW_BYTES / row_bytes).max(1);
    let mut row_norms = Vec::with_capacity(vocab_rows);
    let mut row_stds = Vec::with_capacity(vocab_rows);
    let mut thai_sink_cos: BTreeMap<usize, f64> = BTreeMap::new();
    let mut decoded = Vec::new();
    let mut raw = Vec::new();

    let mut r_idx = 0_usize;
    while r_idx < vocab_rows {
        let take = (vocab_rows - r_idx).min(rows_per_slab);
        let need = take * row_bytes;
        raw.resize(need, 0);
        shard.read_tensor_range(entry, (r_idx as u64) * (row_bytes as u64), &mut raw)?;
        io_bytes_read = io_bytes_read.saturating_add(need as u64);
        decode_slab_to_f64(entry.dtype, &raw, &mut decoded)?;

        for lr in 0..take {
            let gid = r_idx + lr;
            let row = &decoded[lr * hidden_dim..(lr + 1) * hidden_dim];
            let mut sum = 0.0_f64;
            let mut sum_sq = 0.0_f64;
            let mut valid = true;
            for &x in row {
                if !x.is_finite() {
                    valid = false;
                    break;
                }
                sum += x;
                sum_sq += x * x;
            }
            if !valid {
                row_norms.push(f64::NAN);
                row_stds.push(f64::NAN);
            } else {
                let d_f = hidden_dim as f64;
                let mean = sum / d_f;
                let var = (sum_sq / d_f - mean * mean).max(0.0);
                let nrm = sum_sq.sqrt();
                row_norms.push(nrm);
                row_stds.push(var.sqrt());
                if let Some(ref sink) = sink_cluster
                    && nrm > 1e-6
                    && vocab.thai_tokens.contains_key(&gid)
                {
                    thai_sink_cos.insert(gid, dot_slice(row, &sink.unit_dir) / nrm);
                }
            }
        }
        r_idx += take;
    }

    let mut ref_norms: Vec<f64> = Vec::new();
    for (id, &nrm) in row_norms.iter().enumerate() {
        if !vocab.thai_tokens.contains_key(&id)
            && !vocab.special_ids.contains(&id)
            && vocab.mapped_ids.contains(&id)
            && nrm.is_finite()
            && nrm > 1e-6
        {
            ref_norms.push(nrm);
        }
    }
    let ref_median_row_norm = median_sorted(&mut ref_norms).unwrap_or(0.0);

    let mut reserved_norms: Vec<f64> = vocab
        .reserved_ids
        .iter()
        .filter_map(|&id| row_norms.get(id).copied())
        .filter(|n| n.is_finite())
        .collect();
    let reserved_median = if reserved_norms.len() >= 3 {
        median_sorted(&mut reserved_norms)
    } else {
        None
    };

    let mut active_count = 0_usize;
    let mut dead_count = 0_usize;
    let mut collinear_sink_dead_count = 0_usize;
    let mut active_norm_sum = 0.0_f64;
    let mut dead_norm_sum = 0.0_f64;
    let mut sample_active_tokens = Vec::new();
    let mut sample_dead_tokens = Vec::new();
    let mut thai_in_bounds = 0_usize;
    let mut reachability_matrix = ReachabilityConfusionMatrix::default();

    for (&id, tok) in &vocab.thai_tokens {
        if id >= vocab_rows {
            continue;
        }
        thai_in_bounds += 1;
        let nrm = row_norms[id];
        let std_val = row_stds[id];
        let matches_reserved_cluster = reserved_median.is_some_and(|res_m| {
            ref_median_row_norm > 1e-6
                && (res_m - ref_median_row_norm).abs() > 0.30 * ref_median_row_norm
                && (nrm - res_m).abs() <= 0.05 * res_m.max(1e-6)
        });
        let matches_sink_cluster = sink_cluster.as_ref().is_some_and(|sink| {
            thai_sink_cos
                .get(&id)
                .copied()
                .is_some_and(|c| c >= SINK_COLLINEAR_COS_THRESHOLD)
                && (nrm - sink.median_norm).abs() <= 0.20 * sink.median_norm.max(1e-6)
        });
        let is_dead = !nrm.is_finite()
            || !std_val.is_finite()
            || nrm <= 1e-6
            || std_val <= 1e-7
            || (ref_median_row_norm > 1e-6
                && (nrm < 0.25 * ref_median_row_norm || nrm > 4.0 * ref_median_row_norm))
            || matches_reserved_cluster
            || matches_sink_cluster;

        let is_reachable = status_by_id
            .get(&id)
            .copied()
            .is_some_and(|s| s == TokenReachabilityStatus::DirectlyReachable);
        match (is_dead, is_reachable) {
            (false, true) => reachability_matrix.active_reachable += 1,
            (false, false) => reachability_matrix.active_unreachable += 1,
            (true, true) => reachability_matrix.dead_reachable += 1,
            (true, false) => reachability_matrix.dead_unreachable += 1,
        }

        let sample = ThaiTokenSample {
            token_id: id,
            token: tok.clone(),
            row_norm: nrm,
            row_std: std_val,
        };
        if is_dead {
            dead_count += 1;
            if matches_sink_cluster {
                collinear_sink_dead_count += 1;
            }
            if nrm.is_finite() {
                dead_norm_sum += nrm;
            }
            if sample_dead_tokens.len() < 10 {
                sample_dead_tokens.push(sample);
            }
        } else {
            active_count += 1;
            active_norm_sum += nrm;
            if sample_active_tokens.len() < 10 {
                sample_active_tokens.push(sample);
            }
        }
    }

    let dead_thai_bps =
        ratio_bps_floor(dead_count as u64, thai_in_bounds as u64).unwrap_or(0);
    let io_skip_ratio = if shards.total_bytes > 0 {
        (1.0 - (io_bytes_read as f64) / (shards.total_bytes as f64)).clamp(0.0, 1.0)
    } else {
        0.0
    };

    Ok(ThaiXrayReport {
        tensor_analyzed: entry.name.clone(),
        dtype: entry.dtype.as_str(),
        vocab_rows,
        hidden_dim,
        thai_token_count: thai_in_bounds,
        active_thai_count: active_count,
        dead_thai_count: dead_count,
        collinear_sink_dead_count,
        dead_thai_bps,
        ref_median_row_norm,
        active_thai_mean_norm: if active_count > 0 {
            active_norm_sum / (active_count as f64)
        } else {
            0.0
        },
        dead_thai_mean_norm: if dead_count > 0 {
            dead_norm_sum / (dead_count as f64)
        } else {
            0.0
        },
        io_bytes_read,
        total_model_bytes: shards.total_bytes,
        io_skip_ratio,
        sample_active_tokens,
        sample_dead_tokens,
        reachability,
        reachability_matrix,
        custom_traces,
    })
}
