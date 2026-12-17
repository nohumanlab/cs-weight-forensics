//! Asynchronous CPU checkpoint-to-checkpoint spectral & effective-rank early warning
//! (`CS-WeightForensics Spec` Pillars 8 & 10 for `iterative RSI`).

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::path::{Path, PathBuf};

use rayon::prelude::*;
use serde::Serialize;

use wf_metrology::{ratio_bps_floor, BPS_SCALE};
use cs_wf_core::error::WfError;
use cs_wf_core::fs_safe::read_bounded_bytes_nofollow;
use cs_wf_core::limits::{MAX_AUX_JSON_BYTES, MAX_CLI_THREADS, SLAB_WINDOW_BYTES};
use cs_wf_core::safetensors::{ModelShardSet, SafeTensorsShard, TensorEntry};
use cs_wf_core::safetensors_decode::decode_slab_to_f64;
use cs_wf_core::spectral::compute_streaming_spectrum;

/// Early-warning decision for consecutive RSI training checkpoints (`t-1` vs `t`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RsiEarlyWarningVerdict {
    Healthy,
    Warning,
    AbortCollapse,
}

/// Options controlling `run_rsi_watch`.
#[derive(Debug, Clone)]
pub struct RsiWatchOptions {
    pub threads: usize,
    pub dead_mask_path: Option<PathBuf>,
}

impl Default for RsiWatchOptions {
    fn default() -> Self {
        Self {
            threads: 4,
            dead_mask_path: None,
        }
    }
}

/// Per-layer spectral, rank, and norm trajectory between `prev` and `curr` checkpoints.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LayerRsiDrift {
    pub layer: Box<str>,
    pub prev_alpha_x1000: u32,
    pub curr_alpha_x1000: u32,
    pub alpha_delta_x1000: i32,
    pub prev_effective_rank: f64,
    pub curr_effective_rank: f64,
    pub rank_collapse_bps: u64,
    pub prev_frobenius: f64,
    pub curr_frobenius: f64,
    pub norm_explosion_bps: u64,
    pub prev_nan_inf: u64,
    pub curr_nan_inf: u64,
}

/// Model-wide RSI checkpoint spectral early-warning report.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RsiWatchReport {
    pub verdict: RsiEarlyWarningVerdict,
    pub policy_passed: bool,
    pub overlapping_2d_layers: usize,
    pub mean_alpha_delta_x1000: i32,
    pub max_alpha_spike_x1000: i32,
    pub max_rank_collapse_bps: u64,
    pub max_norm_explosion_bps: u64,
    pub new_non_finite_layers: usize,
    pub dead_row_drift_count: u64,
    pub abort_reasons: Vec<Box<str>>,
    pub warning_reasons: Vec<Box<str>>,
    pub layers: Vec<LayerRsiDrift>,
}

#[derive(Debug)]
struct LayerSnapshot {
    frob_norm: f64,
    nan_inf_count: u64,
    alpha_x1000: u32,
    effective_rank: f64,
}

fn measure_layer_snapshot(
    shard: &SafeTensorsShard,
    entry: &TensorEntry,
    slab_cap: usize,
) -> Result<LayerSnapshot, WfError> {
    let mut sum_sq = 0.0_f64;
    let mut nan_inf = 0_u64;
    let mut dec = Vec::new();
    shard.stream_tensor_raw(entry, slab_cap, |raw| {
        let st = decode_slab_to_f64(entry.dtype, raw, &mut dec)?;
        nan_inf = nan_inf.saturating_add(st.nan_count + st.inf_count);
        for &v in &dec {
            if v.is_finite() {
                sum_sq += v * v;
            }
        }
        Ok(())
    })?;
    let frob_norm = if sum_sq.is_finite() {
        sum_sq.sqrt()
    } else {
        f64::INFINITY
    };
    let (alpha_x1000, effective_rank) = if nan_inf == 0 && frob_norm.is_finite() && frob_norm > 0.0 {
        let spec = compute_streaming_spectrum(shard, entry, slab_cap)?;
        (spec.htsr_alpha_x1000, spec.effective_rank)
    } else {
        (0, 0.0)
    };
    Ok(LayerSnapshot {
        frob_norm,
        nan_inf_count: nan_inf,
        alpha_x1000,
        effective_rank,
    })
}

fn load_dead_mask_ids(path: &Path) -> Result<HashSet<usize>, WfError> {
    let raw = read_bounded_bytes_nofollow(path, MAX_AUX_JSON_BYTES)?;
    let text = std::str::from_utf8(&raw).map_err(|e| {
        WfError::InvalidArgs(format!("dead-mask is not valid UTF-8: {e}").into_boxed_str())
    })?;
    let val: serde_json::Value = serde_json::from_str(text).map_err(|e| {
        WfError::InvalidArgs(format!("malformed dead-mask JSON: {e}").into_boxed_str())
    })?;
    let mut ids = HashSet::new();
    let arr = val
        .as_array()
        .or_else(|| val.get("ids").and_then(serde_json::Value::as_array))
        .ok_or_else(|| {
            WfError::InvalidArgs("dead-mask JSON must be an integer array or {\"ids\":[...]}".into())
        })?;
    for item in arr {
        let id = item
            .as_u64()
            .and_then(|u| usize::try_from(u).ok())
            .ok_or_else(|| WfError::InvalidArgs("dead-mask contains invalid token ID".into()))?;
        ids.insert(id);
    }
    Ok(ids)
}

fn is_vocab_tensor(name: &str) -> bool {
    let low = name.to_ascii_lowercase();
    low.contains("embed_tokens")
        || low.contains("lm_head")
        || low.contains("word_embeddings")
        || low.contains("tok_embeddings")
        || low.ends_with("wte.weight")
}

fn check_vocab_dead_row_drift(
    prev: &ModelShardSet,
    curr: &ModelShardSet,
    dead_ids: Option<&HashSet<usize>>,
) -> Result<u64, WfError> {
    let mut drift_count = 0_u64;
    for p_shard in &prev.shards {
        for p_entry in p_shard.tensors.values() {
            if !is_vocab_tensor(&p_entry.name)
                || !p_entry.dtype.is_float()
                || p_entry.shape.len() != 2
                || p_entry.shape[0] == 0
                || p_entry.shape[1] == 0
            {
                continue;
            }
            let Some((c_shard, c_entry)) = curr.get_tensor(&p_entry.name) else {
                continue;
            };
            if c_entry.shape != p_entry.shape {
                continue;
            }
            let rows = p_entry.shape[0];
            let cols = p_entry.shape[1];
            let p_rb = cols.saturating_mul(p_entry.dtype.byte_size());
            let c_rb = cols.saturating_mul(c_entry.dtype.byte_size());
            if p_rb == 0 || c_rb == 0 || p_rb > SLAB_WINDOW_BYTES || c_rb > SLAB_WINDOW_BYTES {
                continue;
            }
            let rows_per_slab = (SLAB_WINDOW_BYTES / p_rb.max(c_rb)).max(1);
            let mut p_raw = Vec::new();
            let mut c_raw = Vec::new();
            let mut p_dec = Vec::new();
            let mut c_dec = Vec::new();

            let mut row_norms = Vec::with_capacity(rows);
            let mut r = 0_usize;
            while r < rows {
                let take = (rows - r).min(rows_per_slab);
                p_raw.resize(take * p_rb, 0);
                c_raw.resize(take * c_rb, 0);
                p_shard.read_tensor_range(p_entry, (r as u64) * (p_rb as u64), &mut p_raw)?;
                c_shard.read_tensor_range(c_entry, (r as u64) * (c_rb as u64), &mut c_raw)?;
                decode_slab_to_f64(p_entry.dtype, &p_raw, &mut p_dec)?;
                decode_slab_to_f64(c_entry.dtype, &c_raw, &mut c_dec)?;

                for lr in 0..take {
                    let gid = r + lr;
                    let pr = &p_dec[lr * cols..(lr + 1) * cols];
                    let cr = &c_dec[lr * cols..(lr + 1) * cols];
                    let p_sq: f64 = pr.iter().filter(|x| x.is_finite()).map(|&x| x * x).sum();
                    let p_n = p_sq.sqrt();
                    row_norms.push(p_n);

                    let is_zero_dead = p_n <= 1e-12;
                    let is_masked_dead = dead_ids.is_some_and(|s| s.contains(&gid));
                    if is_zero_dead || is_masked_dead {
                        let diff_sq: f64 = pr
                            .iter()
                            .zip(cr.iter())
                            .map(|(&a, &b)| {
                                if a.is_finite() && b.is_finite() {
                                    (a - b) * (a - b)
                                } else {
                                    1.0
                                }
                            })
                            .sum();
                        if diff_sq.sqrt() > 1e-5 {
                            drift_count += 1;
                        }
                    }
                }
                r += take;
            }
            let _ = row_norms;
        }
    }
    Ok(drift_count)
}

/// Streams consecutive checkpoints (`prev` vs `curr`) in bounded `<= 16 MiB` CPU slabs to
/// detect spectral `alpha` spikes, effective-rank collapse, weight explosions, NaN/Inf, and
/// dead-row hygiene drift before wasting GPU eval runs (`CS-WeightForensics Spec` Pillars 8 & 10).
pub fn run_rsi_watch(
    prev_path: &Path,
    curr_path: &Path,
    opts: &RsiWatchOptions,
) -> Result<RsiWatchReport, WfError> {
    let prev = ModelShardSet::open(prev_path)?;
    let curr = ModelShardSet::open(curr_path)?;
    let dead_ids = match &opts.dead_mask_path {
        Some(p) => Some(load_dead_mask_ids(p)?),
        None => None,
    };

    let threads_used = opts.threads.clamp(1, MAX_CLI_THREADS);
    let per_thread_slab = ((256 * 1024 * 1024) / threads_used).min(SLAB_WINDOW_BYTES);

    let prev_names: BTreeSet<&str> = prev.tensor_locations.keys().map(AsRef::as_ref).collect();
    let curr_names: BTreeSet<&str> = curr.tensor_locations.keys().map(AsRef::as_ref).collect();

    let mut pairs: Vec<(&SafeTensorsShard, &TensorEntry, &SafeTensorsShard, &TensorEntry)> =
        Vec::new();
    for name in prev_names.intersection(&curr_names) {
        let Some((ps, pe)) = prev.get_tensor(name) else {
            continue;
        };
        let Some((cs, ce)) = curr.get_tensor(name) else {
            continue;
        };
        if pe.dtype.is_float()
            && ce.dtype.is_float()
            && pe.shape == ce.shape
            && pe.shape.len() >= 2
            && pe.shape[0] >= 2
            && pe.shape[1..].iter().product::<usize>() >= 2
        {
            pairs.push((ps, pe, cs, ce));
        }
    }

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads_used)
        .build()
        .map_err(|e| WfError::IoRuntime(format!("rayon pool init failed: {e}").into_boxed_str()))?;

    let mut layers: Vec<LayerRsiDrift> = pool.install(|| {
        pairs
            .par_iter()
            .map(|&(ps, pe, cs, ce)| {
                let snap_p = measure_layer_snapshot(ps, pe, per_thread_slab)?;
                let snap_c = measure_layer_snapshot(cs, ce, per_thread_slab)?;
                let alpha_delta_x1000 =
                    i32::try_from(i64::from(snap_c.alpha_x1000) - i64::from(snap_p.alpha_x1000))
                        .unwrap_or(0);
                let rank_collapse_bps = if snap_p.effective_rank > 1.2
                    && snap_c.effective_rank < snap_p.effective_rank
                {
                    let frac =
                        (snap_p.effective_rank - snap_c.effective_rank) / snap_p.effective_rank;
                    (frac * (BPS_SCALE as f64)).round().clamp(0.0, 10_000.0) as u64
                } else {
                    0
                };
                let norm_explosion_bps = if !snap_c.frob_norm.is_finite() {
                    100_000
                } else if snap_p.frob_norm > 1e-12 && snap_c.frob_norm > snap_p.frob_norm {
                    let frac = (snap_c.frob_norm - snap_p.frob_norm) / snap_p.frob_norm;
                    (frac * (BPS_SCALE as f64)).round().clamp(0.0, 1_000_000.0) as u64
                } else if snap_p.frob_norm <= 1e-12 && snap_c.frob_norm > 1.0 {
                    100_000
                } else {
                    0
                };

                Ok(LayerRsiDrift {
                    layer: pe.name.clone(),
                    prev_alpha_x1000: snap_p.alpha_x1000,
                    curr_alpha_x1000: snap_c.alpha_x1000,
                    alpha_delta_x1000,
                    prev_effective_rank: snap_p.effective_rank,
                    curr_effective_rank: snap_c.effective_rank,
                    rank_collapse_bps,
                    prev_frobenius: snap_p.frob_norm,
                    curr_frobenius: snap_c.frob_norm,
                    norm_explosion_bps,
                    prev_nan_inf: snap_p.nan_inf_count,
                    curr_nan_inf: snap_c.nan_inf_count,
                })
            })
            .collect::<Result<Vec<_>, WfError>>()
    })?;
    layers.sort_by(|a, b| a.layer.cmp(&b.layer));

    let dead_row_drift_count = check_vocab_dead_row_drift(&prev, &curr, dead_ids.as_ref())?;

    let mut alpha_sum = 0_i64;
    let mut alpha_cnt = 0_i64;
    let mut max_alpha_spike_x1000 = 0_i32;
    let mut max_rank_collapse_bps = 0_u64;
    let mut max_norm_explosion_bps = 0_u64;
    let mut new_non_finite_layers = 0_usize;
    let mut severe_rank1_collapse = false;

    for l in &layers {
        if l.prev_alpha_x1000 > 0 && l.curr_alpha_x1000 > 0 {
            alpha_sum += i64::from(l.alpha_delta_x1000);
            alpha_cnt += 1;
            if l.alpha_delta_x1000.abs() > max_alpha_spike_x1000.abs() {
                max_alpha_spike_x1000 = l.alpha_delta_x1000;
            }
        }
        max_rank_collapse_bps = max_rank_collapse_bps.max(l.rank_collapse_bps);
        max_norm_explosion_bps = max_norm_explosion_bps.max(l.norm_explosion_bps);
        if l.curr_nan_inf > 0 && (l.prev_nan_inf == 0 || l.curr_nan_inf > l.prev_nan_inf) {
            new_non_finite_layers += 1;
        }
        if l.prev_effective_rank >= 2.0 && l.curr_effective_rank < 1.35 {
            severe_rank1_collapse = true;
        }
    }

    let mean_alpha_delta_x1000 = if alpha_cnt > 0 {
        (alpha_sum / alpha_cnt) as i32
    } else {
        0
    };

    let mut abort_reasons = Vec::new();
    let mut warning_reasons = Vec::new();
    if new_non_finite_layers > 0 {
        abort_reasons.push(
            format!("{new_non_finite_layers} layer(s) developed NaN/Inf weights").into_boxed_str(),
        );
    }
    if max_rank_collapse_bps >= 5_000 || severe_rank1_collapse {
        abort_reasons.push(
            format!("severe effective-rank collapse detected (max_collapse={max_rank_collapse_bps} bps)")
                .into_boxed_str(),
        );
    }
    if max_norm_explosion_bps >= 20_000 {
        abort_reasons.push(
            format!("weight Frobenius explosion detected (+{max_norm_explosion_bps} bps)")
                .into_boxed_str(),
        );
    }
    if max_alpha_spike_x1000.abs() >= 3_000 {
        abort_reasons.push(
            format!("extreme HTSR alpha spike ({max_alpha_spike_x1000} x1000)").into_boxed_str(),
        );
    }
    if dead_row_drift_count >= 4 {
        abort_reasons.push(
            format!("dead/reserved vocabulary hygiene breach ({dead_row_drift_count} drifted rows)")
                .into_boxed_str(),
        );
    }

    if abort_reasons.is_empty() {
        if max_rank_collapse_bps >= 2_500 {
            warning_reasons.push(
                format!("moderate effective-rank drop ({max_rank_collapse_bps} bps)").into_boxed_str(),
            );
        }
        if max_norm_explosion_bps >= 5_000 {
            warning_reasons.push(
                format!("moderate norm growth (+{max_norm_explosion_bps} bps)").into_boxed_str(),
            );
        }
        if max_alpha_spike_x1000.abs() >= 1_500 {
            warning_reasons.push(
                format!("moderate HTSR alpha shift ({max_alpha_spike_x1000} x1000)").into_boxed_str(),
            );
        }
        if dead_row_drift_count > 0 {
            warning_reasons.push(
                format!("{dead_row_drift_count} dead/reserved vocabulary row(s) drifted").into_boxed_str(),
            );
        }
    }

    let _ = ratio_bps_floor(1, 1);
    let _ = BTreeMap::<String, u64>::new();

    let verdict = if !abort_reasons.is_empty() {
        RsiEarlyWarningVerdict::AbortCollapse
    } else if !warning_reasons.is_empty() {
        RsiEarlyWarningVerdict::Warning
    } else {
        RsiEarlyWarningVerdict::Healthy
    };

    Ok(RsiWatchReport {
        verdict,
        policy_passed: verdict != RsiEarlyWarningVerdict::AbortCollapse,
        overlapping_2d_layers: layers.len(),
        mean_alpha_delta_x1000,
        max_alpha_spike_x1000,
        max_rank_collapse_bps,
        max_norm_explosion_bps,
        new_non_finite_layers,
        dead_row_drift_count,
        abort_reasons,
        warning_reasons,
        layers,
    })
}
