//! Disk-only Weight CT-Scan streaming `<= 16 MiB` tensor slabs across bounded Rayon threads.

use std::path::Path;

use rayon::prelude::*;
use serde::Serialize;

use wf_metrology::ratio_bps_floor;
use cs_wf_core::error::WfError;
use cs_wf_core::limits::{
    bounded_per_thread_raw_slab_bytes, HTSR_HEALTHY_ALPHA_MAX_X1000, HTSR_HEALTHY_ALPHA_MIN_X1000,
    MAX_CLI_THREADS, SLAB_WINDOW_BYTES,
};
use cs_wf_core::safetensors::{ModelShardSet, SafeTensorsShard, TensorEntry};
use cs_wf_core::safetensors_decode::decode_slab_to_f64;
use cs_wf_core::spectral::StreamingGramAccumulator;

/// Per-layer HTSR & numerical health classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SpectralHealth {
    Healthy,
    OverTrained,
    UnderTrained,
    RankCollapsed,
    Degenerate,
    Vector1D,
}

/// Per-layer Weight CT-Scan telemetry.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LayerCtScan {
    pub name: Box<str>,
    pub dtype: &'static str,
    pub shape: Vec<usize>,
    pub numel: u64,
    pub frobenius_norm: f64,
    pub rms_norm: f64,
    pub zero_bps: u64,
    pub subnormal_count: u64,
    pub nan_inf_count: u64,
    pub htsr_alpha_x1000: u32,
    pub effective_rank: f64,
    pub top_singular_value: f64,
    pub sketched: bool,
    pub spectral_health: SpectralHealth,
}

/// Model-wide Weight CT-Scan summary report.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CtScanReport {
    pub threads_used: usize,
    pub shards_scanned: usize,
    pub layers_scanned: usize,
    pub total_params: u64,
    pub total_bytes: u64,
    pub mean_htsr_alpha_x1000: u32,
    pub healthy_2d_layers: usize,
    pub matrix_2d_layers: usize,
    pub healthy_layer_bps: u64,
    pub non_finite_layers: usize,
    pub layers: Vec<LayerCtScan>,
}

fn scan_single_layer(
    shard: &SafeTensorsShard,
    entry: &TensorEntry,
    threads_used: usize,
) -> Result<LayerCtScan, WfError> {
    let elem_bytes = entry.dtype.byte_size();
    let slab_cap = bounded_per_thread_raw_slab_bytes(threads_used, elem_bytes);
    let mut sum_sq = 0.0_f64;
    let mut total = 0_u64;
    let mut zero_count = 0_u64;
    let mut subnormal_count = 0_u64;
    let mut nan_inf_count = 0_u64;
    let mut decoded = Vec::new();

    let cols = if entry.shape.len() >= 2 {
        entry.shape[1..].iter().try_fold(1_usize, |a, &b| a.checked_mul(b)).unwrap_or(0)
    } else {
        0
    };
    let is_matrix = entry.dtype.is_float()
        && entry.shape.len() >= 2
        && entry.shape[0] >= 2
        && cols >= 2;
    let row_bytes = cols.saturating_mul(elem_bytes);
    let can_stream_rows = is_matrix && row_bytes > 0 && row_bytes <= SLAB_WINDOW_BYTES;

    let mut gram_acc = if can_stream_rows {
        Some(StreamingGramAccumulator::new(entry.shape[0], cols, elem_bytes))
    } else {
        None
    };

    if can_stream_rows {
        let rows = entry.shape[0];
        let rows_per_slab = (slab_cap / row_bytes).max(1);
        let mut raw = Vec::new();
        let mut r_idx = 0_usize;
        while r_idx < rows {
            let take = (rows - r_idx).min(rows_per_slab);
            let need = take * row_bytes;
            raw.resize(need, 0);
            shard.read_tensor_range(entry, (r_idx as u64) * (row_bytes as u64), &mut raw)?;
            let st = decode_slab_to_f64(entry.dtype, &raw, &mut decoded)?;
            total += st.total;
            zero_count += st.zero_count;
            subnormal_count += st.subnormal_count;
            nan_inf_count += st.nan_count + st.inf_count;
            for &v in &decoded {
                if v.is_finite() {
                    sum_sq += v * v;
                }
            }
            if let Some(ref mut acc) = gram_acc
                && nan_inf_count == 0
            {
                acc.observe_slab(r_idx, take, &decoded);
            }
            r_idx += take;
        }
    } else {
        shard.stream_tensor_raw(entry, slab_cap, |raw| {
            let st = decode_slab_to_f64(entry.dtype, raw, &mut decoded)?;
            total += st.total;
            zero_count += st.zero_count;
            subnormal_count += st.subnormal_count;
            nan_inf_count += st.nan_count + st.inf_count;
            for &v in &decoded {
                if v.is_finite() {
                    sum_sq += v * v;
                }
            }
            Ok(())
        })?;
    }

    let frobenius_norm = sum_sq.sqrt();
    let rms_norm = if total > 0 {
        (sum_sq / (total as f64)).sqrt()
    } else {
        0.0
    };
    let zero_bps = ratio_bps_floor(zero_count, total).unwrap_or(0);

    let (htsr_alpha_x1000, effective_rank, top_singular_value, sketched, spectral_health) =
        if nan_inf_count > 0 || !frobenius_norm.is_finite() || frobenius_norm == 0.0 {
            (0, 0.0, 0.0, false, SpectralHealth::Degenerate)
        } else if !is_matrix {
            (0, 1.0, frobenius_norm, false, SpectralHealth::Vector1D)
        } else if let Some(acc) = gram_acc {
            let spec = acc.finish();
            let top_sv = spec.sigmas.first().copied().unwrap_or(0.0);
            let health = if spec.htsr_alpha_x1000 == 0 || spec.effective_rank < 1.5 {
                SpectralHealth::RankCollapsed
            } else if spec.htsr_alpha_x1000 < HTSR_HEALTHY_ALPHA_MIN_X1000 {
                SpectralHealth::OverTrained
            } else if spec.htsr_alpha_x1000 <= HTSR_HEALTHY_ALPHA_MAX_X1000 {
                SpectralHealth::Healthy
            } else {
                SpectralHealth::UnderTrained
            };
            (
                spec.htsr_alpha_x1000,
                spec.effective_rank,
                top_sv,
                spec.sketched,
                health,
            )
        } else {
            (0, 0.0, 0.0, true, SpectralHealth::RankCollapsed)
        };

    Ok(LayerCtScan {
        name: entry.name.clone(),
        dtype: entry.dtype.as_str(),
        shape: entry.shape.clone(),
        numel: total,
        frobenius_norm,
        rms_norm,
        zero_bps,
        subnormal_count,
        nan_inf_count,
        htsr_alpha_x1000,
        effective_rank,
        top_singular_value,
        sketched,
        spectral_health,
    })
}

/// Runs disk-only bounded-slab Weight CT-Scan across all shards in `path`.
pub fn run_ct_scan(path: &Path, threads: usize) -> Result<CtScanReport, WfError> {
    let shards = ModelShardSet::open(path)?;
    let threads_used = threads.clamp(1, MAX_CLI_THREADS);

    let mut work: Vec<(&SafeTensorsShard, &TensorEntry)> = Vec::new();
    for shard in &shards.shards {
        for entry in shard.tensors.values() {
            work.push((shard, entry));
        }
    }

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads_used)
        .build()
        .map_err(|err| WfError::IoRuntime(format!("rayon pool init failed: {err}").into_boxed_str()))?;

    let results: Result<Vec<LayerCtScan>, WfError> = pool.install(|| {
        work.par_iter()
            .map(|&(shard, entry)| scan_single_layer(shard, entry, threads_used))
            .collect()
    });
    let mut layers = results?;
    layers.sort_by(|a, b| a.name.cmp(&b.name));

    let total_params: u64 = layers.iter().map(|l| l.numel).sum();
    let matrix_layers: Vec<&LayerCtScan> = layers
        .iter()
        .filter(|l| l.spectral_health != SpectralHealth::Vector1D)
        .collect();
    let matrix_2d_layers = matrix_layers.len();
    let healthy_2d_layers = matrix_layers
        .iter()
        .filter(|l| l.spectral_health == SpectralHealth::Healthy)
        .count();
    let alpha_vals: Vec<u32> = matrix_layers
        .iter()
        .filter(|l| l.htsr_alpha_x1000 > 0)
        .map(|l| l.htsr_alpha_x1000)
        .collect();
    let mean_htsr_alpha_x1000 = if alpha_vals.is_empty() {
        0
    } else {
        let sum: u64 = alpha_vals.iter().map(|&a| u64::from(a)).sum();
        (sum / (alpha_vals.len() as u64)) as u32
    };
    let healthy_layer_bps =
        ratio_bps_floor(healthy_2d_layers as u64, matrix_2d_layers as u64).unwrap_or(0);
    let non_finite_layers = layers.iter().filter(|l| l.nan_inf_count > 0).count();

    Ok(CtScanReport {
        threads_used,
        shards_scanned: shards.shards.len(),
        layers_scanned: layers.len(),
        total_params,
        total_bytes: shards.total_bytes,
        mean_htsr_alpha_x1000,
        healthy_2d_layers,
        matrix_2d_layers,
        healthy_layer_bps,
        non_finite_layers,
        layers,
    })
}
