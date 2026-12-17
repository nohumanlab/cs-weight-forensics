//! Bounded-slab checkpoint lineage comparison (`cosine`, `relative_l2`, streaming `Linear CKA`).

use std::collections::BTreeSet;
use std::path::Path;

use serde::Serialize;

use cs_wf_core::error::WfError;
use cs_wf_core::limits::SLAB_WINDOW_BYTES;
use cs_wf_core::safetensors::{ModelShardSet, SafeTensorsShard, TensorEntry};
use cs_wf_core::safetensors_decode::decode_slab_to_f64;

/// Coarse phylogenetic lineage classification between two checkpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LineageVerdict {
    IdenticalClone,
    LightFineTune,
    DerivedLineage,
    IndependentModel,
}

/// Per-tensor lineage diff metrics.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TensorDiffEntry {
    pub tensor: Box<str>,
    pub cosine_similarity: f64,
    pub relative_l2_diff: f64,
    pub max_abs_diff: f64,
    pub linear_cka: Option<f64>,
}

/// Checkpoint-to-checkpoint lineage diff report.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LineageDiffReport {
    pub verdict: LineageVerdict,
    pub common_tensors: usize,
    pub shape_mismatched_tensors: usize,
    pub base_only_tensors: usize,
    pub target_only_tensors: usize,
    pub tensor_overlap_ratio: f64,
    pub mean_cosine_similarity: f64,
    pub mean_relative_l2_diff: f64,
    pub mean_linear_cka: f64,
    pub max_abs_diff: f64,
    pub per_tensor: Vec<TensorDiffEntry>,
}

fn diff_tensor_pair(
    b_shard: &SafeTensorsShard,
    b_entry: &TensorEntry,
    t_shard: &SafeTensorsShard,
    t_entry: &TensorEntry,
) -> Result<TensorDiffEntry, WfError> {
    let elem_cap = (SLAB_WINDOW_BYTES / 8).min(512 * 1024);
    let b_width = b_entry.dtype.byte_size();
    let t_width = t_entry.dtype.byte_size();

    let is_2d = b_entry.shape.len() >= 2 && b_entry.shape[0] >= 2;
    let cols: usize = if is_2d {
        b_entry.shape[1..].iter().product()
    } else {
        0
    };
    let sketch_d = if is_2d && cols >= 2 { cols.min(32) } else { 0 };
    let rows = if is_2d { b_entry.shape[0] } else { 0 };

    let mut dot = 0.0_f64;
    let mut b_sq = 0.0_f64;
    let mut t_sq = 0.0_f64;
    let mut diff_sq = 0.0_f64;
    let mut max_abs = 0.0_f64;

    let mut sum_x = vec![0.0_f64; sketch_d];
    let mut sum_y = vec![0.0_f64; sketch_d];
    let mut xx = vec![0.0_f64; sketch_d * sketch_d];
    let mut yy = vec![0.0_f64; sketch_d * sketch_d];
    let mut yx = vec![0.0_f64; sketch_d * sketch_d];

    let mut b_raw = Vec::new();
    let mut t_raw = Vec::new();
    let mut b_vals = Vec::new();
    let mut t_vals = Vec::new();

    if sketch_d > 0 {
        let rows_per_slab = (elem_cap / cols).max(1);
        let mut r_idx = 0_usize;
        while r_idx < rows {
            let take = (rows - r_idx).min(rows_per_slab);
            let elems = take * cols;
            b_raw.resize(elems * b_width, 0);
            t_raw.resize(elems * t_width, 0);
            let b_off = (r_idx as u64) * ((cols * b_width) as u64);
            let t_off = (r_idx as u64) * ((cols * t_width) as u64);
            b_shard.read_tensor_range(b_entry, b_off, &mut b_raw)?;
            t_shard.read_tensor_range(t_entry, t_off, &mut t_raw)?;
            decode_slab_to_f64(b_entry.dtype, &b_raw, &mut b_vals)?;
            decode_slab_to_f64(t_entry.dtype, &t_raw, &mut t_vals)?;

            for lr in 0..take {
                let x_row = &b_vals[lr * cols..(lr + 1) * cols];
                let y_row = &t_vals[lr * cols..(lr + 1) * cols];
                for (&x, &y) in x_row.iter().zip(y_row.iter()) {
                    if x.is_finite() && y.is_finite() {
                        dot += x * y;
                        b_sq += x * x;
                        t_sq += y * y;
                        let d = x - y;
                        diff_sq += d * d;
                        max_abs = max_abs.max(d.abs());
                    }
                }
                for i in 0..sketch_d {
                    let xi = x_row[i];
                    let yi = y_row[i];
                    if !xi.is_finite() || !yi.is_finite() {
                        continue;
                    }
                    sum_x[i] += xi;
                    sum_y[i] += yi;
                    for j in 0..sketch_d {
                        let xj = x_row[j];
                        let yj = y_row[j];
                        if !xj.is_finite() || !yj.is_finite() {
                            continue;
                        }
                        xx[i * sketch_d + j] += xi * xj;
                        yy[i * sketch_d + j] += yi * yj;
                        yx[i * sketch_d + j] += yi * xj;
                    }
                }
            }
            r_idx += take;
        }
    } else {
        let total_elems = usize::try_from(b_entry.numel().unwrap_or(0)).unwrap_or(0);
        let mut done = 0_usize;
        while done < total_elems {
            let take = (total_elems - done).min(elem_cap);
            b_raw.resize(take * b_width, 0);
            t_raw.resize(take * t_width, 0);
            b_shard.read_tensor_range(b_entry, (done * b_width) as u64, &mut b_raw)?;
            t_shard.read_tensor_range(t_entry, (done * t_width) as u64, &mut t_raw)?;
            decode_slab_to_f64(b_entry.dtype, &b_raw, &mut b_vals)?;
            decode_slab_to_f64(t_entry.dtype, &t_raw, &mut t_vals)?;
            for (&x, &y) in b_vals.iter().zip(t_vals.iter()) {
                if x.is_finite() && y.is_finite() {
                    dot += x * y;
                    b_sq += x * x;
                    t_sq += y * y;
                    let d = x - y;
                    diff_sq += d * d;
                    max_abs = max_abs.max(d.abs());
                }
            }
            done += take;
        }
    }

    let denom = (b_sq * t_sq).sqrt();
    let cosine_similarity = if denom > 1e-30 {
        (dot / denom).clamp(-1.0, 1.0)
    } else if diff_sq == 0.0 {
        1.0
    } else {
        0.0
    };
    let relative_l2_diff = if b_sq > 1e-30 {
        (diff_sq / b_sq).sqrt()
    } else {
        diff_sq.sqrt()
    };

    let linear_cka = if sketch_d > 0 && rows >= 2 {
        let rf = rows as f64;
        let mut norm_xx = 0.0_f64;
        let mut norm_yy = 0.0_f64;
        let mut norm_yx = 0.0_f64;
        for i in 0..sketch_d {
            for j in 0..sketch_d {
                let cxx = xx[i * sketch_d + j] - (sum_x[i] * sum_x[j]) / rf;
                let cyy = yy[i * sketch_d + j] - (sum_y[i] * sum_y[j]) / rf;
                let cyx = yx[i * sketch_d + j] - (sum_y[i] * sum_x[j]) / rf;
                norm_xx += cxx * cxx;
                norm_yy += cyy * cyy;
                norm_yx += cyx * cyx;
            }
        }
        let cka_denom = (norm_xx * norm_yy).sqrt();
        if cka_denom > 1e-30 {
            Some((norm_yx / cka_denom).clamp(0.0, 1.0))
        } else {
            Some(if norm_yx == 0.0 && diff_sq == 0.0 { 1.0 } else { 0.0 })
        }
    } else {
        None
    };

    Ok(TensorDiffEntry {
        tensor: b_entry.name.clone(),
        cosine_similarity,
        relative_l2_diff,
        max_abs_diff: max_abs,
        linear_cka,
    })
}

/// Compares `base_path` and `target_path` SafeTensors checkpoints in bounded slabs.
pub fn run_lineage_diff(base_path: &Path, target_path: &Path) -> Result<LineageDiffReport, WfError> {
    let base = ModelShardSet::open(base_path)?;
    let target = ModelShardSet::open(target_path)?;

    let base_names: BTreeSet<&str> = base.tensor_locations.keys().map(AsRef::as_ref).collect();
    let target_names: BTreeSet<&str> = target.tensor_locations.keys().map(AsRef::as_ref).collect();
    let union_count = base_names.union(&target_names).count();

    let mut base_only_tensors = 0_usize;
    let mut target_only_tensors = 0_usize;
    let mut shape_mismatched_tensors = 0_usize;
    let mut per_tensor = Vec::new();

    for name in &base_names {
        if !target_names.contains(name) {
            base_only_tensors += 1;
        }
    }
    for name in &target_names {
        if !base_names.contains(name) {
            target_only_tensors += 1;
        }
    }

    for name in base_names.intersection(&target_names) {
        let Some((b_shard, b_entry)) = base.get_tensor(name) else {
            continue;
        };
        let Some((t_shard, t_entry)) = target.get_tensor(name) else {
            continue;
        };
        if b_entry.shape != t_entry.shape {
            shape_mismatched_tensors += 1;
            continue;
        }
        per_tensor.push(diff_tensor_pair(b_shard, b_entry, t_shard, t_entry)?);
    }

    let common_tensors = per_tensor.len();
    let tensor_overlap_ratio = if union_count > 0 {
        (common_tensors as f64) / (union_count as f64)
    } else {
        0.0
    };
    let mean_cosine_similarity = if common_tensors > 0 {
        per_tensor.iter().map(|t| t.cosine_similarity).sum::<f64>() / (common_tensors as f64)
    } else {
        0.0
    };
    let mean_relative_l2_diff = if common_tensors > 0 {
        per_tensor.iter().map(|t| t.relative_l2_diff).sum::<f64>() / (common_tensors as f64)
    } else {
        1.0
    };
    let cka_vals: Vec<f64> = per_tensor.iter().filter_map(|t| t.linear_cka).collect();
    let mean_linear_cka = if cka_vals.is_empty() {
        mean_cosine_similarity.abs()
    } else {
        cka_vals.iter().sum::<f64>() / (cka_vals.len() as f64)
    };
    let max_abs_diff = per_tensor
        .iter()
        .map(|t| t.max_abs_diff)
        .fold(0.0_f64, f64::max);

    let verdict = if common_tensors == 0 {
        LineageVerdict::IndependentModel
    } else if tensor_overlap_ratio >= 0.999
        && mean_relative_l2_diff <= 1e-5
        && mean_cosine_similarity >= 0.999_999
    {
        LineageVerdict::IdenticalClone
    } else if tensor_overlap_ratio >= 0.80
        && mean_cosine_similarity >= 0.95
        && mean_relative_l2_diff <= 0.35
        && mean_linear_cka >= 0.90
    {
        LineageVerdict::LightFineTune
    } else if tensor_overlap_ratio >= 0.50
        && (mean_cosine_similarity >= 0.50 || mean_linear_cka >= 0.60)
    {
        LineageVerdict::DerivedLineage
    } else {
        LineageVerdict::IndependentModel
    };

    Ok(LineageDiffReport {
        verdict,
        common_tensors,
        shape_mismatched_tensors,
        base_only_tensors,
        target_only_tensors,
        tensor_overlap_ratio,
        mean_cosine_similarity,
        mean_relative_l2_diff,
        mean_linear_cka,
        max_abs_diff,
        per_tensor,
    })
}
