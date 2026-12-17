//! Shared Pure-Rust Cyclic-Jacobi spectral analysis and HTSR Hill-MLE tail exponent
//! (`estimate_htsr_tail_alpha_x1000` ported from `upstream spectral benchmark`, `CS-WeightForensics Spec §3`).

use crate::error::WfError;
use crate::limits::SLAB_WINDOW_BYTES;
use crate::safetensors::{SafeTensorsShard, TensorEntry};
use crate::safetensors_decode::decode_slab_to_f64;

/// Data-free scale-invariant HTSR Hill-MLE tail exponent estimator (`alpha * 1000`, clamped to
/// `500..=20_000`). Discards eigenvalues `<= 1e-12 * s_max^2` (above squared-Gram noise floor)
/// and returns `0` for rank-1 / rank-2 degenerate spectra.
#[must_use]
pub fn estimate_htsr_tail_alpha_x1000(sigmas: &[f64]) -> u32 {
    let s_max = sigmas
        .iter()
        .copied()
        .filter(|s| s.is_finite() && *s > 0.0)
        .fold(0.0_f64, f64::max);
    if !s_max.is_finite() || s_max <= 0.0 {
        return 0;
    }
    let inv_max = 1.0 / s_max;
    let mut lambdas: Vec<f64> = sigmas
        .iter()
        .copied()
        .filter(|s| s.is_finite() && *s > 0.0)
        .map(|s| {
            let r = s * inv_max;
            r * r
        })
        .filter(|&l| l.is_finite() && l > 1e-12)
        .collect();
    if lambdas.len() < 3 {
        return 0;
    }
    lambdas.sort_by(|a, b| b.total_cmp(a));
    let k = (lambdas.len() / 2).max(2).min(lambdas.len() - 1);
    let l_min = lambdas[k];
    if l_min <= 0.0 || lambdas[0] <= l_min * (1.0 + 1e-12) {
        return 0;
    }
    let mut sum_ln = 0.0_f64;
    for &l in &lambdas[..k] {
        if l > l_min {
            sum_ln += (l / l_min).ln();
        }
    }
    if !sum_ln.is_finite() || sum_ln <= 1e-12 {
        return 20_000;
    }
    let alpha = 1.0 + (k as f64) / sum_ln;
    if !alpha.is_finite() {
        return 20_000;
    }
    (alpha * 1000.0).round().clamp(500.0, 20_000.0) as u32
}

/// Computes Shannon effective rank `exp(-sum p_i ln p_i)` where `p_i = sigma_i^2 / sum sigma_j^2`.
#[must_use]
pub fn effective_rank_from_sigmas(sigmas: &[f64]) -> f64 {
    let total_sq: f64 = sigmas
        .iter()
        .copied()
        .filter(|s| s.is_finite() && *s > 0.0)
        .map(|s| s * s)
        .sum();
    if !total_sq.is_finite() || total_sq <= 1e-30 {
        return 0.0;
    }
    let mut entropy = 0.0_f64;
    for &s in sigmas {
        if s.is_finite() && s > 0.0 {
            let p = (s * s) / total_sq;
            if p > 1e-18 {
                entropy -= p * p.ln();
            }
        }
    }
    entropy.exp()
}

/// Cyclic Jacobi eigensolver on a symmetric `n x n` PSD Gram matrix `a_in` (`n <= 128`).
/// Returns descending non-negative eigenvalues (singular values squared).
#[must_use]
pub fn jacobi_symmetric_psd_eigenvalues(a_in: &[f64], n: usize) -> Vec<f64> {
    jacobi_symmetric_eigen(a_in, n).0
}

/// Cyclic Jacobi eigensolver on a symmetric `n x n` matrix `a_in`.
/// Returns `(evals_desc, evecs_row_major)` where `evecs_row_major[k * n .. (k + 1) * n]`
/// is the unit eigenvector corresponding to `evals_desc[k]`.
#[must_use]
pub fn jacobi_symmetric_eigen(a_in: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    if n == 0 || a_in.len() != n * n || a_in.iter().any(|x| !x.is_finite()) {
        return (Vec::new(), Vec::new());
    }
    let mut vecs = vec![0.0_f64; n * n];
    for i in 0..n {
        vecs[i * n + i] = 1.0;
    }
    let scale = a_in.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
    if scale == 0.0 {
        return (vec![0.0_f64; n], vecs);
    }
    let mut a: Vec<f64> = a_in.iter().map(|&x| x / scale).collect();
    let max_diag = (0..n)
        .map(|i| a[i * n + i].abs())
        .fold(0.0_f64, f64::max)
        .max(1.0);
    let (rot_eps, stop_eps) = (1e-15 * max_diag, 1e-13 * max_diag);
    for _sweep in 0..60 {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                max_off = max_off.max(apq.abs());
                if apq.abs() <= rot_eps {
                    continue;
                }
                let (app, aqq) = (a[p * n + p], a[q * n + q]);
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + tau.hypot(1.0))
                } else {
                    -1.0 / (-tau + tau.hypot(1.0))
                };
                let c = 1.0 / t.hypot(1.0);
                let s = t * c;
                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;
                for k in 0..n {
                    if k != p && k != q {
                        let (akp, akq) = (a[k * n + p], a[k * n + q]);
                        let (np, nq) = (c * akp - s * akq, s * akp + c * akq);
                        a[k * n + p] = np;
                        a[p * n + k] = np;
                        a[k * n + q] = nq;
                        a[q * n + k] = nq;
                    }
                    let (vkp, vkq) = (vecs[k * n + p], vecs[k * n + q]);
                    vecs[k * n + p] = c * vkp - s * vkq;
                    vecs[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
        if max_off <= stop_eps {
            break;
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| {
        a[j * n + j]
            .max(0.0)
            .total_cmp(&a[i * n + i].max(0.0))
    });
    let mut evals = Vec::with_capacity(n);
    let mut evecs_rows = vec![0.0_f64; n * n];
    for (dst_row, &src_col) in order.iter().enumerate() {
        evals.push(a[src_col * n + src_col].max(0.0) * scale);
        for r in 0..n {
            evecs_rows[dst_row * n + r] = vecs[r * n + src_col];
        }
    }
    (evals, evecs_rows)
}

#[inline]
fn rademacher_sign(col: usize, k_idx: usize) -> f64 {
    let mut z = (col as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add((k_idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    if (z & 1) == 0 {
        1.0
    } else {
        -1.0
    }
}

/// Summary spectrum returned by streaming a 2D+ weight tensor in `<= 16 MiB` slabs.
#[derive(Debug, Clone, PartialEq)]
pub struct StreamingSpectrum {
    pub sigmas: Vec<f64>,
    pub htsr_alpha_x1000: u32,
    pub effective_rank: f64,
    pub top1_over_top2: f64,
    pub top1_energy_ratio: f64,
    pub sketched: bool,
}

/// Streams rows of `entry` in bounded `<= SLAB_WINDOW_BYTES` chunks to compute singular values,
/// HTSR tail alpha, effective rank, and rank-1 spike diagnostics without loading the matrix.
pub fn compute_streaming_spectrum(
    shard: &SafeTensorsShard,
    entry: &TensorEntry,
    max_chunk_bytes: usize,
) -> Result<StreamingSpectrum, WfError> {
    if entry.shape.len() < 2 {
        return Ok(StreamingSpectrum {
            sigmas: Vec::new(),
            htsr_alpha_x1000: 0,
            effective_rank: 0.0,
            top1_over_top2: 0.0,
            top1_energy_ratio: 0.0,
            sketched: false,
        });
    }
    let rows = entry.shape[0];
    let cols: usize = entry.shape[1..]
        .iter()
        .try_fold(1_usize, |a, &b| a.checked_mul(b))
        .unwrap_or(0);
    compute_streaming_spectrum_slice(shard, entry, 0, rows, cols, max_chunk_bytes)
}

/// Precomputed Rademacher projection sketch dimension (`<= 64`).
const SKETCH_DIM: usize = 64;
/// Maximum `cols` for materializing the dense `cols * SKETCH_DIM` sign table (`<= 8 MiB`).
const MAX_TABLE_COLS: usize = 16_384;

/// Single-pass streaming Gram matrix & spectrum accumulator (`<= 16 MiB` slab safe).
///
/// Precomputes the `cols x 64` Rademacher projection table once per tensor instead of calling
/// `SplitMix64` inside the `(row, col, k)` inner loop, yielding >20x faster execution while
/// computing the exact same Rademacher sketch and Gram spectrum.
#[derive(Debug, Clone)]
pub struct StreamingGramAccumulator {
    cols: usize,
    k_dim: usize,
    exact_col_gram: bool,
    sketched: bool,
    row_stride: usize,
    inv_sqrt_k: f64,
    sign_table: Vec<f64>,
    gram: Vec<f64>,
    cur_scale: f64,
    proj_row: Vec<f64>,
    disabled: bool,
}

impl StreamingGramAccumulator {
    /// Creates an accumulator for a `[rows, cols]` 2D matrix slice.
    #[must_use]
    pub fn new(rows: usize, cols: usize, elem_bytes: usize) -> Self {
        let valid_dims = rows >= 2
            && cols >= 2
            && cols
                .checked_mul(elem_bytes)
                .is_some_and(|rb| rb > 0 && rb <= SLAB_WINDOW_BYTES);
        if !valid_dims {
            return Self {
                cols,
                k_dim: 0,
                exact_col_gram: false,
                sketched: true,
                row_stride: 1,
                inv_sqrt_k: 0.0,
                sign_table: Vec::new(),
                gram: Vec::new(),
                cur_scale: 0.0,
                proj_row: Vec::new(),
                disabled: true,
            };
        }

        let exact_col_gram = cols <= SKETCH_DIM && rows.saturating_mul(cols) <= 4_194_304;
        let sketched = !exact_col_gram;
        let k_dim = if exact_col_gram { cols } else { SKETCH_DIM };
        let row_stride = if exact_col_gram || rows <= 4_096 {
            1
        } else {
            (rows / 4_096).max(1)
        };
        let inv_sqrt_k = if exact_col_gram {
            1.0
        } else {
            1.0 / (k_dim as f64).sqrt()
        };

        let sign_table = if !exact_col_gram && cols <= MAX_TABLE_COLS {
            let mut table = Vec::with_capacity(cols * k_dim);
            for c in 0..cols {
                for j in 0..k_dim {
                    table.push(rademacher_sign(c, j) * inv_sqrt_k);
                }
            }
            table
        } else {
            Vec::new()
        };

        Self {
            cols,
            k_dim,
            exact_col_gram,
            sketched,
            row_stride,
            inv_sqrt_k,
            sign_table,
            gram: vec![0.0_f64; k_dim * k_dim],
            cur_scale: 0.0,
            proj_row: vec![0.0_f64; k_dim],
            disabled: false,
        }
    }

    /// Returns `true` if `rows < 2 || cols < 2` or row byte size exceeds `SLAB_WINDOW_BYTES`.
    #[must_use]
    pub const fn is_disabled(&self) -> bool {
        self.disabled
    }

    /// Streams one decoded row (`row_slice.len() == self.cols`) at global index `global_r`.
    pub fn observe_row(&mut self, global_r: usize, row_slice: &[f64]) {
        if self.disabled || !global_r.is_multiple_of(self.row_stride) {
            return;
        }
        if self.exact_col_gram {
            self.proj_row.copy_from_slice(row_slice);
        } else if !self.sign_table.is_empty() {
            let k_dim = self.k_dim;
            self.proj_row.fill(0.0);
            for (c, &val) in row_slice.iter().enumerate() {
                if !val.is_finite() || val == 0.0 {
                    continue;
                }
                let signs = &self.sign_table[c * k_dim..(c + 1) * k_dim];
                for (dst, &s) in self.proj_row.iter_mut().zip(signs.iter()) {
                    *dst += val * s;
                }
            }
        } else {
            self.proj_row.fill(0.0);
            for (c, &val) in row_slice.iter().enumerate() {
                if !val.is_finite() || val == 0.0 {
                    continue;
                }
                let scaled = val * self.inv_sqrt_k;
                for (j, dst) in self.proj_row.iter_mut().enumerate() {
                    *dst += scaled * rademacher_sign(c, j);
                }
            }
        }

        let row_max = self
            .proj_row
            .iter()
            .map(|x| if x.is_finite() { x.abs() } else { 0.0 })
            .fold(0.0_f64, f64::max);
        if row_max == 0.0 {
            return;
        }
        if self.cur_scale == 0.0 {
            self.cur_scale = row_max;
        } else if row_max > self.cur_scale {
            let ratio = self.cur_scale / row_max;
            let ratio_sq = ratio * ratio;
            for g in &mut self.gram {
                *g *= ratio_sq;
            }
            self.cur_scale = row_max;
        }
        let inv_s = 1.0 / self.cur_scale;
        let k_dim = self.k_dim;
        for i in 0..k_dim {
            let xi = if self.proj_row[i].is_finite() {
                self.proj_row[i] * inv_s
            } else {
                0.0
            };
            if xi == 0.0 {
                continue;
            }
            for j in i..k_dim {
                let xj = if self.proj_row[j].is_finite() {
                    self.proj_row[j] * inv_s
                } else {
                    0.0
                };
                self.gram[i * k_dim + j] += xi * xj;
            }
        }
    }

    /// Streams a contiguous decoded slab of `rows_in_slab` rows starting at `start_row`.
    pub fn observe_slab(&mut self, start_row: usize, rows_in_slab: usize, decoded: &[f64]) {
        if self.disabled || self.cols == 0 {
            return;
        }
        for local_r in 0..rows_in_slab {
            let global_r = start_row + local_r;
            if !global_r.is_multiple_of(self.row_stride) {
                continue;
            }
            let row_slice = &decoded[local_r * self.cols..(local_r + 1) * self.cols];
            self.observe_row(global_r, row_slice);
        }
    }

    /// Finalizes the Gram matrix and computes singular values, HTSR alpha, and effective rank.
    #[must_use]
    pub fn finish(mut self) -> StreamingSpectrum {
        if self.disabled {
            return StreamingSpectrum {
                sigmas: Vec::new(),
                htsr_alpha_x1000: 0,
                effective_rank: 0.0,
                top1_over_top2: 0.0,
                top1_energy_ratio: 0.0,
                sketched: self.rows_or_wide_sketched(),
            };
        }
        let k_dim = self.k_dim;
        for i in 0..k_dim {
            for j in (i + 1)..k_dim {
                self.gram[j * k_dim + i] = self.gram[i * k_dim + j];
            }
        }
        let evals = jacobi_symmetric_psd_eigenvalues(&self.gram, k_dim);
        let sigmas: Vec<f64> = evals
            .into_iter()
            .map(|ev| ev.max(0.0).sqrt() * self.cur_scale)
            .collect();
        let htsr_alpha_x1000 = estimate_htsr_tail_alpha_x1000(&sigmas);
        let effective_rank = effective_rank_from_sigmas(&sigmas);
        let s1 = sigmas.first().copied().unwrap_or(0.0);
        let s2 = sigmas.get(1).copied().unwrap_or(0.0);
        let sum_sq: f64 = sigmas.iter().map(|s| s * s).sum();
        let top1_over_top2 = if s2 > 1e-18 {
            s1 / s2
        } else if s1 > 0.0 {
            f64::INFINITY
        } else {
            0.0
        };
        let top1_energy_ratio = if sum_sq > 1e-30 {
            (s1 * s1) / sum_sq
        } else {
            0.0
        };

        StreamingSpectrum {
            sigmas,
            htsr_alpha_x1000,
            effective_rank,
            top1_over_top2,
            top1_energy_ratio,
            sketched: self.sketched,
        }
    }

    const fn rows_or_wide_sketched(&self) -> bool {
        self.cols >= 2
    }
}

/// Streams a `[rows, cols]` 2D slice starting at byte offset `rel_byte_base` inside `entry`
/// (supports both full 2D tensors and individual `[rows, cols]` expert slices of fused 3D MoE
/// tensors `[num_experts, rows, cols]`) in bounded `<= SLAB_WINDOW_BYTES` chunks.
pub fn compute_streaming_spectrum_slice(
    shard: &SafeTensorsShard,
    entry: &TensorEntry,
    rel_byte_base: u64,
    rows: usize,
    cols: usize,
    max_chunk_bytes: usize,
) -> Result<StreamingSpectrum, WfError> {
    if rows < 2 || cols < 2 {
        return Ok(StreamingSpectrum {
            sigmas: Vec::new(),
            htsr_alpha_x1000: 0,
            effective_rank: 0.0,
            top1_over_top2: 0.0,
            top1_energy_ratio: 0.0,
            sketched: false,
        });
    }

    let elem_bytes = entry.dtype.byte_size();
    let Some(row_bytes) = cols.checked_mul(elem_bytes) else {
        return Ok(StreamingSpectrum {
            sigmas: Vec::new(),
            htsr_alpha_x1000: 0,
            effective_rank: 0.0,
            top1_over_top2: 0.0,
            top1_energy_ratio: 0.0,
            sketched: true,
        });
    };
    if row_bytes == 0 || row_bytes > SLAB_WINDOW_BYTES {
        return Ok(StreamingSpectrum {
            sigmas: Vec::new(),
            htsr_alpha_x1000: 0,
            effective_rank: 0.0,
            top1_over_top2: 0.0,
            top1_energy_ratio: 0.0,
            sketched: true,
        });
    }

    let mut acc = StreamingGramAccumulator::new(rows, cols, elem_bytes);
    let rows_per_slab = (max_chunk_bytes.min(SLAB_WINDOW_BYTES) / row_bytes).max(1);
    let mut raw = Vec::new();
    let mut decoded = Vec::new();

    let mut r_idx = 0_usize;
    while r_idx < rows {
        let take = (rows - r_idx).min(rows_per_slab);
        let byte_len = take * row_bytes;
        let rel_off = rel_byte_base
            .checked_add((r_idx as u64).saturating_mul(row_bytes as u64))
            .ok_or_else(|| WfError::MalformedSafeTensors("spectrum slice offset overflow".into()))?;
        raw.resize(byte_len, 0);
        shard.read_tensor_range(entry, rel_off, &mut raw)?;
        decode_slab_to_f64(entry.dtype, &raw, &mut decoded)?;
        acc.observe_slab(r_idx, take, &decoded);
        r_idx += take;
    }

    Ok(acc.finish())
}
