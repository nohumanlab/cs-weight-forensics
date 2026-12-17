//! Pure-Rust Philox4x32-10 PRNG, ChaCha20 null-control PRNG, and CUDA SM-grid detector
//! (`CS-WeightForensics Spec §1.1`, `SM in {132, 148, 152}` at `2,048 threads/SM`).

use std::f64::consts::TAU;

use crate::cert_schema::PhiloxSmSignature;
use crate::limits::{PHILOX_CANDIDATE_SM_COUNTS, PHILOX_THREADS_PER_SM};

const PHILOX_M4X32_0: u32 = 0xD251_1F53;
const PHILOX_M4X32_1: u32 = 0xCD9E_8D57;
const PHILOX_W32_0: u32 = 0x9E37_79B9;
const PHILOX_W32_1: u32 = 0xBB67_AE85;

/// Canonical common seeds probed during Philox SM-grid replay.
const COMMON_PROBE_SEEDS: &[u64] = &[0, 1, 42, 123, 1234, 1337, 2024, 2025, 2026, 3407, 4242];

/// Single-block 10-round `Philox4x32-10` evaluation (`Random123` / NVIDIA cuRAND layout).
#[must_use]
pub fn philox4x32_10(mut ctr: [u32; 4], mut key: [u32; 2]) -> [u32; 4] {
    for round in 0..10 {
        let prod0 = u64::from(PHILOX_M4X32_0) * u64::from(ctr[0]);
        let prod1 = u64::from(PHILOX_M4X32_1) * u64::from(ctr[2]);
        let hi0 = (prod0 >> 32) as u32;
        let lo0 = prod0 as u32;
        let hi1 = (prod1 >> 32) as u32;
        let lo1 = prod1 as u32;
        ctr = [
            hi1 ^ ctr[1] ^ key[0],
            lo1,
            hi0 ^ ctr[3] ^ key[1],
            lo0,
        ];
        if round < 9 {
            key[0] = key[0].wrapping_add(PHILOX_W32_0);
            key[1] = key[1].wrapping_add(PHILOX_W32_1);
        }
    }
    ctr
}

fn u32_to_unit_open_one(x: u32) -> f64 {
    (f64::from(x) + 0.5) / 4_294_967_296.0
}

/// Converts a 4-word Philox output into 4 independent Box-Muller standard normals `N(0, 1)`.
#[must_use]
pub fn box_muller_4(words: [u32; 4]) -> [f64; 4] {
    let u0 = u32_to_unit_open_one(words[0]).max(1e-12);
    let u1 = u32_to_unit_open_one(words[1]);
    let u2 = u32_to_unit_open_one(words[2]).max(1e-12);
    let u3 = u32_to_unit_open_one(words[3]);
    let r0 = (-2.0 * u0.ln()).sqrt();
    let t0 = TAU * u1;
    let r1 = (-2.0 * u2.ln()).sqrt();
    let t1 = TAU * u3;
    [r0 * t0.cos(), r0 * t0.sin(), r1 * t1.cos(), r1 * t1.sin()]
}

/// Generates synthetic PyTorch/cuRAND-style grid-strided `Philox4x32-10` normal weights
/// (`G = 2048 * sm_count` threads; thread `tid` writes `tid + (4 * step + r) * G`).
#[must_use]
pub fn generate_philox_sm_grid_weights(
    seed: u64,
    offset: u32,
    sm_count: usize,
    len: usize,
    std_dev: f64,
) -> Vec<f64> {
    let grid = sm_count.max(1) * PHILOX_THREADS_PER_SM;
    let key = [seed as u32, (seed >> 32) as u32];
    let mut out = vec![0.0_f64; len];
    let mut idx = 0_usize;
    while idx < len {
        let step = (idx / (grid * 4)) as u32;
        let rem = idx % (grid * 4);
        let lane = rem / grid;
        let tid = (rem % grid) as u32;
        let words = philox4x32_10([step, 0, tid, offset], key);
        let norms = box_muller_4(words);
        out[idx] = norms[lane] * std_dev;
        idx += 1;
    }
    out
}

/// Deterministic Pure-Rust `ChaCha20` block cipher (RFC 8439 quarter-rounds) used for
/// CPU null-control weight generation and future Phase `p2` CPU re-initialization.
#[must_use]
pub fn chacha20_block(key: [u32; 8], counter: u32, nonce: [u32; 3]) -> [u32; 16] {
    let initial = [
        0x6170_7865,
        0x3320_646e,
        0x7962_2d32,
        0x6b20_6574,
        key[0],
        key[1],
        key[2],
        key[3],
        key[4],
        key[5],
        key[6],
        key[7],
        counter,
        nonce[0],
        nonce[1],
        nonce[2],
    ];
    let mut st = initial;
    for _ in 0..10 {
        qr(&mut st, 0, 4, 8, 12);
        qr(&mut st, 1, 5, 9, 13);
        qr(&mut st, 2, 6, 10, 14);
        qr(&mut st, 3, 7, 11, 15);
        qr(&mut st, 0, 5, 10, 15);
        qr(&mut st, 1, 6, 11, 12);
        qr(&mut st, 2, 7, 8, 13);
        qr(&mut st, 3, 4, 9, 14);
    }
    for (s, init) in st.iter_mut().zip(initial.iter()) {
        *s = s.wrapping_add(*init);
    }
    st
}

fn qr(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
    s[a] = s[a].wrapping_add(s[b]);
    s[d] = (s[d] ^ s[a]).rotate_left(16);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_left(12);
    s[a] = s[a].wrapping_add(s[b]);
    s[d] = (s[d] ^ s[a]).rotate_left(8);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_left(7);
}

/// Generates deterministic CPU `ChaCha20` normal `N(0, std_dev^2)` weights (null control).
#[must_use]
pub fn generate_chacha20_normal_weights(seed: u64, len: usize, std_dev: f64) -> Vec<f64> {
    let key = [
        seed as u32,
        (seed >> 32) as u32,
        0x243f_6a88,
        0x85a3_08d3,
        0x1319_8a2e,
        0x0370_7344,
        0xa409_3822,
        0x299f_31d0,
    ];
    let nonce = [0x1122_3344, 0x5566_7788, 0x99aa_bbcc];
    let mut out = Vec::with_capacity(len);
    let mut ctr = 0_u32;
    while out.len() < len {
        let block = chacha20_block(key, ctr, nonce);
        for &chunk in block.as_chunks::<4>().0 {
            let norms = box_muller_4(chunk);
            for n in norms {
                if out.len() == len {
                    break;
                }
                out.push(n * std_dev);
            }
        }
        ctr = ctr.wrapping_add(1);
    }
    out
}

/// Forensic result from scanning a tensor slice against Philox SM grid candidates.
#[derive(Debug, Clone, PartialEq)]
pub struct PhiloxScanResult {
    pub signature: PhiloxSmSignature,
    pub max_sm_z_score: f64,
    pub best_sm_geometry: Option<usize>,
    pub matched_seed: Option<u64>,
    pub sm_disambiguated: bool,
}

fn philox_expected_at(idx: usize, sm_count: usize, seed: u64) -> f64 {
    let grid = sm_count * PHILOX_THREADS_PER_SM;
    let step = (idx / (grid * 4)) as u32;
    let rem = idx % (grid * 4);
    let lane = rem / grid;
    let tid = (rem % grid) as u32;
    let key = [seed as u32, (seed >> 32) as u32];
    let words = philox4x32_10([step, 0, tid, 0], key);
    box_muller_4(words)[lane]
}

fn replay_z_score_range_signed(
    weights: &[f64],
    sm_count: usize,
    seed: u64,
    start: usize,
    end: usize,
    stride: usize,
) -> f64 {
    if end <= start || stride == 0 {
        return 0.0;
    }
    let mut dot = 0.0_f64;
    let mut sum_ww = 0.0_f64;
    let mut sum_pp = 0.0_f64;
    let mut count = 0_usize;
    let mut idx = start;
    while idx < end {
        let w = weights[idx];
        if w.is_finite() {
            let p = philox_expected_at(idx, sm_count, seed);
            dot += w * p;
            sum_ww += w * w;
            sum_pp += p * p;
            count += 1;
        }
        idx += stride;
    }
    if count < 16 || sum_ww <= 1e-24 || sum_pp <= 1e-24 {
        return 0.0;
    }
    let r = (dot / (sum_ww * sum_pp).sqrt()).clamp(-1.0, 1.0);
    (count as f64).sqrt() * r
}

fn lag_periodicity_raw_r_at(weights: &[f64], lag: usize) -> (f64, usize) {
    if lag == 0 || weights.len() <= lag + 64 {
        return (0.0, 0);
    }
    let avail = weights.len() - lag;
    let stride = (avail / 32_768).max(1);
    let mut sum_a = 0.0_f64;
    let mut sum_b = 0.0_f64;
    let mut sum_aa = 0.0_f64;
    let mut sum_bb = 0.0_f64;
    let mut sum_ab = 0.0_f64;
    let mut n = 0_usize;
    let mut i = 0_usize;
    while i < avail {
        let a = weights[i];
        let b = weights[i + lag];
        if a.is_finite() && b.is_finite() {
            sum_a += a;
            sum_b += b;
            sum_aa += a * a;
            sum_bb += b * b;
            sum_ab += a * b;
            n += 1;
        }
        i += stride;
    }
    if n < 32 {
        return (0.0, n);
    }
    let nf = n as f64;
    let var_a = sum_aa - (sum_a * sum_a) / nf;
    let var_b = sum_bb - (sum_b * sum_b) / nf;
    if var_a <= 1e-24 || var_b <= 1e-24 {
        return (0.0, n);
    }
    let cov = sum_ab - (sum_a * sum_b) / nf;
    let r = (cov / (var_a * var_b).sqrt()).clamp(-1.0, 1.0).abs();
    (r, n)
}

/// Computes background-corrected excess periodicity z-score at `lag = sm_count * 2048`
/// relative to adjacent SM lags (`sm +/- 1..=3`) and exact row-aligned matrix shifts
/// (`(lag / cols +/- 1, +/- 2) * cols` when `lag % cols == 0`), comparing scale-free
/// correlation `r` before multiplying by `sqrt(n)` so integer stride rounding cannot leak bias.
fn lag_periodicity_z_score(weights: &[f64], sm_count: usize, row_stride: Option<usize>) -> f64 {
    let Some(target_lag) = sm_count.checked_mul(PHILOX_THREADS_PER_SM) else {
        return 0.0;
    };
    let (target_r, target_n) = lag_periodicity_raw_r_at(weights, target_lag);
    if target_n < 32 {
        return 0.0;
    }
    let target_nf = (target_n as f64).sqrt();
    let target_z = target_nf * target_r;
    if target_z < 3.0 {
        return target_z;
    }
    let mut max_adj_r = 0.0_f64;
    for delta in [-3_isize, -2, -1, 1, 2, 3] {
        if let Some(adj_sm) = sm_count.checked_add_signed(delta)
            && let Some(adj_lag) = adj_sm.checked_mul(PHILOX_THREADS_PER_SM)
        {
            let (adj_r, adj_n) = lag_periodicity_raw_r_at(weights, adj_lag);
            if adj_n >= 32 {
                max_adj_r = max_adj_r.max(adj_r);
            }
        }
    }
    if let Some(cols) = row_stride
        && cols > 0
        && target_lag.is_multiple_of(cols)
    {
        let row_shift = target_lag / cols;
        for r_delta in [-2_isize, -1, 1, 2] {
            if let Some(adj_rows) = row_shift.checked_add_signed(r_delta)
                && adj_rows > 0
                && let Some(adj_lag) = adj_rows.checked_mul(cols)
            {
                let (adj_r, adj_n) = lag_periodicity_raw_r_at(weights, adj_lag);
                if adj_n >= 32 {
                    max_adj_r = max_adj_r.max(adj_r);
                }
            }
        }
    }
    (target_r - max_adj_r).max(0.0) * target_nf
}

/// Scans `weights` for CUDA Philox SM grid signatures (`132/148/152` at `2048` threads/SM).
///
/// Uses a two-stage screen + disjoint holdout verification on post-wrap indices (`i >= 2048*132`)
/// so wrong-SM hypotheses fail cleanly and `ChaCha20` null controls suffer zero multiple-testing inflation.
#[must_use]
pub fn detect_philox_sm_grid(weights: &[f64], probe_seed: Option<u64>) -> PhiloxScanResult {
    detect_philox_sm_grid_with_row_stride(weights, None, probe_seed)
}

/// Shape-aware Philox SM grid scan accounting for 2D matrix `row_stride` (`hidden_dim`)
/// during lag-baseline negative control subtraction.
#[must_use]
pub fn detect_philox_sm_grid_with_row_stride(
    weights: &[f64],
    row_stride: Option<usize>,
    probe_seed: Option<u64>,
) -> PhiloxScanResult {
    let min_wrap = 132 * PHILOX_THREADS_PER_SM;
    if weights.len() <= min_wrap + 1_024 {
        return PhiloxScanResult {
            signature: PhiloxSmSignature::NotDetected,
            max_sm_z_score: 0.0,
            best_sm_geometry: None,
            matched_seed: None,
            sm_disambiguated: false,
        };
    }

    let post_start = min_wrap;
    let post_len = weights.len() - post_start;
    let screen_end = post_start + (post_len / 8).clamp(512, 4_096).min(post_len);
    let holdout_start = screen_end;
    let holdout_stride = ((weights.len() - holdout_start) / 32_768).max(1);

    let mut seeds: Vec<u64> = COMMON_PROBE_SEEDS.to_vec();
    if let Some(s) = probe_seed
        && !seeds.contains(&s)
    {
        seeds.push(s);
    }

    let mut best_z = 0.0_f64;
    let mut best_sm: Option<usize> = None;
    let mut best_seed: Option<u64> = None;

    for &sm in PHILOX_CANDIDATE_SM_COUNTS {
        // Screen candidate seeds on the disjoint screen prefix (positive correlation only),
        // then score only the top seed on holdout requiring consistent positive sign.
        let mut top_seed = seeds[0];
        let mut top_screen = f64::NEG_INFINITY;
        for &seed in &seeds {
            let z = replay_z_score_range_signed(weights, sm, seed, post_start, screen_end, 1);
            if z > top_screen {
                top_screen = z;
                top_seed = seed;
            }
        }
        let z_holdout_raw = replay_z_score_range_signed(
            weights,
            sm,
            top_seed,
            holdout_start,
            weights.len(),
            holdout_stride,
        );
        let z_holdout = if top_screen > 0.0 && z_holdout_raw > 0.0 {
            z_holdout_raw
        } else {
            0.0
        };
        if z_holdout > best_z {
            best_z = z_holdout;
            best_sm = Some(sm);
            if z_holdout >= 3.0 {
                best_seed = Some(top_seed);
            }
        }

        // Seed-agnostic lag-G correlation check with adjacent-SM and row-stride baseline subtraction.
        let z_lag = lag_periodicity_z_score(weights, sm, row_stride);
        if z_lag > best_z {
            best_z = z_lag;
            best_sm = Some(sm);
            if z_lag >= 3.0 {
                best_seed = None;
            }
        }
    }

    let signature = if best_z >= 5.0 {
        PhiloxSmSignature::ConfirmedGrid
    } else if best_z >= 3.0 {
        PhiloxSmSignature::CandidateDetected
    } else {
        PhiloxSmSignature::NotDetected
    };

    PhiloxScanResult {
        signature,
        max_sm_z_score: best_z,
        best_sm_geometry: if best_z >= 3.0 { best_sm } else { None },
        matched_seed: if best_z >= 3.0 { best_seed } else { None },
        sm_disambiguated: true,
    }
}
