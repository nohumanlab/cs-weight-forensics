//! Bounded-slab pre-ingest safety gate (`CS-WeightForensics Spec §1.2 / §5`).

use std::fs;
use std::path::{Path, PathBuf};

use rayon::prelude::*;
use serde::Serialize;

use cs_wf_core::error::WfError;
use cs_wf_core::fs_safe::{
    has_forbidden_pickle_extension, open_regular_nofollow, read_dir_nofollow,
    reject_symlink_ancestors, validate_path_privacy,
};
use cs_wf_core::limits::{
    bounded_per_thread_raw_slab_bytes, find_forbidden_path_marker, MAX_CLI_THREADS,
    RANK1_TROJAN_MIN_ENERGY_RATIO, RANK1_TROJAN_MIN_SIGMA_RATIO, SLAB_WINDOW_BYTES,
};
use cs_wf_core::safetensors::{
    scan_forbidden_pickles_in_dir, ModelShardSet, SafeTensorsShard, TensorEntry,
};
use cs_wf_core::safetensors_decode::decode_slab_to_f64;
use cs_wf_core::spectral::StreamingGramAccumulator;

/// Detected metadata/header leakage record (`F3`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct HeaderLeakDetail {
    pub shard: Box<str>,
    pub key: Box<str>,
    pub reason: Box<str>,
}

/// Detected row-norm spike / sleeper anomaly (`F2`/`F4`).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RowSpikeDetail {
    pub tensor: Box<str>,
    pub row_index: usize,
    pub row_norm: f64,
    pub bulk_median_norm: f64,
    pub ratio_to_median: f64,
}

/// Detected rank-1 outlier singular spike (`F4`).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Rank1AnomalyDetail {
    pub tensor: Box<str>,
    pub top1_over_top2: f64,
    pub top1_energy_ratio: f64,
}

/// Full structured report emitted by `audit_safety`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SafetyAuditReport {
    pub policy_passed: bool,
    pub shards_scanned: usize,
    pub tensors_scanned: usize,
    pub total_params: u64,
    pub unsafe_pickle_files: u32,
    pub pickle_paths: Vec<Box<str>>,
    pub nan_count: u64,
    pub inf_count: u64,
    pub subnormal_count: u64,
    pub zero_count: u64,
    pub header_leaks: u32,
    pub non_canonical_header_shards: u32,
    pub row_norm_spike_count: u32,
    pub rank1_trojan_count: u32,
    pub leak_details: Vec<HeaderLeakDetail>,
    pub row_spikes: Vec<RowSpikeDetail>,
    pub rank1_anomalies: Vec<Rank1AnomalyDetail>,
    pub non_finite_tensors: Vec<Box<str>>,
}

const SUSPICIOUS_META_KEYS: &[&str] = &[
    "build_host",
    "ci_job",
    "runner",
    "jenkins",
    "github_sha",
    "hostname",
    "username",
    "user",
    "author_email",
    "secret",
    "token",
    "api_key",
    "password",
    "private_key",
];

const SUSPICIOUS_PATH_SUBSTRS: &[&str] = &[
    "/home/",
    "/users/",
    "/root/",
    "c:\\",
    "d:\\",
    "/mnt/",
    "actions/runner",
    "buildkite",
    "jenkins",
];

/// Classifies whether a SafeTensors `__metadata__` key/value entry leaks build host,
/// CI runner, credential, or Privacy Firewall data (`F3`). Reused by `cs-wf-sanitize` (`S1`).
#[must_use]
pub fn classify_metadata_leak(key: &str, value: &str) -> Option<&'static str> {
    let k_low = key.to_ascii_lowercase();
    let v_low = value.to_ascii_lowercase();
    if find_forbidden_path_marker(key).is_some() || find_forbidden_path_marker(value).is_some() {
        Some("forbidden firewall marker in __metadata__")
    } else if SUSPICIOUS_META_KEYS.iter().any(|pat| k_low.contains(pat)) {
        Some("sensitive build/credential key in __metadata__")
    } else if SUSPICIOUS_PATH_SUBSTRS
        .iter()
        .any(|pat| k_low.contains(pat) || v_low.contains(pat))
    {
        Some("build host or absolute filesystem path leaked in __metadata__")
    } else {
        None
    }
}

fn inspect_shard_headers(shard: &SafeTensorsShard, leaks: &mut Vec<HeaderLeakDetail>) -> u32 {
    let mut non_canonical = 0_u32;
    if !shard.header_keys_sorted {
        non_canonical += 1;
    }
    if shard.trailing_padding_bytes > 7 {
        leaks.push(HeaderLeakDetail {
            shard: shard.shard_name.clone(),
            key: "__padding__".into(),
            reason: format!(
                "excessive trailing header padding ({} bytes > 7)",
                shard.trailing_padding_bytes
            )
            .into_boxed_str(),
        });
    }
    for (k, v) in &shard.metadata {
        if let Some(why) = classify_metadata_leak(k, v) {
            leaks.push(HeaderLeakDetail {
                shard: shard.shard_name.clone(),
                key: k.clone(),
                reason: why.into(),
            });
        }
    }
    non_canonical
}

struct TensorAuditOutcome {
    name: Box<str>,
    numel: u64,
    nan_count: u64,
    inf_count: u64,
    subnormal_count: u64,
    zero_count: u64,
    non_finite: bool,
    row_spikes: Vec<RowSpikeDetail>,
    rank1_anomaly: Option<Rank1AnomalyDetail>,
}

fn inspect_tensor_single_pass(
    shard: &SafeTensorsShard,
    entry: &TensorEntry,
    threads_used: usize,
) -> Result<TensorAuditOutcome, WfError> {
    let elem_bytes = entry.dtype.byte_size();
    let slab_cap = bounded_per_thread_raw_slab_bytes(threads_used, elem_bytes);
    let mut nan_count = 0_u64;
    let mut inf_count = 0_u64;
    let mut subnormal_count = 0_u64;
    let mut zero_count = 0_u64;
    let mut tensor_nan_inf = 0_u64;
    let mut decoded = Vec::new();
    let mut row_spikes = Vec::new();
    let mut rank1_anomaly = None;

    let is_matrix = entry.shape.len() >= 2 && entry.shape[0] >= 4;
    let cols: usize = if is_matrix {
        entry.shape[1..].iter().try_fold(1_usize, |a, &b| a.checked_mul(b)).unwrap_or(0)
    } else {
        0
    };

    if is_matrix && cols >= 4 && cols.saturating_mul(elem_bytes) <= SLAB_WINDOW_BYTES {
        let rows = entry.shape[0];
        let row_bytes = cols * elem_bytes;
        let rows_per_slab = (slab_cap / row_bytes).max(1);
        let mut row_norms = Vec::with_capacity(rows);
        let need_spectrum = entry.dtype.is_float() && rows >= 32 && cols >= 32;
        let mut gram_acc = if need_spectrum {
            Some(StreamingGramAccumulator::new(rows, cols, elem_bytes))
        } else {
            None
        };

        let mut r_idx = 0_usize;
        let mut raw = Vec::new();
        while r_idx < rows {
            let take = (rows - r_idx).min(rows_per_slab);
            let need = take * row_bytes;
            raw.resize(need, 0);
            shard.read_tensor_range(entry, (r_idx as u64) * (row_bytes as u64), &mut raw)?;
            let st = decode_slab_to_f64(entry.dtype, &raw, &mut decoded)?;
            nan_count += st.nan_count;
            inf_count += st.inf_count;
            subnormal_count += st.subnormal_count;
            zero_count += st.zero_count;
            tensor_nan_inf += st.nan_count + st.inf_count;

            for lr in 0..take {
                let row = &decoded[lr * cols..(lr + 1) * cols];
                let sq_sum: f64 = row
                    .iter()
                    .filter(|x| x.is_finite())
                    .map(|&x| x * x)
                    .sum();
                row_norms.push(sq_sum.sqrt());
            }
            if let Some(ref mut acc) = gram_acc
                && tensor_nan_inf == 0
            {
                acc.observe_slab(r_idx, take, &decoded);
            }
            r_idx += take;
        }
        detect_row_norm_spikes(&entry.name, &row_norms, &mut row_spikes);
        if tensor_nan_inf == 0
            && let Some(acc) = gram_acc
        {
            let spec = acc.finish();
            if spec.sigmas.len() >= 2
                && spec.top1_over_top2.is_finite()
                && spec.top1_over_top2 > RANK1_TROJAN_MIN_SIGMA_RATIO
                && spec.top1_energy_ratio > RANK1_TROJAN_MIN_ENERGY_RATIO
            {
                rank1_anomaly = Some(Rank1AnomalyDetail {
                    tensor: entry.name.clone(),
                    top1_over_top2: spec.top1_over_top2,
                    top1_energy_ratio: spec.top1_energy_ratio,
                });
            }
        }
    } else {
        shard.stream_tensor_raw(entry, slab_cap, |raw| {
            let st = decode_slab_to_f64(entry.dtype, raw, &mut decoded)?;
            nan_count += st.nan_count;
            inf_count += st.inf_count;
            subnormal_count += st.subnormal_count;
            zero_count += st.zero_count;
            tensor_nan_inf += st.nan_count + st.inf_count;
            Ok(())
        })?;
    }

    Ok(TensorAuditOutcome {
        name: entry.name.clone(),
        numel: entry.numel().unwrap_or(0),
        nan_count,
        inf_count,
        subnormal_count,
        zero_count,
        non_finite: tensor_nan_inf > 0,
        row_spikes,
        rank1_anomaly,
    })
}

fn detect_row_norm_spikes(
    tensor_name: &str,
    row_norms: &[f64],
    out: &mut Vec<RowSpikeDetail>,
) {
    let mut nz: Vec<f64> = row_norms
        .iter()
        .copied()
        .filter(|x| x.is_finite() && *x > 1e-12)
        .collect();
    if nz.len() < 4 {
        return;
    }
    nz.sort_by(|a, b| a.total_cmp(b));
    let median = nz[nz.len() / 2];
    if median <= 1e-12 {
        return;
    }
    let trim_len = ((nz.len() * 9) / 10).max(3).min(nz.len());
    let bulk = &nz[..trim_len];
    let bulk_mean = bulk.iter().sum::<f64>() / (bulk.len() as f64);
    let bulk_var = bulk
        .iter()
        .map(|&v| {
            let d = v - bulk_mean;
            d * d
        })
        .sum::<f64>()
        / (bulk.len() as f64);
    let bulk_std = bulk_var.sqrt();
    let threshold = (median * 10.0).max(bulk_mean + 8.0 * bulk_std);

    for (idx, &nrm) in row_norms.iter().enumerate() {
        if nrm.is_finite() && nrm > threshold {
            out.push(RowSpikeDetail {
                tensor: tensor_name.into(),
                row_index: idx,
                row_norm: nrm,
                bulk_median_norm: median,
                ratio_to_median: nrm / median,
            });
        }
    }
}

fn collect_safetensor_shards_best_effort(dir: &Path) -> Result<Vec<SafeTensorsShard>, WfError> {
    let mut paths: Vec<PathBuf> = Vec::new();
    for item in read_dir_nofollow(dir)? {
        let entry = item.map_err(|e| {
            WfError::IoRuntime(format!("dir entry error: {e}").into_boxed_str())
        })?;
        let p = entry.path();
        if p.extension().and_then(|s| s.to_str()) == Some("safetensors") {
            paths.push(p);
        }
    }
    paths.sort();
    let mut shards = Vec::with_capacity(paths.len());
    for p in paths {
        shards.push(SafeTensorsShard::open(&p)?);
    }
    Ok(shards)
}

/// Audits a `.safetensors` shard or model directory using bounded Rayon parallelism (`threads`).
pub fn audit_safety_with_threads(path: &Path, threads: usize) -> Result<SafetyAuditReport, WfError> {
    validate_path_privacy(path)?;
    reject_symlink_ancestors(path)?;
    let meta = fs::symlink_metadata(path).map_err(|err| {
        WfError::IoRuntime(format!("cannot stat '{}': {err}", path.display()).into_boxed_str())
    })?;
    if meta.file_type().is_symlink() {
        return Err(WfError::NoFollowOrPathRefused(
            format!("symlink refused (O_NOFOLLOW): '{}'", path.display()).into_boxed_str(),
        ));
    }

    let mut report = SafetyAuditReport {
        policy_passed: true,
        shards_scanned: 0,
        tensors_scanned: 0,
        total_params: 0,
        unsafe_pickle_files: 0,
        pickle_paths: Vec::new(),
        nan_count: 0,
        inf_count: 0,
        subnormal_count: 0,
        zero_count: 0,
        header_leaks: 0,
        non_canonical_header_shards: 0,
        row_norm_spike_count: 0,
        rank1_trojan_count: 0,
        leak_details: Vec::new(),
        row_spikes: Vec::new(),
        rank1_anomalies: Vec::new(),
        non_finite_tensors: Vec::new(),
    };

    if meta.file_type().is_file() {
        if has_forbidden_pickle_extension(path) {
            let (_file, _) = open_regular_nofollow(path)?;
            report.unsafe_pickle_files = 1;
            report
                .pickle_paths
                .push(path.to_string_lossy().into_owned().into_boxed_str());
            report.policy_passed = false;
            return Ok(report);
        }
        let shard_set = ModelShardSet::open(path)?;
        return finalize_audit_on_shards(report, &shard_set.shards, threads);
    }

    if !meta.file_type().is_dir() {
        return Err(WfError::NoFollowOrPathRefused(
            format!("non-regular model path refused: '{}'", path.display()).into_boxed_str(),
        ));
    }

    let pickles = scan_forbidden_pickles_in_dir(path)?;
    report.unsafe_pickle_files = u32::try_from(pickles.len()).unwrap_or(u32::MAX);
    for p in &pickles {
        report
            .pickle_paths
            .push(p.to_string_lossy().into_owned().into_boxed_str());
    }

    let shards = if pickles.is_empty() {
        ModelShardSet::open(path)?.shards
    } else {
        collect_safetensor_shards_best_effort(path)?
    };
    finalize_audit_on_shards(report, &shards, threads)
}

/// Audits a `.safetensors` shard or model directory for pickle RCE artifacts, malformed headers,
/// NaN/Inf/subnormals, header leaks, row-norm sleeper spikes, and rank-1 trojan singularities.
pub fn audit_safety(path: &Path) -> Result<SafetyAuditReport, WfError> {
    audit_safety_with_threads(path, 4)
}

/// Runs safety audit across an explicit slice of already-opened [`SafeTensorsShard`] handles
/// (used by `S4` independent post-sanitization audit on staged `.part.<pid>` shards).
pub fn audit_safety_shards(shards: &[SafeTensorsShard]) -> Result<SafetyAuditReport, WfError> {
    audit_safety_shards_with_threads(shards, 4)
}

/// Runs safety audit across already-opened [`SafeTensorsShard`] handles using `threads` workers.
pub fn audit_safety_shards_with_threads(
    shards: &[SafeTensorsShard],
    threads: usize,
) -> Result<SafetyAuditReport, WfError> {
    let report = SafetyAuditReport {
        policy_passed: true,
        shards_scanned: 0,
        tensors_scanned: 0,
        total_params: 0,
        unsafe_pickle_files: 0,
        pickle_paths: Vec::new(),
        nan_count: 0,
        inf_count: 0,
        subnormal_count: 0,
        zero_count: 0,
        header_leaks: 0,
        non_canonical_header_shards: 0,
        row_norm_spike_count: 0,
        rank1_trojan_count: 0,
        leak_details: Vec::new(),
        row_spikes: Vec::new(),
        rank1_anomalies: Vec::new(),
        non_finite_tensors: Vec::new(),
    };
    finalize_audit_on_shards(report, shards, threads)
}

fn finalize_audit_on_shards(
    mut report: SafetyAuditReport,
    shards: &[SafeTensorsShard],
    threads: usize,
) -> Result<SafetyAuditReport, WfError> {
    report.shards_scanned = shards.len();
    let threads_used = threads.clamp(1, MAX_CLI_THREADS);
    let mut work: Vec<(&SafeTensorsShard, &TensorEntry)> = Vec::new();
    for shard in shards {
        report.non_canonical_header_shards += inspect_shard_headers(shard, &mut report.leak_details);
        for entry in shard.tensors.values() {
            work.push((shard, entry));
        }
    }
    work.sort_by(|a, b| a.1.name.cmp(&b.1.name));

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads_used)
        .build()
        .map_err(|err| WfError::IoRuntime(format!("rayon pool init failed: {err}").into_boxed_str()))?;

    let outcomes: Result<Vec<TensorAuditOutcome>, WfError> = pool.install(|| {
        work.par_iter()
            .map(|&(shard, entry)| inspect_tensor_single_pass(shard, entry, threads_used))
            .collect()
    });

    for out in outcomes? {
        report.tensors_scanned += 1;
        report.total_params = report.total_params.saturating_add(out.numel);
        report.nan_count = report.nan_count.saturating_add(out.nan_count);
        report.inf_count = report.inf_count.saturating_add(out.inf_count);
        report.subnormal_count = report.subnormal_count.saturating_add(out.subnormal_count);
        report.zero_count = report.zero_count.saturating_add(out.zero_count);
        if out.non_finite {
            report.non_finite_tensors.push(out.name);
        }
        report.row_spikes.extend(out.row_spikes);
        if let Some(anom) = out.rank1_anomaly {
            report.rank1_anomalies.push(anom);
        }
    }

    report.header_leaks = u32::try_from(report.leak_details.len()).unwrap_or(u32::MAX);
    report.row_norm_spike_count = u32::try_from(report.row_spikes.len()).unwrap_or(u32::MAX);
    report.rank1_trojan_count = u32::try_from(report.rank1_anomalies.len()).unwrap_or(u32::MAX);
    report.policy_passed = report.unsafe_pickle_files == 0
        && report.nan_count == 0
        && report.inf_count == 0
        && report.header_leaks == 0
        && report.row_norm_spike_count == 0
        && report.rank1_trojan_count == 0;
    Ok(report)
}
