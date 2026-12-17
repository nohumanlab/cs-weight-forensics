//! CUDA Philox SM-grid (`132/148/152`) vs CPU `ChaCha20` init forensics (`CS-WeightForensics Spec §1.1`).

use std::path::Path;

use serde::Serialize;

use cs_wf_core::cert_schema::PhiloxSmSignature;
use cs_wf_core::error::WfError;
use cs_wf_core::limits::{PHILOX_THREADS_PER_SM, SLAB_WINDOW_BYTES};
use cs_wf_core::philox::detect_philox_sm_grid_with_row_stride;
use cs_wf_core::safetensors::{ModelShardSet, SafeTensorsShard, TensorEntry};
use cs_wf_core::safetensors_decode::decode_slab_to_f64;

/// Per-tensor Philox SM scan telemetry.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TensorInitFinding {
    pub tensor: Box<str>,
    pub dtype: &'static str,
    pub elements_scanned: usize,
    pub sm_disambiguated: bool,
    pub philox_sm_signature: PhiloxSmSignature,
    pub max_sm_z_score: f64,
    pub best_sm_geometry: Option<usize>,
    pub matched_seed: Option<u64>,
}

/// Top-level `inspect-init` forensic report.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InspectInitReport {
    pub philox_sm_signature: PhiloxSmSignature,
    pub max_sm_z_score: f64,
    pub best_sm_geometry: Option<usize>,
    pub matched_seed: Option<u64>,
    pub tensors_scanned: usize,
    pub eligible_tensors: usize,
    pub io_bytes_read: u64,
    pub total_model_bytes: u64,
    pub io_skip_ratio: f64,
    pub findings: Vec<TensorInitFinding>,
}

fn is_priority_init_tensor(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("embed_tokens")
        || lower.contains("lm_head")
        || lower.contains("word_embeddings")
        || lower.contains("tok_embeddings")
        || lower.ends_with("wte.weight")
}

/// Inspects candidate embedding / large weight slabs for CUDA Philox SM grid signatures.
pub fn inspect_init(path: &Path, probe_seed: Option<u64>) -> Result<InspectInitReport, WfError> {
    let shards = ModelShardSet::open(path)?;
    inspect_init_shard_set(&shards, probe_seed)
}

/// Inspects an already-opened [`ModelShardSet`] (reused by `S4` post-audit on `.part.<pid>` shards).
pub fn inspect_init_shard_set(
    shards: &ModelShardSet,
    probe_seed: Option<u64>,
) -> Result<InspectInitReport, WfError> {
    let min_wrap_elems = 132_usize * PHILOX_THREADS_PER_SM;

    let mut candidates: Vec<(&SafeTensorsShard, &TensorEntry, bool, u64)> = Vec::new();
    for shard in &shards.shards {
        for entry in shard.tensors.values() {
            if !entry.dtype.is_float() {
                continue;
            }
            let numel = entry.numel().unwrap_or(0);
            if numel == 0 {
                continue;
            }
            let prio = is_priority_init_tensor(&entry.name);
            candidates.push((shard, entry, prio, numel));
        }
    }

    candidates.sort_by(|a, b| {
        b.2.cmp(&a.2)
            .then_with(|| b.3.cmp(&a.3))
            .then_with(|| a.1.name.cmp(&b.1.name))
    });

    let eligible_tensors = candidates
        .iter()
        .filter(|c| c.3 as usize > min_wrap_elems + 1_024)
        .count();
    candidates.truncate(8);

    let max_slab_bytes = (SLAB_WINDOW_BYTES / 2).max(4 * 1024 * 1024);
    let mut io_bytes_read = shards.total_header_bytes();
    let mut findings = Vec::with_capacity(candidates.len());
    let mut best_sig = PhiloxSmSignature::NotDetected;
    let mut max_z = 0.0_f64;
    let mut best_sm: Option<usize> = None;
    let mut matched_seed: Option<u64> = None;
    let mut decoded = Vec::new();

    for (shard, entry, _prio, _numel) in candidates {
        let width = entry.dtype.byte_size();
        let cap_bytes = (max_slab_bytes / width).max(1) * width;
        let read_bytes = usize::try_from(entry.byte_len().min(cap_bytes as u64)).unwrap_or(cap_bytes);
        let mut raw = vec![0_u8; read_bytes];
        shard.read_tensor_range(entry, 0, &mut raw)?;
        io_bytes_read = io_bytes_read.saturating_add(read_bytes as u64);

        decode_slab_to_f64(entry.dtype, &raw, &mut decoded)?;
        let row_stride = (entry.shape.len() >= 2)
            .then(|| entry.shape[1..].iter().copied().try_fold(1_usize, |a, b| a.checked_mul(b)))
            .flatten();
        let scan = detect_philox_sm_grid_with_row_stride(&decoded, row_stride, probe_seed);
        if scan.max_sm_z_score > max_z {
            max_z = scan.max_sm_z_score;
            best_sig = scan.signature;
            best_sm = scan.best_sm_geometry;
            matched_seed = scan.matched_seed;
        }
        findings.push(TensorInitFinding {
            tensor: entry.name.clone(),
            dtype: entry.dtype.as_str(),
            elements_scanned: decoded.len(),
            sm_disambiguated: scan.sm_disambiguated,
            philox_sm_signature: scan.signature,
            max_sm_z_score: scan.max_sm_z_score,
            best_sm_geometry: scan.best_sm_geometry,
            matched_seed: scan.matched_seed,
        });
    }

    let io_skip_ratio = if shards.total_bytes > 0 {
        (1.0 - (io_bytes_read as f64) / (shards.total_bytes as f64)).clamp(0.0, 1.0)
    } else {
        0.0
    };

    Ok(InspectInitReport {
        philox_sm_signature: best_sig,
        max_sm_z_score: max_z,
        best_sm_geometry: best_sm,
        matched_seed,
        tensors_scanned: findings.len(),
        eligible_tensors,
        io_bytes_read,
        total_model_bytes: shards.total_bytes,
        io_skip_ratio,
        findings,
    })
}
