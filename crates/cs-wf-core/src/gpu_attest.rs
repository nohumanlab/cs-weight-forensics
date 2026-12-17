//! Cloud GPU 5-Second Preflight Attestation policy & verifier (`CS-WeightForensics Spec` Pillar 7).
//!
//! 100% Pure-Rust (`#![forbid(unsafe_code)]`, zero Python, zero network crates):
//! - Live hardware preflight invokes `nvidia-smi` directly under a hard
//!   `PROBE_TIMEOUT_SECS = 5` kill watchdog and validates SKU, SM count, VRAM floor,
//!   compute capability, and MIG state (`ExitCode 6` on mismatch or timeout).
//! - Structured `--probe-json <FILE>` remains supported so exempt external CUDA jobs
//!   (`GPU kernel benchmarks`, `iterative RSI`) can feed BF16/FP16 Tensor-Core matmul and Philox checksums
//!   into the exact same Pure-Rust policy engine.

use std::fmt::Write as _;
use std::path::PathBuf;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::WfError;
use crate::fs_safe::read_bounded_bytes_nofollow;
use crate::gpu_attest_policy::validate_gpu_telemetry_inner;
use crate::gpu_nvidia_smi::spawn_nvidia_smi_probe;
use crate::limits::{GPU_ATTEST_MATMUL_DIM, PROBE_MAX_RESPONSE_BYTES};
use crate::safetensors_decode::{decode_bf16, decode_f16, encode_bf16_rne, encode_f16};

pub use crate::gpu_attest_policy::{validate_gpu_telemetry, validate_nvidia_smi_telemetry};
pub use crate::gpu_nvidia_smi::CANONICAL_NVIDIA_SMI_BINS;
pub use crate::gpu_nvidia_smi_csv::parse_nvidia_smi_csv;

/// Canonical NVIDIA SKU specification in the Rust attestation registry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct GpuSkuSpec {
    pub sku: &'static str,
    pub expected_sms: u32,
    pub min_vram_mib: u64,
    pub min_cc_major: u32,
    pub min_cc_minor: u32,
    pub supports_bf16: bool,
}

/// Canonical GPU SKU registry (`CS-WeightForensics Spec` Pillar 7).
pub const CANONICAL_GPU_SKUS: &[GpuSkuSpec] = &[
    GpuSkuSpec {
        sku: "H100_SXM",
        expected_sms: 132,
        min_vram_mib: 76_000,
        min_cc_major: 9,
        min_cc_minor: 0,
        supports_bf16: true,
    },
    GpuSkuSpec {
        sku: "H200_SXM",
        expected_sms: 132,
        min_vram_mib: 135_000,
        min_cc_major: 9,
        min_cc_minor: 0,
        supports_bf16: true,
    },
    GpuSkuSpec {
        sku: "B200",
        expected_sms: 148,
        min_vram_mib: 175_000,
        min_cc_major: 10,
        min_cc_minor: 0,
        supports_bf16: true,
    },
    GpuSkuSpec {
        sku: "B300",
        expected_sms: 148,
        min_vram_mib: 240_000,
        min_cc_major: 10,
        min_cc_minor: 0,
        supports_bf16: true,
    },
    GpuSkuSpec {
        sku: "GB200",
        expected_sms: 152,
        min_vram_mib: 175_000,
        min_cc_major: 10,
        min_cc_minor: 0,
        supports_bf16: true,
    },
    GpuSkuSpec {
        sku: "A100_80G",
        expected_sms: 108,
        min_vram_mib: 76_000,
        min_cc_major: 8,
        min_cc_minor: 0,
        supports_bf16: true,
    },
    GpuSkuSpec {
        sku: "RTX_5090",
        expected_sms: 170,
        min_vram_mib: 30_000,
        min_cc_major: 12,
        min_cc_minor: 0,
        supports_bf16: true,
    },
    GpuSkuSpec {
        sku: "P100",
        expected_sms: 56,
        min_vram_mib: 15_000,
        min_cc_major: 6,
        min_cc_minor: 0,
        supports_bf16: false,
    },
];

/// Looks up a canonical [`GpuSkuSpec`] case-insensitively (`H200_SXM`, `h200`, `B200`, etc.).
#[must_use]
pub fn lookup_gpu_sku(name: &str) -> Option<GpuSkuSpec> {
    let norm = name
        .trim()
        .to_ascii_uppercase()
        .replace('-', "_");
    let alias = match norm.as_str() {
        "H100" | "H100_SXM5" | "H100_80G" => "H100_SXM",
        "H200" | "H200_141G" => "H200_SXM",
        "A100" | "A100_SXM" => "A100_80G",
        "RTX5090" | "5090" => "RTX_5090",
        "TESLA_P100" => "P100",
        other => other,
    };
    CANONICAL_GPU_SKUS.iter().copied().find(|s| s.sku == alias)
}

/// Maps a raw `nvidia-smi` GPU product name string to a canonical [`GpuSkuSpec`].
#[must_use]
pub fn infer_sku_from_nvidia_smi(device_name: &str) -> Option<GpuSkuSpec> {
    let upper = device_name.trim().to_ascii_uppercase();
    let canonical = if upper.contains("GB200") {
        Some("GB200")
    } else if upper.contains("B300") {
        Some("B300")
    } else if upper.contains("B200") {
        Some("B200")
    } else if upper.contains("H200") {
        Some("H200_SXM")
    } else if upper.contains("H100") {
        if upper.contains("PCIE") || upper.contains("NVL") {
            None
        } else {
            Some("H100_SXM")
        }
    } else if upper.contains("A100") {
        Some("A100_80G")
    } else if (upper.contains("RTX 5090")
        || upper.contains("RTX_5090")
        || upper.contains("RTX-5090"))
        && !upper.contains("5090D")
    {
        Some("RTX_5090")
    } else if upper.contains("P100") {
        Some("P100")
    } else {
        None
    };
    canonical.and_then(lookup_gpu_sku)
}

/// Parsed hardware record emitted by Pure-Rust `nvidia-smi` CSV query.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NvidiaSmiTelemetry {
    pub device_name: Box<str>,
    pub vram_mib: u64,
    pub vram_bytes: u64,
    pub uuid: Box<str>,
    pub driver_version: Box<str>,
    pub compute_capability: Box<str>,
    pub cc_major: u32,
    pub cc_minor: u32,
    pub mig_mode: Box<str>,
    pub mig_enabled: bool,
    pub inferred_sku: Option<GpuSkuSpec>,
}

/// Structured CUDA/matmul telemetry payload accepted via `--probe-json <FILE>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuTelemetry {
    pub probe_version: u16,
    pub cuda_available: bool,
    pub device_index: u32,
    pub device_name: Box<str>,
    pub sm_count: u32,
    pub vram_bytes: u64,
    pub compute_capability: Box<str>,
    pub matmul_bf16_checksum: Option<Box<str>>,
    pub matmul_fp16_checksum: Option<Box<str>>,
    pub philox_sample_checksum: Option<Box<str>>,
    pub error: Option<Box<str>>,
}

/// Type-safe GPU attestation telemetry source (mutually exclusive modes by construction).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum GpuAttestSource {
    #[default]
    LiveNvidiaSmi,
    ProbeJson(PathBuf),
    MockProbe,
}

/// Options controlling [`run_gpu_attest`].
#[derive(Debug, Clone, Default)]
pub struct GpuAttestOptions {
    pub source: GpuAttestSource,
    pub sku: Option<Box<str>>,
    pub expected_sms: Option<u32>,
    pub min_vram_mib: Option<u64>,
    pub device_index: u32,
    pub expected_matmul_bf16: Option<Box<str>>,
    pub expected_matmul_fp16: Option<Box<str>>,
    pub expected_philox: Option<Box<str>>,
}

/// Final Pure-Rust attestation verdict report (`CS-WeightForensics Spec` Pillar 7).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GpuAttestReport {
    pub attested: bool,
    pub mode: &'static str,
    pub sku: Option<Box<str>>,
    pub expected_sms: Option<u32>,
    pub min_vram_mib: Option<u64>,
    pub observed_sms: u32,
    pub observed_vram_mib: u64,
    pub compute_capability: Box<str>,
    pub device_name: Box<str>,
    pub expected_bf16_checksum: Box<str>,
    pub expected_fp16_checksum: Box<str>,
    pub bf16_checksum_matched: bool,
    pub fp16_checksum_matched: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub philox_checksum_matched: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_uuid: Option<Box<str>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub driver_version: Option<Box<str>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mig_mode: Option<Box<str>>,
    pub elapsed_ms: u64,
}

fn sha256_hex_slice(bytes: &[u8]) -> Box<str> {
    let raw: [u8; 32] = Sha256::digest(bytes).into();
    let mut s = String::with_capacity(64);
    for b in raw {
        let _ = write!(&mut s, "{b:02x}");
    }
    s.into_boxed_str()
}

/// Returns `true` when `s` is a valid 64-character hexadecimal SHA-256 digest.
#[must_use]
pub fn is_hex_64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Computes canonical deterministic `32x32` BF16 and FP16 dyadic matmul SHA-256 reference
/// checksums for cross-verification against `--probe-json` CUDA Tensor-Core telemetry.
#[must_use]
pub fn expected_matmul_checksums() -> (Box<str>, Box<str>) {
    let n = GPU_ATTEST_MATMUL_DIM;
    let mut a = vec![0.0_f32; n * n];
    let mut b = vec![0.0_f32; n * n];
    for i in 0..n {
        for j in 0..n {
            let av = (((i * 5 + j * 3) % 5) as i32 - 2) as f32 * 0.25;
            let bv = (((i * 7 + j * 11) % 5) as i32 - 2) as f32 * 0.25;
            a[i * n + j] = av;
            b[i * n + j] = bv;
        }
    }

    let mut bf16_bytes = Vec::with_capacity(n * n * 4);
    let mut fp16_bytes = Vec::with_capacity(n * n * 4);
    for i in 0..n {
        for j in 0..n {
            let mut acc_bf16 = 0.0_f64;
            let mut acc_fp16 = 0.0_f64;
            for k in 0..n {
                let ab = decode_bf16(encode_bf16_rne(a[i * n + k]));
                let bb = decode_bf16(encode_bf16_rne(b[k * n + j]));
                acc_bf16 += ab * bb;

                let af = decode_f16(encode_f16(a[i * n + k]));
                let bf = decode_f16(encode_f16(b[k * n + j]));
                acc_fp16 += af * bf;
            }
            let c_bf16 = decode_bf16(encode_bf16_rne(acc_bf16 as f32)) as f32;
            let c_fp16 = decode_f16(encode_f16(acc_fp16 as f32)) as f32;
            bf16_bytes.extend_from_slice(&c_bf16.to_le_bytes());
            fp16_bytes.extend_from_slice(&c_fp16.to_le_bytes());
        }
    }
    (sha256_hex_slice(&bf16_bytes), sha256_hex_slice(&fp16_bytes))
}

fn build_mock_telemetry(sku_spec: Option<GpuSkuSpec>, opts: &GpuAttestOptions) -> GpuTelemetry {
    let (exp_bf16, exp_fp16) = expected_matmul_checksums();
    let sm = opts
        .expected_sms
        .or_else(|| sku_spec.map(|s| s.expected_sms))
        .unwrap_or(132);
    let vram_mib = opts
        .min_vram_mib
        .or_else(|| sku_spec.map(|s| s.min_vram_mib))
        .unwrap_or(135_000);
    let cc = sku_spec.map_or_else(
        || Box::from("9.0"),
        |s| format!("{}.{}", s.min_cc_major, s.min_cc_minor).into_boxed_str(),
    );
    let dev_name = sku_spec.map_or_else(
        || Box::from("NVIDIA Mock Attested GPU"),
        |s| format!("NVIDIA {}", s.sku).into_boxed_str(),
    );
    let supports_bf16 = sku_spec.is_none_or(|s| s.supports_bf16);

    GpuTelemetry {
        probe_version: 1,
        cuda_available: true,
        device_index: opts.device_index,
        device_name: dev_name,
        sm_count: sm,
        vram_bytes: vram_mib.saturating_mul(1024 * 1024),
        compute_capability: cc,
        matmul_bf16_checksum: supports_bf16.then_some(exp_bf16),
        matmul_fp16_checksum: Some(exp_fp16),
        philox_sample_checksum: Some(sha256_hex_slice(b"mock-philox-seed-42")),
        error: None,
    }
}

fn validate_expected_hex_opts(opts: &GpuAttestOptions) -> Result<(), WfError> {
    for (flag, val) in [
        ("--expected-matmul-bf16", &opts.expected_matmul_bf16),
        ("--expected-matmul-fp16", &opts.expected_matmul_fp16),
        ("--expected-philox", &opts.expected_philox),
    ] {
        if let Some(hex) = val
            && !is_hex_64(hex)
        {
            return Err(WfError::InvalidArgs(
                format!("{flag} must be a 64-character hex SHA-256 digest").into_boxed_str(),
            ));
        }
    }
    Ok(())
}

/// Resolves mutually exclusive `--mock-probe` and `--probe-json` flags in core (`ExitCode 2`).
pub fn resolve_attest_source(
    mock_probe: bool,
    probe_json: Option<PathBuf>,
) -> Result<GpuAttestSource, WfError> {
    match (mock_probe, probe_json) {
        (true, Some(_)) => Err(WfError::InvalidArgs(
            "--mock-probe and --probe-json are mutually exclusive".into(),
        )),
        (true, None) => Ok(GpuAttestSource::MockProbe),
        (false, Some(p)) => Ok(GpuAttestSource::ProbeJson(p)),
        (false, None) => Ok(GpuAttestSource::LiveNvidiaSmi),
    }
}

/// Validates GPU hardware SKU, SM count, VRAM floor, compute capability, MIG isolation, and
/// deterministic numerical matmul/Philox checksums before cloud pod billing (`ExitCode 6` on mismatch).
pub fn run_gpu_attest(opts: &GpuAttestOptions) -> Result<GpuAttestReport, WfError> {
    let start = Instant::now();
    // GpuAttestSource enforces mode exclusivity at the type level (via `resolve_attest_source`).
    validate_expected_hex_opts(opts)?;

    let sku_spec = if let Some(ref sku_name) = opts.sku {
        Some(lookup_gpu_sku(sku_name).ok_or_else(|| {
            WfError::InvalidArgs(
                format!("unknown GPU SKU '{sku_name}' (supported: H100_SXM, H200_SXM, B200, B300, GB200, A100_80G, RTX_5090, P100)").into_boxed_str(),
            )
        })?)
    } else {
        None
    };

    let expected_sms = opts.expected_sms.or_else(|| sku_spec.map(|s| s.expected_sms));
    let min_vram_mib = opts.min_vram_mib.or_else(|| sku_spec.map(|s| s.min_vram_mib));

    // Mode mutual exclusion (`LiveNvidiaSmi` vs `ProbeJson` vs `MockProbe`) is enforced in core by
    // the `GpuAttestSource` enum itself; incompatible checksum expectations fail closed below.
    match &opts.source {
        GpuAttestSource::MockProbe => {
            let telemetry = build_mock_telemetry(sku_spec, opts);
            validate_gpu_telemetry_inner(
                &telemetry,
                sku_spec,
                expected_sms,
                min_vram_mib,
                Some(opts.device_index),
                opts.expected_matmul_bf16.as_deref(),
                opts.expected_matmul_fp16.as_deref(),
                opts.expected_philox.as_deref(),
                "mock_probe",
                start.elapsed(),
            )
        }
        GpuAttestSource::ProbeJson(json_path) => {
            let bytes = read_bounded_bytes_nofollow(json_path, PROBE_MAX_RESPONSE_BYTES as u64)?;
            let telemetry: GpuTelemetry = serde_json::from_slice(&bytes).map_err(|e| {
                WfError::GpuMismatch(format!("malformed --probe-json payload: {e}").into_boxed_str())
            })?;
            validate_gpu_telemetry_inner(
                &telemetry,
                sku_spec,
                expected_sms,
                min_vram_mib,
                Some(opts.device_index),
                opts.expected_matmul_bf16.as_deref(),
                opts.expected_matmul_fp16.as_deref(),
                opts.expected_philox.as_deref(),
                "probe_json",
                start.elapsed(),
            )
        }
        GpuAttestSource::LiveNvidiaSmi => {
            if opts.expected_matmul_bf16.is_some()
                || opts.expected_matmul_fp16.is_some()
                || opts.expected_philox.is_some()
            {
                return Err(WfError::GpuMismatch(
                    "numerical checksum flags (--expected-matmul-bf16 / --expected-matmul-fp16 / --expected-philox) require --probe-json <FILE>; nvidia-smi live probe only verifies hardware SKU, VRAM, compute capability, and MIG state".into(),
                ));
            }
            let smi = spawn_nvidia_smi_probe(opts.device_index)?;
            validate_nvidia_smi_telemetry(&smi, sku_spec, expected_sms, min_vram_mib, start.elapsed())
        }
    }
}
