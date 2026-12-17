//! Pure-Rust GPU attestation policy validators (`CS-WeightForensics Spec` Pillar 7, `ExitCode 6` on mismatch).

use std::time::Duration;

use crate::error::WfError;
use crate::gpu_attest::{
    expected_matmul_checksums, is_hex_64, GpuAttestReport, GpuSkuSpec, GpuTelemetry,
    NvidiaSmiTelemetry,
};
use crate::gpu_nvidia_smi_csv::parse_cc;

/// Pure-Rust policy validator over live [`NvidiaSmiTelemetry`] (`ExitCode 6` on any mismatch).
pub fn validate_nvidia_smi_telemetry(
    telemetry: &NvidiaSmiTelemetry,
    sku_spec: Option<GpuSkuSpec>,
    expected_sms: Option<u32>,
    min_vram_mib: Option<u64>,
    elapsed: Duration,
) -> Result<GpuAttestReport, WfError> {
    if telemetry.mig_enabled {
        return Err(WfError::GpuMismatch(
            format!(
                "GPU MIG mode is '{}' on '{}' (unexpected MIG-partitioned slice when full GPU expected)",
                telemetry.mig_mode, telemetry.device_name
            )
            .into_boxed_str(),
        ));
    }

    if let Some(spec) = sku_spec {
        if telemetry.inferred_sku.map(|inf| inf.sku) != Some(spec.sku) {
            return Err(WfError::GpuMismatch(
                format!(
                    "GPU SKU mismatch: expected {}, observed '{}' (inferred {:?})",
                    spec.sku,
                    telemetry.device_name,
                    telemetry.inferred_sku.map(|s| s.sku)
                )
                .into_boxed_str(),
            ));
        }
        if (telemetry.cc_major, telemetry.cc_minor) < (spec.min_cc_major, spec.min_cc_minor) {
            return Err(WfError::GpuMismatch(
                format!(
                    "GPU compute capability {}.{} < required {}.{} for {}",
                    telemetry.cc_major,
                    telemetry.cc_minor,
                    spec.min_cc_major,
                    spec.min_cc_minor,
                    spec.sku
                )
                .into_boxed_str(),
            ));
        }
    }

    let observed_sms = telemetry.inferred_sku.map_or(0, |s| s.expected_sms);
    if let Some(exp_sm) = expected_sms {
        if observed_sms == 0 {
            return Err(WfError::GpuMismatch(
                format!(
                    "cannot verify expected {exp_sm} SMs from nvidia-smi device '{}' (unmapped SKU; supply --probe-json for SM count)",
                    telemetry.device_name
                )
                .into_boxed_str(),
            ));
        }
        if observed_sms != exp_sm {
            return Err(WfError::GpuMismatch(
                format!(
                    "GPU SM mismatch: expected {exp_sm} SMs, inferred {observed_sms} SMs for '{}'",
                    telemetry.device_name
                )
                .into_boxed_str(),
            ));
        }
    }

    if let Some(floor_mib) = min_vram_mib
        && telemetry.vram_mib < floor_mib
    {
        return Err(WfError::GpuMismatch(
            format!(
                "GPU VRAM / MIG slice shortfall: observed {} MiB < required {floor_mib} MiB",
                telemetry.vram_mib
            )
            .into_boxed_str(),
        ));
    }

    let (exp_bf16, exp_fp16) = expected_matmul_checksums();
    Ok(GpuAttestReport {
        attested: true,
        mode: "nvidia_smi",
        sku: sku_spec
            .map(|s| Box::from(s.sku))
            .or_else(|| telemetry.inferred_sku.map(|s| Box::from(s.sku))),
        expected_sms,
        min_vram_mib,
        observed_sms,
        observed_vram_mib: telemetry.vram_mib,
        compute_capability: Box::from(telemetry.compute_capability.as_ref()),
        device_name: Box::from(telemetry.device_name.as_ref()),
        expected_bf16_checksum: exp_bf16,
        expected_fp16_checksum: exp_fp16,
        bf16_checksum_matched: false,
        fp16_checksum_matched: false,
        philox_checksum_matched: None,
        gpu_uuid: Some(Box::from(telemetry.uuid.as_ref())),
        driver_version: Some(Box::from(telemetry.driver_version.as_ref())),
        mig_mode: Some(Box::from(telemetry.mig_mode.as_ref())),
        elapsed_ms: u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX),
    })
}

/// Pure-Rust policy validator over raw [`GpuTelemetry`] (`ExitCode 6` on any mismatch).
pub fn validate_gpu_telemetry(
    telemetry: &GpuTelemetry,
    sku_spec: Option<GpuSkuSpec>,
    expected_sms: Option<u32>,
    min_vram_mib: Option<u64>,
    mode: &'static str,
    elapsed: Duration,
) -> Result<GpuAttestReport, WfError> {
    validate_gpu_telemetry_inner(
        telemetry,
        sku_spec,
        expected_sms,
        min_vram_mib,
        None,
        None,
        None,
        None,
        mode,
        elapsed,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_gpu_telemetry_inner(
    telemetry: &GpuTelemetry,
    sku_spec: Option<GpuSkuSpec>,
    expected_sms: Option<u32>,
    min_vram_mib: Option<u64>,
    expected_device_index: Option<u32>,
    expected_bf16_override: Option<&str>,
    expected_fp16_override: Option<&str>,
    expected_philox_override: Option<&str>,
    mode: &'static str,
    elapsed: Duration,
) -> Result<GpuAttestReport, WfError> {
    if telemetry.probe_version != 1 {
        return Err(WfError::GpuMismatch(
            format!("unsupported gpu probe_version {}", telemetry.probe_version).into_boxed_str(),
        ));
    }
    if !telemetry.cuda_available {
        let reason = telemetry
            .error
            .as_deref()
            .unwrap_or("CUDA device unavailable");
        return Err(WfError::GpuMismatch(
            format!("GPU attestation failed closed: {reason}").into_boxed_str(),
        ));
    }
    if let Some(exp_idx) = expected_device_index
        && telemetry.device_index != exp_idx
    {
        return Err(WfError::GpuMismatch(
            format!(
                "GPU device_index mismatch: expected {exp_idx}, observed {}",
                telemetry.device_index
            )
            .into_boxed_str(),
        ));
    }

    if let Some(exp_sm) = expected_sms
        && telemetry.sm_count != exp_sm
    {
        return Err(WfError::GpuMismatch(
            format!(
                "GPU SM mismatch: expected {exp_sm} SMs, observed {} SMs on '{}'",
                telemetry.sm_count, telemetry.device_name
            )
            .into_boxed_str(),
        ));
    }

    let observed_vram_mib = telemetry.vram_bytes / (1024 * 1024);
    if let Some(floor_mib) = min_vram_mib
        && observed_vram_mib < floor_mib
    {
        return Err(WfError::GpuMismatch(
            format!(
                "GPU VRAM / MIG slice shortfall: observed {observed_vram_mib} MiB < required {floor_mib} MiB"
            )
            .into_boxed_str(),
        ));
    }

    let (cc_maj, cc_min) = parse_cc(&telemetry.compute_capability)?;
    if let Some(spec) = sku_spec
        && (cc_maj, cc_min) < (spec.min_cc_major, spec.min_cc_minor)
    {
        return Err(WfError::GpuMismatch(
            format!(
                "GPU compute capability {}.{} < required {}.{} for {}",
                cc_maj, cc_min, spec.min_cc_major, spec.min_cc_minor, spec.sku
            )
            .into_boxed_str(),
        ));
    }

    let (canon_bf16, canon_fp16) = expected_matmul_checksums();
    let target_fp16: Box<str> = expected_fp16_override.map_or(canon_fp16, Box::from);
    let fp16_ok = telemetry
        .matmul_fp16_checksum
        .as_deref()
        .is_some_and(|c| c.eq_ignore_ascii_case(&target_fp16));
    if !fp16_ok {
        return Err(WfError::GpuMismatch(
            "FP16 Tensor-Core numerical rounding checksum mismatch".into(),
        ));
    }

    let target_bf16: Box<str> = expected_bf16_override.map_or(canon_bf16, Box::from);
    let bf16_required = expected_bf16_override.is_some()
        || sku_spec.is_some_and(|s| s.supports_bf16)
        || cc_maj >= 8;
    let bf16_matched = match telemetry.matmul_bf16_checksum.as_deref() {
        Some(obs) => {
            if !obs.eq_ignore_ascii_case(&target_bf16) {
                return Err(WfError::GpuMismatch(
                    "BF16 Tensor-Core numerical rounding checksum mismatch".into(),
                ));
            }
            true
        }
        None => {
            if bf16_required {
                return Err(WfError::GpuMismatch(
                    "BF16 matmul checksum missing on BF16-capable SKU".into(),
                ));
            }
            false
        }
    };

    let philox_checksum_matched = match expected_philox_override {
        Some(exp_ph) => {
            let ok = telemetry
                .philox_sample_checksum
                .as_deref()
                .is_some_and(|obs| obs.eq_ignore_ascii_case(exp_ph));
            if !ok {
                return Err(WfError::GpuMismatch(
                    "cuRAND Philox sample checksum missing or mismatch".into(),
                ));
            }
            Some(true)
        }
        None => {
            if let Some(ref ph) = telemetry.philox_sample_checksum
                && !is_hex_64(ph)
            {
                return Err(WfError::GpuMismatch(
                    "malformed philox_sample_checksum reported by GPU probe".into(),
                ));
            }
            None
        }
    };

    Ok(GpuAttestReport {
        attested: true,
        mode,
        sku: sku_spec.map(|s| Box::from(s.sku)),
        expected_sms,
        min_vram_mib,
        observed_sms: telemetry.sm_count,
        observed_vram_mib,
        compute_capability: Box::from(telemetry.compute_capability.as_ref()),
        device_name: Box::from(telemetry.device_name.as_ref()),
        expected_bf16_checksum: target_bf16,
        expected_fp16_checksum: target_fp16,
        bf16_checksum_matched: bf16_matched,
        fp16_checksum_matched: true,
        philox_checksum_matched,
        gpu_uuid: None,
        driver_version: None,
        mig_mode: None,
        elapsed_ms: u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX),
    })
}
