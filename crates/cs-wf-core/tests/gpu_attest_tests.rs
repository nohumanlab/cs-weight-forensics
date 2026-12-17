use std::error::Error;
use std::fs;
use std::os::unix::fs::symlink;
use std::path::Path;
use std::time::Duration;

use tempfile::TempDir;

use cs_wf_core::error::WfExitCode;
use cs_wf_core::gpu_attest::{
    expected_matmul_checksums, infer_sku_from_nvidia_smi, lookup_gpu_sku, parse_nvidia_smi_csv,
    run_gpu_attest, validate_nvidia_smi_telemetry, GpuAttestOptions, GpuAttestSource,
    GpuTelemetry,
};

struct TelemetrySpec<'a> {
    device_name: &'a str,
    sm_count: u32,
    vram_mib: u64,
    cc: &'a str,
    bf16: Option<&'a str>,
    fp16: Option<&'a str>,
    philox: Option<&'a str>,
}

fn write_telemetry_json(path: &Path, spec: TelemetrySpec<'_>) -> Result<(), Box<dyn Error>> {
    let tel = GpuTelemetry {
        probe_version: 1,
        cuda_available: true,
        device_index: 0,
        device_name: Box::from(spec.device_name),
        sm_count: spec.sm_count,
        vram_bytes: spec.vram_mib * 1024 * 1024,
        compute_capability: Box::from(spec.cc),
        matmul_bf16_checksum: spec.bf16.map(Box::from),
        matmul_fp16_checksum: spec.fp16.map(Box::from),
        philox_sample_checksum: spec.philox.map(Box::from),
        error: None,
    };
    fs::write(path, serde_json::to_vec_pretty(&tel)?)?;
    Ok(())
}

#[test]
fn nvidia_smi_csv_parser_and_policy_validation_edge_cases() -> Result<(), Box<dyn Error>> {
    let h200 = parse_nvidia_smi_csv(
        b"NVIDIA H200, 143771, GPU-11111111-2222-3333-4444-555555555555, 560.35.03, 9.0, Disabled\n",
    )?;
    assert_eq!(h200.inferred_sku.map(|s| s.sku), Some("H200_SXM"));
    assert_eq!(h200.vram_mib, 143_771);
    assert!(!h200.mig_enabled);
    let rep_h200 = validate_nvidia_smi_telemetry(
        &h200,
        lookup_gpu_sku("H200_SXM"),
        Some(132),
        Some(135_000),
        Duration::from_millis(5),
    )?;
    assert!(rep_h200.attested);
    assert_eq!(rep_h200.observed_sms, 132);
    assert!(!rep_h200.bf16_checksum_matched);
    assert!(!rep_h200.fp16_checksum_matched);

    let b200 = parse_nvidia_smi_csv(
        b"NVIDIA B200, 183359, GPU-22222222-3333-4444-5555-666666666666, 570.86.15, 10.0, Disabled\n",
    )?;
    let rep_b200 = validate_nvidia_smi_telemetry(
        &b200,
        lookup_gpu_sku("B200"),
        Some(148),
        Some(175_000),
        Duration::from_millis(5),
    )?;
    assert_eq!(rep_b200.observed_sms, 148);

    // Spoofed SKU (H200 reported when B200 requested) -> ExitCode 6.
    assert_eq!(
        validate_nvidia_smi_telemetry(&h200, lookup_gpu_sku("B200"), Some(148), Some(175_000), Duration::from_millis(5))
            .err()
            .map(|e| e.exit_code()),
        Some(WfExitCode::GpuAttestMismatch)
    );

    // MIG-enabled rejection -> ExitCode 6.
    let mig = parse_nvidia_smi_csv(
        b"NVIDIA H200, 143771, GPU-11111111-2222-3333-4444-555555555555, 560.35.03, 9.0, Enabled\n",
    )?;
    assert_eq!(
        validate_nvidia_smi_telemetry(&mig, lookup_gpu_sku("H200_SXM"), Some(132), Some(135_000), Duration::from_millis(5))
            .err()
            .map(|e| e.exit_code()),
        Some(WfExitCode::GpuAttestMismatch)
    );

    // VRAM shortfall -> ExitCode 6.
    let low_vram = parse_nvidia_smi_csv(
        b"NVIDIA H200, 40000, GPU-11111111-2222-3333-4444-555555555555, 560.35.03, 9.0, Disabled\n",
    )?;
    assert_eq!(
        validate_nvidia_smi_telemetry(&low_vram, lookup_gpu_sku("H200_SXM"), Some(132), Some(135_000), Duration::from_millis(5))
            .err()
            .map(|e| e.exit_code()),
        Some(WfExitCode::GpuAttestMismatch)
    );

    let rtx = parse_nvidia_smi_csv(
        b"NVIDIA GeForce RTX 5090, 32607, GPU-99999999-8888-7777-6666-555555555555, 570.86.15, 12.0, [N/A]\n",
    )?;
    assert_eq!(rtx.inferred_sku.map(|s| s.sku), Some("RTX_5090"));

    assert_eq!(infer_sku_from_nvidia_smi("NVIDIA H100 PCIe"), None);
    assert_eq!(
        infer_sku_from_nvidia_smi("NVIDIA H100 80GB HBM3").map(|s| s.sku),
        Some("H100_SXM")
    );
    assert_eq!(
        infer_sku_from_nvidia_smi("NVIDIA GB200").map(|s| s.sku),
        Some("GB200")
    );

    for bad in [
        b"" as &[u8],
        b"\xff\xfe, 143771, GPU-1, 560.35, 9.0, Disabled\n",
        b"NVIDIA H200, 143771, GPU-1, 560.35, 9.0\n",
        b"NVIDIA H200, 143771, GPU-1, 560.35, 9.0, Disabled, extra\n",
        b"NVIDIA H200, 143771, GPU-1, 560.35, 9.0, Disabled\nNVIDIA H200, 143771, GPU-2, 560.35, 9.0, Disabled\n",
        b"NVIDIA H200, 0, GPU-1, 560.35, 9.0, Disabled\n",
        b"NVIDIA H200, 143771, MIG-1111, 560.35, 9.0, Disabled\n",
        b"NVIDIA H200, 143771, GPU-1, 560.35, badcc, Disabled\n",
        b"NVIDIA H200, 143771, GPU-1, 560.35, 9.0, UnknownState\n",
    ] {
        assert_eq!(
            parse_nvidia_smi_csv(bad).err().map(|e| e.exit_code()),
            Some(WfExitCode::GpuAttestMismatch)
        );
    }

    // Requested numerical checksums without --probe-json fail closed (ExitCode 6).
    let (exp_bf16, exp_fp16) = expected_matmul_checksums();
    for (bf16, fp16, ph) in [
        (Some(exp_bf16.as_ref()), None, None),
        (None, Some(exp_fp16.as_ref()), None),
        (None, None, Some("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")),
    ] {
        assert_eq!(
            run_gpu_attest(&GpuAttestOptions {
                sku: Some("H200_SXM".into()),
                expected_matmul_bf16: bf16.map(Box::from),
                expected_matmul_fp16: fp16.map(Box::from),
                expected_philox: ph.map(Box::from),
                ..GpuAttestOptions::default()
            })
            .err()
            .map(|e| e.exit_code()),
            Some(WfExitCode::GpuAttestMismatch)
        );
    }

    // On a host without canonical nvidia-smi, live mode fails closed cleanly (ExitCode 6).
    if !cs_wf_core::gpu_attest::CANONICAL_NVIDIA_SMI_BINS
        .iter()
        .any(|p| Path::new(p).exists())
    {
        assert_eq!(
            run_gpu_attest(&GpuAttestOptions {
                sku: Some("H200_SXM".into()),
                ..GpuAttestOptions::default()
            })
            .err()
            .map(|e| e.exit_code()),
            Some(WfExitCode::GpuAttestMismatch)
        );
    }
    Ok(())
}

#[test]
fn gpu_attest_probe_json_mock_and_checksum_enforcement() -> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;
    let (exp_bf16, exp_fp16) = expected_matmul_checksums();
    let exp_ph = "ab".repeat(32);

    let rep_mock = run_gpu_attest(&GpuAttestOptions {
        source: GpuAttestSource::MockProbe,
        sku: Some("H200_SXM".into()),
        ..GpuAttestOptions::default()
    })?;
    assert!(rep_mock.attested);
    assert_eq!(rep_mock.observed_sms, 132);
    assert!(rep_mock.bf16_checksum_matched);
    assert!(rep_mock.fp16_checksum_matched);

    let ok_json = tmp.path().join("ok_h200.json");
    write_telemetry_json(
        &ok_json,
        TelemetrySpec {
            device_name: "NVIDIA H200",
            sm_count: 132,
            vram_mib: 143_771,
            cc: "9.0",
            bf16: Some(&exp_bf16),
            fp16: Some(&exp_fp16),
            philox: Some(&exp_ph),
        },
    )?;
    let rep_json = run_gpu_attest(&GpuAttestOptions {
        source: GpuAttestSource::ProbeJson(ok_json.to_path_buf()),
        sku: Some("H200_SXM".into()),
        expected_matmul_bf16: Some(Box::from(exp_bf16.as_ref())),
        expected_matmul_fp16: Some(Box::from(exp_fp16.as_ref())),
        expected_philox: Some(Box::from(exp_ph.as_str())),
        ..GpuAttestOptions::default()
    })?;
    assert!(rep_json.attested);
    assert_eq!(rep_json.philox_checksum_matched, Some(true));

    assert_eq!(
        run_gpu_attest(&GpuAttestOptions {
            source: GpuAttestSource::ProbeJson(ok_json),
            sku: Some("H200_SXM".into()),
            expected_philox: Some("cd".repeat(32).into_boxed_str()),
            ..GpuAttestOptions::default()
        })
        .err()
        .map(|e| e.exit_code()),
        Some(WfExitCode::GpuAttestMismatch)
    );

    let spoof_path = tmp.path().join("spoof_b200.json");
    write_telemetry_json(
        &spoof_path,
        TelemetrySpec {
            device_name: "NVIDIA B200",
            sm_count: 132,
            vram_mib: 185_000,
            cc: "10.0",
            bf16: Some(&exp_bf16),
            fp16: Some(&exp_fp16),
            philox: Some(&"aa".repeat(32)),
        },
    )?;
    assert_eq!(
        run_gpu_attest(&GpuAttestOptions {
            source: GpuAttestSource::ProbeJson(spoof_path.to_path_buf()),
            sku: Some("B200".into()),
            ..GpuAttestOptions::default()
        })
        .err()
        .map(|e| e.exit_code()),
        Some(WfExitCode::GpuAttestMismatch)
    );

    let mig_path = tmp.path().join("mig_short.json");
    write_telemetry_json(
        &mig_path,
        TelemetrySpec {
            device_name: "NVIDIA H200 MIG 2g",
            sm_count: 132,
            vram_mib: 40_000,
            cc: "9.0",
            bf16: Some(&exp_bf16),
            fp16: Some(&exp_fp16),
            philox: Some(&"bb".repeat(32)),
        },
    )?;
    assert_eq!(
        run_gpu_attest(&GpuAttestOptions {
            source: GpuAttestSource::ProbeJson(mig_path),
            sku: Some("H200_SXM".into()),
            ..GpuAttestOptions::default()
        })
        .err()
        .map(|e| e.exit_code()),
        Some(WfExitCode::GpuAttestMismatch)
    );

    let bad_math_path = tmp.path().join("bad_math.json");
    write_telemetry_json(
        &bad_math_path,
        TelemetrySpec {
            device_name: "NVIDIA H100 SXM",
            sm_count: 132,
            vram_mib: 80_000,
            cc: "9.0",
            bf16: Some(&"00".repeat(32)),
            fp16: Some(&exp_fp16),
            philox: Some(&"cc".repeat(32)),
        },
    )?;
    assert_eq!(
        run_gpu_attest(&GpuAttestOptions {
            source: GpuAttestSource::ProbeJson(bad_math_path),
            sku: Some("H100_SXM".into()),
            ..GpuAttestOptions::default()
        })
        .err()
        .map(|e| e.exit_code()),
        Some(WfExitCode::GpuAttestMismatch)
    );

    let sym_json = tmp.path().join("sym.json");
    symlink(&spoof_path, &sym_json)?;
    assert_eq!(
        run_gpu_attest(&GpuAttestOptions {
            source: GpuAttestSource::ProbeJson(sym_json),
            sku: Some("H200_SXM".into()),
            ..GpuAttestOptions::default()
        })
        .err()
        .map(|e| e.exit_code()),
        Some(WfExitCode::ConfigOrONofollowRefused)
    );
    Ok(())
}
