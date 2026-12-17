use super::*;
use crate::error::WfExitCode;
use crate::gpu_attest::{lookup_gpu_sku, validate_nvidia_smi_telemetry};
use crate::limits::PROBE_MAX_RESPONSE_BYTES;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::time::Instant;
use tempfile::TempDir;

fn write_shim(path: &Path, body: &str) -> Result<(), Box<dyn std::error::Error>> {
    fs::write(path, body)?;
    let mut perms = fs::metadata(path)?.permissions();
    perms.set_mode(0o755);
    fs::set_permissions(path, perms)?;
    Ok(())
}

#[test]
fn subprocess_shim_validates_flood_ceiling_exit_codes_and_5s_timeout()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = TempDir::new()?;

    // 1. stdout flood (> PROBE_MAX_RESPONSE_BYTES) must abort + kill with GpuAttestMismatch.
    let flood_bin = tmp.path().join("nvsmi_flood");
    write_shim(&flood_bin, "#!/bin/sh\nexec dd if=/dev/zero bs=4096 count=80 2>/dev/null | tr '\\0' 'A'\n")?;
    let flood_err = spawn_and_read_nvidia_smi(flood_bin.as_os_str(), 0)
        .err()
        .ok_or("expected flood stdout failure")?;
    assert_eq!(flood_err.exit_code(), WfExitCode::GpuAttestMismatch);
    assert!(flood_err.to_string().contains(&PROBE_MAX_RESPONSE_BYTES.to_string()));

    // 2. hung binary exceeding PROBE_TIMEOUT_SECS=5 must kill child + return GpuAttestMismatch.
    let hung_bin = tmp.path().join("nvsmi_hung");
    write_shim(&hung_bin, "#!/bin/sh\nexec sleep 30\n")?;
    let t0 = Instant::now();
    let timeout_err = spawn_and_read_nvidia_smi(hung_bin.as_os_str(), 0)
        .err()
        .ok_or("expected timeout failure")?;
    let elapsed = t0.elapsed();
    assert_eq!(timeout_err.exit_code(), WfExitCode::GpuAttestMismatch);
    assert!(timeout_err.to_string().contains("timed out"));
    assert!(elapsed.as_secs() >= PROBE_TIMEOUT_SECS && elapsed.as_secs() <= PROBE_TIMEOUT_SECS + 3);

    // 3. valid H200 CSV + non-zero exit + NotFound miss.
    let ok_h200 = tmp.path().join("nvsmi_h200");
    write_shim(&ok_h200, "#!/bin/sh\nprintf 'NVIDIA H200, 143771, GPU-11111111-2222-3333-4444-555555555555, 560.35.03, 9.0, Disabled\\n'\n")?;
    let smi = spawn_and_read_nvidia_smi(ok_h200.as_os_str(), 0)?.ok_or("shim NotFound")?;
    let rep = validate_nvidia_smi_telemetry(&smi, lookup_gpu_sku("H200_SXM"), Some(132), Some(135_000), Duration::from_millis(12))?;
    assert!(rep.attested && rep.observed_sms == 132 && !rep.bf16_checksum_matched);

    let fail_bin = tmp.path().join("nvsmi_fail");
    write_shim(&fail_bin, "#!/bin/sh\nprintf 'driver communication failed\\n' >&2\nexit 9\n")?;
    let fail_err = spawn_and_read_nvidia_smi(fail_bin.as_os_str(), 0)
        .err()
        .ok_or("expected non-zero failure")?;
    assert_eq!(fail_err.exit_code(), WfExitCode::GpuAttestMismatch);
    assert!(fail_err.to_string().contains("driver communication failed"));
    assert!(spawn_and_read_nvidia_smi(Path::new("/nonexistent/nvidia-smi-missing").as_os_str(), 0)?.is_none());
    Ok(())
}
