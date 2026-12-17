//! Pure-Rust `nvidia-smi` canonical allowlist launcher (`CS-WeightForensics Spec` Pillar 7).

use std::ffi::OsStr;
use std::io::ErrorKind;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Duration;

use crate::error::WfError;
use crate::gpu_attest::NvidiaSmiTelemetry;
use crate::gpu_nvidia_smi_csv::parse_nvidia_smi_csv;
use crate::gpu_watchdog::wait_and_read_bounded_child;
use crate::limits::PROBE_TIMEOUT_SECS;

/// Canonical system binary allowlist for `nvidia-smi` (never searches untrusted `$PATH` or CLI flags).
pub const CANONICAL_NVIDIA_SMI_BINS: &[&str] = &[
    "/usr/bin/nvidia-smi",
    "/usr/local/nvidia/bin/nvidia-smi",
    "/usr/local/bin/nvidia-smi",
    "/bin/nvidia-smi",
    "/run/current-system/sw/bin/nvidia-smi",
];

fn spawn_and_read_nvidia_smi(
    bin_os: &OsStr,
    device_index: u32,
) -> Result<Option<NvidiaSmiTelemetry>, WfError> {
    let id_arg = format!("--id={device_index}");
    let child = match Command::new(bin_os)
        .args([
            id_arg.as_str(),
            "--query-gpu=name,memory.total,uuid,driver_version,compute_cap,mig.mode.current",
            "--format=csv,noheader,nounits",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) => {
            return Err(WfError::GpuMismatch(
                format!("nvidia-smi failed to spawn '{}': {e}", Path::new(bin_os).display())
                    .into_boxed_str(),
            ));
        }
    };

    let raw = wait_and_read_bounded_child(child, Duration::from_secs(PROBE_TIMEOUT_SECS))?;
    parse_nvidia_smi_csv(&raw).map(Some)
}

pub(crate) fn spawn_nvidia_smi_probe(device_index: u32) -> Result<NvidiaSmiTelemetry, WfError> {
    // Spawn canonical absolute allowlist entries directly without `.exists()` pre-check (zero TOCTOU).
    for &cand in CANONICAL_NVIDIA_SMI_BINS {
        if let Some(tel) = spawn_and_read_nvidia_smi(OsStr::new(cand), device_index)? {
            return Ok(tel);
        }
    }
    Err(WfError::GpuMismatch(
        "canonical nvidia-smi binary unavailable in system allowlist (pass --probe-json <FILE> on non-NVIDIA/external hosts)".into(),
    ))
}

#[cfg(test)]
#[path = "gpu_nvidia_smi_tests.rs"]
mod tests;
