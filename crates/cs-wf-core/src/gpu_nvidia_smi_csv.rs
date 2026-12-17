//! Zero-Python CSV parser for `nvidia-smi --query-gpu` (`CS-WeightForensics Spec` Pillar 7).

use crate::error::WfError;
use crate::gpu_attest::{infer_sku_from_nvidia_smi, NvidiaSmiTelemetry};

/// Parses `nvidia-smi --id=<device_index> --query-gpu=name,memory.total,uuid,driver_version,compute_cap,mig.mode.current --format=csv,noheader,nounits`.
pub fn parse_nvidia_smi_csv(raw: &[u8]) -> Result<NvidiaSmiTelemetry, WfError> {
    let text = std::str::from_utf8(raw)
        .map_err(|_| WfError::GpuMismatch("non-UTF-8 output emitted by nvidia-smi".into()))?;

    // `--id=<device_index>` scopes the query to a single device; reject empty or multi-row output fail-closed.
    let mut rows = text.lines().map(str::trim).filter(|l| !l.is_empty());
    let Some(row) = rows.next() else {
        return Err(WfError::GpuMismatch("empty output emitted by nvidia-smi".into()));
    };
    if rows.next().is_some() {
        return Err(WfError::GpuMismatch(
            "expected 1 CSV row for --id=<device_index>, observed multiple rows".into(),
        ));
    }

    let mut fields = [""; 6];
    let mut iter = row.split(',').map(str::trim);
    for (idx, slot) in fields.iter_mut().enumerate() {
        *slot = iter.next().ok_or_else(|| {
            WfError::GpuMismatch(
                format!("malformed nvidia-smi CSV row: expected 6 fields, observed {idx}")
                    .into_boxed_str(),
            )
        })?;
    }
    if iter.next().is_some() {
        return Err(WfError::GpuMismatch(
            "malformed nvidia-smi CSV row: expected 6 fields, observed >6".into(),
        ));
    }
    let [device_name, mem_str, uuid, driver_version, cc_str, mig_raw] = fields;

    if is_sentinel_na(device_name) {
        return Err(WfError::GpuMismatch("nvidia-smi reported missing GPU product name".into()));
    }
    let vram_mib = mem_str.parse::<u64>().map_err(|_| {
        WfError::GpuMismatch(format!("malformed nvidia-smi memory.total '{mem_str}'").into_boxed_str())
    })?;
    if vram_mib == 0 {
        return Err(WfError::GpuMismatch("nvidia-smi reported zero memory.total".into()));
    }
    let vram_bytes = vram_mib
        .checked_mul(1024 * 1024)
        .ok_or_else(|| WfError::GpuMismatch("nvidia-smi memory.total overflow".into()))?;

    if is_sentinel_na(uuid) || uuid.starts_with("MIG-") || !uuid.starts_with("GPU-") {
        return Err(WfError::GpuMismatch(
            format!("invalid or MIG-scoped GPU UUID '{uuid}' from nvidia-smi").into_boxed_str(),
        ));
    }
    if is_sentinel_na(driver_version) || !driver_version.bytes().any(|b| b.is_ascii_digit()) {
        return Err(WfError::GpuMismatch(
            format!("invalid nvidia-smi driver_version '{driver_version}'").into_boxed_str(),
        ));
    }
    if is_sentinel_na(cc_str) {
        return Err(WfError::GpuMismatch("nvidia-smi reported missing compute_cap".into()));
    }
    let (cc_major, cc_minor) = parse_cc(cc_str)?;

    let mig_enabled = if mig_raw.eq_ignore_ascii_case("enabled") {
        true
    } else if mig_raw.eq_ignore_ascii_case("disabled")
        || mig_raw.eq_ignore_ascii_case("n/a")
        || mig_raw.eq_ignore_ascii_case("[n/a]")
        || mig_raw.eq_ignore_ascii_case("[not supported]")
    {
        false
    } else {
        return Err(WfError::GpuMismatch(
            format!("unrecognized nvidia-smi mig.mode.current '{mig_raw}'").into_boxed_str(),
        ));
    };

    Ok(NvidiaSmiTelemetry {
        device_name: Box::from(device_name),
        vram_mib,
        vram_bytes,
        uuid: Box::from(uuid),
        driver_version: Box::from(driver_version),
        compute_capability: Box::from(cc_str),
        cc_major,
        cc_minor,
        mig_mode: Box::from(mig_raw),
        mig_enabled,
        inferred_sku: infer_sku_from_nvidia_smi(device_name),
    })
}

pub(crate) fn parse_cc(cc: &str) -> Result<(u32, u32), WfError> {
    let Some((maj, min)) = cc.trim().split_once('.') else {
        return Err(WfError::GpuMismatch(
            format!("malformed GPU compute_capability '{cc}'").into_boxed_str(),
        ));
    };
    let major = maj.parse::<u32>().map_err(|_| {
        WfError::GpuMismatch(format!("invalid compute_capability major '{cc}'").into_boxed_str())
    })?;
    let minor = min.parse::<u32>().map_err(|_| {
        WfError::GpuMismatch(format!("invalid compute_capability minor '{cc}'").into_boxed_str())
    })?;
    Ok((major, minor))
}

fn is_sentinel_na(val: &str) -> bool {
    val.is_empty() || val.starts_with('[') || val.eq_ignore_ascii_case("N/A")
}
