//! `p3` CLI subcommand parsers (`ct-scan`, `rsi-watch`, `gpu-attest`, `probe-api`).

use std::path::PathBuf;

use cs_wf_core::error::WfExitCode;
use crate::args::next_flag_val;

#[cfg(not(feature = "community"))]
use cs_wf_core::gpu_attest::{is_hex_64, resolve_attest_source, GpuAttestOptions};
#[cfg(not(feature = "community"))]
use cs_wf_probe::ProbeEndpointMode;
#[cfg(not(feature = "community"))]
use crate::args::ProbeApiArgs;

pub fn parse_ct_scan(args: &[String]) -> Result<(PathBuf, Option<PathBuf>), (WfExitCode, String)> {
    let mut target: Option<PathBuf> = None;
    let mut baseline: Option<PathBuf> = None;
    let mut i = 0_usize;
    while i < args.len() {
        match args[i].as_str() {
            "--baseline" => {
                baseline = Some(PathBuf::from(next_flag_val(args, &mut i, "--baseline")?));
            }
            flag if flag.starts_with('-') => {
                return Err((
                    WfExitCode::CliInvalidArgs,
                    format!("unknown ct-scan flag '{flag}'"),
                ));
            }
            pos => {
                if target.is_some() {
                    return Err((
                        WfExitCode::CliInvalidArgs,
                        "ct-scan accepts only 1 positional <MODEL_DIR_OR_SHARD>".to_owned(),
                    ));
                }
                target = Some(PathBuf::from(pos));
            }
        }
        i += 1;
    }
    let model = target.ok_or_else(|| {
        (
            WfExitCode::CliInvalidArgs,
            "ct-scan requires <MODEL_DIR_OR_SHARD>".to_owned(),
        )
    })?;
    Ok((model, baseline))
}

#[cfg(not(feature = "community"))]
pub fn parse_rsi_watch(
    args: &[String],
) -> Result<(PathBuf, PathBuf, Option<PathBuf>), (WfExitCode, String)> {
    let mut prev: Option<PathBuf> = None;
    let mut curr: Option<PathBuf> = None;
    let mut dead_mask: Option<PathBuf> = None;
    let mut pos = Vec::new();
    let mut i = 0_usize;
    while i < args.len() {
        match args[i].as_str() {
            "--prev" => prev = Some(PathBuf::from(next_flag_val(args, &mut i, "--prev")?)),
            "--curr" => curr = Some(PathBuf::from(next_flag_val(args, &mut i, "--curr")?)),
            "--dead-mask" | "--scrub-mask" => {
                dead_mask = Some(PathBuf::from(next_flag_val(args, &mut i, "--dead-mask")?));
            }
            flag if flag.starts_with('-') => {
                return Err((
                    WfExitCode::CliInvalidArgs,
                    format!("unknown rsi-watch flag '{flag}'"),
                ));
            }
            p => pos.push(PathBuf::from(p)),
        }
        i += 1;
    }
    match (prev, curr, pos.len()) {
        (Some(p), Some(c), 0) => Ok((p, c, dead_mask)),
        (None, None, 2) => {
            let mut it = pos.into_iter();
            match (it.next(), it.next()) {
                (Some(p), Some(c)) => Ok((p, c, dead_mask)),
                _ => Err((
                    WfExitCode::CliInvalidArgs,
                    "rsi-watch requires --prev <CKPT_A> --curr <CKPT_B>".to_owned(),
                )),
            }
        }
        _ => Err((
            WfExitCode::CliInvalidArgs,
            "rsi-watch requires --prev <CKPT_A> --curr <CKPT_B> (or two positional checkpoints)"
                .to_owned(),
        )),
    }
}

#[cfg(not(feature = "community"))]
pub fn parse_gpu_attest(args: &[String]) -> Result<GpuAttestOptions, (WfExitCode, String)> {
    let mut opts = GpuAttestOptions::default();
    let mut probe_json: Option<PathBuf> = None;
    let mut mock_probe = false;
    let mut i = 0_usize;
    while i < args.len() {
        match args[i].as_str() {
            "--sku" => opts.sku = Some(Box::from(next_flag_val(args, &mut i, "--sku")?)),
            "--expected-sms" => {
                let v = next_flag_val(args, &mut i, "--expected-sms")?;
                opts.expected_sms = Some(v.parse::<u32>().map_err(|_| {
                    (
                        WfExitCode::CliInvalidArgs,
                        format!("invalid --expected-sms '{v}'"),
                    )
                })?);
            }
            "--min-vram-mib" => {
                let v = next_flag_val(args, &mut i, "--min-vram-mib")?;
                opts.min_vram_mib = Some(v.parse::<u64>().map_err(|_| {
                    (
                        WfExitCode::CliInvalidArgs,
                        format!("invalid --min-vram-mib '{v}'"),
                    )
                })?);
            }
            "--device-index" => {
                let v = next_flag_val(args, &mut i, "--device-index")?;
                opts.device_index = v.parse::<u32>().map_err(|_| {
                    (
                        WfExitCode::CliInvalidArgs,
                        format!("invalid --device-index '{v}'"),
                    )
                })?;
            }
            "--probe-json" => {
                probe_json = Some(PathBuf::from(next_flag_val(args, &mut i, "--probe-json")?));
            }
            "--expected-matmul-bf16" => {
                let v = next_flag_val(args, &mut i, "--expected-matmul-bf16")?;
                if !is_hex_64(v) {
                    return Err((
                        WfExitCode::CliInvalidArgs,
                        "--expected-matmul-bf16 must be 64 hex chars".to_owned(),
                    ));
                }
                opts.expected_matmul_bf16 = Some(Box::from(v));
            }
            "--expected-matmul-fp16" => {
                let v = next_flag_val(args, &mut i, "--expected-matmul-fp16")?;
                if !is_hex_64(v) {
                    return Err((
                        WfExitCode::CliInvalidArgs,
                        "--expected-matmul-fp16 must be 64 hex chars".to_owned(),
                    ));
                }
                opts.expected_matmul_fp16 = Some(Box::from(v));
            }
            "--expected-philox" => {
                let v = next_flag_val(args, &mut i, "--expected-philox")?;
                if !is_hex_64(v) {
                    return Err((
                        WfExitCode::CliInvalidArgs,
                        "--expected-philox must be 64 hex chars".to_owned(),
                    ));
                }
                opts.expected_philox = Some(Box::from(v));
            }
            "--mock-probe" => mock_probe = true,
            retired @ ("--probe-script" | "--python" | "--nvidia-smi-bin") => {
                return Err((
                    WfExitCode::CliInvalidArgs,
                    format!(
                        "flag '{retired}' was retired in Pure-Rust v0.1 (use canonical nvidia-smi preflight or pass --probe-json <FILE> from an external telemetry job)"
                    ),
                ));
            }
            flag if flag.starts_with('-') => {
                return Err((
                    WfExitCode::CliInvalidArgs,
                    format!("unknown gpu-attest flag '{flag}'"),
                ));
            }
            pos => {
                return Err((
                    WfExitCode::CliInvalidArgs,
                    format!(
                        "unexpected positional argument '{pos}' in gpu-attest (use --sku / --probe-json)"
                    ),
                ));
            }
        }
        i += 1;
    }
    opts.source = resolve_attest_source(mock_probe, probe_json)
        .map_err(|e| (e.exit_code(), e.to_string()))?;
    Ok(opts)
}

#[cfg(not(feature = "community"))]
pub fn parse_probe_api(args: &[String]) -> Result<ProbeApiArgs, (WfExitCode, String)> {
    let mut out = ProbeApiArgs {
        reference: None,
        candidate: None,
        url: None,
        model: None,
        endpoint_mode: ProbeEndpointMode::Completions,
        api_key_env: None,
        capture_out: None,
        precision_label: "bf16".to_owned(),
    };
    let mut i = 0_usize;
    while i < args.len() {
        match args[i].as_str() {
            "--reference" => {
                out.reference = Some(PathBuf::from(next_flag_val(args, &mut i, "--reference")?));
            }
            "--candidate" => {
                out.candidate = Some(PathBuf::from(next_flag_val(args, &mut i, "--candidate")?));
            }
            "--url" => out.url = Some(next_flag_val(args, &mut i, "--url")?.to_owned()),
            "--model" => out.model = Some(next_flag_val(args, &mut i, "--model")?.to_owned()),
            "--endpoint-mode" => {
                let m = next_flag_val(args, &mut i, "--endpoint-mode")?;
                out.endpoint_mode = match m {
                    "completions" => ProbeEndpointMode::Completions,
                    "chat" | "chat_completions" => ProbeEndpointMode::ChatCompletions,
                    other => {
                        return Err((
                            WfExitCode::CliInvalidArgs,
                            format!(
                                "invalid --endpoint-mode '{other}' (expected completions or chat)"
                            ),
                        ));
                    }
                };
            }
            "--api-key-env" => {
                out.api_key_env =
                    Some(next_flag_val(args, &mut i, "--api-key-env")?.to_owned());
            }
            "--capture-out" => {
                out.capture_out =
                    Some(PathBuf::from(next_flag_val(args, &mut i, "--capture-out")?));
            }
            "--precision-label" => {
                out.precision_label =
                    next_flag_val(args, &mut i, "--precision-label")?.to_owned();
            }
            flag if flag.starts_with('-') => {
                return Err((
                    WfExitCode::CliInvalidArgs,
                    format!("unknown probe-api flag '{flag}'"),
                ));
            }
            pos => {
                return Err((
                    WfExitCode::CliInvalidArgs,
                    format!("unexpected positional argument '{pos}' in probe-api"),
                ));
            }
        }
        i += 1;
    }

    if out.capture_out.is_some() {
        if out.url.is_none() {
            return Err((
                WfExitCode::CliInvalidArgs,
                "probe-api --capture-out requires --url <HTTP_URL>".to_owned(),
            ));
        }
        return Ok(out);
    }

    match (&out.reference, &out.candidate, &out.url) {
        (Some(_), Some(_), None) | (Some(_), None, Some(_)) => Ok(out),
        (Some(_), Some(_), Some(_)) => Err((
            WfExitCode::CliInvalidArgs,
            "probe-api --candidate and --url are mutually exclusive".to_owned(),
        )),
        _ => Err((
            WfExitCode::CliInvalidArgs,
            "probe-api requires (--reference <REF> --candidate <CAND>) OR (--reference <REF> --url <HTTP_URL>) OR (--url <HTTP_URL> --capture-out <FILE>)"
                .to_owned(),
        )),
    }
}
