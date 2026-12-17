//! Strict CLI argument and flag composition parsers (`CS-WeightForensics Spec §5.4` + `p3` extensions).

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use cs_wf_core::error::WfExitCode;
use cs_wf_core::fs_safe::is_dir_nofollow;
use cs_wf_core::limits::MAX_CLI_THREADS;

#[cfg(not(feature = "community"))]
use cs_wf_core::cert_schema::CertSignatureScheme;
#[cfg(not(feature = "community"))]
use cs_wf_probe::ProbeEndpointMode;
#[cfg(not(feature = "community"))]
use cs_wf_sanitize::{SanitizeConfig, SanitizeMode};

pub use crate::args_p3::parse_ct_scan;
#[cfg(not(feature = "community"))]
pub use crate::args_p3::{parse_gpu_attest, parse_probe_api, parse_rsi_watch};
use cs_wf_ctscan::ScriptId;

pub struct GlobalOpts {
    pub json: bool,
    pub threads: usize,
    pub help: bool,
    pub license: Option<PathBuf>,
    pub license_vk: Option<PathBuf>,
    pub require_pqc: bool,
}

pub struct VerifyCertArgs {
    pub model: PathBuf,
    pub cert: PathBuf,
    pub vk: Option<PathBuf>,
    pub require_pqc: bool,
    pub verify_nullspace: bool,
    #[cfg_attr(feature = "community", allow(dead_code))]
    pub parent_merkle_root: Option<Box<str>>,
}

#[cfg(not(feature = "community"))]
pub struct ProbeApiArgs {
    pub reference: Option<PathBuf>,
    pub candidate: Option<PathBuf>,
    pub url: Option<String>,
    pub model: Option<String>,
    pub endpoint_mode: ProbeEndpointMode,
    pub api_key_env: Option<String>,
    pub capture_out: Option<PathBuf>,
    pub precision_label: String,
}

pub fn parse_utf8_args() -> Result<Vec<String>, WfExitCode> {
    let mut out = Vec::new();
    for os in env::args_os().skip(1) {
        match os.into_string() {
            Ok(s) => out.push(s),
            Err(_) => return Err(WfExitCode::CliInvalidArgs),
        }
    }
    Ok(out)
}

pub fn split_global_and_rest(raw: &[String]) -> Result<(GlobalOpts, Vec<String>), (WfExitCode, String)> {
    let mut opts = GlobalOpts {
        json: false,
        threads: 4,
        help: false,
        license: None,
        license_vk: None,
        require_pqc: false,
    };
    let mut rest = Vec::new();
    let mut i = 0_usize;
    while i < raw.len() {
        match raw[i].as_str() {
            "--json" => opts.json = true,
            "-h" | "--help" => opts.help = true,
            "--require-pqc" | "--license-require-pqc" => opts.require_pqc = true,
            "--license" => {
                let val = next_flag_val(raw, &mut i, "--license")?;
                opts.license = Some(PathBuf::from(val));
            }
            "--license-vk" => {
                let val = next_flag_val(raw, &mut i, "--license-vk")?;
                opts.license_vk = Some(PathBuf::from(val));
            }
            "--threads" => {
                let Some(val) = raw.get(i + 1) else {
                    return Err((
                        WfExitCode::CliInvalidArgs,
                        "--threads requires an integer value 1..=16".to_owned(),
                    ));
                };
                let parsed: usize = val.parse().map_err(|_| {
                    (
                        WfExitCode::CliInvalidArgs,
                        format!("invalid --threads value '{val}'"),
                    )
                })?;
                if parsed == 0 || parsed > MAX_CLI_THREADS {
                    return Err((
                        WfExitCode::CliInvalidArgs,
                        format!("--threads must be 1..={MAX_CLI_THREADS} (got {parsed})"),
                    ));
                }
                opts.threads = parsed;
                i += 1;
            }
            _ => rest.push(raw[i].clone()),
        }
        i += 1;
    }
    Ok((opts, rest))
}

pub(crate) fn next_flag_val<'a>(
    args: &'a [String],
    i: &mut usize,
    flag: &str,
) -> Result<&'a str, (WfExitCode, String)> {
    let Some(v) = args.get(*i + 1) else {
        return Err((
            WfExitCode::CliInvalidArgs,
            format!("{flag} requires a value"),
        ));
    };
    *i += 1;
    Ok(v.as_str())
}

#[cfg(not(feature = "community"))]
fn parse_scheme(s: &str) -> Result<CertSignatureScheme, (WfExitCode, String)> {
    match s {
        "ed25519" => Ok(CertSignatureScheme::Ed25519),
        "hybrid" | "ed25519+ml-dsa-65" => Ok(CertSignatureScheme::HybridEd25519MlDsa65),
        other => Err((
            WfExitCode::CliInvalidArgs,
            format!("invalid --scheme '{other}' (expected ed25519 or hybrid)"),
        )),
    }
}

pub fn require_single_target<'a>(
    cmd: &str,
    args: &'a [String],
) -> Result<&'a Path, (WfExitCode, String)> {
    if args.len() != 1 || args[0].starts_with('-') {
        return Err((
            WfExitCode::CliInvalidArgs,
            format!("{cmd} requires exactly 1 <MODEL_DIR_OR_SHARD> positional argument"),
        ));
    }
    Ok(Path::new(&args[0]))
}

pub fn parse_inspect_init(args: &[String]) -> Result<(PathBuf, Option<u64>), (WfExitCode, String)> {
    let mut target: Option<PathBuf> = None;
    let mut seed: Option<u64> = None;
    let mut i = 0_usize;
    while i < args.len() {
        match args[i].as_str() {
            "--seed" => {
                let v = next_flag_val(args, &mut i, "--seed")?;
                seed = Some(v.parse().map_err(|_| {
                    (WfExitCode::CliInvalidArgs, format!("invalid --seed '{v}'"))
                })?);
            }
            flag if flag.starts_with('-') => {
                return Err((
                    WfExitCode::CliInvalidArgs,
                    format!("unknown inspect-init flag '{flag}'"),
                ));
            }
            pos => {
                if target.is_some() {
                    return Err((
                        WfExitCode::CliInvalidArgs,
                        "inspect-init accepts only 1 positional path".to_owned(),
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
            "inspect-init requires <MODEL_DIR_OR_SHARD>".to_owned(),
        )
    })?;
    Ok((model, seed))
}

pub struct ThaiXrayArgs {
    pub model: Option<PathBuf>,
    pub tokenizer: PathBuf,
    pub tokenizer_only: bool,
    pub traces: Vec<String>,
}

pub fn parse_thai_xray(args: &[String]) -> Result<ThaiXrayArgs, (WfExitCode, String)> {
    let mut model: Option<PathBuf> = None;
    let mut tokenizer: Option<PathBuf> = None;
    let mut tokenizer_only = false;
    let mut traces: Vec<String> = Vec::new();
    let mut i = 0_usize;
    while i < args.len() {
        match args[i].as_str() {
            "--tokenizer" => {
                tokenizer = Some(PathBuf::from(next_flag_val(args, &mut i, "--tokenizer")?));
            }
            "--tokenizer-only" => {
                tokenizer_only = true;
                tokenizer = Some(PathBuf::from(next_flag_val(args, &mut i, "--tokenizer-only")?));
            }
            "--trace" => {
                let val = next_flag_val(args, &mut i, "--trace")?;
                if val.is_empty() || val.len() > cs_wf_ctscan::script_xray::MAX_TRACE_INPUT_BYTES {
                    return Err((
                        WfExitCode::CliInvalidArgs,
                        format!(
                            "--trace text must be non-empty and <= {} bytes (got {})",
                            cs_wf_ctscan::script_xray::MAX_TRACE_INPUT_BYTES,
                            val.len()
                        ),
                    ));
                }
                traces.push(val.to_owned());
            }
            flag if flag.starts_with('-') => {
                return Err((
                    WfExitCode::CliInvalidArgs,
                    format!("unknown thai-xray flag '{flag}'"),
                ));
            }
            pos => {
                if model.is_some() {
                    return Err((
                        WfExitCode::CliInvalidArgs,
                        "thai-xray accepts only 1 positional model path".to_owned(),
                    ));
                }
                model = Some(PathBuf::from(pos));
            }
        }
        i += 1;
    }
    if tokenizer_only {
        if model.is_some() {
            return Err((
                WfExitCode::CliInvalidArgs,
                "--tokenizer-only and positional <MODEL_DIR_OR_SHARD> are mutually exclusive"
                    .to_owned(),
            ));
        }
        let tok_path = tokenizer.ok_or_else(|| {
            (
                WfExitCode::CliInvalidArgs,
                "thai-xray --tokenizer-only requires <TOKENIZER_JSON>".to_owned(),
            )
        })?;
        return Ok(ThaiXrayArgs {
            model: None,
            tokenizer: tok_path,
            tokenizer_only: true,
            traces,
        });
    }
    let model_path = model.ok_or_else(|| {
        (
            WfExitCode::CliInvalidArgs,
            "thai-xray requires <MODEL_DIR_OR_SHARD> (or --tokenizer-only <FILE>)".to_owned(),
        )
    })?;
    let tok_path = match tokenizer {
        Some(t) => t,
        None => {
            let is_dir = is_dir_nofollow(&model_path).map_err(|e| (e.exit_code(), e.to_string()))?;
            if is_dir {
                model_path.join("tokenizer.json")
            } else {
                return Err((
                    WfExitCode::CliInvalidArgs,
                    "thai-xray requires --tokenizer <FILE> when model path is a shard file"
                        .to_owned(),
                ));
            }
        }
    };
    Ok(ThaiXrayArgs {
        model: Some(model_path),
        tokenizer: tok_path,
        tokenizer_only: false,
        traces,
    })
}

pub struct ScriptXrayArgs {
    pub tokenizer: PathBuf,
    pub scripts: Vec<ScriptId>,
    pub simulate_pm_fix: bool,
    pub traces: Vec<String>,
}

pub fn parse_script_xray(args: &[String]) -> Result<ScriptXrayArgs, (WfExitCode, String)> {
    let mut tokenizer: Option<PathBuf> = None;
    let mut scripts: Vec<ScriptId> = ScriptId::ALL.to_vec();
    let mut simulate_pm_fix = false;
    let mut traces: Vec<String> = Vec::new();
    let mut i = 0_usize;

    while i < args.len() {
        match args[i].as_str() {
            "--tokenizer" | "--tokenizer-only" => {
                let flag = args[i].as_str();
                if tokenizer.is_some() {
                    return Err((
                        WfExitCode::CliInvalidArgs,
                        "script-xray accepts only 1 <TOKENIZER_JSON> path".to_owned(),
                    ));
                }
                tokenizer = Some(PathBuf::from(next_flag_val(args, &mut i, flag)?));
            }
            "--scripts" => {
                let raw = next_flag_val(args, &mut i, "--scripts")?;
                scripts = ScriptId::parse_list(raw)
                    .map_err(|msg| (WfExitCode::CliInvalidArgs, msg))?;
            }
            "--simulate-pm-fix" => simulate_pm_fix = true,
            "--trace" => {
                let val = next_flag_val(args, &mut i, "--trace")?;
                if val.is_empty() || val.len() > cs_wf_ctscan::script_xray::MAX_TRACE_INPUT_BYTES {
                    return Err((
                        WfExitCode::CliInvalidArgs,
                        format!(
                            "--trace text must be non-empty and <= {} bytes (got {})",
                            cs_wf_ctscan::script_xray::MAX_TRACE_INPUT_BYTES,
                            val.len()
                        ),
                    ));
                }
                traces.push(val.to_owned());
            }
            flag if flag.starts_with('-') => {
                return Err((
                    WfExitCode::CliInvalidArgs,
                    format!("unknown script-xray flag '{flag}'"),
                ));
            }
            pos => {
                if tokenizer.is_some() {
                    return Err((
                        WfExitCode::CliInvalidArgs,
                        "script-xray accepts only 1 positional <TOKENIZER_JSON> path".to_owned(),
                    ));
                }
                tokenizer = Some(PathBuf::from(pos));
            }
        }
        i += 1;
    }

    let tok_path = tokenizer.ok_or_else(|| {
        (
            WfExitCode::CliInvalidArgs,
            "script-xray requires <TOKENIZER_JSON>".to_owned(),
        )
    })?;
    Ok(ScriptXrayArgs {
        tokenizer: tok_path,
        scripts,
        simulate_pm_fix,
        traces,
    })
}

pub fn parse_lineage_diff(args: &[String]) -> Result<(PathBuf, PathBuf), (WfExitCode, String)> {
    let mut base: Option<PathBuf> = None;
    let mut target: Option<PathBuf> = None;
    let mut pos = Vec::new();
    let mut i = 0_usize;
    while i < args.len() {
        match args[i].as_str() {
            "--base" => base = Some(PathBuf::from(next_flag_val(args, &mut i, "--base")?)),
            "--target" => target = Some(PathBuf::from(next_flag_val(args, &mut i, "--target")?)),
            flag if flag.starts_with('-') => {
                return Err((
                    WfExitCode::CliInvalidArgs,
                    format!("unknown lineage-diff flag '{flag}'"),
                ));
            }
            p => pos.push(PathBuf::from(p)),
        }
        i += 1;
    }
    match (base, target, pos.len()) {
        (Some(b), Some(t), 0) => Ok((b, t)),
        (None, None, 2) => {
            let mut it = pos.into_iter();
            match (it.next(), it.next()) {
                (Some(b), Some(t)) => Ok((b, t)),
                _ => Err((
                    WfExitCode::CliInvalidArgs,
                    "lineage-diff requires <BASE> <TARGET>".to_owned(),
                )),
            }
        }
        _ => Err((
            WfExitCode::CliInvalidArgs,
            "lineage-diff requires either <BASE> <TARGET> or --base <PATH> --target <PATH>"
                .to_owned(),
        )),
    }
}

#[cfg(not(feature = "community"))]
pub fn parse_sanitize(args: &[String], threads: usize) -> Result<SanitizeConfig, (WfExitCode, String)> {
    let mut cfg = SanitizeConfig {
        threads,
        ..SanitizeConfig::default()
    };
    let mut model: Option<PathBuf> = None;
    let mut saw_dry_run = false;
    let mut saw_apply = false;
    let mut saw_metadata_only = false;
    let mut explicit_mode: Option<SanitizeMode> = None;

    let mut i = 0_usize;
    while i < args.len() {
        match args[i].as_str() {
            "--dry-run" => saw_dry_run = true,
            "--apply" => saw_apply = true,
            "--in-place-atomic" => cfg.in_place_atomic = true,
            "--metadata-only" => saw_metadata_only = true,
            "--zero-reserved" => cfg.zero_reserved = true,
            "--nullspace-seal" => cfg.nullspace_seal = true,
            "--scrub-rank1-trojan" => cfg.scrub_rank1_trojan = true,
            "--out-dir" => cfg.out_dir = Some(PathBuf::from(next_flag_val(args, &mut i, "--out-dir")?)),
            "--mode" => {
                let m = next_flag_val(args, &mut i, "--mode")?;
                explicit_mode = Some(match m {
                    "strict-active" => SanitizeMode::StrictActive,
                    "bounded-nullspace" => SanitizeMode::BoundedNullspace,
                    other => {
                        return Err((
                            WfExitCode::CliInvalidArgs,
                            format!("invalid --mode '{other}' (expected strict-active or bounded-nullspace)"),
                        ));
                    }
                });
            }
            "--preset" => {
                let p = next_flag_val(args, &mut i, "--preset")?;
                if p == "rsi-hygiene" {
                    cfg.rsi_hygiene_preset = true;
                } else {
                    return Err((
                        WfExitCode::CliInvalidArgs,
                        format!("invalid --preset '{p}' (supported: rsi-hygiene)"),
                    ));
                }
            }
            "--parent-merkle-root" => {
                cfg.parent_merkle_root = Some(Box::from(next_flag_val(args, &mut i, "--parent-merkle-root")?));
            }
            "--tokenizer" => {
                cfg.tokenizer_path = Some(PathBuf::from(next_flag_val(args, &mut i, "--tokenizer")?));
            }
            "--scrub-mask" => {
                cfg.scrub_mask_path = Some(PathBuf::from(next_flag_val(args, &mut i, "--scrub-mask")?));
            }
            "--active-token-histogram" => {
                cfg.active_token_histogram_path = Some(PathBuf::from(next_flag_val(
                    args,
                    &mut i,
                    "--active-token-histogram",
                )?));
            }
            "--preserve-tokens" => {
                cfg.preserve_tokens_path =
                    Some(PathBuf::from(next_flag_val(args, &mut i, "--preserve-tokens")?));
            }
            "--cert" => {
                cfg.cert_path = Some(PathBuf::from(next_flag_val(args, &mut i, "--cert")?));
            }
            "--key" | "--signing-key" => {
                cfg.signing_key_path = Some(PathBuf::from(next_flag_val(args, &mut i, "--key")?));
            }
            "--scheme" => {
                cfg.scheme = Some(parse_scheme(next_flag_val(args, &mut i, "--scheme")?)?);
            }
            "--seed" => {
                let v = next_flag_val(args, &mut i, "--seed")?;
                cfg.seed = Some(v.parse().map_err(|_| {
                    (WfExitCode::CliInvalidArgs, format!("invalid --seed '{v}'"))
                })?);
            }
            flag if flag.starts_with('-') => {
                return Err((
                    WfExitCode::CliInvalidArgs,
                    format!("unknown sanitize flag '{flag}'"),
                ));
            }
            pos => {
                if model.is_some() {
                    return Err((
                        WfExitCode::CliInvalidArgs,
                        "sanitize accepts only 1 positional <MODEL_DIR_OR_SHARD> path".to_owned(),
                    ));
                }
                model = Some(PathBuf::from(pos));
            }
        }
        i += 1;
    }

    if saw_dry_run && saw_apply {
        return Err((
            WfExitCode::CliInvalidArgs,
            "--dry-run and --apply are mutually exclusive".to_owned(),
        ));
    }
    if saw_metadata_only && explicit_mode.is_some() {
        return Err((
            WfExitCode::CliInvalidArgs,
            "--metadata-only and --mode are mutually exclusive".to_owned(),
        ));
    }
    cfg.apply = saw_apply;
    cfg.mode = if saw_metadata_only {
        SanitizeMode::MetadataOnly
    } else {
        explicit_mode.unwrap_or(SanitizeMode::StrictActive)
    };
    cfg.model_path = model.ok_or_else(|| {
        (
            WfExitCode::CliInvalidArgs,
            "sanitize requires <MODEL_DIR_OR_SHARD>".to_owned(),
        )
    })?;
    cfg.validate().map_err(|e| (e.exit_code(), e.to_string()))?;
    Ok(cfg)
}

pub fn parse_verify_cert(args: &[String]) -> Result<VerifyCertArgs, (WfExitCode, String)> {
    let mut pos = Vec::new();
    let mut cert: Option<PathBuf> = None;
    let mut vk: Option<PathBuf> = None;
    let mut require_pqc = false;
    let mut verify_nullspace = false;
    let mut parent_merkle_root: Option<Box<str>> = None;

    let mut i = 0_usize;
    while i < args.len() {
        match args[i].as_str() {
            "--cert" => cert = Some(PathBuf::from(next_flag_val(args, &mut i, "--cert")?)),
            "--vk" => vk = Some(PathBuf::from(next_flag_val(args, &mut i, "--vk")?)),
            "--require-pqc" => require_pqc = true,
            "--verify-nullspace-seal" => verify_nullspace = true,
            "--parent-merkle-root" => {
                parent_merkle_root = Some(Box::from(next_flag_val(args, &mut i, "--parent-merkle-root")?));
            }
            flag if flag.starts_with('-') => {
                return Err((
                    WfExitCode::CliInvalidArgs,
                    format!("unknown verify-cert flag '{flag}'"),
                ));
            }
            p => pos.push(PathBuf::from(p)),
        }
        i += 1;
    }

    let (model_path, cert_path) = match (pos.len(), cert) {
        (1, Some(c)) => (pos.remove(0), c),
        (2, None) => {
            let m = pos.remove(0);
            let c = pos.remove(0);
            (m, c)
        }
        (1, None) => {
            let m = pos.remove(0);
            let is_dir = is_dir_nofollow(&m).map_err(|e| (e.exit_code(), e.to_string()))?;
            if !is_dir {
                return Err((
                    WfExitCode::CliInvalidArgs,
                    "verify-cert requires <MODEL_DIR_OR_SHARD> --cert <FILE>".to_owned(),
                ));
            }
            let candidate = m.join("weightseal.cert.v1.json");
            if fs::symlink_metadata(&candidate).is_ok() {
                (m, candidate)
            } else {
                return Err((
                    WfExitCode::CliInvalidArgs,
                    "verify-cert requires --cert <FILE> (default weightseal.cert.v1.json not found)"
                        .to_owned(),
                ));
            }
        }
        _ => {
            return Err((
                WfExitCode::CliInvalidArgs,
                "verify-cert requires <MODEL_DIR_OR_SHARD> --cert <FILE>".to_owned(),
            ));
        }
    };

    Ok(VerifyCertArgs {
        model: model_path,
        cert: cert_path,
        vk,
        require_pqc,
        verify_nullspace,
        parent_merkle_root,
    })
}

#[cfg(not(feature = "community"))]
pub fn parse_keygen(
    args: &[String],
) -> Result<(PathBuf, Option<PathBuf>, CertSignatureScheme), (WfExitCode, String)> {
    let mut out: Option<PathBuf> = None;
    let mut vk_out: Option<PathBuf> = None;
    let mut scheme = CertSignatureScheme::Ed25519;
    let mut i = 0_usize;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => out = Some(PathBuf::from(next_flag_val(args, &mut i, "--out")?)),
            "--vk-out" => vk_out = Some(PathBuf::from(next_flag_val(args, &mut i, "--vk-out")?)),
            "--scheme" => scheme = parse_scheme(next_flag_val(args, &mut i, "--scheme")?)?,
            flag if flag.starts_with('-') => {
                return Err((
                    WfExitCode::CliInvalidArgs,
                    format!("unknown keygen flag '{flag}'"),
                ));
            }
            pos => {
                return Err((
                    WfExitCode::CliInvalidArgs,
                    format!("unexpected positional argument '{pos}' in keygen (use --out <FILE>)"),
                ));
            }
        }
        i += 1;
    }
    let out_path = out.ok_or_else(|| {
        (
            WfExitCode::CliInvalidArgs,
            "keygen requires --out <KEY_FILE>".to_owned(),
        )
    })?;
    Ok((out_path, vk_out, scheme))
}
