#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

//! `cs-weight-forensics` Dual-Edition CLI entrypoint (`CS-WeightForensics Spec` Phase `p4`).

mod args;
mod args_p3;
mod edition;
mod license_cmd;
mod render;

use std::env;
use std::process::ExitCode;

use cs_wf_audit::{audit_safety_with_threads, inspect_init};
use cs_wf_cert::{
    load_verifying_key, verify_certificate_with_policy, PqcVerifyPolicy,
};
use cs_wf_core::error::{WfError, WfExitCode};
use cs_wf_ctscan::{
    run_ct_scan, run_lineage_diff, run_script_xray, run_thai_reachability,
    run_thai_xray_with_traces,
};
use cs_wf_license::LicenseTier;

#[cfg(not(feature = "community"))]
use cs_wf_cert::{decode_hex_32, generate_and_save_keypair};
#[cfg(not(feature = "community"))]
use cs_wf_core::gpu_attest::run_gpu_attest;
#[cfg(not(feature = "community"))]
use cs_wf_ctscan::{run_rsi_watch, RsiWatchOptions};
#[cfg(not(feature = "community"))]
use cs_wf_moe::{run_moe_audit, MoeAuditOptions};
#[cfg(not(feature = "community"))]
use cs_wf_probe::{
    capture_reference_trace, load_probe_trace, probe_endpoint_with_breaker, run_probe_offline,
    ProbeCircuitBreaker, ProbeThresholds,
};
#[cfg(not(feature = "community"))]
use cs_wf_sanitize::{run_sanitize, verify_nullspace_seal_with_parent};

use args::{
    parse_ct_scan, parse_inspect_init, parse_lineage_diff, parse_script_xray, parse_thai_xray,
    parse_utf8_args, parse_verify_cert, require_single_target, split_global_and_rest, GlobalOpts,
};
#[cfg(not(feature = "community"))]
use args::{parse_gpu_attest, parse_keygen, parse_probe_api, parse_rsi_watch, parse_sanitize};
use edition::enforce_command_license;
#[cfg(not(feature = "enterprise-full"))]
use edition::refuse_issuer_subcommand;
#[cfg(feature = "enterprise-full")]
use license_cmd::run_license_issue_cmd;
use license_cmd::{run_license_inspect_cmd, run_license_verify_cmd};
use render::{
    emit_error, print_audit_safety, print_ct_scan, print_inspect_init, print_lineage_diff,
    print_script_xray, print_thai_reachability, print_thai_xray, print_usage, print_verify_cert,
};
#[cfg(not(feature = "community"))]
use render::{
    print_gpu_attest, print_keygen, print_moe_audit, print_probe_capture, print_probe_report,
    print_rsi_watch, print_sanitize,
};

fn check_kill_switch(cmd: &str, json: bool) -> Option<WfExitCode> {
    if let Some(val) = env::var_os("CS_WF_MODE")
        && let Some(s) = val.to_str()
        && s.eq_ignore_ascii_case("off")
    {
        emit_error(
            cmd,
            WfExitCode::ConfigOrONofollowRefused,
            "CS_WF_MODE=off emergency kill-switch active (fail-closed)",
            json,
        );
        return Some(WfExitCode::ConfigOrONofollowRefused);
    }
    None
}

fn run_verify_cert_cmd(args: &[String], opts: &GlobalOpts) -> WfExitCode {
    let parsed = match parse_verify_cert(args) {
        Ok(p) => p,
        Err((code, msg)) => {
            emit_error("verify-cert", code, &msg, opts.json);
            return code;
        }
    };
    #[cfg(feature = "community")]
    if parsed.verify_nullspace {
        emit_error(
            "verify-cert",
            WfExitCode::PolicyGateBlocked,
            "--verify-nullspace-seal requires WeightSeal Enterprise or Sovereign Pack edition",
            opts.json,
        );
        return WfExitCode::PolicyGateBlocked;
    }

    #[cfg(not(feature = "community"))]
    let parent_bytes = match &parsed.parent_merkle_root {
        Some(hex) => match decode_hex_32(hex) {
            Ok(b) => Some(b),
            Err(_) => {
                emit_error(
                    "verify-cert",
                    WfExitCode::CliInvalidArgs,
                    "--parent-merkle-root must be 64 hex chars",
                    opts.json,
                );
                return WfExitCode::CliInvalidArgs;
            }
        },
        None => None,
    };

    let expected_vk = match &parsed.vk {
        Some(vk_path) => match load_verifying_key(vk_path) {
            Ok(b) => Some(b),
            Err(err) => {
                let code = err.exit_code();
                emit_error("verify-cert", code, &err.to_string(), opts.json);
                return code;
            }
        },
        None => None,
    };
    let policy = if parsed.require_pqc || opts.require_pqc {
        PqcVerifyPolicy::RequireHybridPqc
    } else {
        PqcVerifyPolicy::LegacyOrHybrid
    };
    let rep = match verify_certificate_with_policy(
        &parsed.model,
        &parsed.cert,
        expected_vk.as_ref(),
        policy,
    ) {
        Ok(r) => r,
        Err(err) => {
            let code = err.exit_code();
            emit_error("verify-cert", code, &err.to_string(), opts.json);
            return code;
        }
    };

    #[cfg(feature = "community")]
    {
        print_verify_cert(&rep, opts.json);
        WfExitCode::Ok
    }

    #[cfg(not(feature = "community"))]
    {
        let seal_rep = if parsed.verify_nullspace {
            let vk_bytes = match &expected_vk {
                Some(b) => b.ed25519_vk.to_bytes(),
                None => rep.ed25519_vk_bytes,
            };
            match verify_nullspace_seal_with_parent(&parsed.model, &vk_bytes, parent_bytes.as_ref())
            {
                Ok(sr) if sr.verified => Some(sr),
                Ok(sr) => {
                    emit_error(
                        "verify-cert",
                        WfExitCode::CertOrMerkleTamper,
                        &format!(
                            "nullspace seal verification failed ({}/{} bits)",
                            sr.matched_bits, sr.total_bits
                        ),
                        opts.json,
                    );
                    return WfExitCode::CertOrMerkleTamper;
                }
                Err(err) => {
                    let code = err.exit_code();
                    emit_error("verify-cert", code, &err.to_string(), opts.json);
                    return code;
                }
            }
        } else {
            None
        };

        print_verify_cert(&rep, seal_rep.as_ref(), opts.json);
        WfExitCode::Ok
    }
}

#[cfg(not(feature = "community"))]
fn run_probe_api_cmd(args: &[String], json: bool) -> WfExitCode {
    let parsed = match parse_probe_api(args) {
        Ok(p) => p,
        Err((code, msg)) => {
            emit_error("probe-api", code, &msg, json);
            return code;
        }
    };
    if let Some(ref out_path) = parsed.capture_out {
        let url = parsed.url.as_deref().unwrap_or("");
        let model = parsed.model.as_deref().unwrap_or("default");
        return handle_result(
            "probe-api",
            capture_reference_trace(
                url,
                model,
                &parsed.precision_label,
                parsed.endpoint_mode,
                parsed.api_key_env.as_deref(),
                out_path,
            ),
            json,
            |trace| {
                print_probe_capture(&trace, json);
                WfExitCode::Ok
            },
        );
    }

    let ref_path = parsed.reference.as_deref().unwrap_or_else(|| std::path::Path::new(""));
    if let Some(ref cand_path) = parsed.candidate {
        return handle_result(
            "probe-api",
            run_probe_offline(ref_path, cand_path, &ProbeThresholds::default()),
            json,
            |rep| print_probe_report(&rep, json),
        );
    }

    let ref_trace = match load_probe_trace(ref_path) {
        Ok(t) => t,
        Err(err) => {
            let code = err.exit_code();
            emit_error("probe-api", code, &err.to_string(), json);
            return code;
        }
    };
    let url = parsed.url.as_deref().unwrap_or("");
    let model = parsed
        .model
        .as_deref()
        .unwrap_or(ref_trace.model_id.as_ref());
    let mut breaker = ProbeCircuitBreaker::new(model);
    handle_result(
        "probe-api",
        probe_endpoint_with_breaker(
            url,
            model,
            parsed.endpoint_mode,
            &ref_trace,
            &mut breaker,
            parsed.api_key_env.as_deref(),
            &ProbeThresholds::default(),
        ),
        json,
        |rep| print_probe_report(&rep, json),
    )
}

fn handle_result<T, F>(cmd: &str, res: Result<T, WfError>, json: bool, on_ok: F) -> WfExitCode
where
    F: FnOnce(T) -> WfExitCode,
{
    match res {
        Ok(val) => on_ok(val),
        Err(err) => {
            let code = err.exit_code();
            emit_error(cmd, code, &err.to_string(), json);
            code
        }
    }
}

#[cfg(not(feature = "community"))]
fn run_licensed_enterprise_cmd(cmd: &str, cmd_args: &[String], opts: &GlobalOpts) -> WfExitCode {
    let required = match cmd {
        "probe-api" | "gpu-attest" => LicenseTier::SovereignPack,
        _ => LicenseTier::WeightSealEnterprise,
    };
    if let Err((code, msg)) = enforce_command_license(cmd, required, opts) {
        emit_error(cmd, code, &msg, opts.json);
        return code;
    }

    match cmd {
        "moe-audit" => match require_single_target(cmd, cmd_args) {
            Ok(target) => {
                let moe_opts = MoeAuditOptions {
                    threads: opts.threads,
                    ..MoeAuditOptions::default()
                };
                handle_result(cmd, run_moe_audit(target, &moe_opts), opts.json, |rep| {
                    print_moe_audit(&rep, opts.json);
                    WfExitCode::Ok
                })
            }
            Err((code, msg)) => {
                emit_error(cmd, code, &msg, opts.json);
                code
            }
        },
        "probe-api" => run_probe_api_cmd(cmd_args, opts.json),
        "gpu-attest" => match parse_gpu_attest(cmd_args) {
            Ok(g_opts) => handle_result(cmd, run_gpu_attest(&g_opts), opts.json, |rep| {
                print_gpu_attest(&rep, opts.json);
                WfExitCode::Ok
            }),
            Err((code, msg)) => {
                emit_error(cmd, code, &msg, opts.json);
                code
            }
        },
        "rsi-watch" => match parse_rsi_watch(cmd_args) {
            Ok((prev, curr, dead_mask_path)) => handle_result(
                cmd,
                run_rsi_watch(
                    &prev,
                    &curr,
                    &RsiWatchOptions {
                        threads: opts.threads,
                        dead_mask_path,
                    },
                ),
                opts.json,
                |rep| print_rsi_watch(cmd, &rep, opts.json),
            ),
            Err((code, msg)) => {
                emit_error(cmd, code, &msg, opts.json);
                code
            }
        },
        "sanitize" => match parse_sanitize(cmd_args, opts.threads) {
            Ok(cfg) => handle_result(cmd, run_sanitize(&cfg), opts.json, |rep| {
                print_sanitize(&rep, opts.json);
                WfExitCode::Ok
            }),
            Err((code, msg)) => {
                emit_error(cmd, code, &msg, opts.json);
                code
            }
        },
        "keygen" => match parse_keygen(cmd_args) {
            Ok((out, vk_out, scheme)) => handle_result(
                cmd,
                generate_and_save_keypair(&out, vk_out.as_deref(), scheme),
                opts.json,
                |info| {
                    print_keygen(&info, opts.json);
                    WfExitCode::Ok
                },
            ),
            Err((code, msg)) => {
                emit_error(cmd, code, &msg, opts.json);
                code
            }
        },
        _ => WfExitCode::CliInvalidArgs,
    }
}

fn run_cli() -> WfExitCode {
    let raw_args = match parse_utf8_args() {
        Ok(a) => a,
        Err(code) => {
            emit_error("cli", code, "non-UTF-8 CLI arguments rejected", false);
            return code;
        }
    };
    let json_hint = raw_args.iter().any(|a| a == "--json");
    let (opts, rest) = match split_global_and_rest(&raw_args) {
        Ok(v) => v,
        Err((code, msg)) => {
            emit_error("cli", code, &msg, json_hint);
            return code;
        }
    };
    if opts.help {
        print_usage();
        return WfExitCode::Ok;
    }
    let Some((cmd, cmd_args)) = rest.split_first() else {
        emit_error(
            "cli",
            WfExitCode::CliInvalidArgs,
            "missing subcommand; run with --help",
            opts.json,
        );
        return WfExitCode::CliInvalidArgs;
    };

    if let Some(kill_code) = check_kill_switch(cmd, opts.json) {
        return kill_code;
    }

    match cmd.as_str() {
        "audit-safety" => match require_single_target(cmd, cmd_args) {
            Ok(target) => {
                handle_result(cmd, audit_safety_with_threads(target, opts.threads), opts.json, |rep| {
                    print_audit_safety(&rep, opts.json)
                })
            }
            Err((code, msg)) => {
                emit_error(cmd, code, &msg, opts.json);
                code
            }
        },
        "inspect-init" => match parse_inspect_init(cmd_args) {
            Ok((target, seed)) => handle_result(cmd, inspect_init(&target, seed), opts.json, |rep| {
                print_inspect_init(&rep, opts.json);
                WfExitCode::Ok
            }),
            Err((code, msg)) => {
                emit_error(cmd, code, &msg, opts.json);
                code
            }
        },
        "ct-scan" => match parse_ct_scan(cmd_args) {
            Ok((target, Some(baseline))) => {
                if let Err((code, msg)) =
                    enforce_command_license("rsi-watch", LicenseTier::WeightSealEnterprise, &opts)
                {
                    emit_error(cmd, code, &msg, opts.json);
                    return code;
                }
                #[cfg(feature = "community")]
                {
                    let _ = (target, baseline);
                    WfExitCode::PolicyGateBlocked
                }
                #[cfg(not(feature = "community"))]
                {
                    handle_result(
                        cmd,
                        run_rsi_watch(
                            &baseline,
                            &target,
                            &RsiWatchOptions {
                                threads: opts.threads,
                                dead_mask_path: None,
                            },
                        ),
                        opts.json,
                        |rep| print_rsi_watch(cmd, &rep, opts.json),
                    )
                }
            }
            Ok((target, None)) => {
                handle_result(cmd, run_ct_scan(&target, opts.threads), opts.json, |rep| {
                    print_ct_scan(&rep, opts.json);
                    WfExitCode::Ok
                })
            }
            Err((code, msg)) => {
                emit_error(cmd, code, &msg, opts.json);
                code
            }
        },
        "thai-xray" => match parse_thai_xray(cmd_args) {
            Ok(req) if req.tokenizer_only => handle_result(
                cmd,
                run_thai_reachability(&req.tokenizer, &req.traces),
                opts.json,
                |rep| {
                    print_thai_reachability(&rep, opts.json);
                    WfExitCode::Ok
                },
            ),
            Ok(req) => {
                let model = req.model.unwrap_or_default();
                handle_result(
                    cmd,
                    run_thai_xray_with_traces(&model, &req.tokenizer, &req.traces),
                    opts.json,
                    |rep| {
                        print_thai_xray(&rep, opts.json);
                        WfExitCode::Ok
                    },
                )
            }
            Err((code, msg)) => {
                emit_error(cmd, code, &msg, opts.json);
                code
            }
        },
        "script-xray" => match parse_script_xray(cmd_args) {
            Ok(req) => handle_result(
                cmd,
                run_script_xray(
                    &req.tokenizer,
                    &req.scripts,
                    req.simulate_pm_fix,
                    &req.traces,
                ),
                opts.json,
                |rep| {
                    print_script_xray(&rep, opts.json);
                    WfExitCode::Ok
                },
            ),
            Err((code, msg)) => {
                emit_error(cmd, code, &msg, opts.json);
                code
            }
        },
        "lineage-diff" => match parse_lineage_diff(cmd_args) {
            Ok((base, target)) => {
                handle_result(cmd, run_lineage_diff(&base, &target), opts.json, |rep| {
                    print_lineage_diff(&rep, opts.json);
                    WfExitCode::Ok
                })
            }
            Err((code, msg)) => {
                emit_error(cmd, code, &msg, opts.json);
                code
            }
        },
        "verify-cert" => run_verify_cert_cmd(cmd_args, &opts),
        "license-inspect" => run_license_inspect_cmd(cmd_args, &opts),
        "license-verify" => run_license_verify_cmd(cmd_args, &opts),
        "license-issue" => {
            #[cfg(feature = "enterprise-full")]
            {
                run_license_issue_cmd(cmd_args, &opts)
            }
            #[cfg(not(feature = "enterprise-full"))]
            {
                let (code, msg) = refuse_issuer_subcommand();
                emit_error(cmd, code, &msg, opts.json);
                code
            }
        }
        "moe-audit" | "probe-api" | "gpu-attest" | "rsi-watch" | "sanitize" | "keygen" => {
            #[cfg(feature = "community")]
            {
                let required = cs_wf_license::required_tier_for_command(cmd)
                    .unwrap_or(LicenseTier::WeightSealEnterprise);
                match enforce_command_license(cmd, required, &opts) {
                    Ok(()) => WfExitCode::Ok,
                    Err((code, msg)) => {
                        emit_error(cmd, code, &msg, opts.json);
                        code
                    }
                }
            }
            #[cfg(not(feature = "community"))]
            {
                run_licensed_enterprise_cmd(cmd, cmd_args, &opts)
            }
        }
        other => {
            let msg = format!("unknown subcommand '{other}'; run --help");
            emit_error(other, WfExitCode::CliInvalidArgs, &msg, opts.json);
            WfExitCode::CliInvalidArgs
        }
    }
}

fn main() -> ExitCode {
    ExitCode::from(run_cli().as_u8())
}
