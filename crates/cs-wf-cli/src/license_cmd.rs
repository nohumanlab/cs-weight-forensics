//! CLI handlers for `license-inspect`, `license-verify`, and `license-issue`.

use std::env;
use std::path::PathBuf;

use cs_wf_cert::{load_verifying_key_config, PqcVerifyPolicy};
use cs_wf_core::error::WfExitCode;
use cs_wf_license::{
    current_unix_secs, inspect_license_file, verify_license, LicenseInspectReport, LicenseTier,
};

#[cfg(feature = "enterprise-full")]
use cs_wf_cert::load_signing_key;
#[cfg(feature = "enterprise-full")]
use cs_wf_license::{issue_license, write_license_atomic, LicenseDraft};

use crate::args::{next_flag_val, GlobalOpts};
use crate::edition::{compiled_edition_str, compiled_subcommands};
use crate::render::{emit_error, emit_success_json, write_stdout_line};

fn resolve_opt_path(cli_val: Option<&PathBuf>, env_name: &str) -> Option<PathBuf> {
    cli_val.cloned().or_else(|| {
        env::var_os(env_name)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    })
}

pub fn run_license_inspect_cmd(args: &[String], opts: &GlobalOpts) -> WfExitCode {
    let mut license_path: Option<PathBuf> = opts.license.clone();
    let mut vk_path: Option<PathBuf> = opts.license_vk.clone();
    let mut i = 0_usize;
    while i < args.len() {
        match args[i].as_str() {
            "--vk" => match next_flag_val(args, &mut i, "--vk") {
                Ok(v) => vk_path = Some(PathBuf::from(v)),
                Err((code, msg)) => {
                    emit_error("license-inspect", code, &msg, opts.json);
                    return code;
                }
            },
            flag if flag.starts_with('-') => {
                emit_error(
                    "license-inspect",
                    WfExitCode::CliInvalidArgs,
                    &format!("unknown license-inspect flag '{flag}'"),
                    opts.json,
                );
                return WfExitCode::CliInvalidArgs;
            }
            pos => {
                if license_path.is_some() {
                    emit_error(
                        "license-inspect",
                        WfExitCode::CliInvalidArgs,
                        "license-inspect accepts at most 1 license path",
                        opts.json,
                    );
                    return WfExitCode::CliInvalidArgs;
                }
                license_path = Some(PathBuf::from(pos));
            }
        }
        i += 1;
    }

    let policy = if opts.require_pqc {
        PqcVerifyPolicy::RequireHybridPqc
    } else {
        PqcVerifyPolicy::LegacyOrHybrid
    };

    let license_entry = match license_path {
        Some(ref p) => {
            match inspect_license_file(p, vk_path.as_deref(), policy, current_unix_secs()) {
                Ok(entry) => Some(entry),
                Err(err) => {
                    let code = err.exit_code();
                    emit_error("license-inspect", code, &err.to_string(), opts.json);
                    return code;
                }
            }
        }
        None => None,
    };

    let rep = LicenseInspectReport {
        compiled_edition: compiled_edition_str(),
        cli_version: env!("CARGO_PKG_VERSION"),
        compiled_subcommands: compiled_subcommands(),
        license_file: license_entry,
    };
    if opts.json {
        emit_success_json("license-inspect", &rep);
    } else {
        let cmds = rep.compiled_subcommands.join(", ");
        write_stdout_line(&format!(
            "license-inspect: edition={} version={} subcommands=[{cmds}]",
            rep.compiled_edition, rep.cli_version
        ));
        if let Some(lic) = &rep.license_file {
            write_stdout_line(&format!(
                "  license: id={} org={} tier={} verified={} expires_utc={} seats={} air_gapped={}",
                lic.license_id,
                lic.customer_org,
                lic.tier.as_str(),
                lic.verified,
                lic.expires_at_utc,
                lic.max_seats,
                lic.air_gapped_only
            ));
        }
    }
    WfExitCode::Ok
}

pub fn run_license_verify_cmd(args: &[String], opts: &GlobalOpts) -> WfExitCode {
    let mut license_path = resolve_opt_path(opts.license.as_ref(), "CS_WF_LICENSE");
    let mut vk_path = resolve_opt_path(opts.license_vk.as_ref(), "CS_WF_LICENSE_VK");
    let mut required_tier = LicenseTier::Community;

    let mut i = 0_usize;
    while i < args.len() {
        match args[i].as_str() {
            "--vk" => match next_flag_val(args, &mut i, "--vk") {
                Ok(v) => vk_path = Some(PathBuf::from(v)),
                Err((code, msg)) => {
                    emit_error("license-verify", code, &msg, opts.json);
                    return code;
                }
            },
            "--tier" => match next_flag_val(args, &mut i, "--tier") {
                Ok(v) => match LicenseTier::from_cli_str(v) {
                    Ok(t) => required_tier = t,
                    Err(e) => {
                        let code = e.exit_code();
                        emit_error("license-verify", code, &e.to_string(), opts.json);
                        return code;
                    }
                },
                Err((code, msg)) => {
                    emit_error("license-verify", code, &msg, opts.json);
                    return code;
                }
            },
            flag if flag.starts_with('-') => {
                emit_error(
                    "license-verify",
                    WfExitCode::CliInvalidArgs,
                    &format!("unknown license-verify flag '{flag}'"),
                    opts.json,
                );
                return WfExitCode::CliInvalidArgs;
            }
            pos => {
                if opts.license.is_some() {
                    emit_error(
                        "license-verify",
                        WfExitCode::CliInvalidArgs,
                        "license-verify accepts at most 1 license path",
                        opts.json,
                    );
                    return WfExitCode::CliInvalidArgs;
                }
                license_path = Some(PathBuf::from(pos));
            }
        }
        i += 1;
    }

    let Some(lic_p) = license_path else {
        emit_error(
            "license-verify",
            WfExitCode::CliInvalidArgs,
            "license-verify requires --license <FILE> (or CS_WF_LICENSE)",
            opts.json,
        );
        return WfExitCode::CliInvalidArgs;
    };
    let Some(vk_p) = vk_path else {
        emit_error(
            "license-verify",
            WfExitCode::CliInvalidArgs,
            "license-verify requires --vk <FILE> / --license-vk <FILE> (or CS_WF_LICENSE_VK)",
            opts.json,
        );
        return WfExitCode::CliInvalidArgs;
    };

    let vk = match load_verifying_key_config(&vk_p) {
        Ok(v) => v,
        Err(err) => {
            let code = err.exit_code();
            emit_error("license-verify", code, &err.to_string(), opts.json);
            return code;
        }
    };
    let policy = if opts.require_pqc {
        PqcVerifyPolicy::RequireHybridPqc
    } else {
        PqcVerifyPolicy::LegacyOrHybrid
    };
    match verify_license(&lic_p, &vk, required_tier, policy) {
        Ok(rep) => {
            if opts.json {
                emit_success_json("license-verify", &rep);
            } else {
                write_stdout_line(&format!(
                    "license-verify PASS: id={} org={} tier={} sig={} expires={} seats={}",
                    rep.license_id,
                    rep.customer_org,
                    rep.tier.as_str(),
                    rep.signature_kind,
                    rep.expires_at_utc,
                    rep.max_seats
                ));
            }
            WfExitCode::Ok
        }
        Err(err) => {
            let code = err.exit_code();
            emit_error("license-verify", code, &err.to_string(), opts.json);
            code
        }
    }
}

#[cfg(feature = "enterprise-full")]
pub fn run_license_issue_cmd(args: &[String], opts: &GlobalOpts) -> WfExitCode {
    let mut key_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut license_id: Option<String> = None;
    let mut org: Option<String> = None;
    let mut tier: Option<LicenseTier> = None;
    let mut max_seats: u32 = 1;
    let mut ttl_days: Option<u64> = None;
    let mut issued_at: Option<u64> = None;
    let mut expires_at: Option<u64> = None;
    let mut air_gapped_only = true;

    let mut i = 0_usize;
    while i < args.len() {
        let res: Result<(), (WfExitCode, String)> = match args[i].as_str() {
            "--key" | "--signing-key" => next_flag_val(args, &mut i, "--key").map(|v| {
                key_path = Some(PathBuf::from(v));
            }),
            "--out" => next_flag_val(args, &mut i, "--out").map(|v| {
                out_path = Some(PathBuf::from(v));
            }),
            "--id" | "--license-id" => next_flag_val(args, &mut i, "--id").map(|v| {
                license_id = Some(v.to_owned());
            }),
            "--org" | "--customer" => next_flag_val(args, &mut i, "--org").map(|v| {
                org = Some(v.to_owned());
            }),
            "--tier" => next_flag_val(args, &mut i, "--tier").and_then(|v| {
                LicenseTier::from_cli_str(v)
                    .map(|t| tier = Some(t))
                    .map_err(|e| (e.exit_code(), e.to_string()))
            }),
            "--max-seats" => next_flag_val(args, &mut i, "--max-seats").and_then(|v| {
                v.parse::<u32>()
                    .map(|n| max_seats = n)
                    .map_err(|_| (WfExitCode::CliInvalidArgs, format!("invalid --max-seats '{v}'")))
            }),
            "--ttl-days" => next_flag_val(args, &mut i, "--ttl-days").and_then(|v| {
                v.parse::<u64>()
                    .map(|d| ttl_days = Some(d))
                    .map_err(|_| (WfExitCode::CliInvalidArgs, format!("invalid --ttl-days '{v}'")))
            }),
            "--issued-at" => next_flag_val(args, &mut i, "--issued-at").and_then(|v| {
                v.parse::<u64>()
                    .map(|t| issued_at = Some(t))
                    .map_err(|_| (WfExitCode::CliInvalidArgs, format!("invalid --issued-at '{v}'")))
            }),
            "--expires-at" => next_flag_val(args, &mut i, "--expires-at").and_then(|v| {
                v.parse::<u64>()
                    .map(|t| expires_at = Some(t))
                    .map_err(|_| (WfExitCode::CliInvalidArgs, format!("invalid --expires-at '{v}'")))
            }),
            "--non-airgapped" => {
                air_gapped_only = false;
                Ok(())
            }
            other => Err((
                WfExitCode::CliInvalidArgs,
                format!("unknown license-issue argument '{other}'"),
            )),
        };
        if let Err((code, msg)) = res {
            emit_error("license-issue", code, &msg, opts.json);
            return code;
        }
        i += 1;
    }

    if ttl_days.is_some() && expires_at.is_some() {
        emit_error(
            "license-issue",
            WfExitCode::CliInvalidArgs,
            "--ttl-days and --expires-at are mutually exclusive",
            opts.json,
        );
        return WfExitCode::CliInvalidArgs;
    }
    let (Some(k_p), Some(o_p), Some(id_s), Some(org_s), Some(t)) =
        (key_path, out_path, license_id, org, tier)
    else {
        emit_error(
            "license-issue",
            WfExitCode::CliInvalidArgs,
            "license-issue requires --key <FILE> --out <FILE> --id <ID> --org <ORG> --tier <TIER>",
            opts.json,
        );
        return WfExitCode::CliInvalidArgs;
    };

    let issued_at_unix = issued_at.unwrap_or_else(current_unix_secs);
    let expires_at_unix = match (expires_at, ttl_days) {
        (Some(exp), _) => exp,
        (None, Some(days)) => issued_at_unix.saturating_add(days.saturating_mul(86_400)),
        (None, None) => issued_at_unix.saturating_add(365_u64 * 86_400),
    };

    let key = match load_signing_key(&k_p) {
        Ok(k) => k,
        Err(err) => {
            let code = err.exit_code();
            emit_error("license-issue", code, &err.to_string(), opts.json);
            return code;
        }
    };
    let license = match issue_license(
        LicenseDraft {
            license_id: id_s.into_boxed_str(),
            customer_org: org_s.into_boxed_str(),
            tier: t,
            issued_at_unix,
            expires_at_unix,
            max_seats,
            air_gapped_only,
        },
        &key,
    ) {
        Ok(l) => l,
        Err(err) => {
            let code = err.exit_code();
            emit_error("license-issue", code, &err.to_string(), opts.json);
            return code;
        }
    };
    if let Err(err) = write_license_atomic(&o_p, &license) {
        let code = err.exit_code();
        emit_error("license-issue", code, &err.to_string(), opts.json);
        return code;
    }

    if opts.json {
        emit_success_json("license-issue", &license);
    } else {
        write_stdout_line(&format!(
            "license-issue PASS: id={} org={} tier={} out={} scheme={:?}",
            license.license_id,
            license.customer_org,
            license.tier.as_str(),
            o_p.display(),
            license.signature.scheme
        ));
    }
    WfExitCode::Ok
}
