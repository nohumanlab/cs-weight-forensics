//! Compile-time edition feature guards (`community` | `commercial-licensed` | `enterprise-full`)
//! and fail-closed offline license enforcement for commercial builds (`CS-WeightForensics Spec` Phase `p4`).

#[cfg(all(feature = "community", feature = "commercial-licensed"))]
compile_error!(
    "features `community` and `commercial-licensed` are mutually exclusive; pass `--no-default-features --features <edition>`"
);

#[cfg(all(feature = "community", feature = "enterprise-full"))]
compile_error!(
    "features `community` and `enterprise-full` are mutually exclusive; pass `--no-default-features --features <edition>`"
);

#[cfg(all(feature = "commercial-licensed", feature = "enterprise-full"))]
compile_error!(
    "features `commercial-licensed` and `enterprise-full` are mutually exclusive; pass `--no-default-features --features <edition>`"
);

#[cfg(not(any(
    feature = "community",
    feature = "commercial-licensed",
    feature = "enterprise-full"
)))]
compile_error!(
    "exactly one edition feature (`community`, `commercial-licensed`, or `enterprise-full`) must be enabled"
);

use cs_wf_core::error::WfExitCode;
use cs_wf_license::LicenseTier;

use crate::args::GlobalOpts;

#[cfg(feature = "commercial-licensed")]
use std::env;
#[cfg(feature = "commercial-licensed")]
use std::path::PathBuf;
#[cfg(feature = "commercial-licensed")]
use cs_wf_cert::{load_verifying_key_config, PqcVerifyPolicy};
#[cfg(feature = "commercial-licensed")]
use cs_wf_license::verify_license;

/// Canonical compiled edition identifier (`community` | `commercial_licensed` | `enterprise_full`).
#[must_use]
pub const fn compiled_edition_str() -> &'static str {
    #[cfg(feature = "community")]
    {
        "community"
    }
    #[cfg(feature = "commercial-licensed")]
    {
        "commercial_licensed"
    }
    #[cfg(feature = "enterprise-full")]
    {
        "enterprise_full"
    }
}

/// Ordered list of subcommands compiled into this binary edition.
#[must_use]
pub const fn compiled_subcommands() -> &'static [&'static str] {
    #[cfg(feature = "community")]
    {
        &[
            "inspect-init",
            "audit-safety",
            "ct-scan",
            "thai-xray",
            "script-xray",
            "lineage-diff",
            "verify-cert",
            "license-inspect",
            "license-verify",
        ]
    }
    #[cfg(feature = "commercial-licensed")]
    {
        &[
            "inspect-init",
            "audit-safety",
            "ct-scan",
            "thai-xray",
            "script-xray",
            "lineage-diff",
            "verify-cert",
            "license-inspect",
            "license-verify",
            "sanitize",
            "keygen",
            "moe-audit",
            "rsi-watch",
            "probe-api",
            "gpu-attest",
        ]
    }
    #[cfg(feature = "enterprise-full")]
    {
        &[
            "inspect-init",
            "audit-safety",
            "ct-scan",
            "thai-xray",
            "script-xray",
            "lineage-diff",
            "verify-cert",
            "license-inspect",
            "license-verify",
            "license-issue",
            "sanitize",
            "keygen",
            "moe-audit",
            "rsi-watch",
            "probe-api",
            "gpu-attest",
        ]
    }
}

/// Enforces edition & offline license entitlements before executing gated subcommands.
#[cfg_attr(any(feature = "enterprise-full", feature = "community"), allow(unused_variables))]
pub fn enforce_command_license(
    cmd: &str,
    required_tier: LicenseTier,
    opts: &GlobalOpts,
) -> Result<(), (WfExitCode, String)> {
    #[cfg(feature = "enterprise-full")]
    {
        Ok(())
    }
    #[cfg(feature = "community")]
    {
        Err((
            WfExitCode::PolicyGateBlocked,
            format!(
                "subcommand '{cmd}' requires '{}' tier (community Apache-2.0 build is Open-Core only)",
                required_tier.as_str()
            ),
        ))
    }
    #[cfg(feature = "commercial-licensed")]
    {
        let license_path = opts
            .license
            .clone()
            .or_else(|| {
                env::var_os("CS_WF_LICENSE")
                    .filter(|v| !v.is_empty())
                    .map(PathBuf::from)
            })
            .ok_or_else(|| {
                (
                    WfExitCode::PolicyGateBlocked,
                    format!(
                        "missing offline enterprise license for '{cmd}' (tier '{}' required; pass --license <FILE> or set CS_WF_LICENSE)",
                        required_tier.as_str()
                    ),
                )
            })?;

        let vk_path = opts
            .license_vk
            .clone()
            .or_else(|| {
                env::var_os("CS_WF_LICENSE_VK")
                    .filter(|v| !v.is_empty())
                    .map(PathBuf::from)
            })
            .ok_or_else(|| {
                (
                    WfExitCode::PolicyGateBlocked,
                    format!(
                        "missing license verifying key for '{cmd}' (pass --license-vk <FILE> or set CS_WF_LICENSE_VK)"
                    ),
                )
            })?;

        let vk = load_verifying_key_config(&vk_path).map_err(|e| (e.exit_code(), e.to_string()))?;
        let env_require_pqc = env::var_os("CS_WF_LICENSE_REQUIRE_PQC")
            .and_then(|v| v.into_string().ok())
            .is_some_and(|s| s == "1" || s.eq_ignore_ascii_case("true"));
        let policy = if required_tier == LicenseTier::SovereignPack
            || opts.require_pqc
            || env_require_pqc
        {
            PqcVerifyPolicy::RequireHybridPqc
        } else {
            PqcVerifyPolicy::LegacyOrHybrid
        };

        verify_license(&license_path, &vk, required_tier, policy)
            .map(|_| ())
            .map_err(|e| (e.exit_code(), e.to_string()))
    }
}

/// Refuses `license-issue` fail-closed outside `enterprise-full` builds.
#[cfg(not(feature = "enterprise-full"))]
pub fn refuse_issuer_subcommand() -> (WfExitCode, String) {
    (
        WfExitCode::PolicyGateBlocked,
        format!(
            "subcommand 'license-issue' is excluded from '{}' builds (CSWRLD issuer build only)",
            compiled_edition_str()
        ),
    )
}
