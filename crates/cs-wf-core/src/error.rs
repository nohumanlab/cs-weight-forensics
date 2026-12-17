//! Canonical `CS-WeightForensics Spec §5.4` exit codes, typed errors, and fail-closed error redaction.

use serde::Serialize;
use thiserror::Error;

use crate::limits::{find_forbidden_path_marker, FORBIDDEN_DIR_PREFIXES, FORBIDDEN_PATH_MARKERS};

/// Exact `CS-WeightForensics Spec §5.4` CLI exit codes (`0..=7`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum WfExitCode {
    Ok = 0,
    InternalIoRuntimeErr = 1,
    CliInvalidArgs = 2,
    ConfigOrONofollowRefused = 3,
    PolicyGateBlocked = 4,
    CertOrMerkleTamper = 5,
    GpuAttestMismatch = 6,
    MalformedSafetensorsInput = 7,
}

impl WfExitCode {
    /// Numeric POSIX exit status (`0..=7`).
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Stable machine-readable error code identifier (`CS-WeightForensics Spec §5.4`).
    #[must_use]
    pub const fn error_code(self) -> &'static str {
        match self {
            Self::Ok => "OK",
            Self::InternalIoRuntimeErr => "INTERNAL_IO_RUNTIME_ERR",
            Self::CliInvalidArgs => "CLI_INVALID_ARGS",
            Self::ConfigOrONofollowRefused => "CONFIG_OR_O_NOFOLLOW_REFUSED",
            Self::PolicyGateBlocked => "POLICY_GATE_BLOCKED",
            Self::CertOrMerkleTamper => "CERT_OR_MERKLE_TAMPER",
            Self::GpuAttestMismatch => "GPU_ATTEST_MISMATCH",
            Self::MalformedSafetensorsInput => "MALFORMED_SAFETENSORS_INPUT",
        }
    }

    /// Stable remediation hint (`CS-WeightForensics Spec §5.4`).
    #[must_use]
    pub const fn remediation(self) -> &'static str {
        match self {
            Self::Ok => "None",
            Self::InternalIoRuntimeErr => "Inspect stderr & clean scratch",
            Self::CliInvalidArgs => "Fix mutually-exclusive CLI flags or UTF-8 args",
            Self::ConfigOrONofollowRefused => "Pass non-symlink paths & valid key",
            Self::PolicyGateBlocked => "Fix pickle/NaN/drift/Philox failure",
            Self::CertOrMerkleTamper => "Re-verify SHA-256 & PQC sig",
            Self::GpuAttestMismatch => "Verify GPU SM & precision before billing",
            Self::MalformedSafetensorsInput => {
                "Check 8-byte header, UTF-8 JSON, padding, or tensor offsets"
            }
        }
    }
}

/// Unified typed error enum across all `cs-wf-*` crates.
#[derive(Debug, Error)]
pub enum WfError {
    #[error("{0}")]
    InvalidArgs(Box<str>),
    #[error("{0}")]
    NoFollowOrPathRefused(Box<str>),
    #[error("{0}")]
    PolicyBlocked(Box<str>),
    #[error("{0}")]
    CertTamper(Box<str>),
    #[error("{0}")]
    GpuMismatch(Box<str>),
    #[error("{0}")]
    MalformedSafeTensors(Box<str>),
    #[error("{0}")]
    IoRuntime(Box<str>),
}

impl WfError {
    /// Maps the typed error to its canonical `CS-WeightForensics Spec §5.4` exit code.
    #[must_use]
    pub const fn exit_code(&self) -> WfExitCode {
        match self {
            Self::InvalidArgs(_) => WfExitCode::CliInvalidArgs,
            Self::NoFollowOrPathRefused(_) => WfExitCode::ConfigOrONofollowRefused,
            Self::PolicyBlocked(_) => WfExitCode::PolicyGateBlocked,
            Self::CertTamper(_) => WfExitCode::CertOrMerkleTamper,
            Self::GpuMismatch(_) => WfExitCode::GpuAttestMismatch,
            Self::MalformedSafeTensors(_) => WfExitCode::MalformedSafetensorsInput,
            Self::IoRuntime(_) => WfExitCode::InternalIoRuntimeErr,
        }
    }

    /// Formats and redacts the error message strictly within `512` bytes.
    #[must_use]
    pub fn redacted_message(&self) -> Box<str> {
        redact_error_text(&self.to_string(), crate::limits::MAX_ERROR_TEXT_BYTES)
    }
}

/// Structured `--json` error envelope matching `CS-WeightForensics Spec §5.4`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CliErrorEnvelope<'a> {
    pub ok: bool,
    pub command: &'a str,
    pub exit_code: u8,
    pub error_code: &'static str,
    pub error: Box<str>,
    pub remediation: &'static str,
}

const REDACTED_TAG: &str = "[REDACTED_FIREWALL_MARKER]";

const SECRET_PREFIXES: &[&str] = &[
    "sk-",
    "hf_",
    "ghp_",
    "gho_",
    "ghu_",
    "github_pat_",
    "xoxb-",
    "xoxp-",
    "akia",
];

fn strip_ansi_and_controls(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = String::with_capacity(raw.len());
    let mut i = 0_usize;
    while i < bytes.len() {
        if bytes[i] == 0x1b {
            i += 1;
            if bytes.get(i) == Some(&b'[') {
                i += 1;
                while i < bytes.len() && !(0x40..=0x7e).contains(&bytes[i]) {
                    i += 1;
                }
                if i < bytes.len() {
                    i += 1;
                }
            } else if bytes.get(i) == Some(&b']') {
                i += 1;
                while i < bytes.len() && bytes[i] != 0x07 {
                    if bytes[i] == 0x1b && bytes.get(i + 1) == Some(&b'\\') {
                        i += 2;
                        break;
                    }
                    i += 1;
                }
                if bytes.get(i) == Some(&0x07) {
                    i += 1;
                }
            }
            continue;
        }
        let rest = &raw[i..];
        if let Some(ch) = rest.chars().next() {
            let ch_len = ch.len_utf8();
            if ch.is_control() {
                if ch == '\n' || ch == '\r' || ch == '\t' {
                    out.push(' ');
                }
            } else {
                out.push(ch);
            }
            i += ch_len;
        } else {
            break;
        }
    }
    out
}

fn scrub_pem_blocks(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(pos) = rest.to_ascii_uppercase().find("-----BEGIN ") {
        out.push_str(&rest[..pos]);
        out.push_str(REDACTED_TAG);
        let after_begin = &rest[pos + 11..];
        let upper_after = after_begin.to_ascii_uppercase();
        if let Some(end_rel) = upper_after.find("-----END ") {
            let tail = &after_begin[end_rel + 9..];
            if let Some(close_dashes) = tail.find("-----") {
                rest = &tail[close_dashes + 5..];
                continue;
            }
        }
        rest = "";
        break;
    }
    out.push_str(rest);
    out
}

fn scrub_token(tok: &str) -> String {
    if tok.is_empty() {
        return String::new();
    }
    let trim_chars: &[char] = &['\'', '"', ',', ';', ')', ']', '}', '(', '[', '{'];
    let lead_trimmed = tok.trim_start_matches(|c: char| trim_chars.contains(&c));
    let lead_len = tok.len() - lead_trimmed.len();
    let core = lead_trimmed.trim_end_matches(|c: char| trim_chars.contains(&c));
    let lead = &tok[..lead_len];
    let trail = &lead_trimmed[core.len()..];

    if core.is_empty() {
        return tok.to_owned();
    }
    let core_lower = core.to_ascii_lowercase();
    if find_forbidden_path_marker(core).is_some()
        || FORBIDDEN_DIR_PREFIXES
            .iter()
            .any(|p| core_lower.starts_with(p))
        || FORBIDDEN_PATH_MARKERS
            .iter()
            .any(|m| core_lower == *m || core_lower.ends_with(&format!("/{m}")))
    {
        return format!("{lead}{REDACTED_TAG}{trail}");
    }
    if SECRET_PREFIXES
        .iter()
        .any(|p| core_lower.starts_with(p) && core.len() > p.len())
    {
        return format!("{lead}{REDACTED_TAG}{trail}");
    }
    if let Some((lhs, rhs)) = core.split_once('=') {
        let rhs_scrubbed = scrub_token(rhs);
        let lhs_lower = lhs.to_ascii_lowercase();
        if lhs_lower.contains("token")
            || lhs_lower.contains("secret")
            || lhs_lower.contains("password")
            || lhs_lower.contains("api_key")
        {
            return format!("{lead}{lhs}={REDACTED_TAG}{trail}");
        }
        return format!("{lead}{lhs}={rhs_scrubbed}{trail}");
    }
    if let Some((lhs, rhs)) = core.split_once(':') {
        let lhs_lower = lhs.to_ascii_lowercase();
        if (lhs_lower == "authorization" || lhs_lower == "bearer") && !rhs.is_empty() {
            return format!("{lead}{lhs}:{REDACTED_TAG}{trail}");
        }
        if rhs.contains('/') || find_forbidden_path_marker(rhs).is_some() {
            return format!("{lead}{lhs}:{}{trail}", scrub_token(rhs));
        }
    }
    tok.to_owned()
}

fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> Box<str> {
    if s.len() <= max_bytes {
        return s.to_owned().into_boxed_str();
    }
    if max_bytes == 0 {
        return Box::from("");
    }
    let suffix = if max_bytes >= 3 { "..." } else { "" };
    let cap = max_bytes - suffix.len();
    let mut end = 0_usize;
    for (idx, ch) in s.char_indices() {
        let next = idx + ch.len_utf8();
        if next <= cap {
            end = next;
        } else {
            break;
        }
    }
    let mut out = String::with_capacity(end + suffix.len());
    out.push_str(&s[..end]);
    out.push_str(suffix);
    out.into_boxed_str()
}

/// Strips control/ANSI bytes, redacts Privacy Firewall markers (`wf-metrology`),
/// PEM headers, and API tokens with `[REDACTED_FIREWALL_MARKER]`, and caps to `max_bytes`.
#[must_use]
pub fn redact_error_text(msg: &str, max_bytes: usize) -> Box<str> {
    let cleaned = strip_ansi_and_controls(msg);
    let no_pem = scrub_pem_blocks(&cleaned);
    let mut parts: Vec<String> = Vec::new();
    let mut redact_next_auth = false;
    for raw_tok in no_pem.split_whitespace() {
        if redact_next_auth {
            parts.push(REDACTED_TAG.to_owned());
            redact_next_auth = false;
            continue;
        }
        let lower = raw_tok.to_ascii_lowercase();
        if lower == "bearer" || lower == "authorization:" {
            parts.push(raw_tok.to_owned());
            redact_next_auth = true;
            continue;
        }
        parts.push(scrub_token(raw_tok));
    }
    let joined = parts.join(" ");
    truncate_utf8_bytes(&joined, max_bytes)
}
