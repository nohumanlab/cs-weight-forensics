#![forbid(unsafe_code)]
#![deny(clippy::all, clippy::unwrap_used, clippy::expect_used, clippy::panic)]

//! Pure-std metrology scales, file safety caps, and generic credential/OS path
//! redaction helpers for the standalone `CS-WeightForensics` Community edition.

/// Basis-point fixed-point scale (`10_000 = 100.00% = 1.00x`).
pub const BPS_SCALE: u64 = 10_000;

/// SafeTensors binary header length ceiling (`100 MiB`).
pub const MAX_SAFETENSORS_HEADER_BYTES: u64 = 100 * 1024 * 1024;

/// Maximum bounded input path/receipt buffer inspected by `find_forbidden_path_marker`.
pub const MAX_RECEIPT_BYTES: u64 = 1024 * 1024;

/// Forbidden Python pickle and legacy serialized weight extensions.
pub const FORBIDDEN_PICKLE_EXTENSIONS: &[&str] =
    &[".pkl", ".pickle", ".pt", ".pth", ".bin", ".ckpt", ".joblib"];

/// Standard sensitive OS directory prefixes blocked from untrusted path access.
pub const FORBIDDEN_DIR_PREFIXES: &[&str] = &["/etc/shadow", "/etc/ssh", "/root"];

/// Standard generic credential/key path markers blocked from untrusted path access.
pub const FORBIDDEN_PATH_MARKERS: &[&str] = &[
    ".env",
    "authorized_keys",
    "credentials.json",
    "secrets.json",
    "id_ed25519",
    "id_rsa",
];

/// Extended generic key/secret text markers checked alongside `FORBIDDEN_PATH_MARKERS`.
pub const FORBIDDEN_SECRET_TEXT_MARKERS: &[&str] = &[
    ".ssh",
    ".pem",
    "BEGIN OPENSSH PRIVATE KEY",
    "BEGIN RSA PRIVATE KEY",
    "BEGIN PRIVATE KEY",
];

/// Returns `true` if `ext` matches `FORBIDDEN_PICKLE_EXTENSIONS` (ASCII case-insensitive).
#[must_use]
pub fn is_forbidden_pickle_extension(ext: &str) -> bool {
    let normalized = ext.strip_prefix('.').unwrap_or(ext);
    if normalized.is_empty() {
        return false;
    }
    FORBIDDEN_PICKLE_EXTENSIONS.iter().any(|&blocked| {
        let candidate = blocked.strip_prefix('.').unwrap_or(blocked);
        normalized.eq_ignore_ascii_case(candidate)
    })
}

/// Computes `floor(numerator * BPS_SCALE / denominator)` using `u128` arithmetic.
#[must_use]
pub fn ratio_bps_floor(numerator: u64, denominator: u64) -> Option<u64> {
    if denominator == 0 {
        return None;
    }
    let scaled = u128::from(numerator) * u128::from(BPS_SCALE);
    u64::try_from(scaled / u128::from(denominator)).ok()
}

fn starts_with_dir_prefix_ci(bytes: &[u8], start: usize, prefix: &[u8]) -> bool {
    if bytes.len() - start < prefix.len() {
        return false;
    }
    for (idx, &p) in prefix.iter().enumerate() {
        let b = bytes[start + idx];
        let matched = if p == b'/' {
            b == b'/' || b == b'\\'
        } else {
            b.eq_ignore_ascii_case(&p)
        };
        if !matched {
            return false;
        }
    }
    let after = start + prefix.len();
    bytes
        .get(after)
        .is_none_or(|&b| b == b'/' || b == b'\\' || (!b.is_ascii_alphanumeric() && !matches!(b, b'.' | b'_' | b'-')))
}

fn contains_ascii_ci_bounded(seg: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() || seg.len() < needle.len() {
        return false;
    }
    let mut search_from = 0_usize;
    while search_from + needle.len() <= seg.len() {
        if let Some(rel) = seg[search_from..]
            .windows(needle.len())
            .position(|w| w.eq_ignore_ascii_case(needle))
        {
            let pos = search_from + rel;
            let before_ok = pos == 0 || !seg[pos - 1].is_ascii_alphanumeric();
            let after = pos + needle.len();
            let after_ok = seg.get(after).is_none_or(|b| !b.is_ascii_alphanumeric());
            if before_ok && after_ok {
                return true;
            }
            search_from = pos + 1;
        } else {
            break;
        }
    }
    false
}

fn seg_matches_dotted_marker(seg: &[u8], marker: &[u8]) -> bool {
    if seg.len() < marker.len() {
        return false;
    }
    let mut search_from = 0_usize;
    while search_from + marker.len() <= seg.len() {
        let Some(rel) = seg[search_from..]
            .windows(marker.len())
            .position(|w| w.eq_ignore_ascii_case(marker))
        else {
            break;
        };
        let pos = search_from + rel;
        let after = pos + marker.len();
        if seg.get(after).is_none_or(|b| !b.is_ascii_alphanumeric()) {
            return true;
        }
        search_from = pos + 1;
    }
    false
}

fn scan_segment_forbidden_marker(seg: &[u8]) -> Option<&'static str> {
    if seg.is_empty() {
        return None;
    }
    if seg_matches_dotted_marker(seg, b".env") || seg_matches_dotted_marker(seg, b".envrc") {
        return Some(".env");
    }
    if seg_matches_dotted_marker(seg, b".ssh") {
        return Some(".ssh");
    }
    if seg_matches_dotted_marker(seg, b".pem") {
        return Some(".pem");
    }
    for &marker in FORBIDDEN_PATH_MARKERS
        .iter()
        .chain(FORBIDDEN_SECRET_TEXT_MARKERS.iter())
    {
        if matches!(marker, ".env" | ".ssh" | ".pem") || marker.contains(' ') {
            continue;
        }
        if contains_ascii_ci_bounded(seg, marker.as_bytes()) {
            return Some(marker);
        }
    }
    None
}

fn scan_bytes_prefix_or_pem_marker(bytes: &[u8]) -> Option<&'static str> {
    for (idx, &b) in bytes.iter().enumerate() {
        if b == b'/' || b == b'\\' {
            for &prefix in FORBIDDEN_DIR_PREFIXES {
                if starts_with_dir_prefix_ci(bytes, idx, prefix.as_bytes()) {
                    return Some(prefix);
                }
            }
        } else if !b.is_ascii_whitespace()
            && (idx == 0 || !bytes[idx - 1].is_ascii_alphanumeric())
        {
            for &hdr in FORBIDDEN_SECRET_TEXT_MARKERS {
                if !hdr.contains(' ') {
                    continue;
                }
                let hb = hdr.as_bytes();
                let after = idx + hb.len();
                if let Some(&first) = hb.first()
                    && b.eq_ignore_ascii_case(&first)
                    && bytes.len() - idx >= hb.len()
                    && bytes[idx..after].eq_ignore_ascii_case(hb)
                    && bytes.get(after).is_none_or(|c| !c.is_ascii_alphanumeric())
                {
                    return Some(hdr);
                }
            }
        }
    }
    None
}

/// Boundary-aware generic secret/OS path scanner bounded by `MAX_RECEIPT_BYTES`.
#[must_use]
pub fn find_forbidden_path_marker(raw_path: &str) -> Option<&'static str> {
    if raw_path.len() as u64 > MAX_RECEIPT_BYTES {
        return Some("payload_exceeds_max_receipt_bytes");
    }
    if let Some(m) = scan_bytes_prefix_or_pem_marker(raw_path.as_bytes()) {
        return Some(m);
    }
    for seg in raw_path.split(['/', '\\']) {
        if let Some(m) = scan_segment_forbidden_marker(seg.as_bytes()) {
            return Some(m);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boundary_aware_markers_avoid_false_positives() {
        assert_eq!(find_forbidden_path_marker("/tmp/respond.db"), None);
        assert_eq!(find_forbidden_path_marker("/tmp/devtools.db"), None);
        assert_eq!(find_forbidden_path_marker("/var/log/openssh.log"), None);
        assert_eq!(find_forbidden_path_marker("/var/log/ssh_agent.log"), None);
        assert_eq!(find_forbidden_path_marker("pilot.envelope.json"), None);

        assert_eq!(find_forbidden_path_marker("/app/.env"), Some(".env"));
        assert_eq!(find_forbidden_path_marker("/app/credentials.json"), Some("credentials.json"));
        assert_eq!(find_forbidden_path_marker("/etc/shadow"), Some("/etc/shadow"));
        assert!(is_forbidden_pickle_extension(".pt"));
        assert!(!is_forbidden_pickle_extension(".safetensors"));
        assert_eq!(ratio_bps_floor(1, 2), Some(5_000));
        assert_eq!(ratio_bps_floor(1, 0), None);
    }
}
