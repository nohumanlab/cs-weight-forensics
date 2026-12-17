//! Offline air-gapped keypair generation (`0600` private / `.pub` verifying bundle)
//! and fail-closed key loading (`O_NOFOLLOW`, zero secret stdout/Debug leaks).

use std::fmt;
use std::path::{Path, PathBuf};

#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;

use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
use ed25519_dalek::{SigningKey as Ed25519SigningKey, VerifyingKey as Ed25519VerifyingKey};
use serde::{Deserialize, Serialize};
use zeroize::{Zeroize, Zeroizing};

use wf_pqc::provenance::{
    decode_ed25519_verifying_key_b64, ed25519_pubkey_fingerprint_16, MlDsa65Seed,
    MlDsa65VerifyingKey, ED25519_PUBKEY_LEN, ML_DSA_65_SEED_LEN,
};
use cs_wf_core::cert_schema::CertSignatureScheme;
use cs_wf_core::error::WfError;
use cs_wf_core::fs_safe::{
    open_regular_nofollow, read_config_bytes_nofollow, read_exact_at_bounded,
    reject_symlink_ancestors, validate_path_privacy, write_bytes_atomic_nofollow,
};
use cs_wf_core::shard_set::paths_refer_to_same_target;

const SIGNING_KEY_SCHEMA_V1: &str = "cswrld.wf_signing_key.v1";
const VERIFYING_KEY_SCHEMA_V1: &str = "cswrld.wf_verifying_key.v1";
const MAX_KEY_FILE_BYTES: u64 = 64 * 1024;

/// In-memory zeroizing signing key material (classical `Ed25519` or Hybrid `Ed25519 + ML-DSA-65`).
#[derive(Clone)]
pub enum SigningKeyMaterial {
    Ed25519 {
        ed25519_seed: Zeroizing<[u8; ED25519_PUBKEY_LEN]>,
    },
    Hybrid {
        ed25519_seed: Zeroizing<[u8; ED25519_PUBKEY_LEN]>,
        ml_dsa_65_seed: MlDsa65Seed,
    },
}

impl fmt::Debug for SigningKeyMaterial {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SigningKeyMaterial")
            .field("scheme", &self.scheme())
            .field("secret", &"[REDACTED]")
            .finish()
    }
}

impl SigningKeyMaterial {
    /// Generates a fresh cryptographic signing keypair from OS CSPRNG (`getrandom`).
    pub fn generate(scheme: CertSignatureScheme) -> Result<Self, WfError> {
        let mut ed_seed = Zeroizing::new([0_u8; ED25519_PUBKEY_LEN]);
        getrandom::getrandom(ed_seed.as_mut()).map_err(|e| {
            WfError::IoRuntime(format!("OS CSPRNG error generating Ed25519 seed: {e}").into_boxed_str())
        })?;
        match scheme {
            CertSignatureScheme::Ed25519 => Ok(Self::Ed25519 {
                ed25519_seed: ed_seed,
            }),
            CertSignatureScheme::HybridEd25519MlDsa65 => {
                let pq_seed = MlDsa65Seed::generate().map_err(|e| {
                    WfError::IoRuntime(
                        format!("OS CSPRNG error generating ML-DSA-65 seed: {e}").into_boxed_str(),
                    )
                })?;
                Ok(Self::Hybrid {
                    ed25519_seed: ed_seed,
                    ml_dsa_65_seed: pq_seed,
                })
            }
        }
    }

    /// Signature scheme bound to this key material.
    #[must_use]
    pub const fn scheme(&self) -> CertSignatureScheme {
        match self {
            Self::Ed25519 { .. } => CertSignatureScheme::Ed25519,
            Self::Hybrid { .. } => CertSignatureScheme::HybridEd25519MlDsa65,
        }
    }

    /// Derives the corresponding public [`VerifyingKeyBundle`].
    #[must_use]
    pub fn verifying_bundle(&self) -> VerifyingKeyBundle {
        match self {
            Self::Ed25519 { ed25519_seed } => {
                let sk = Ed25519SigningKey::from_bytes(ed25519_seed);
                VerifyingKeyBundle {
                    scheme: CertSignatureScheme::Ed25519,
                    ed25519_vk: sk.verifying_key(),
                    ml_dsa_65_vk: None,
                }
            }
            Self::Hybrid {
                ed25519_seed,
                ml_dsa_65_seed,
            } => {
                let sk = Ed25519SigningKey::from_bytes(ed25519_seed);
                VerifyingKeyBundle {
                    scheme: CertSignatureScheme::HybridEd25519MlDsa65,
                    ed25519_vk: sk.verifying_key(),
                    ml_dsa_65_vk: Some(ml_dsa_65_seed.verifying_key()),
                }
            }
        }
    }

    /// Borrows the Ed25519 signing key constructed ephemerally from the zeroized seed.
    #[must_use]
    pub fn ed25519_signing_key(&self) -> Ed25519SigningKey {
        match self {
            Self::Ed25519 { ed25519_seed } | Self::Hybrid { ed25519_seed, .. } => {
                Ed25519SigningKey::from_bytes(ed25519_seed)
            }
        }
    }

    /// Borrows the `ML-DSA-65` seed if this is a Hybrid key.
    #[must_use]
    pub const fn ml_dsa_65_seed(&self) -> Option<&MlDsa65Seed> {
        match self {
            Self::Ed25519 { .. } => None,
            Self::Hybrid { ml_dsa_65_seed, .. } => Some(ml_dsa_65_seed),
        }
    }
}

/// Public verifying key bundle used for offline verification (`verify-cert --vk`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifyingKeyBundle {
    pub scheme: CertSignatureScheme,
    pub ed25519_vk: Ed25519VerifyingKey,
    pub ml_dsa_65_vk: Option<MlDsa65VerifyingKey>,
}

/// Public metadata returned after `keygen` (contains zero private key bytes).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct GeneratedKeyInfo {
    pub private_key_path: PathBuf,
    pub verifying_key_path: PathBuf,
    pub scheme: CertSignatureScheme,
    pub ed25519_fp_16: Box<str>,
    pub ml_dsa_65_fp_16: Option<Box<str>>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SigningKeyFileV1 {
    schema: String,
    scheme: CertSignatureScheme,
    ed25519_seed_b64: String,
    ml_dsa_65_seed_b64: Option<String>,
}

impl Drop for SigningKeyFileV1 {
    fn drop(&mut self) {
        self.ed25519_seed_b64.zeroize();
        if let Some(s) = &mut self.ml_dsa_65_seed_b64 {
            s.zeroize();
        }
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct VerifyingKeyFileV1 {
    schema: String,
    scheme: CertSignatureScheme,
    ed25519_vk_b64: Box<str>,
    ed25519_fp_16: Box<str>,
    ml_dsa_65_vk_b64: Option<Box<str>>,
    ml_dsa_65_fp_16: Option<Box<str>>,
}

/// Default verifying-key sidecar path derived from a private key path (`<key>.pub`).
#[must_use]
pub fn default_verifying_key_path(priv_path: &Path) -> PathBuf {
    let mut os = priv_path.as_os_str().to_os_string();
    os.push(".pub");
    PathBuf::from(os)
}

/// Generates an offline signing keypair and writes:
/// - Private signing key file with strict `0o600` permissions (`O_NOFOLLOW | O_NONBLOCK`)
/// - Public verifying key bundle (`<out>.pub` or `pub_out_opt`) with `0o644` permissions
///
/// Never echoes secret key bytes to stdout or stderr.
pub fn generate_and_save_keypair(
    priv_out: &Path,
    pub_out_opt: Option<&Path>,
    scheme: CertSignatureScheme,
) -> Result<GeneratedKeyInfo, WfError> {
    validate_path_privacy(priv_out)?;
    reject_symlink_ancestors(priv_out)?;
    let pub_out = pub_out_opt
        .map(Path::to_path_buf)
        .unwrap_or_else(|| default_verifying_key_path(priv_out));
    validate_path_privacy(&pub_out)?;
    reject_symlink_ancestors(&pub_out)?;
    if paths_refer_to_same_target(priv_out, &pub_out)? {
        return Err(WfError::InvalidArgs(
            "private signing key --out and verifying key --vk-out must be distinct paths".into(),
        ));
    }

    let key = SigningKeyMaterial::generate(scheme)?;
    let vk_bundle = key.verifying_bundle();
    let ed_fp = ed25519_pubkey_fingerprint_16(&vk_bundle.ed25519_vk);
    let (pq_b64_pub, pq_fp) = match &vk_bundle.ml_dsa_65_vk {
        Some(vk) => (Some(vk.to_b64().into_boxed_str()), Some(vk.fingerprint_16())),
        None => (None, None),
    };

    let (ed_seed_b64, pq_seed_b64) = match &key {
        SigningKeyMaterial::Ed25519 { ed25519_seed } => {
            (B64.encode(ed25519_seed.as_slice()), None)
        }
        SigningKeyMaterial::Hybrid {
            ed25519_seed,
            ml_dsa_65_seed,
        } => (
            B64.encode(ed25519_seed.as_slice()),
            Some(B64.encode(ml_dsa_65_seed.as_bytes())),
        ),
    };

    let priv_file = SigningKeyFileV1 {
        schema: SIGNING_KEY_SCHEMA_V1.to_owned(),
        scheme,
        ed25519_seed_b64: ed_seed_b64,
        ml_dsa_65_seed_b64: pq_seed_b64,
    };
    let priv_json = Zeroizing::new(
        serde_json::to_vec_pretty(&priv_file).map_err(|e| {
            WfError::IoRuntime(format!("failed serializing signing key: {e}").into_boxed_str())
        })?,
    );
    drop(priv_file);

    let pub_file = VerifyingKeyFileV1 {
        schema: VERIFYING_KEY_SCHEMA_V1.to_owned(),
        scheme,
        ed25519_vk_b64: B64.encode(vk_bundle.ed25519_vk.as_bytes()).into_boxed_str(),
        ed25519_fp_16: ed_fp.clone(),
        ml_dsa_65_vk_b64: pq_b64_pub,
        ml_dsa_65_fp_16: pq_fp.clone(),
    };
    let pub_json = serde_json::to_vec_pretty(&pub_file).map_err(|e| {
        WfError::IoRuntime(format!("failed serializing verifying key: {e}").into_boxed_str())
    })?;

    write_bytes_atomic_nofollow(priv_out, priv_json.as_slice(), 0o600)?;
    write_bytes_atomic_nofollow(&pub_out, &pub_json, 0o644)?;

    Ok(GeneratedKeyInfo {
        private_key_path: priv_out.to_path_buf(),
        verifying_key_path: pub_out,
        scheme,
        ed25519_fp_16: ed_fp,
        ml_dsa_65_fp_16: pq_fp,
    })
}

/// Loads a private signing key file (`O_NOFOLLOW`, enforces `0600` non-group/world permissions on Unix).
pub fn load_signing_key(path: &Path) -> Result<SigningKeyMaterial, WfError> {
    let (file, file_len) = open_regular_nofollow(path)?;
    if file_len == 0 || file_len > MAX_KEY_FILE_BYTES {
        return Err(WfError::NoFollowOrPathRefused(
            format!("signing key file size out of bounds ({file_len} bytes)").into_boxed_str(),
        ));
    }
    #[cfg(unix)]
    {
        let mode = file
            .metadata()
            .map_err(|e| WfError::IoRuntime(format!("stat signing key failed: {e}").into_boxed_str()))?
            .permissions()
            .mode();
        if (mode & 0o077) != 0 {
            return Err(WfError::NoFollowOrPathRefused(
                format!(
                    "signing key '{}' has permissive mode {:04o}; require 0600",
                    path.display(),
                    mode & 0o777
                )
                .into_boxed_str(),
            ));
        }
    }

    let cap = usize::try_from(file_len).map_err(|_| {
        WfError::IoRuntime("signing key size overflows usize".into())
    })?;
    let mut raw = Zeroizing::new(vec![0_u8; cap]);
    read_exact_at_bounded(&file, 0, raw.as_mut())?;
    let parsed: SigningKeyFileV1 = serde_json::from_slice(raw.as_slice()).map_err(|e| {
        WfError::NoFollowOrPathRefused(format!("malformed signing key JSON: {e}").into_boxed_str())
    })?;
    if parsed.schema != SIGNING_KEY_SCHEMA_V1 {
        return Err(WfError::NoFollowOrPathRefused(
            format!("unsupported signing key schema '{}'", parsed.schema).into_boxed_str(),
        ));
    }

    let ed_raw = Zeroizing::new(
        B64.decode(parsed.ed25519_seed_b64.trim()).map_err(|e| {
            WfError::NoFollowOrPathRefused(
                format!("invalid base64 ed25519 seed: {e}").into_boxed_str(),
            )
        })?,
    );
    let ed_arr: [u8; ED25519_PUBKEY_LEN] = ed_raw.as_slice().try_into().map_err(|_| {
        WfError::NoFollowOrPathRefused(
            format!("ed25519 seed must be {ED25519_PUBKEY_LEN} bytes").into_boxed_str(),
        )
    })?;
    let ed25519_seed = Zeroizing::new(ed_arr);

    match (parsed.scheme, &parsed.ml_dsa_65_seed_b64) {
        (CertSignatureScheme::Ed25519, None) => Ok(SigningKeyMaterial::Ed25519 { ed25519_seed }),
        (CertSignatureScheme::HybridEd25519MlDsa65, Some(pq_b64)) => {
            let pq_raw = Zeroizing::new(
                B64.decode(pq_b64.trim()).map_err(|e| {
                    WfError::NoFollowOrPathRefused(
                        format!("invalid base64 ML-DSA-65 seed: {e}").into_boxed_str(),
                    )
                })?,
            );
            if pq_raw.len() != ML_DSA_65_SEED_LEN {
                return Err(WfError::NoFollowOrPathRefused(
                    format!("ML-DSA-65 seed must be {ML_DSA_65_SEED_LEN} bytes").into_boxed_str(),
                ));
            }
            let ml_dsa_65_seed = MlDsa65Seed::from_slice(pq_raw.as_slice()).map_err(|e| {
                WfError::NoFollowOrPathRefused(
                    format!("invalid ML-DSA-65 seed: {e}").into_boxed_str(),
                )
            })?;
            Ok(SigningKeyMaterial::Hybrid {
                ed25519_seed,
                ml_dsa_65_seed,
            })
        }
        _ => Err(WfError::NoFollowOrPathRefused(
            "signing key scheme does not match ML-DSA-65 seed presence".into(),
        )),
    }
}

/// Parses a JSON-encoded [`VerifyingKeyBundle`] from raw bytes fail-closed.
pub fn parse_verifying_key_bytes(raw: &[u8]) -> Result<VerifyingKeyBundle, WfError> {
    let parsed: VerifyingKeyFileV1 = serde_json::from_slice(raw).map_err(|e| {
        WfError::CertTamper(format!("malformed verifying key JSON: {e}").into_boxed_str())
    })?;
    if parsed.schema != VERIFYING_KEY_SCHEMA_V1 {
        return Err(WfError::CertTamper(
            format!("unsupported verifying key schema '{}'", parsed.schema).into_boxed_str(),
        ));
    }
    let ed25519_vk = decode_ed25519_verifying_key_b64(&parsed.ed25519_vk_b64)
        .map_err(|e| WfError::CertTamper(format!("invalid Ed25519 public key: {e}").into_boxed_str()))?;
    let actual_ed_fp = ed25519_pubkey_fingerprint_16(&ed25519_vk);
    if actual_ed_fp.as_ref() != parsed.ed25519_fp_16.as_ref() {
        return Err(WfError::CertTamper(
            "Ed25519 verifying key fingerprint mismatch".into(),
        ));
    }

    let ml_dsa_65_vk = match (parsed.scheme, &parsed.ml_dsa_65_vk_b64, &parsed.ml_dsa_65_fp_16) {
        (CertSignatureScheme::Ed25519, None, None) => None,
        (CertSignatureScheme::HybridEd25519MlDsa65, Some(pk_b64), Some(fp)) => {
            let pq_vk = MlDsa65VerifyingKey::from_b64(pk_b64).map_err(|e| {
                WfError::CertTamper(format!("invalid ML-DSA-65 public key: {e}").into_boxed_str())
            })?;
            if pq_vk.fingerprint_16().as_ref() != fp.as_ref() {
                return Err(WfError::CertTamper(
                    "ML-DSA-65 verifying key fingerprint mismatch".into(),
                ));
            }
            Some(pq_vk)
        }
        _ => {
            return Err(WfError::CertTamper(
                "verifying key bundle scheme/PQC fields inconsistent".into(),
            ));
        }
    };

    Ok(VerifyingKeyBundle {
        scheme: parsed.scheme,
        ed25519_vk,
        ml_dsa_65_vk,
    })
}

/// Loads a public verifying key bundle (`VerifyingKeyFileV1`, rejecting private keys & symlinks).
pub fn load_verifying_key(path: &Path) -> Result<VerifyingKeyBundle, WfError> {
    let (file, file_len) = open_regular_nofollow(path)?;
    if file_len == 0 || file_len > MAX_KEY_FILE_BYTES {
        return Err(WfError::NoFollowOrPathRefused(
            format!("verifying key file size out of bounds ({file_len} bytes)").into_boxed_str(),
        ));
    }
    let cap = usize::try_from(file_len).map_err(|_| {
        WfError::IoRuntime("verifying key size overflows usize".into())
    })?;
    let mut raw = vec![0_u8; cap];
    read_exact_at_bounded(&file, 0, &mut raw)?;
    parse_verifying_key_bytes(&raw)
}

/// Loads a public verifying key bundle using strict config semantics (`ExitCode 3` on missing,
/// symlink, empty, or oversized key paths).
pub fn load_verifying_key_config(path: &Path) -> Result<VerifyingKeyBundle, WfError> {
    let raw = read_config_bytes_nofollow(path, MAX_KEY_FILE_BYTES as usize)?;
    if raw.is_empty() {
        return Err(WfError::NoFollowOrPathRefused(
            format!("verifying key file '{}' is empty", path.display()).into_boxed_str(),
        ));
    }
    parse_verifying_key_bytes(&raw)
}
