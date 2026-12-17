use std::fmt::{self, Write as _};

use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
use ed25519_dalek::{Signature as Ed25519Signature, VerifyingKey as Ed25519VerifyingKey};
use ml_dsa::signature::rand_core::{TryCryptoRng, TryRng};
use ml_dsa::{
    EncodedSignature, EncodedVerifyingKey, Keypair as _, MlDsa65, Seed, Signature as MlDsaSignature,
    SigningKey as MlDsaSigningKey, VerifyingKey as MlDsaVerifyingKey,
};
use sha2::{Digest, Sha256};
use zeroize::Zeroizing;

use crate::error::PqcProtoError;

/// FIPS 204 context string (`ctx`, 30 bytes <= 255) for Hybrid ML-DSA-65 release manifest binding.
pub const MANIFEST_PQC_CTX_V1: &[u8] = b"CSWRLD-PROMOTE-MANIFEST-PQC-V1";
/// Canonical wire identifier for NIST FIPS 204 ML-DSA-65.
pub const PQC_SCHEME_ML_DSA_65: &str = "ml-dsa-65-fips204";

pub const ED25519_PUBKEY_LEN: usize = 32;
pub const ED25519_SIG_LEN: usize = 64;
pub const ML_DSA_65_SEED_LEN: usize = 32;
pub const ML_DSA_65_PUBKEY_LEN: usize = 1952;
pub const ML_DSA_65_SIG_LEN: usize = 3309;
pub const COMPOSITE_MSG_LEN: usize = 128;

/// Verification policy governing classical vs Hybrid PQC proofs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PqcVerifyPolicy {
    LegacyOrHybrid,
    RequireHybridPqc,
}

/// Cryptographic proof tier verified for a certificate, license, or manifest.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerifiedSignatureKind {
    Ed25519Only,
    HybridEd25519MlDsa65,
}

#[derive(Debug, thiserror::Error)]
#[error("OS CSPRNG error: {0}")]
struct OsRngErr(getrandom::Error);

struct OsCsprng;

impl TryRng for OsCsprng {
    type Error = OsRngErr;

    fn try_next_u32(&mut self) -> Result<u32, Self::Error> {
        let mut buf = [0u8; 4];
        self.try_fill_bytes(&mut buf)?;
        Ok(u32::from_le_bytes(buf))
    }

    fn try_next_u64(&mut self) -> Result<u64, Self::Error> {
        let mut buf = [0u8; 8];
        self.try_fill_bytes(&mut buf)?;
        Ok(u64::from_le_bytes(buf))
    }

    fn try_fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), Self::Error> {
        getrandom::getrandom(dest).map_err(OsRngErr)
    }
}

impl TryCryptoRng for OsCsprng {}

/// Zeroizing 32-byte NIST FIPS 204 `ML-DSA-65` master seed.
#[derive(Clone)]
pub struct MlDsa65Seed(Zeroizing<[u8; ML_DSA_65_SEED_LEN]>);

impl fmt::Debug for MlDsa65Seed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MlDsa65Seed")
            .field("seed", &"[REDACTED]")
            .finish()
    }
}

impl MlDsa65Seed {
    /// Generates a fresh 32-byte `ML-DSA-65` seed from OS CSPRNG.
    pub fn generate() -> Result<Self, PqcProtoError> {
        let mut seed = Zeroizing::new([0u8; ML_DSA_65_SEED_LEN]);
        getrandom::getrandom(seed.as_mut()).map_err(|e| PqcProtoError::RngFailed(e.to_string()))?;
        Ok(Self(seed))
    }

    /// Constructs from a 32-byte seed array inside a zeroizing wrapper.
    #[must_use]
    pub fn from_bytes(seed: &[u8; ML_DSA_65_SEED_LEN]) -> Self {
        Self(Zeroizing::new(*seed))
    }

    /// Constructs from a byte slice after validating exact 32-byte length.
    pub fn from_slice(raw: &[u8]) -> Result<Self, PqcProtoError> {
        let arr: [u8; ML_DSA_65_SEED_LEN] = raw.try_into().map_err(|_| PqcProtoError::InvalidLength {
            kind: "ML-DSA-65 seed",
            expected: ML_DSA_65_SEED_LEN,
            actual: raw.len(),
        })?;
        Ok(Self::from_bytes(&arr))
    }

    /// Borrows the raw 32-byte seed.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8; ML_DSA_65_SEED_LEN] {
        &self.0
    }

    /// Derives the 1,952-byte FIPS 204 `ML-DSA-65` verifying key.
    #[must_use]
    pub fn verifying_key(&self) -> MlDsa65VerifyingKey {
        let seed_arr: Seed = (*self.0).into();
        let sk = MlDsaSigningKey::<MlDsa65>::from_seed(&seed_arr);
        let vk = sk.verifying_key().clone();
        MlDsa65VerifyingKey::from_inner(vk)
    }

    /// Signs `msg` with FIPS 204 hedged (randomized) mode.
    pub fn sign_hedged(
        &self,
        msg: &[u8],
        ctx: &[u8],
    ) -> Result<Box<[u8; ML_DSA_65_SIG_LEN]>, PqcProtoError> {
        if ctx.len() > 255 {
            return Err(PqcProtoError::MlDsaSigningFailed("FIPS 204 context exceeds 255 bytes"));
        }
        let seed_arr: Seed = (*self.0).into();
        let sk = MlDsaSigningKey::<MlDsa65>::from_seed(&seed_arr);
        let mut rng = OsCsprng;
        let sig = sk
            .expanded_key()
            .sign_randomized(msg, ctx, &mut rng)
            .map_err(|_| PqcProtoError::MlDsaSigningFailed("sign_randomized rejected"))?;
        Ok(encode_ml_dsa_sig(&sig))
    }
}

fn encode_ml_dsa_sig(sig: &MlDsaSignature<MlDsa65>) -> Box<[u8; ML_DSA_65_SIG_LEN]> {
    let encoded: EncodedSignature<MlDsa65> = sig.encode();
    let mut out = Box::new([0u8; ML_DSA_65_SIG_LEN]);
    out.copy_from_slice(encoded.as_slice());
    out
}

/// Canonical 1,952-byte FIPS 204 `ML-DSA-65` Verifying (Public) Key.
#[derive(Clone)]
pub struct MlDsa65VerifyingKey {
    inner: MlDsaVerifyingKey<MlDsa65>,
    encoded: Box<[u8; ML_DSA_65_PUBKEY_LEN]>,
}

impl PartialEq for MlDsa65VerifyingKey {
    fn eq(&self, other: &Self) -> bool {
        self.encoded == other.encoded
    }
}

impl Eq for MlDsa65VerifyingKey {}

impl fmt::Debug for MlDsa65VerifyingKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MlDsa65VerifyingKey")
            .field("fp", &self.fingerprint_16())
            .finish()
    }
}

impl MlDsa65VerifyingKey {
    fn from_inner(inner: MlDsaVerifyingKey<MlDsa65>) -> Self {
        let enc: EncodedVerifyingKey<MlDsa65> = inner.encode();
        let mut boxed = Box::new([0u8; ML_DSA_65_PUBKEY_LEN]);
        boxed.copy_from_slice(enc.as_slice());
        Self { inner, encoded: boxed }
    }

    /// Decodes a canonical 1,952-byte FIPS 204 `ML-DSA-65` verifying key.
    pub fn from_bytes(raw: &[u8]) -> Result<Self, PqcProtoError> {
        let arr: [u8; ML_DSA_65_PUBKEY_LEN] =
            raw.try_into().map_err(|_| PqcProtoError::InvalidLength {
                kind: "ML-DSA-65 public key",
                expected: ML_DSA_65_PUBKEY_LEN,
                actual: raw.len(),
            })?;
        let enc: EncodedVerifyingKey<MlDsa65> = arr.into();
        let inner = MlDsaVerifyingKey::<MlDsa65>::decode(&enc);
        if inner.encode().as_slice() != raw {
            return Err(PqcProtoError::InvalidMlDsaKey);
        }
        Ok(Self { inner, encoded: Box::new(arr) })
    }

    /// Decodes a Base64-encoded 1,952-byte `ML-DSA-65` verifying key.
    pub fn from_b64(raw_b64: &str) -> Result<Self, PqcProtoError> {
        let decoded = B64
            .decode(raw_b64.trim())
            .map_err(|e| PqcProtoError::InvalidBase64 {
                field: "ML-DSA-65 public key",
                detail: e.to_string(),
            })?;
        Self::from_bytes(&decoded)
    }

    /// Encodes the 1,952-byte public key as standard Base64.
    #[must_use]
    pub fn to_b64(&self) -> String {
        B64.encode(self.encoded.as_slice())
    }

    /// Returns the 16-character lowercase hex fingerprint (`SHA-256(pk_1952B)[0..8]`).
    #[must_use]
    pub fn fingerprint_16(&self) -> Box<str> {
        sha256_hex_prefix_16(self.encoded.as_slice())
    }

    /// Verifies a raw 3,309-byte FIPS 204 `ML-DSA-65` signature over `msg` with context `ctx`.
    pub fn verify_with_context(
        &self,
        msg: &[u8],
        ctx: &[u8],
        sig_bytes: &[u8],
    ) -> Result<(), PqcProtoError> {
        if ctx.len() > 255 {
            return Err(PqcProtoError::MlDsaSignatureInvalid);
        }
        let arr: [u8; ML_DSA_65_SIG_LEN] =
            sig_bytes.try_into().map_err(|_| PqcProtoError::InvalidLength {
                kind: "ML-DSA-65 signature",
                expected: ML_DSA_65_SIG_LEN,
                actual: sig_bytes.len(),
            })?;
        let enc: EncodedSignature<MlDsa65> = arr.into();
        let sig = MlDsaSignature::<MlDsa65>::decode(&enc)
            .ok_or(PqcProtoError::MlDsaSignatureInvalid)?;
        if !self.inner.verify_with_context(msg, ctx, &sig) {
            return Err(PqcProtoError::MlDsaSignatureInvalid);
        }
        Ok(())
    }
}

/// Computes the 16-character lowercase hex SHA-256 fingerprint of any byte slice (`digest[0..8]`).
#[must_use]
pub fn sha256_hex_prefix_16(bytes: &[u8]) -> Box<str> {
    let digest = Sha256::digest(bytes);
    let mut hex = String::with_capacity(16);
    for b in digest.iter().take(8) {
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex.into_boxed_str()
}

/// Computes the 16-character lowercase hex fingerprint of an Ed25519 verifying key.
#[must_use]
pub fn ed25519_pubkey_fingerprint_16(vk: &Ed25519VerifyingKey) -> Box<str> {
    sha256_hex_prefix_16(vk.as_bytes())
}

/// Decodes a Base64-encoded 32-byte Ed25519 verifying key.
pub fn decode_ed25519_verifying_key_b64(raw_b64: &str) -> Result<Ed25519VerifyingKey, PqcProtoError> {
    let decoded = B64
        .decode(raw_b64.trim())
        .map_err(|e| PqcProtoError::InvalidBase64 {
            field: "Ed25519 public key",
            detail: e.to_string(),
        })?;
    let key_bytes: [u8; ED25519_PUBKEY_LEN] =
        decoded.try_into().map_err(|v: Vec<u8>| PqcProtoError::InvalidLength {
            kind: "Ed25519 public key",
            expected: ED25519_PUBKEY_LEN,
            actual: v.len(),
        })?;
    Ed25519VerifyingKey::from_bytes(&key_bytes)
        .map_err(|e| PqcProtoError::InvalidEd25519Key(e.to_string()))
}

/// Builds the non-separable 128-byte composite message bound by `ML-DSA-65`:
/// `SHA-256(canonical) (32 B) || ed25519_vk (32 B) || ed25519_sig (64 B)`.
#[must_use]
pub fn build_pqc_composite_message(
    canonical_v4: &[u8],
    ed_vk: &Ed25519VerifyingKey,
    ed_sig_bytes: &[u8; ED25519_SIG_LEN],
) -> [u8; COMPOSITE_MSG_LEN] {
    let v4_hash = Sha256::digest(canonical_v4);
    let mut msg = [0u8; COMPOSITE_MSG_LEN];
    msg[0..32].copy_from_slice(v4_hash.as_slice());
    msg[32..64].copy_from_slice(ed_vk.as_bytes());
    msg[64..128].copy_from_slice(ed_sig_bytes);
    msg
}

/// Standalone verifier for classical Ed25519 + optional non-separable `ML-DSA-65` fields.
#[allow(clippy::too_many_arguments)]
pub fn verify_hybrid_signature_fields(
    canonical_v4: &[u8],
    ed_sig_b64: &str,
    pqc_scheme: Option<&str>,
    pqc_pubkey_fp: Option<&str>,
    pqc_sig_b64: Option<&str>,
    ed_vk: &Ed25519VerifyingKey,
    pqc_vk: Option<&MlDsa65VerifyingKey>,
    policy: PqcVerifyPolicy,
) -> Result<VerifiedSignatureKind, PqcProtoError> {
    let raw_ed_sig = B64
        .decode(ed_sig_b64.trim())
        .map_err(|e| PqcProtoError::InvalidBase64 {
            field: "Ed25519 signature",
            detail: e.to_string(),
        })?;
    let ed_sig_bytes: [u8; ED25519_SIG_LEN] =
        raw_ed_sig
            .try_into()
            .map_err(|v: Vec<u8>| PqcProtoError::InvalidLength {
                kind: "Ed25519 signature",
                expected: ED25519_SIG_LEN,
                actual: v.len(),
            })?;
    let ed_sig = Ed25519Signature::from_bytes(&ed_sig_bytes);
    ed_vk
        .verify_strict(canonical_v4, &ed_sig)
        .map_err(|_| PqcProtoError::Ed25519SignatureInvalid)?;

    match (pqc_scheme, pqc_pubkey_fp, pqc_sig_b64) {
        (None, None, None) => match policy {
            PqcVerifyPolicy::LegacyOrHybrid => Ok(VerifiedSignatureKind::Ed25519Only),
            PqcVerifyPolicy::RequireHybridPqc => Err(PqcProtoError::PqcRequiredButMissing),
        },
        (Some(scheme), Some(fp), Some(sig_b64)) => {
            if scheme != PQC_SCHEME_ML_DSA_65 {
                return Err(PqcProtoError::UnsupportedPqcScheme(scheme.to_string()));
            }
            let trusted_pqc_vk = pqc_vk.ok_or(PqcProtoError::PqcPubkeyNotConfigured)?;
            let expected_fp = trusted_pqc_vk.fingerprint_16();
            if fp != expected_fp.as_ref() {
                return Err(PqcProtoError::PqcPubkeyFingerprintMismatch {
                    expected: expected_fp.into_string(),
                    actual: fp.to_string(),
                });
            }
            let raw_pqc_sig =
                B64.decode(sig_b64.trim())
                    .map_err(|e| PqcProtoError::InvalidBase64 {
                        field: "ML-DSA-65 signature",
                        detail: e.to_string(),
                    })?;
            let composite = build_pqc_composite_message(canonical_v4, ed_vk, &ed_sig_bytes);
            trusted_pqc_vk.verify_with_context(&composite, MANIFEST_PQC_CTX_V1, &raw_pqc_sig)?;
            Ok(VerifiedSignatureKind::HybridEd25519MlDsa65)
        }
        _ => Err(PqcProtoError::IncompletePqcMetadata),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ed25519_dalek::{Signer as _, SigningKey as Ed25519SigningKey};

    #[test]
    fn hybrid_sign_and_verify_roundtrip_rejects_tamper() -> Result<(), PqcProtoError> {
        let ed_sk = Ed25519SigningKey::from_bytes(&[7_u8; ED25519_PUBKEY_LEN]);
        let ed_vk = ed_sk.verifying_key();
        let pq_seed = MlDsa65Seed::from_bytes(&[9_u8; ML_DSA_65_SEED_LEN]);
        let pq_vk = pq_seed.verifying_key();
        let decoded_pq_vk = MlDsa65VerifyingKey::from_b64(&pq_vk.to_b64())?;
        assert_eq!(pq_vk, decoded_pq_vk);

        let payload = b"community-hybrid-provenance-check";
        let ed_sig = ed_sk.sign(payload);
        let composite = build_pqc_composite_message(payload, &ed_vk, &ed_sig.to_bytes());
        let pq_sig = pq_seed.sign_hedged(&composite, MANIFEST_PQC_CTX_V1)?;
        let ed_sig_b64 = B64.encode(ed_sig.to_bytes());
        let pq_sig_b64 = B64.encode(pq_sig.as_slice());
        let fp = pq_vk.fingerprint_16();

        let kind = verify_hybrid_signature_fields(
            payload,
            &ed_sig_b64,
            Some(PQC_SCHEME_ML_DSA_65),
            Some(fp.as_ref()),
            Some(&pq_sig_b64),
            &ed_vk,
            Some(&decoded_pq_vk),
            PqcVerifyPolicy::RequireHybridPqc,
        )?;
        assert_eq!(kind, VerifiedSignatureKind::HybridEd25519MlDsa65);

        let err = verify_hybrid_signature_fields(
            b"tampered-payload",
            &ed_sig_b64,
            Some(PQC_SCHEME_ML_DSA_65),
            Some(fp.as_ref()),
            Some(&pq_sig_b64),
            &ed_vk,
            Some(&decoded_pq_vk),
            PqcVerifyPolicy::RequireHybridPqc,
        );
        assert!(err.is_err());
        Ok(())
    }
}
