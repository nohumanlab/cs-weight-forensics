//! Bounded-slab (`<= 16 MiB`, `O_NOFOLLOW`, `SLAB_IO_TIMEOUT_SECS`) streaming SHA-256
//! and domain-separated binary Merkle roots for SafeTensors checkpoints (`CS-WeightForensics Spec §6`).

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::Path;

use sha2::{Digest, Sha256};

use cs_wf_core::error::WfError;
use cs_wf_core::fs_safe::{open_regular_nofollow, read_exact_at_bounded};
use cs_wf_core::limits::SLAB_WINDOW_BYTES;
use cs_wf_core::safetensors::ModelShardSet;
use cs_wf_core::shard_set::shard_relative_key;

/// Streamed SHA-256 digest and byte size of a single SafeTensors shard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamedShardDigest {
    pub filename: Box<str>,
    pub sha256_hex: Box<str>,
    pub sha256_raw: [u8; 32],
    pub bytes: u64,
}

/// Encodes a 32-byte digest as 64 lowercase hex chars.
#[must_use]
pub fn encode_hex_32(digest: &[u8; 32]) -> Box<str> {
    let mut s = String::with_capacity(64);
    for b in digest {
        let _ = write!(&mut s, "{b:02x}");
    }
    s.into_boxed_str()
}

/// Decodes a 64-character hex string into a 32-byte digest (`ExitCode 5` on invalid input).
pub fn decode_hex_32(hex: &str) -> Result<[u8; 32], WfError> {
    let trimmed = hex.trim();
    if trimmed.len() != 64 {
        return Err(WfError::CertTamper(
            format!("invalid sha256/merkle hex length {} (expected 64)", trimmed.len())
                .into_boxed_str(),
        ));
    }
    let mut out = [0_u8; 32];
    let bytes = trimmed.as_bytes();
    for i in 0..32 {
        let hi = hex_nibble(bytes[i * 2])?;
        let lo = hex_nibble(bytes[i * 2 + 1])?;
        out[i] = (hi << 4) | lo;
    }
    Ok(out)
}

fn hex_nibble(b: u8) -> Result<u8, WfError> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(WfError::CertTamper(
            "invalid non-hex character in digest".into(),
        )),
    }
}

/// Streams `path` via `O_NOFOLLOW | O_NONBLOCK` in `<= 16 MiB` slabs (`SLAB_IO_TIMEOUT_SECS`)
/// to compute exact SHA-256 and byte length without loading the file into RAM.
pub fn stream_file_sha256(path: &Path) -> Result<(Box<str>, [u8; 32], u64), WfError> {
    let (file, file_len) = open_regular_nofollow(path)?;
    let mut hasher = Sha256::new();
    let buf_cap = usize::try_from(file_len.min(SLAB_WINDOW_BYTES as u64)).unwrap_or(SLAB_WINDOW_BYTES);
    let mut buf = vec![0_u8; buf_cap.max(1)];
    let mut offset = 0_u64;
    while offset < file_len {
        let step_u64 = (file_len - offset).min(SLAB_WINDOW_BYTES as u64);
        let step = usize::try_from(step_u64).unwrap_or(SLAB_WINDOW_BYTES);
        read_exact_at_bounded(&file, offset, &mut buf[..step])?;
        hasher.update(&buf[..step]);
        offset += step_u64;
    }
    let raw: [u8; 32] = hasher.finalize().into();
    Ok((encode_hex_32(&raw), raw, file_len))
}

/// Computes a deterministic, domain-separated sorted-filename binary Merkle root (`64` hex chars).
///
/// - Leaf (`0x00`): `SHA256(0x00 || len_u32_le(name) || name || sha256_raw_32B || bytes_u64_le)`
/// - Internal (`0x01`): `SHA256(0x01 || left_32B || right_32B)` (odd trailing nodes promote upward)
pub fn compute_merkle_root_hex(leaves: &[(Box<str>, [u8; 32], u64)]) -> Result<Box<str>, WfError> {
    if leaves.is_empty() {
        return Err(WfError::CertTamper(
            "cannot compute Merkle root over empty shard set".into(),
        ));
    }
    let mut sorted: Vec<(&str, [u8; 32], u64)> =
        leaves.iter().map(|(n, h, sz)| (n.as_ref(), *h, *sz)).collect();
    sorted.sort_by(|a, b| a.0.cmp(b.0));

    let mut seen = BTreeSet::new();
    let mut level: Vec<[u8; 32]> = Vec::with_capacity(sorted.len());
    for (name, sha_raw, bytes) in sorted {
        if !seen.insert(name) {
            return Err(WfError::CertTamper(
                format!("duplicate shard filename '{name}' in Merkle tree").into_boxed_str(),
            ));
        }
        let name_len = u32::try_from(name.len()).map_err(|_| {
            WfError::CertTamper("shard filename length overflows u32".into())
        })?;
        let mut h = Sha256::new();
        h.update([0x00_u8]);
        h.update(name_len.to_le_bytes());
        h.update(name.as_bytes());
        h.update(sha_raw);
        h.update(bytes.to_le_bytes());
        level.push(h.finalize().into());
    }

    while level.len() > 1 {
        let mut next = Vec::with_capacity(level.len().div_ceil(2));
        let mut i = 0_usize;
        while i < level.len() {
            if i + 1 < level.len() {
                let mut h = Sha256::new();
                h.update([0x01_u8]);
                h.update(level[i]);
                h.update(level[i + 1]);
                next.push(h.finalize().into());
                i += 2;
            } else {
                next.push(level[i]);
                i += 1;
            }
        }
        level = next;
    }

    Ok(encode_hex_32(&level[0]))
}

/// Computes sorted per-shard SHA-256 digests and binary Merkle root across an open [`ModelShardSet`].
pub fn compute_checkpoint_digests(
    shards: &ModelShardSet,
) -> Result<(Vec<StreamedShardDigest>, Box<str>), WfError> {
    let mut digests = Vec::with_capacity(shards.shards.len());
    for shard in &shards.shards {
        let filename = shard_relative_key(&shards.root_path, &shard.path);
        let (sha256_hex, sha256_raw, bytes) = stream_file_sha256(&shard.path)?;
        digests.push(StreamedShardDigest {
            filename,
            sha256_hex,
            sha256_raw,
            bytes,
        });
    }
    digests.sort_by(|a, b| a.filename.cmp(&b.filename));
    let leaves: Vec<(Box<str>, [u8; 32], u64)> = digests
        .iter()
        .map(|d| (d.filename.clone(), d.sha256_raw, d.bytes))
        .collect();
    let merkle_root = compute_merkle_root_hex(&leaves)?;
    Ok((digests, merkle_root))
}
