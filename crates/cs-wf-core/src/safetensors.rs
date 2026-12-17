//! Bounded-slab `.safetensors` wire parser (`CS-WeightForensics Spec §1.1`, `#![forbid(unsafe_code)]`).
//!
//! Enforces strict header validation (`header_len`, UTF-8, `0x20` padding, duplicate JSON keys,
//! overlapping/OOB offsets, ZIP/pickle magic-byte rejection) and single/multi-shard resolution.

use std::collections::BTreeMap;
use std::fmt;
use std::fs::File;
use std::path::{Path, PathBuf};

use serde::de::{self, Deserializer, MapAccess, Visitor};
use serde::{Deserialize, Serialize};

use crate::error::WfError;
use crate::fs_safe::{
    has_forbidden_pickle_extension, open_regular_nofollow, read_exact_at_bounded,
};
use crate::limits::{MAX_SAFETENSORS_HEADER_BYTES, SLAB_WINDOW_BYTES};
use crate::safetensors_decode::Dtype;
pub use crate::shard_set::{
    scan_forbidden_pickles_in_dir, write_safetensors_fixture, ModelShardSet,
};

/// Parsed SafeTensors tensor metadata entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct TensorEntry {
    pub name: Box<str>,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub data_start: u64,
    pub data_end: u64,
}

impl TensorEntry {
    /// Total element count across `shape`, guarding against overflow.
    #[must_use]
    pub fn numel(&self) -> Option<u64> {
        self.shape
            .iter()
            .try_fold(1_u64, |acc, &d| acc.checked_mul(d as u64))
    }

    /// Byte length of this tensor payload on disk.
    #[must_use]
    pub const fn byte_len(&self) -> u64 {
        self.data_end.saturating_sub(self.data_start)
    }
}

/// SafeTensors single-shard streaming reader backed by an `O_NOFOLLOW`-opened regular file.
#[derive(Debug)]
pub struct SafeTensorsShard {
    pub path: PathBuf,
    pub shard_name: Box<str>,
    pub file: File,
    pub file_len: u64,
    pub header_len: u64,
    pub data_offset: u64,
    pub trailing_padding_bytes: usize,
    pub header_keys_sorted: bool,
    pub metadata: BTreeMap<Box<str>, Box<str>>,
    pub tensors: BTreeMap<Box<str>, TensorEntry>,
}

struct NoDupMetaMap(BTreeMap<Box<str>, Box<str>>);

impl<'de> Deserialize<'de> for NoDupMetaMap {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct MetaVisitor;
        impl<'de> Visitor<'de> for MetaVisitor {
            type Value = NoDupMetaMap;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a JSON object of string metadata entries without duplicate keys")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut out = BTreeMap::new();
                while let Some((k, v)) = map.next_entry::<String, String>()? {
                    let key: Box<str> = k.into_boxed_str();
                    if out.contains_key(&key) {
                        return Err(de::Error::custom(format!(
                            "duplicate __metadata__ key '{key}'"
                        )));
                    }
                    out.insert(key, v.into_boxed_str());
                }
                Ok(NoDupMetaMap(out))
            }
        }
        deserializer.deserialize_map(MetaVisitor)
    }
}

struct RawTensorMeta {
    dtype: String,
    shape: Vec<u64>,
    data_offsets: [u64; 2],
}

impl<'de> Deserialize<'de> for RawTensorMeta {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct TensorVisitor;
        impl<'de> Visitor<'de> for TensorVisitor {
            type Value = RawTensorMeta;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a tensor descriptor object with dtype, shape, and data_offsets")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut dtype: Option<String> = None;
                let mut shape: Option<Vec<u64>> = None;
                let mut data_offsets: Option<[u64; 2]> = None;
                while let Some(k) = map.next_key::<String>()? {
                    match k.as_str() {
                        "dtype" => {
                            if dtype.is_some() {
                                return Err(de::Error::duplicate_field("dtype"));
                            }
                            dtype = Some(map.next_value()?);
                        }
                        "shape" => {
                            if shape.is_some() {
                                return Err(de::Error::duplicate_field("shape"));
                            }
                            shape = Some(map.next_value()?);
                        }
                        "data_offsets" => {
                            if data_offsets.is_some() {
                                return Err(de::Error::duplicate_field("data_offsets"));
                            }
                            data_offsets = Some(map.next_value()?);
                        }
                        other => {
                            return Err(de::Error::custom(format!(
                                "unexpected tensor field '{other}'"
                            )));
                        }
                    }
                }
                Ok(RawTensorMeta {
                    dtype: dtype.ok_or_else(|| de::Error::missing_field("dtype"))?,
                    shape: shape.ok_or_else(|| de::Error::missing_field("shape"))?,
                    data_offsets: data_offsets
                        .ok_or_else(|| de::Error::missing_field("data_offsets"))?,
                })
            }
        }
        deserializer.deserialize_map(TensorVisitor)
    }
}

struct ParsedHeader {
    metadata: BTreeMap<Box<str>, Box<str>>,
    tensors: BTreeMap<Box<str>, RawTensorMeta>,
    keys_sorted: bool,
}

impl<'de> Deserialize<'de> for ParsedHeader {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct HeaderVisitor;
        impl<'de> Visitor<'de> for HeaderVisitor {
            type Value = ParsedHeader;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a safetensors JSON header object")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut metadata: Option<BTreeMap<Box<str>, Box<str>>> = None;
                let mut tensors: BTreeMap<Box<str>, RawTensorMeta> = BTreeMap::new();
                let mut prev_key: Option<String> = None;
                let mut keys_sorted = true;
                while let Some(k) = map.next_key::<String>()? {
                    if let Some(prev) = &prev_key
                        && &k < prev
                    {
                        keys_sorted = false;
                    }
                    if k == "__metadata__" {
                        if metadata.is_some() {
                            return Err(de::Error::duplicate_field("__metadata__"));
                        }
                        let meta: NoDupMetaMap = map.next_value()?;
                        metadata = Some(meta.0);
                    } else {
                        let key: Box<str> = k.as_str().into();
                        if tensors.contains_key(&key) {
                            return Err(de::Error::custom(format!(
                                "duplicate tensor key '{k}' in header"
                            )));
                        }
                        let val: RawTensorMeta = map.next_value()?;
                        tensors.insert(key, val);
                    }
                    prev_key = Some(k);
                }
                Ok(ParsedHeader {
                    metadata: metadata.unwrap_or_default(),
                    tensors,
                    keys_sorted,
                })
            }
        }
        deserializer.deserialize_map(HeaderVisitor)
    }
}

fn has_zip_or_pickle_magic(prefix: &[u8]) -> bool {
    prefix.starts_with(b"PK\x03\x04") || prefix.first() == Some(&0x80)
}

impl SafeTensorsShard {
    /// Opens and strictly validates a `.safetensors` shard (`O_NOFOLLOW | O_NONBLOCK`).
    pub fn open(path: &Path) -> Result<Self, WfError> {
        if has_forbidden_pickle_extension(path) {
            return Err(WfError::PolicyBlocked(
                format!("forbidden pickle file extension refused: '{}'", path.display())
                    .into_boxed_str(),
            ));
        }
        let (file, file_len) = open_regular_nofollow(path)?;
        if file_len == 0 {
            return Err(WfError::MalformedSafeTensors(
                "empty 0-byte safetensors file".into(),
            ));
        }
        let peek_len = usize::try_from(file_len.min(8)).unwrap_or(8);
        let mut len_buf = [0_u8; 8];
        read_exact_at_bounded(&file, 0, &mut len_buf[..peek_len])?;
        if len_buf[..peek_len].starts_with(b"PK\x03\x04") {
            return Err(WfError::MalformedSafeTensors(
                "ZIP (PK\\x03\\x04) or pickle (0x80) magic bytes detected inside .safetensors"
                    .into(),
            ));
        }
        if file_len < 10 {
            if len_buf[..peek_len].first() == Some(&0x80) {
                return Err(WfError::MalformedSafeTensors(
                    "ZIP (PK\\x03\\x04) or pickle (0x80) magic bytes detected inside .safetensors"
                        .into(),
                ));
            }
            return Err(WfError::MalformedSafeTensors(
                format!("safetensors file too short ({file_len} bytes < 10)").into_boxed_str(),
            ));
        }
        let header_len = u64::from_le_bytes(len_buf);
        let data_offset_check = 8_u64.saturating_add(header_len);
        if len_buf.first() == Some(&0x80)
            && (header_len > MAX_SAFETENSORS_HEADER_BYTES || data_offset_check > file_len)
        {
            return Err(WfError::MalformedSafeTensors(
                "ZIP (PK\\x03\\x04) or pickle (0x80) magic bytes detected inside .safetensors"
                    .into(),
            ));
        }
        if !(2..=MAX_SAFETENSORS_HEADER_BYTES).contains(&header_len) {
            return Err(WfError::MalformedSafeTensors(
                format!("invalid safetensors header_len {header_len}").into_boxed_str(),
            ));
        }
        let data_offset = 8_u64.checked_add(header_len).ok_or_else(|| {
            WfError::MalformedSafeTensors("header_len + 8 overflow".into())
        })?;
        if data_offset > file_len {
            return Err(WfError::MalformedSafeTensors(
                format!(
                    "truncated safetensors: 8 + {header_len} exceeds file length {file_len}"
                )
                .into_boxed_str(),
            ));
        }
        let hdr_usize = usize::try_from(header_len).map_err(|_| {
            WfError::MalformedSafeTensors("header_len exceeds host address space".into())
        })?;
        let mut hdr_bytes = vec![0_u8; hdr_usize];
        read_exact_at_bounded(&file, 8, &mut hdr_bytes)?;
        if has_zip_or_pickle_magic(&hdr_bytes) {
            return Err(WfError::MalformedSafeTensors(
                "ZIP or pickle magic bytes detected inside safetensors header".into(),
            ));
        }
        let hdr_str = std::str::from_utf8(&hdr_bytes).map_err(|err| {
            WfError::MalformedSafeTensors(
                format!("safetensors header is not valid UTF-8: {err}").into_boxed_str(),
            )
        })?;
        if !hdr_str.starts_with('{') {
            return Err(WfError::MalformedSafeTensors(
                "safetensors JSON header must begin directly with '{'".into(),
            ));
        }

        let trimmed_spaces = hdr_str.trim_end_matches(' ');
        if !trimmed_spaces.ends_with('}') {
            return Err(WfError::MalformedSafeTensors(
                "non-0x20 padding or trailing bytes detected after closing JSON brace".into(),
            ));
        }
        let trailing_padding_bytes = hdr_bytes.len() - trimmed_spaces.len();

        let mut stream = serde_json::Deserializer::from_str(trimmed_spaces).into_iter::<ParsedHeader>();
        let parsed = match stream.next() {
            Some(Ok(val)) => val,
            Some(Err(err)) => {
                return Err(WfError::MalformedSafeTensors(
                    format!("malformed safetensors JSON header: {err}").into_boxed_str(),
                ));
            }
            None => {
                return Err(WfError::MalformedSafeTensors(
                    "empty safetensors JSON header".into(),
                ));
            }
        };
        if stream.next().is_some() || stream.byte_offset() != trimmed_spaces.len() {
            return Err(WfError::MalformedSafeTensors(
                "trailing non-padding tokens detected in safetensors header".into(),
            ));
        }

        let payload_len = file_len - data_offset;
        let mut intervals: Vec<(u64, u64)> = Vec::with_capacity(parsed.tensors.len());
        let mut tensors: BTreeMap<Box<str>, TensorEntry> = BTreeMap::new();
        for (name, raw) in parsed.tensors {
            let dtype = Dtype::from_wire(&raw.dtype)?;
            let mut shape = Vec::with_capacity(raw.shape.len());
            let mut elems = 1_u64;
            for dim in raw.shape {
                let d_usize = usize::try_from(dim).map_err(|_| {
                    WfError::MalformedSafeTensors(
                        format!("tensor '{name}' dimension {dim} overflows usize")
                            .into_boxed_str(),
                    )
                })?;
                elems = elems.checked_mul(dim).ok_or_else(|| {
                    WfError::MalformedSafeTensors(
                        format!("tensor '{name}' element count overflow").into_boxed_str(),
                    )
                })?;
                shape.push(d_usize);
            }
            let expected_bytes = elems.checked_mul(dtype.byte_size() as u64).ok_or_else(|| {
                WfError::MalformedSafeTensors(
                    format!("tensor '{name}' byte-size overflow").into_boxed_str(),
                )
            })?;
            let [start, end] = raw.data_offsets;
            if start > end || end > payload_len || (end - start) != expected_bytes {
                return Err(WfError::MalformedSafeTensors(
                    format!(
                        "tensor '{name}' invalid offsets [{start}, {end}] (expected {expected_bytes} bytes, payload {payload_len})"
                    )
                    .into_boxed_str(),
                ));
            }
            intervals.push((start, end));
            tensors.insert(
                name.clone(),
                TensorEntry {
                    name,
                    dtype,
                    shape,
                    data_start: start,
                    data_end: end,
                },
            );
        }

        intervals.sort_unstable_by_key(|&(s, e)| (s, e));
        for pair in intervals.windows(2) {
            if pair[0].1 > pair[1].0 {
                return Err(WfError::MalformedSafeTensors(
                    format!(
                        "overlapping tensor data_offsets [{}, {}] and [{}, {}]",
                        pair[0].0, pair[0].1, pair[1].0, pair[1].1
                    )
                    .into_boxed_str(),
                ));
            }
        }

        let shard_name: Box<str> = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("model.safetensors")
            .into();

        Ok(Self {
            path: path.to_path_buf(),
            shard_name,
            file,
            file_len,
            header_len,
            data_offset,
            trailing_padding_bytes,
            header_keys_sorted: parsed.keys_sorted,
            metadata: parsed.metadata,
            tensors,
        })
    }

    /// Streams raw tensor bytes in bounded `<= max_chunk_bytes` (`<= SLAB_WINDOW_BYTES`) slabs
    /// via `read_exact_at_bounded`.
    pub fn stream_tensor_raw<F>(
        &self,
        entry: &TensorEntry,
        max_chunk_bytes: usize,
        mut on_chunk: F,
    ) -> Result<u64, WfError>
    where
        F: FnMut(&[u8]) -> Result<(), WfError>,
    {
        let width = entry.dtype.byte_size();
        let raw_cap = max_chunk_bytes.clamp(width, SLAB_WINDOW_BYTES);
        let aligned_cap = (raw_cap / width).max(1) * width;
        let total = entry.byte_len();
        let base_off = self.data_offset.checked_add(entry.data_start).ok_or_else(|| {
            WfError::MalformedSafeTensors("tensor disk offset overflow".into())
        })?;
        let mut read_done = 0_u64;
        let buf_len = usize::try_from(total.min(aligned_cap as u64)).unwrap_or(aligned_cap);
        let mut buf = vec![0_u8; buf_len];
        while read_done < total {
            let step_u64 = (total - read_done).min(aligned_cap as u64);
            let step = usize::try_from(step_u64).unwrap_or(aligned_cap);
            read_exact_at_bounded(&self.file, base_off + read_done, &mut buf[..step])?;
            on_chunk(&buf[..step])?;
            read_done += step_u64;
        }
        Ok(total)
    }

    /// Reads an exact byte slice within a tensor (`[rel_start..rel_start+len]`) bounded by `SLAB_WINDOW_BYTES`.
    pub fn read_tensor_range(
        &self,
        entry: &TensorEntry,
        rel_start: u64,
        dst: &mut [u8],
    ) -> Result<(), WfError> {
        let end = rel_start.checked_add(dst.len() as u64).ok_or_else(|| {
            WfError::MalformedSafeTensors("tensor slice range overflow".into())
        })?;
        if end > entry.byte_len() {
            return Err(WfError::MalformedSafeTensors(
                format!("tensor '{}' slice [{rel_start}..{end}) out of bounds", entry.name)
                    .into_boxed_str(),
            ));
        }
        let disk_off = self
            .data_offset
            .checked_add(entry.data_start)
            .and_then(|o| o.checked_add(rel_start))
            .ok_or_else(|| WfError::MalformedSafeTensors("disk slice offset overflow".into()))?;
        read_exact_at_bounded(&self.file, disk_off, dst)
    }
}
