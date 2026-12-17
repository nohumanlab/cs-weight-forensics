//! Multi-shard SafeTensors directory & `model.safetensors.index.json` resolver (`CS-WeightForensics Spec`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};

use serde::Deserialize;

use crate::error::WfError;
use crate::fs_safe::{
    has_forbidden_pickle_extension, is_dir_nofollow, read_bounded_bytes_nofollow, read_dir_nofollow,
    reject_symlink_ancestors, validate_path_privacy, validate_relative_shard_path,
};
use crate::limits::MAX_AUX_JSON_BYTES;
use crate::safetensors::{SafeTensorsShard, TensorEntry};
use crate::safetensors_decode::Dtype;

#[derive(Deserialize)]
struct SafeTensorsIndexJson {
    weight_map: BTreeMap<String, String>,
}

/// Scans a directory cleanly (`O_NOFOLLOW`) for forbidden serialized pickle artifacts.
pub fn scan_forbidden_pickles_in_dir(dir: &Path) -> Result<Vec<PathBuf>, WfError> {
    let mut bad = Vec::new();
    for item in read_dir_nofollow(dir)? {
        let entry = item.map_err(|err| {
            WfError::IoRuntime(format!("dir entry error '{}': {err}", dir.display()).into_boxed_str())
        })?;
        let p = entry.path();
        let meta = fs::symlink_metadata(&p).map_err(|err| {
            WfError::IoRuntime(format!("stat failed '{}': {err}", p.display()).into_boxed_str())
        })?;
        if meta.file_type().is_symlink() {
            return Err(WfError::NoFollowOrPathRefused(
                format!("symlink entry refused in model dir: '{}'", p.display()).into_boxed_str(),
            ));
        }
        if meta.file_type().is_file() && has_forbidden_pickle_extension(&p) {
            bad.push(p);
        }
    }
    bad.sort();
    Ok(bad)
}

/// Multi-shard or single-file `.safetensors` handle resolved fail-closed.
#[derive(Debug)]
pub struct ModelShardSet {
    pub root_path: PathBuf,
    pub shards: Vec<SafeTensorsShard>,
    pub tensor_locations: BTreeMap<Box<str>, usize>,
    pub total_bytes: u64,
    pub index_weight_map: Option<BTreeMap<Box<str>, Box<str>>>,
}

impl ModelShardSet {
    /// Opens an explicit slice of `.safetensors` shard paths (used by `S4` post-audit on `.part.<pid>` files).
    pub fn open_explicit(root_path: &Path, shard_paths: &[PathBuf]) -> Result<Self, WfError> {
        if shard_paths.is_empty() {
            return Err(WfError::MalformedSafeTensors(
                "explicit shard list cannot be empty".into(),
            ));
        }
        Self::open_shard_paths(root_path, shard_paths.to_vec(), None)
    }

    /// Opens a single `.safetensors` shard or directory (supporting `model.safetensors.index.json`
    /// and multi-shard directory layouts) fail-closed.
    pub fn open(path: &Path) -> Result<Self, WfError> {
        validate_path_privacy(path)?;
        reject_symlink_ancestors(path)?;
        let meta = fs::symlink_metadata(path).map_err(|err| {
            WfError::IoRuntime(format!("cannot stat '{}': {err}", path.display()).into_boxed_str())
        })?;
        if meta.file_type().is_symlink() {
            return Err(WfError::NoFollowOrPathRefused(
                format!("symlink model path refused (O_NOFOLLOW): '{}'", path.display())
                    .into_boxed_str(),
            ));
        }
        if meta.file_type().is_file() {
            let shard = SafeTensorsShard::open(path)?;
            let total_bytes = shard.file_len;
            let mut tensor_locations = BTreeMap::new();
            for k in shard.tensors.keys() {
                tensor_locations.insert(k.clone(), 0);
            }
            return Ok(Self {
                root_path: path.to_path_buf(),
                shards: vec![shard],
                tensor_locations,
                total_bytes,
                index_weight_map: None,
            });
        }
        if !meta.file_type().is_dir() {
            return Err(WfError::NoFollowOrPathRefused(
                format!("path is neither regular file nor directory: '{}'", path.display())
                    .into_boxed_str(),
            ));
        }

        let forbidden = scan_forbidden_pickles_in_dir(path)?;
        if !forbidden.is_empty() {
            return Err(WfError::PolicyBlocked(
                format!(
                    "forbidden pickle weight artifacts detected ({} file(s), first: '{}')",
                    forbidden.len(),
                    forbidden[0].display()
                )
                .into_boxed_str(),
            ));
        }

        let (shard_paths, index_weight_map) = resolve_dir_shard_paths(path)?;
        Self::open_shard_paths(path, shard_paths, index_weight_map)
    }

    fn open_shard_paths(
        root_path: &Path,
        shard_paths: Vec<PathBuf>,
        index_weight_map: Option<BTreeMap<Box<str>, Box<str>>>,
    ) -> Result<Self, WfError> {
        let mut shards = Vec::with_capacity(shard_paths.len());
        let mut tensor_locations = BTreeMap::new();
        let mut total_bytes = 0_u64;
        for (idx, sp) in shard_paths.into_iter().enumerate() {
            let shard = SafeTensorsShard::open(&sp)?;
            total_bytes = total_bytes.saturating_add(shard.file_len);
            for tname in shard.tensors.keys() {
                if tensor_locations.insert(tname.clone(), idx).is_some() {
                    return Err(WfError::MalformedSafeTensors(
                        format!("duplicate tensor '{tname}' across shards").into_boxed_str(),
                    ));
                }
            }
            shards.push(shard);
        }
        Ok(Self {
            root_path: root_path.to_path_buf(),
            shards,
            tensor_locations,
            total_bytes,
            index_weight_map,
        })
    }

    /// Looks up a tensor entry and its owning shard.
    #[must_use]
    pub fn get_tensor(&self, name: &str) -> Option<(&SafeTensorsShard, &TensorEntry)> {
        let &idx = self.tensor_locations.get(name)?;
        let shard = self.shards.get(idx)?;
        let entry = shard.tensors.get(name)?;
        Some((shard, entry))
    }

    /// Sums header bytes across all shards (`8 + header_len` per shard).
    #[must_use]
    pub fn total_header_bytes(&self) -> u64 {
        self.shards.iter().map(|s| s.data_offset).sum()
    }
}

/// Computes canonical forward-slash relative key for a shard within `root_path`.
#[must_use]
pub fn shard_relative_key(root_path: &Path, shard_path: &Path) -> Box<str> {
    if is_dir_nofollow(root_path).unwrap_or(false)
        && let Ok(rel) = shard_path.strip_prefix(root_path)
        && let Some(s) = rel.to_str()
        && !s.is_empty()
    {
        return s.replace('\\', "/").into_boxed_str();
    }
    shard_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model.safetensors")
        .into()
}

type ResolvedDirShards = (Vec<PathBuf>, Option<BTreeMap<Box<str>, Box<str>>>);

fn resolve_dir_shard_paths(dir: &Path) -> Result<ResolvedDirShards, WfError> {
    let index_path = dir.join("model.safetensors.index.json");
    if fs::symlink_metadata(&index_path).is_ok() {
        let bytes = read_bounded_bytes_nofollow(&index_path, MAX_AUX_JSON_BYTES)?;
        let parsed: SafeTensorsIndexJson = serde_json::from_slice(&bytes).map_err(|err| {
            WfError::MalformedSafeTensors(
                format!("malformed model.safetensors.index.json: {err}").into_boxed_str(),
            )
        })?;
        if parsed.weight_map.is_empty() {
            return Err(WfError::MalformedSafeTensors(
                "model.safetensors.index.json weight_map is empty".into(),
            ));
        }
        let mut unique = BTreeSet::new();
        let mut wmap = BTreeMap::new();
        for (tensor_name, rel) in parsed.weight_map {
            let safe_path = validate_relative_shard_path(dir, &rel)?;
            unique.insert(safe_path);
            wmap.insert(tensor_name.into_boxed_str(), rel.into_boxed_str());
        }
        return Ok((unique.into_iter().collect(), Some(wmap)));
    }

    let mut found = Vec::new();
    for item in read_dir_nofollow(dir)? {
        let entry = item.map_err(|err| {
            WfError::IoRuntime(format!("dir entry error: {err}").into_boxed_str())
        })?;
        let p = entry.path();
        if p.extension().and_then(|s| s.to_str()) == Some("safetensors") {
            found.push(p);
        }
    }
    found.sort();
    if found.is_empty() {
        return Err(WfError::MalformedSafeTensors(
            format!("no .safetensors shards found in '{}'", dir.display()).into_boxed_str(),
        ));
    }
    Ok((found, None))
}

/// Writes deterministic multi-dtype `.safetensors` payloads for offline testing and fixtures.
pub fn write_safetensors_fixture(
    path: &Path,
    tensors: &[(&str, Dtype, &[usize], &[u8])],
    metadata: &BTreeMap<&str, &str>,
) -> Result<(), WfError> {
    let mut header = serde_json::Map::new();
    if !metadata.is_empty() {
        let mut meta_obj = serde_json::Map::new();
        for (&k, &v) in metadata {
            meta_obj.insert(k.to_owned(), serde_json::Value::String(v.to_owned()));
        }
        header.insert("__metadata__".to_owned(), serde_json::Value::Object(meta_obj));
    }
    let mut offset = 0_usize;
    for &(name, dtype, shape, raw) in tensors {
        let end = offset + raw.len();
        let mut obj = serde_json::Map::new();
        obj.insert(
            "dtype".to_owned(),
            serde_json::Value::String(dtype.as_str().to_owned()),
        );
        obj.insert(
            "shape".to_owned(),
            serde_json::Value::Array(shape.iter().map(|&d| serde_json::Value::from(d)).collect()),
        );
        obj.insert(
            "data_offsets".to_owned(),
            serde_json::Value::Array(vec![
                serde_json::Value::from(offset),
                serde_json::Value::from(end),
            ]),
        );
        header.insert(name.to_owned(), serde_json::Value::Object(obj));
        offset = end;
    }
    let mut hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(header))
        .map_err(|e| WfError::IoRuntime(e.to_string().into_boxed_str()))?;
    let pad = (8 - (hdr_bytes.len() % 8)) % 8;
    hdr_bytes.extend(std::iter::repeat_n(b' ', pad));
    let mut out = Vec::with_capacity(8 + hdr_bytes.len() + offset);
    out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&hdr_bytes);
    for &(_, _, _, raw) in tensors {
        out.extend_from_slice(raw);
    }
    fs::write(path, &out)
        .map_err(|e| WfError::IoRuntime(format!("fixture write failed: {e}").into_boxed_str()))
}

fn normalize_path_with_existing_ancestor(path: &Path) -> Result<PathBuf, WfError> {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|e| WfError::IoRuntime(format!("current_dir failed: {e}").into_boxed_str()))?
            .join(path)
    };
    let mut stack = Vec::new();
    for comp in abs.components() {
        match comp {
            Component::Prefix(_) | Component::RootDir => stack.push(comp.as_os_str().to_os_string()),
            Component::CurDir => {}
            Component::ParentDir => {
                if stack.len() > 1 {
                    let _ = stack.pop();
                }
            }
            Component::Normal(s) => stack.push(s.to_os_string()),
        }
    }
    let mut lexical = PathBuf::new();
    for part in stack {
        lexical.push(part);
    }

    let mut tail = Vec::new();
    let mut probe = lexical.as_path();
    while !probe.exists() {
        let Some(name) = probe.file_name() else {
            break;
        };
        tail.push(name.to_os_string());
        let Some(parent) = probe.parent() else {
            break;
        };
        probe = parent;
    }
    let mut resolved = fs::canonicalize(probe).unwrap_or_else(|_| probe.to_path_buf());
    for seg in tail.into_iter().rev() {
        resolved.push(seg);
    }
    Ok(resolved)
}

/// Returns `Ok(true)` if two paths resolve to the same target location even across `.` / `..` aliases
/// or non-existent nested subdirectories (`O_NOFOLLOW`-safe via existing ancestor canonicalization).
pub fn paths_refer_to_same_target(a: &Path, b: &Path) -> Result<bool, WfError> {
    if a == b {
        return Ok(true);
    }
    Ok(normalize_path_with_existing_ancestor(a)? == normalize_path_with_existing_ancestor(b)?)
}
