//! Fail-closed `O_NOFOLLOW | O_NONBLOCK` regular-file I/O, traversal guards, and bounded slab reads.

use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::time::{Duration, Instant};

#[cfg(unix)]
use std::os::unix::fs::{FileExt, OpenOptionsExt};

use crate::error::WfError;
use crate::limits::{
    find_forbidden_path_marker, FORBIDDEN_PICKLE_EXTENSIONS, SLAB_IO_TIMEOUT_SECS,
    SLAB_WINDOW_BYTES,
};

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub const UNIX_O_NOFOLLOW: i32 = 0o400_000;
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
pub const UNIX_O_NOFOLLOW: i32 = 0o100_000;
#[cfg(all(
    unix,
    not(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))
))]
pub const UNIX_O_NOFOLLOW: i32 = 0x20000;

#[cfg(target_os = "linux")]
pub const UNIX_O_NONBLOCK: i32 = 0o4_000;
#[cfg(all(unix, not(target_os = "linux")))]
pub const UNIX_O_NONBLOCK: i32 = 0x0004;

#[cfg(target_os = "linux")]
const UNIX_ELOOP_ERRNO: i32 = 40;
#[cfg(all(unix, not(target_os = "linux")))]
const UNIX_ELOOP_ERRNO: i32 = 62;

/// Returns `true` when `path` ends with a forbidden serialized pickle extension (`.pt`, `.bin`, etc.).
#[must_use]
pub fn has_forbidden_pickle_extension(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    FORBIDDEN_PICKLE_EXTENSIONS
        .iter()
        .any(|ext| lower.ends_with(ext))
}

/// Rejects any path touching CSWRLD Privacy Firewall markers fail-closed (`ExitCode 3`).
pub fn validate_path_privacy(path: &Path) -> Result<(), WfError> {
    let raw = path.to_string_lossy();
    if find_forbidden_path_marker(&raw).is_some() {
        return Err(WfError::NoFollowOrPathRefused(
            format!("privacy firewall refused path '{raw}'").into_boxed_str(),
        ));
    }
    if let Ok(canon) = fs::canonicalize(path) {
        let canon_str = canon.to_string_lossy();
        if find_forbidden_path_marker(&canon_str).is_some() {
            return Err(WfError::NoFollowOrPathRefused(
                format!("privacy firewall refused canonical path '{canon_str}'").into_boxed_str(),
            ));
        }
    }
    Ok(())
}

/// Rejects any symlink along ancestor components or at the leaf itself (`ExitCode 3`).
pub fn reject_symlink_ancestors(path: &Path) -> Result<(), WfError> {
    let mut walk = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::Prefix(p) => walk.push(p.as_os_str()),
            Component::RootDir => walk.push(Path::new("/")),
            Component::CurDir => {
                if walk.as_os_str().is_empty() {
                    walk.push(".");
                }
            }
            Component::ParentDir => {
                walk.push("..");
                if let Ok(meta) = fs::symlink_metadata(&walk)
                    && meta.file_type().is_symlink()
                {
                    return Err(WfError::NoFollowOrPathRefused(
                        format!("symlink ancestor refused at '{}'", walk.display()).into_boxed_str(),
                    ));
                }
            }
            Component::Normal(seg) => {
                walk.push(seg);
                if let Ok(meta) = fs::symlink_metadata(&walk)
                    && meta.file_type().is_symlink()
                {
                    return Err(WfError::NoFollowOrPathRefused(
                        format!("symlink path refused (O_NOFOLLOW) at '{}'", walk.display())
                            .into_boxed_str(),
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Validates a relative child path from `model.safetensors.index.json`, blocking `..` traversal
/// and absolute escapes fail-closed (`ExitCode 3`).
pub fn validate_relative_shard_path(base_dir: &Path, rel: &str) -> Result<PathBuf, WfError> {
    if rel.is_empty() || rel.contains('\0') || rel.contains('\\') {
        return Err(WfError::NoFollowOrPathRefused(
            "invalid or empty relative shard path in index".into(),
        ));
    }
    let rel_path = Path::new(rel);
    if rel_path.is_absolute() {
        return Err(WfError::NoFollowOrPathRefused(
            "absolute shard path refused in model index".into(),
        ));
    }
    for comp in rel_path.components() {
        match comp {
            Component::Normal(_) | Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(WfError::NoFollowOrPathRefused(
                    format!("path traversal refused in shard index entry '{rel}'").into_boxed_str(),
                ));
            }
        }
    }
    let joined = base_dir.join(rel_path);
    validate_path_privacy(&joined)?;
    reject_symlink_ancestors(&joined)?;
    Ok(joined)
}

/// Opens an existing regular file with `O_NOFOLLOW | O_NONBLOCK`, rejecting symlinks, FIFOs,
/// directories, and Privacy Firewall paths fail-closed (`ExitCode 3`).
pub fn open_regular_nofollow(path: &Path) -> Result<(File, u64), WfError> {
    validate_path_privacy(path)?;
    reject_symlink_ancestors(path)?;

    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    opts.custom_flags(UNIX_O_NOFOLLOW | UNIX_O_NONBLOCK);

    let file = opts.open(path).map_err(|err| {
        #[cfg(unix)]
        if err.raw_os_error() == Some(UNIX_ELOOP_ERRNO) {
            return WfError::NoFollowOrPathRefused(
                format!("symlink refused by O_NOFOLLOW: '{}'", path.display()).into_boxed_str(),
            );
        }
        WfError::IoRuntime(format!("open failed '{}': {err}", path.display()).into_boxed_str())
    })?;

    let meta = file.metadata().map_err(|err| {
        WfError::IoRuntime(format!("fstat failed '{}': {err}", path.display()).into_boxed_str())
    })?;
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return Err(WfError::NoFollowOrPathRefused(
            format!(
                "non-regular file or symlink refused: '{}'",
                path.display()
            )
            .into_boxed_str(),
        ));
    }
    Ok((file, meta.len()))
}

/// Opens a non-symlink directory safely (`ExitCode 3` on symlinks/non-directories/privacy block).
pub fn read_dir_nofollow(path: &Path) -> Result<fs::ReadDir, WfError> {
    validate_path_privacy(path)?;
    reject_symlink_ancestors(path)?;
    let meta = fs::symlink_metadata(path).map_err(|err| {
        WfError::IoRuntime(format!("stat dir failed '{}': {err}", path.display()).into_boxed_str())
    })?;
    if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
        return Err(WfError::NoFollowOrPathRefused(
            format!("symlink or non-directory refused: '{}'", path.display()).into_boxed_str(),
        ));
    }
    fs::read_dir(path).map_err(|err| {
        WfError::IoRuntime(format!("read_dir failed '{}': {err}", path.display()).into_boxed_str())
    })
}

/// Returns `Ok(true)` if `path` is a real non-symlink directory, `Ok(false)` if not found or regular
/// file, and refuses private markers, ancestor symlinks, or leaf symlinks with `ExitCode 3`.
pub fn is_dir_nofollow(path: &Path) -> Result<bool, WfError> {
    validate_path_privacy(path)?;
    reject_symlink_ancestors(path)?;
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(WfError::NoFollowOrPathRefused(
                    format!("refusing symlink path: '{}'", path.display()).into_boxed_str(),
                ));
            }
            Ok(meta.file_type().is_dir())
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(err) => Err(WfError::NoFollowOrPathRefused(
            format!("cannot inspect '{}': {err}", path.display()).into_boxed_str(),
        )),
    }
}

/// Reads an exact byte slice at `offset` in bounded `<= SLAB_WINDOW_BYTES` (`16 MiB`) chunks,
/// enforcing `SLAB_IO_TIMEOUT_SECS` (`30s`) per chunk (`ExitCode 1` on stall/EOF/IO error).
pub fn read_exact_at_bounded(file: &File, offset: u64, dst: &mut [u8]) -> Result<(), WfError> {
    read_exact_at_with_timeout(file, offset, dst, SLAB_IO_TIMEOUT_SECS)
}

/// Reads `dst` at `offset` in bounded slabs with an explicit timeout ceiling (`SLAB_IO_TIMEOUT_SECS`).
pub fn read_exact_at_with_timeout(
    file: &File,
    offset: u64,
    dst: &mut [u8],
    timeout_secs: u64,
) -> Result<(), WfError> {
    let deadline = Duration::from_secs(timeout_secs);
    let mut done = 0_usize;
    while done < dst.len() {
        let chunk_start = Instant::now();
        let remaining = dst.len() - done;
        let step = remaining.min(SLAB_WINDOW_BYTES);
        let pos = offset.checked_add(done as u64).ok_or_else(|| {
            WfError::MalformedSafeTensors("file offset arithmetic overflow".into())
        })?;
        #[cfg(unix)]
        {
            file.read_exact_at(&mut dst[done..done + step], pos)
                .map_err(|err| {
                    WfError::IoRuntime(
                        format!("bounded slab read failed at offset {pos}: {err}").into_boxed_str(),
                    )
                })?;
        }
        #[cfg(not(unix))]
        {
            use std::io::{Read, Seek, SeekFrom};
            let mut f = file;
            f.seek(SeekFrom::Start(pos)).map_err(|err| {
                WfError::IoRuntime(format!("seek failed at {pos}: {err}").into_boxed_str())
            })?;
            f.read_exact(&mut dst[done..done + step]).map_err(|err| {
                WfError::IoRuntime(format!("read failed at {pos}: {err}").into_boxed_str())
            })?;
        }
        if chunk_start.elapsed() > deadline {
            return Err(WfError::IoRuntime(
                format!("slab read exceeded {timeout_secs}s I/O timeout at offset {pos}")
                    .into_boxed_str(),
            ));
        }
        done += step;
    }
    Ok(())
}

/// Reads a bounded UTF-8 JSON file via `open_regular_nofollow` up to `max_bytes`.
pub fn read_bounded_bytes_nofollow(path: &Path, max_bytes: u64) -> Result<Vec<u8>, WfError> {
    let (file, file_len) = open_regular_nofollow(path)?;
    if file_len > max_bytes {
        return Err(WfError::InvalidArgs(
            format!(
                "auxiliary file '{}' exceeds cap ({file_len} > {max_bytes} bytes)",
                path.display()
            )
            .into_boxed_str(),
        ));
    }
    let cap = usize::try_from(file_len).map_err(|_| {
        WfError::IoRuntime("auxiliary file size overflows usize".into())
    })?;
    let mut buf = vec![0_u8; cap];
    read_exact_at_bounded(&file, 0, &mut buf)?;
    Ok(buf)
}

/// Reads a bounded security configuration, key, license, or release manifest file via
/// `O_NOFOLLOW | O_NONBLOCK`, mapping missing paths, symlinks, non-regular files, and files
/// exceeding `max_bytes` fail-closed to [`WfError::NoFollowOrPathRefused`] (`ExitCode 3`).
pub fn read_config_bytes_nofollow(path: &Path, max_bytes: usize) -> Result<Vec<u8>, WfError> {
    validate_path_privacy(path)?;
    reject_symlink_ancestors(path)?;

    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    opts.custom_flags(UNIX_O_NOFOLLOW | UNIX_O_NONBLOCK);

    let file = opts.open(path).map_err(|err| {
        #[cfg(unix)]
        if err.raw_os_error() == Some(UNIX_ELOOP_ERRNO) {
            return WfError::NoFollowOrPathRefused(
                format!("symlink refused by O_NOFOLLOW: '{}'", path.display()).into_boxed_str(),
            );
        }
        match err.kind() {
            std::io::ErrorKind::NotFound | std::io::ErrorKind::PermissionDenied => {
                WfError::NoFollowOrPathRefused(
                    format!("missing or unreadable config path '{}': {err}", path.display())
                        .into_boxed_str(),
                )
            }
            _ => WfError::IoRuntime(
                format!("open config failed '{}': {err}", path.display()).into_boxed_str(),
            ),
        }
    })?;

    let meta = file.metadata().map_err(|err| {
        WfError::IoRuntime(format!("fstat failed '{}': {err}", path.display()).into_boxed_str())
    })?;
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return Err(WfError::NoFollowOrPathRefused(
            format!("non-regular file or symlink refused: '{}'", path.display()).into_boxed_str(),
        ));
    }
    let file_len = meta.len();
    let max_u64 = u64::try_from(max_bytes).unwrap_or(u64::MAX);
    if file_len > max_u64 {
        return Err(WfError::NoFollowOrPathRefused(
            format!(
                "config file '{}' exceeds limit ({file_len} > {max_bytes} bytes)",
                path.display()
            )
            .into_boxed_str(),
        ));
    }
    let cap = usize::try_from(file_len).map_err(|_| {
        WfError::NoFollowOrPathRefused("config file size overflows usize".into())
    })?;
    let mut buf = vec![0_u8; cap];
    if cap > 0 {
        read_exact_at_bounded(&file, 0, &mut buf)?;
    }
    Ok(buf)
}

/// Ensures `dir` exists as a real non-symlink directory (`O_NOFOLLOW` ancestor check, `ExitCode 3`).
pub fn ensure_dir_nofollow(dir: &Path) -> Result<(), WfError> {
    validate_path_privacy(dir)?;
    reject_symlink_ancestors(dir)?;
    fs::create_dir_all(dir).map_err(|err| {
        WfError::IoRuntime(format!("create_dir_all failed '{}': {err}", dir.display()).into_boxed_str())
    })?;
    reject_symlink_ancestors(dir)?;
    let meta = fs::symlink_metadata(dir).map_err(|err| {
        WfError::IoRuntime(format!("stat dir failed '{}': {err}", dir.display()).into_boxed_str())
    })?;
    if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
        return Err(WfError::NoFollowOrPathRefused(
            format!("target directory is symlink or non-dir: '{}'", dir.display()).into_boxed_str(),
        ));
    }
    Ok(())
}

/// Opens an existing non-symlink directory with `O_NOFOLLOW | O_NONBLOCK` for `sync_all`.
pub fn open_dir_nofollow(dir: &Path) -> Result<File, WfError> {
    validate_path_privacy(dir)?;
    reject_symlink_ancestors(dir)?;
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    opts.custom_flags(UNIX_O_NOFOLLOW | UNIX_O_NONBLOCK);
    let file = opts.open(dir).map_err(|err| {
        #[cfg(unix)]
        if err.raw_os_error() == Some(UNIX_ELOOP_ERRNO) {
            return WfError::NoFollowOrPathRefused(
                format!("symlink directory refused by O_NOFOLLOW: '{}'", dir.display())
                    .into_boxed_str(),
            );
        }
        WfError::IoRuntime(format!("open dir failed '{}': {err}", dir.display()).into_boxed_str())
    })?;
    let meta = file.metadata().map_err(|err| {
        WfError::IoRuntime(format!("fstat dir failed '{}': {err}", dir.display()).into_boxed_str())
    })?;
    if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
        return Err(WfError::NoFollowOrPathRefused(
            format!("non-directory or symlink refused: '{}'", dir.display()).into_boxed_str(),
        ));
    }
    Ok(file)
}

/// RAII staging guard ensuring `<target>.part.<pid>` stays flock-locked until commit and unlinked on abort.
#[derive(Debug)]
pub struct StagedFileGuard {
    part_path: PathBuf,
    final_path: PathBuf,
    lock_file: Option<File>,
    committed: bool,
}

impl StagedFileGuard {
    /// Path to the active `.part.<pid>` staged temporary file.
    #[must_use]
    pub fn part_path(&self) -> &Path {
        &self.part_path
    }

    /// Final destination path committed upon `commit()`.
    #[must_use]
    pub fn final_path(&self) -> &Path {
        &self.final_path
    }

    /// Atomically renames `.part.<pid>` to `final_path` and `sync_all()`s the parent directory.
    pub fn commit(mut self) -> Result<(), WfError> {
        validate_path_privacy(&self.final_path)?;
        reject_symlink_ancestors(&self.final_path)?;
        if let Ok(meta) = fs::symlink_metadata(&self.final_path)
            && (meta.file_type().is_symlink() || meta.file_type().is_dir())
        {
            return Err(WfError::NoFollowOrPathRefused(
                format!(
                    "refusing atomic rename onto symlink or directory: '{}'",
                    self.final_path.display()
                )
                .into_boxed_str(),
            ));
        }
        let part_meta = fs::symlink_metadata(&self.part_path).map_err(|err| {
            WfError::IoRuntime(
                format!("staged part missing before rename '{}': {err}", self.part_path.display())
                    .into_boxed_str(),
            )
        })?;
        if part_meta.file_type().is_symlink() || !part_meta.file_type().is_file() {
            return Err(WfError::NoFollowOrPathRefused(
                format!(
                    "staged file turned into symlink/non-file: '{}'",
                    self.part_path.display()
                )
                .into_boxed_str(),
            ));
        }
        fs::rename(&self.part_path, &self.final_path).map_err(|err| {
            WfError::IoRuntime(
                format!(
                    "atomic rename failed '{}' -> '{}': {err}",
                    self.part_path.display(),
                    self.final_path.display()
                )
                .into_boxed_str(),
            )
        })?;
        self.committed = true;
        drop(self.lock_file.take());

        if let Some(parent) = self.final_path.parent()
            && !parent.as_os_str().is_empty()
        {
            let dir_file = open_dir_nofollow(parent)?;
            dir_file.sync_all().map_err(|err| {
                WfError::IoRuntime(
                    format!("parent directory sync_all failed '{}': {err}", parent.display())
                        .into_boxed_str(),
                )
            })?;
        }
        Ok(())
    }
}

impl Drop for StagedFileGuard {
    fn drop(&mut self) {
        if !self.committed {
            let _ = fs::remove_file(&self.part_path);
        }
        drop(self.lock_file.take());
    }
}

fn staged_part_path(final_path: &Path) -> Result<PathBuf, WfError> {
    let fname = final_path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| {
            WfError::NoFollowOrPathRefused(
                format!("invalid non-UTF-8 or empty target filename: '{}'", final_path.display())
                    .into_boxed_str(),
            )
        })?;
    let part_name = format!("{fname}.part.{}", std::process::id());
    Ok(match final_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.join(part_name),
        _ => PathBuf::from(part_name),
    })
}

fn acquire_flock_with_timeout(file: &File, timeout_secs: u64) -> Result<(), WfError> {
    let start = Instant::now();
    let deadline = Duration::from_secs(timeout_secs);
    loop {
        match file.try_lock() {
            Ok(()) => return Ok(()),
            Err(TryLockError::WouldBlock) => {
                if start.elapsed() >= deadline {
                    return Err(WfError::IoRuntime(
                        format!("staging flock exceeded {timeout_secs}s timeout").into_boxed_str(),
                    ));
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(TryLockError::Error(err)) => {
                return Err(WfError::IoRuntime(
                    format!("staging flock failed: {err}").into_boxed_str(),
                ));
            }
        }
    }
}

/// Creates a crash-safe staged `.part.<pid>` file with `O_NOFOLLOW | O_NONBLOCK`, `O_CREAT | O_EXCL`,
/// advisory `flock` bounded by `SLAB_IO_TIMEOUT_SECS`, and an RAII cleanup guard.
pub fn create_staged_file_nofollow(
    final_path: &Path,
    unix_mode: u32,
) -> Result<(File, StagedFileGuard), WfError> {
    validate_path_privacy(final_path)?;
    reject_symlink_ancestors(final_path)?;
    if let Some(parent) = final_path.parent()
        && !parent.as_os_str().is_empty()
    {
        ensure_dir_nofollow(parent)?;
    }
    if let Ok(meta) = fs::symlink_metadata(final_path)
        && (meta.file_type().is_symlink() || meta.file_type().is_dir())
    {
        return Err(WfError::NoFollowOrPathRefused(
            format!(
                "refusing staged target onto symlink or directory: '{}'",
                final_path.display()
            )
            .into_boxed_str(),
        ));
    }

    let part_path = staged_part_path(final_path)?;
    validate_path_privacy(&part_path)?;
    reject_symlink_ancestors(&part_path)?;

    if let Ok(meta) = fs::symlink_metadata(&part_path) {
        if meta.file_type().is_symlink() || !meta.file_type().is_file() {
            return Err(WfError::NoFollowOrPathRefused(
                format!("stale staging path is symlink/non-regular: '{}'", part_path.display())
                    .into_boxed_str(),
            ));
        }
        let (existing, _) = open_regular_nofollow(&part_path)?;
        acquire_flock_with_timeout(&existing, 1)?;
        fs::remove_file(&part_path).map_err(|err| {
            WfError::IoRuntime(
                format!("failed clearing stale unlocked staging file '{}': {err}", part_path.display())
                    .into_boxed_str(),
            )
        })?;
        drop(existing);
    }

    let mut opts = OpenOptions::new();
    opts.read(true).write(true).create_new(true);
    #[cfg(unix)]
    {
        opts.mode(unix_mode);
        opts.custom_flags(UNIX_O_NOFOLLOW | UNIX_O_NONBLOCK);
    }
    let file = opts.open(&part_path).map_err(|err| {
        #[cfg(unix)]
        if err.raw_os_error() == Some(UNIX_ELOOP_ERRNO) {
            return WfError::NoFollowOrPathRefused(
                format!("symlink refused at staging path: '{}'", part_path.display())
                    .into_boxed_str(),
            );
        }
        WfError::IoRuntime(
            format!("failed creating staged file '{}': {err}", part_path.display()).into_boxed_str(),
        )
    })?;
    acquire_flock_with_timeout(&file, SLAB_IO_TIMEOUT_SECS)?;
    let lock_file = file.try_clone().map_err(|err| {
        WfError::IoRuntime(format!("failed cloning staged lock handle: {err}").into_boxed_str())
    })?;
    let guard = StagedFileGuard {
        part_path,
        final_path: final_path.to_path_buf(),
        lock_file: Some(lock_file),
        committed: false,
    };
    Ok((file, guard))
}

/// Writes `data` in bounded `<= SLAB_WINDOW_BYTES` chunks enforcing `SLAB_IO_TIMEOUT_SECS`.
pub fn write_all_bounded(file: &mut File, data: &[u8]) -> Result<(), WfError> {
    write_all_with_timeout(file, data, SLAB_IO_TIMEOUT_SECS)
}

/// Writes `data` in bounded `<= SLAB_WINDOW_BYTES` chunks with explicit `timeout_secs`.
pub fn write_all_with_timeout(
    file: &mut File,
    data: &[u8],
    timeout_secs: u64,
) -> Result<(), WfError> {
    let deadline = Duration::from_secs(timeout_secs);
    let mut done = 0_usize;
    while done < data.len() {
        let start = Instant::now();
        let step = (data.len() - done).min(SLAB_WINDOW_BYTES);
        file.write_all(&data[done..done + step]).map_err(|err| {
            WfError::IoRuntime(format!("bounded slab write failed at offset {done}: {err}").into_boxed_str())
        })?;
        if start.elapsed() > deadline {
            return Err(WfError::IoRuntime(
                format!("slab write exceeded {timeout_secs}s I/O timeout at offset {done}")
                    .into_boxed_str(),
            ));
        }
        done += step;
    }
    Ok(())
}

/// Atomically writes `bytes` to `final_path` via `.part.<pid>`, `flush()`, `sync_data()`,
/// `fs::rename`, and parent `sync_all()` with `unix_mode` permissions (`O_NOFOLLOW`).
pub fn write_bytes_atomic_nofollow(
    final_path: &Path,
    bytes: &[u8],
    unix_mode: u32,
) -> Result<(), WfError> {
    let (mut file, guard) = create_staged_file_nofollow(final_path, unix_mode)?;
    write_all_bounded(&mut file, bytes)?;
    file.flush().map_err(|err| {
        WfError::IoRuntime(format!("flush failed '{}': {err}", guard.part_path().display()).into_boxed_str())
    })?;
    file.sync_data().map_err(|err| {
        WfError::IoRuntime(
            format!("sync_data failed '{}': {err}", guard.part_path().display()).into_boxed_str(),
        )
    })?;
    drop(file);
    guard.commit()
}
