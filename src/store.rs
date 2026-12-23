//! Crash-safe JSON persistence for user-owned stores.
//!
//! Writes go to a sibling temp file and are renamed into place, so a crash
//! never leaves a half-written store. A store that fails to parse is moved
//! aside before it can be replaced, so the user's data is never silently
//! overwritten by an empty one.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// Write `contents` to `path` atomically (temp file, then rename).
pub fn write_atomic(path: &Path, contents: &str) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
    }
    let tmp = tmp_path(path);
    fs::write(&tmp, contents).map_err(|e| format!("failed to write {}: {e}", tmp.display()))?;
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("failed to replace {}: {e}", path.display())
    })
}

/// Move an unreadable store aside as `<name>.corrupt-<unix-seconds>`.
/// Returns the new location so callers can report it.
pub fn quarantine_corrupt(path: &Path) -> Result<PathBuf, String> {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "store.json".to_string());
    let moved = path.with_file_name(format!("{name}.corrupt-{stamp}"));
    fs::rename(path, &moved)
        .map_err(|e| format!("failed to move corrupt store {}: {e}", path.display()))?;
    eprintln!(
        "warning: {} is not valid JSON; kept a copy at {}",
        path.display(),
        moved.display()
    );
    Ok(moved)
}

fn tmp_path(path: &Path) -> PathBuf {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "store".to_string());
    path.with_file_name(format!(".{name}.tmp-{}", std::process::id()))
}
