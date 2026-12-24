use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read};
use std::path::{Component, Path, PathBuf};
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::runtime::ollama;
use crate::unified::CatalogRow;

/// Pure-Rust HTTP client used by the downloader (testable via trait).
pub trait DownloadClient {
    fn get_text(&self, url: &str) -> Result<String, String>;
    fn download_to(&self, url: &str, dest: &Path) -> Result<u64, String>;
}

/// Live HTTPS downloader (pure-Rust rustls).
#[derive(Debug, Clone, Copy, Default)]
pub struct LiveHttpDownloadClient;

impl DownloadClient for LiveHttpDownloadClient {
    fn get_text(&self, url: &str) -> Result<String, String> {
        crate::runtime::http_get(url, 20)
    }

    fn download_to(&self, url: &str, dest: &Path) -> Result<u64, String> {
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
        }
        let response = ureq::get(url)
            .timeout(Duration::from_secs(300))
            .call()
            .map_err(|e| format!("GET {url} failed: {e}"))?;
        let mut reader = response.into_reader();
        let mut file =
            File::create(dest).map_err(|e| format!("failed to create {}: {e}", dest.display()))?;
        std::io::copy(&mut reader, &mut file)
            .map_err(|e| format!("failed to write {}: {e}", dest.display()))
    }
}

/// Result of pulling a model bundle to disk.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PulledModel {
    pub repo_id: String,
    pub local_dir: String,
    pub files: Vec<String>,
    pub entry_path: Option<String>,
}

fn sanitize_segment(raw: &str) -> String {
    raw.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' {
                c
            } else {
                '-'
            }
        })
        .collect()
}

/// Percent-encode a file path, keeping `/` separators.
pub fn encode_path(path: &str) -> String {
    let mut out = String::new();
    for b in path.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'/' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char)
            }
            other => out.push_str(&format!("%{other:02X}")),
        }
    }
    out
}

/// Parse `https://huggingface.co/api/models/<repo>` into sibling file paths.
pub fn parse_hf_repo_files_json(json: &str) -> Result<Vec<String>, String> {
    let value: serde_json::Value =
        serde_json::from_str(json).map_err(|e| format!("invalid HF repo JSON: {e}"))?;
    hf_repo_files(&value)
}

fn hf_repo_files(value: &serde_json::Value) -> Result<Vec<String>, String> {
    let siblings = value
        .get("siblings")
        .and_then(|s| s.as_array())
        .ok_or_else(|| "HF repo JSON missing 'siblings'".to_string())?;
    let mut out = Vec::new();
    for s in siblings {
        if let Some(name) = s.get("rfilename").and_then(|v| v.as_str())
            && !name.is_empty()
        {
            out.push(name.to_string());
        }
    }
    if out.is_empty() {
        return Err("HF repo JSON has no files".to_string());
    }
    Ok(out)
}

fn skip_doc_file(path: &str) -> bool {
    let name = path.rsplit('/').next().unwrap_or(path).to_lowercase();
    name == ".gitattributes"
        || name == ".gitignore"
        || name == "readme.md"
        || name == "license"
        || name == "license.txt"
}

/// Choose the downloadable bundle/files from a Hugging Face repo's file list.
///
pub fn select_bundle_files(siblings: &[String]) -> Result<Vec<String>, String> {
    select_artifact_files(siblings, None)
}

pub fn select_artifact_files(
    siblings: &[String],
    artifact: Option<&str>,
) -> Result<Vec<String>, String> {
    let mut groups: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for path in siblings {
        if skip_doc_file(path) {
            continue;
        }
        let bundle = path.match_indices('/').find_map(|(end, _)| {
            let prefix = &path[..end];
            (prefix.ends_with(".mlpackage") || prefix.ends_with(".mlmodelc")).then_some(prefix)
        });
        if let Some(entry) = bundle.or_else(|| path.ends_with(".mlmodel").then_some(path.as_str()))
        {
            groups
                .entry(entry.to_owned())
                .or_default()
                .push(path.clone());
        }
    }
    match (artifact, groups.len()) {
        (_, 0) => Err("no runnable Core ML artifact found in repo".into()),
        (Some(path), _) if groups.contains_key(path) => Ok(groups.remove(path).unwrap_or_default()),
        (None, 1) => Ok(groups.into_values().flatten().collect()),
        _ => Err(format!(
            "select a Core ML artifact with --artifact: {}",
            groups.keys().cloned().collect::<Vec<_>>().join(", ")
        )),
    }
}

fn safe_join(root: &Path, relative: &str) -> Result<PathBuf, String> {
    let rel = Path::new(relative);
    if rel.is_absolute() {
        return Err(format!("unsafe absolute path: {relative}"));
    }
    for comp in rel.components() {
        match comp {
            Component::Normal(_) => {}
            Component::CurDir => {}
            _ => return Err(format!("unsafe path component in {relative:?}")),
        }
    }
    Ok(root.join(rel))
}

/// Default models cache directory: `$NPULAB_MODELS_DIR` or `~/.cache/npulab/models`.
pub fn default_models_dir() -> PathBuf {
    if let Ok(custom) = std::env::var("NPULAB_MODELS_DIR")
        && !custom.trim().is_empty()
    {
        return PathBuf::from(custom);
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
    PathBuf::from(home)
        .join(".cache")
        .join("npulab")
        .join("models")
}

/// Download a Hugging Face repo's Core ML / NPU bundle into `dest_root`.
pub fn download_hf_repo(
    repo: &str,
    dest_root: &Path,
    client: &dyn DownloadClient,
) -> Result<PulledModel, String> {
    download_hf_artifact(repo, None, dest_root, client)
}

pub fn download_hf_artifact(
    repo: &str,
    artifact: Option<&str>,
    dest_root: &Path,
    client: &dyn DownloadClient,
) -> Result<PulledModel, String> {
    let (org, name) = repo
        .split_once('/')
        .ok_or_else(|| format!("invalid Hugging Face repo {repo:?} (expected org/name)"))?;
    let valid_segment = |part: &str| {
        !part.is_empty()
            && !matches!(part, "." | "..")
            && part
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    };
    if !valid_segment(org) || !valid_segment(name) {
        return Err(format!("invalid Hugging Face repo {repo:?}"));
    }
    let meta_url = format!("https://huggingface.co/api/models/{repo}?blobs=true");
    let meta_json = client.get_text(&meta_url)?;
    let metadata: serde_json::Value =
        serde_json::from_str(&meta_json).map_err(|e| format!("invalid HF repo JSON: {e}"))?;
    let revision = metadata["sha"]
        .as_str()
        .filter(|sha| sha.len() == 40 && sha.bytes().all(|b| b.is_ascii_hexdigit()))
        .ok_or_else(|| format!("Hugging Face did not report a valid commit for {repo}"))?;
    let siblings = hf_repo_files(&metadata)?;
    let files = select_artifact_files(&siblings, artifact)?;
    let file_metadata: BTreeMap<_, _> = metadata["siblings"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|entry| Some((entry["rfilename"].as_str()?, entry)))
        .collect();

    let dir = dest_root.join(format!(
        "{}--{}",
        sanitize_segment(org),
        sanitize_segment(name)
    ));
    if dir.exists() {
        return Err(format!(
            "model cache already exists at {}; move it before pulling again",
            dir.display()
        ));
    }
    fs::create_dir_all(dest_root)
        .map_err(|e| format!("failed to create {}: {e}", dest_root.display()))?;
    let staging = tempfile::Builder::new()
        .prefix(".npulab-pull-")
        .tempdir_in(dest_root)
        .map_err(|e| format!("failed to stage download in {}: {e}", dest_root.display()))?;

    for file in &files {
        let dest = safe_join(staging.path(), file)?;
        let url = format!(
            "https://huggingface.co/{repo}/resolve/{revision}/{}",
            encode_path(file)
        );
        let entry = file_metadata[file.as_str()];
        let expected_size = entry["size"]
            .as_u64()
            .ok_or_else(|| format!("Hugging Face did not report a size for {file}"))?;
        let downloaded = client.download_to(&url, &dest)?;
        if downloaded != expected_size {
            return Err(format!(
                "size mismatch for {file}: expected {expected_size}, received {downloaded}"
            ));
        }
        if !entry["lfs"].is_null() {
            let expected = entry["lfs"]["sha256"]
                .as_str()
                .ok_or_else(|| format!("Hugging Face did not report an LFS checksum for {file}"))?;
            verify_sha256(&dest, expected)?;
        }
    }

    if let Some(entry) = find_entry_in_files(staging.path(), &files) {
        let relative = entry
            .strip_prefix(staging.path())
            .map_err(|e| e.to_string())?;
        let provenance =
            serde_json::json!({"repo": repo, "revision": revision, "artifact": relative});
        fs::write(
            staging.path().join(".npulab-source.json"),
            provenance.to_string(),
        )
        .map_err(|e| format!("failed to record download revision: {e}"))?;
    }
    // A completed cache is nonempty; a concurrent pull cannot replace it.
    fs::rename(staging.path(), &dir)
        .map_err(|e| format!("failed to install model cache at {}: {e}", dir.display()))?;

    let entry_path = find_entry_in_files(&dir, &files);
    Ok(PulledModel {
        repo_id: repo.to_string(),
        local_dir: dir.display().to_string(),
        files,
        entry_path: entry_path.map(|p| p.display().to_string()),
    })
}

fn verify_sha256(path: &Path, expected: &str) -> Result<(), String> {
    let mut context = ring::digest::Context::new(&ring::digest::SHA256);
    let read_error = |error| format!("cannot verify {}: {error}", path.display());
    let mut file = File::open(path).map_err(read_error)?;
    let mut buffer = [0; 64 * 1024];
    loop {
        let count = file.read(&mut buffer).map_err(read_error)?;
        if count == 0 {
            break;
        }
        context.update(&buffer[..count]);
    }
    let actual: String = context
        .finish()
        .as_ref()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    if !actual.eq_ignore_ascii_case(expected) {
        return Err(format!("SHA-256 mismatch for {}", path.display()));
    }
    Ok(())
}

fn find_entry_in_files(dir: &Path, files: &[String]) -> Option<PathBuf> {
    for file in files {
        let parts: Vec<&str> = file.split('/').collect();
        if parts.len() >= 2 {
            let top = parts[0];
            if top.ends_with(".mlpackage") || top.ends_with(".mlmodelc") {
                return Some(dir.join(top));
            }
            if parts
                .iter()
                .any(|p| p.ends_with(".mlmodelc") || p.ends_with(".mlpackage"))
            {
                // First component directory holding the bundle.
                for (i, p) in parts.iter().enumerate() {
                    if p.ends_with(".mlmodelc") || p.ends_with(".mlpackage") {
                        return Some(dir.join(parts[..=i].join("/")));
                    }
                }
            }
        }
        let low = file.to_lowercase();
        if low.ends_with(".mlmodel") || low.ends_with(".onnx") || low.ends_with(".xml") {
            return Some(dir.join(file));
        }
    }
    None
}

/// Find the runnable model artifact inside a downloaded/cached model directory.
pub fn find_auto_model_path(dir: &Path) -> Option<PathBuf> {
    let Ok(entries) = fs::read_dir(dir) else {
        return None;
    };
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    paths.sort();
    for p in &paths {
        if is_artifact(p) {
            return Some(p.clone());
        }
    }
    for p in &paths {
        if p.is_dir()
            && let Some(found) = find_auto_model_path(p)
        {
            return Some(found);
        }
    }
    None
}

fn is_artifact(path: &Path) -> bool {
    let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
    let low = name.to_lowercase();
    (path.is_dir() && (low.ends_with(".mlpackage") || low.ends_with(".mlmodelc")))
        || (path.is_file()
            && (low.ends_with(".mlmodel") || low.ends_with(".onnx") || low.ends_with(".xml")))
}

/// Pull a model via local Ollama's `/api/pull` endpoint.
pub fn ollama_pull(tag: &str, base_url: &str) -> Result<(), String> {
    let url = format!("{}/api/pull", base_url.trim_end_matches('/'));
    let payload = serde_json::json!({ "model": tag, "stream": true });
    let response = ureq::post(&url)
        .timeout(Duration::from_secs(3600))
        .set("Content-Type", "application/json")
        .send_string(&payload.to_string())
        .map_err(|e| format!("POST {url} failed: {e}"))?;
    let reader = BufReader::new(response.into_reader());
    for line in reader.lines() {
        let line = line.map_err(|e| format!("reading Ollama pull stream failed: {e}"))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(value) = serde_json::from_str::<serde_json::Value>(trimmed)
            && let Some(err) = value.get("error").and_then(|v| v.as_str())
        {
            return Err(format!("Ollama pull failed for {tag}: {err}"));
        }
    }
    Ok(())
}

/// Scan installed models: downloaded bundles under `models_dir` + running Ollama tags.
#[derive(Debug, Clone, Default)]
pub struct InstalledIndex {
    pub repo_ids: BTreeSet<String>,
    pub ollama_tags: BTreeSet<String>,
    pub dirs: BTreeMap<String, PathBuf>,
}

impl InstalledIndex {
    pub fn scan(models_dir: &Path) -> Self {
        let mut idx = Self::default();
        let Ok(entries) = fs::read_dir(models_dir) else {
            return idx;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            let name = entry.file_name().to_string_lossy().to_string();
            if name.starts_with(".npulab-pull-") {
                continue;
            }
            if let Some((org, repo)) = name.split_once("--") {
                let repo_id = format!("{org}/{repo}");
                idx.repo_ids.insert(repo_id.clone());
                idx.dirs.insert(repo_id, path);
            }
        }
        idx
    }

    pub fn with_ollama_tags(mut self, tags: Vec<String>) -> Self {
        for t in tags {
            self.ollama_tags.insert(t);
        }
        self
    }

    pub fn detect_live(models_dir: &Path, ollama_url: &str) -> Self {
        let tags = ollama::list_models(ollama_url)
            .map(|m| m.into_iter().map(|x| x.name).collect())
            .unwrap_or_default();
        Self::scan(models_dir).with_ollama_tags(tags)
    }

    pub fn is_installed(&self, repo_or_id: &str) -> bool {
        self.repo_ids.contains(repo_or_id)
            || self.ollama_tags.contains(repo_or_id)
            || self
                .ollama_tags
                .iter()
                .any(|t| t.starts_with(&format!("{repo_or_id}:")))
    }

    /// Mark rows installed in place (matches repo_id, id, or Ollama tag).
    pub fn mark_rows(&self, rows: &mut [CatalogRow]) {
        for row in rows {
            if self.is_installed(&row.repo_id) || self.is_installed(&row.id) {
                row.installed = true;
            }
        }
    }

    /// Resolve the local model directory for a repo id.
    pub fn resolve_dir(&self, repo_or_id: &str) -> Option<PathBuf> {
        self.dirs.get(repo_or_id).cloned()
    }

    /// Resolve the runnable artifact path (for `bench-npu --auto-path`).
    pub fn resolve_auto_path(&self, repo_or_id: &str) -> Option<PathBuf> {
        let dir = self.resolve_dir(repo_or_id)?;
        find_auto_model_path(&dir)
    }

    pub fn len(&self) -> usize {
        self.repo_ids.len() + self.ollama_tags.len()
    }

    pub fn is_empty(&self) -> bool {
        self.repo_ids.is_empty() && self.ollama_tags.is_empty()
    }
}
