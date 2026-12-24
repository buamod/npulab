use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::hardware::{NpuVendor, SystemProfile};
use crate::unified::{CatalogRow, RowSource};

/// One repository returned by the Hugging Face Hub search API.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HfRepo {
    pub id: String,
    #[serde(default)]
    pub author: Option<String>,
    #[serde(rename = "createdAt", default)]
    pub created_at: Option<String>,
    #[serde(default)]
    pub downloads: Option<u64>,
    #[serde(default)]
    pub likes: Option<u64>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub pipeline_tag: Option<String>,
}

/// Client abstraction so remote search can be tested offline.
pub trait RemoteSearchClient {
    fn search(&self, query: &str, limit: usize) -> Result<String, String>;
}

/// Live Hugging Face Hub API client (pure-Rust HTTPS).
#[derive(Debug, Clone, Copy, Default)]
pub struct LiveHfSearchClient;

impl RemoteSearchClient for LiveHfSearchClient {
    fn search(&self, query: &str, limit: usize) -> Result<String, String> {
        let url = format!(
            "https://huggingface.co/api/models?search={}&limit={}&full=false",
            encode_query(query),
            limit.clamp(1, 100)
        );
        crate::runtime::http_get(&url, 10)
    }
}

/// Percent-encode a query string for the HF search API.
pub fn encode_query(raw: &str) -> String {
    let mut out = String::new();
    for b in raw.trim().bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char)
            }
            b' ' => out.push_str("%20"),
            other => out.push_str(&format!("%{other:02X}")),
        }
    }
    out
}

/// Parse a Hugging Face Hub search JSON response.
pub fn parse_hf_search_json(json: &str) -> Result<Vec<HfRepo>, String> {
    let repos: Vec<HfRepo> =
        serde_json::from_str(json).map_err(|e| format!("invalid HF search JSON: {e}"))?;
    Ok(repos)
}

/// Classified kind of a discovered repository.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RepoKind {
    Npu,
    Llm,
}

/// A remote model scored against the current hardware and ready for display/saving.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiscoveredModel {
    pub repo_id: String,
    pub kind: RepoKind,
    pub framework: String,
    pub task: Option<String>,
    pub npu_use_case: Option<String>,
    pub row: CatalogRow,
}

fn sanitize_id(raw: &str) -> String {
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    let trimmed = out.trim_matches('-').to_string();
    trimmed.chars().take(64).collect()
}

fn lower_joined(repo: &HfRepo) -> String {
    let tags = repo.tags.join(" ").to_lowercase();
    format!(
        "{} {} {}",
        repo.id.to_lowercase(),
        tags,
        repo.pipeline_tag.clone().unwrap_or_default().to_lowercase()
    )
}

fn classify_framework(repo: &HfRepo) -> (RepoKind, &'static str) {
    let low = lower_joined(repo);
    let author = repo
        .author
        .clone()
        .or_else(|| repo.id.split('/').next().map(|s| s.to_string()))
        .unwrap_or_default()
        .to_lowercase();
    if low.contains("openvino") || author == "openvino" {
        return (RepoKind::Npu, "openvino");
    }
    if author == "qualcomm" || low.contains("qnn") || low.contains("hexagon") {
        return (RepoKind::Npu, "qnn");
    }
    if author == "amd"
        && (low.contains("ryzen")
            || low.contains("xdna")
            || low.contains("npu")
            || low.contains("rai"))
    {
        return (RepoKind::Npu, "ryzen_ai");
    }
    if low.contains("coreml") || low.contains("core ml") || low.contains("anemll") {
        return (RepoKind::Npu, "coreml");
    }
    if low.contains("mlx") || author == "mlx-community" {
        return (RepoKind::Llm, "mlx");
    }
    (RepoKind::Llm, "gguf")
}

fn classify_npu_task(low: &str) -> (&'static str, &'static str) {
    if any_of(low, &["anemll"]) {
        return ("text_generation", "npu_embed");
    }
    if any_of(
        low,
        &[
            "whisper",
            "whisperkit",
            "speech",
            "transcribe",
            "parakeet",
            "zipformer",
            "silero",
            "vad",
            "audio",
        ],
    ) {
        if any_of(low, &["tts", "kokoro", "vits"]) {
            return ("tts", "npu_speech");
        }
        return ("speech_to_text", "npu_speech");
    }
    if any_of(
        low,
        &[
            "stable-diffusion",
            "sdxl",
            "sd3",
            "lcm",
            "dreamshaper",
            "diffusion",
            "flux",
        ],
    ) {
        return ("image_gen", "npu_image");
    }
    if any_of(low, &["esrgan", "upscale", "super-resolution", "swin2sr"]) {
        return ("upscaling", "npu_image");
    }
    if any_of(
        low,
        &[
            "embed",
            "minilm",
            "bge-",
            "bert",
            "classifier",
            "toxicity",
            "sentiment",
            "roberta",
        ],
    ) {
        return ("embedding", "npu_embed");
    }
    if any_of(low, &["segment", "deeplab"]) {
        return ("segmentation", "npu_vision");
    }
    if any_of(low, &["depth"]) {
        return ("depth", "npu_vision");
    }
    if any_of(low, &["ocr", "trocr", "ppocr"]) {
        return ("ocr", "npu_vision");
    }
    if any_of(low, &["yolo", "detr", "detect", "grounding"]) {
        return ("detection", "npu_vision");
    }
    ("classification", "npu_vision")
}

fn classify_llm_use_case(low: &str) -> &'static str {
    if any_of(low, &["embed", "bge-", "minilm", "nomic-embed"]) {
        return "embedding";
    }
    if any_of(low, &["codestral", "coder", "codeqwen", "starcoder"]) {
        return "coder";
    }
    if any_of(low, &["cyber", "security", "seclog", "ctf", "pentest"]) {
        return "cyber";
    }
    if any_of(low, &["reason", "r1", "thinking", "think", "qvq"]) {
        return "reasoning";
    }
    if any_of(low, &["vl", "vision", "llava", "gemma-3"]) {
        return "multimodal";
    }
    "chat"
}

fn any_of(hay: &str, needles: &[&str]) -> bool {
    needles.iter().any(|n| hay.contains(n))
}

/// Parse a parameter count from a model name, e.g. `Qwen3-8B` → 8.0, `8x7b` → 56/7, `30b-a3b` → 30/3.
pub fn parse_params_from_name(name: &str) -> (f64, f64) {
    let bytes = name.to_ascii_lowercase().into_bytes();
    let mut total: Option<f64> = None;
    let mut active: Option<f64> = None;
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'b' && i > 0 {
            // Scan backwards over digits / '.'
            let mut start = i;
            while start > 0 && (bytes[start - 1].is_ascii_digit() || bytes[start - 1] == b'.') {
                start -= 1;
            }
            if start < i {
                let num_str = std::str::from_utf8(&bytes[start..i]).unwrap_or("");
                if let Ok(num) = num_str.parse::<f64>() {
                    if start >= 2 && bytes[start - 1] == b'a' {
                        active = Some(num);
                    } else if start >= 2 && bytes[start - 1] == b'x' {
                        // e.g. 8x7b
                        let mut s2 = start - 1;
                        while s2 > 0 && (bytes[s2 - 1].is_ascii_digit() || bytes[s2 - 1] == b'.') {
                            s2 -= 1;
                        }
                        if s2 < start - 1
                            && let Ok(n2) = std::str::from_utf8(&bytes[s2..start - 1])
                                .unwrap_or("")
                                .parse::<f64>()
                        {
                            total = Some(n2 * num);
                            active = Some(num);
                        }
                    } else if total.is_none() {
                        total = Some(num);
                    }
                }
            }
        }
        i += 1;
    }
    let t = total.unwrap_or(7.0).max(0.05);
    let a = active.unwrap_or(t).min(t).max(0.05);
    (t, a)
}

fn clamp_quality(raw: f64) -> f64 {
    raw.clamp(50.0, 82.0)
}

/// Score a discovered repository against the current hardware.
pub fn score_discovered(repo: &HfRepo, profile: &SystemProfile) -> DiscoveredModel {
    let low = lower_joined(repo);
    let (kind, framework) = classify_framework(repo);
    let author = repo
        .author
        .clone()
        .or_else(|| repo.id.split('/').next().map(|s| s.to_string()))
        .unwrap_or_else(|| "unknown".to_string());
    let repo_name = repo.id.split('/').nth(1).unwrap_or(&repo.id).to_string();
    let id = sanitize_id(&repo.id);
    let budget_mb = crate::npu::score::npu_memory_budget_mb(profile).max(1.0);
    let (params_total, params_active) = parse_params_from_name(&repo_name);
    let downloads = repo.downloads.unwrap_or(0) as f64;
    let likes = repo.likes.unwrap_or(0) as f64;
    let pop_bonus = (downloads.max(1.0).log10() * 2.0).min(12.0) + (likes / 200.0).min(4.0);
    let date = repo
        .created_at
        .clone()
        .map(|s| s.chars().take(10).collect())
        .unwrap_or_else(|| "-".to_string());

    let (
        task,
        npu_use_case,
        accel,
        framework_label,
        quality,
        speed_score,
        fit_score,
        hw_match,
        size_mb,
    ) = if kind == RepoKind::Npu {
        let (task, uc) = classify_npu_task(&low);
        let (accel, framework_label) = match framework {
            "coreml" => ("ANE/CoreML", "coreml"),
            "openvino" => ("Intel NPU", "openvino"),
            "qnn" => ("Qualcomm Hexagon", "qnn"),
            _ => ("AMD XDNA", "ryzen_ai"),
        };
        let size_mb = (25.0 + params_total * 65.0).min(3200.0);
        let quality = clamp_quality(58.0 + pop_bonus);
        let hw_match = match framework {
            "coreml" => profile.npu.vendor == NpuVendor::AppleAne && profile.npu.coreml_available,
            "openvino" => profile.npu.vendor == NpuVendor::IntelNpu,
            "qnn" => profile.npu.vendor == NpuVendor::QualcommHexagon,
            _ => profile.npu.vendor == NpuVendor::AmdXdna,
        };
        let target: f64 = match uc {
            "npu_vision" => 15.0,
            "npu_speech" => 40.0,
            "npu_image" => 1500.0,
            _ => 8.0,
        };
        let est_latency: f64 = match uc {
            "npu_vision" => 4.0,
            "npu_speech" => 12.0,
            "npu_image" => 900.0,
            _ => 3.0,
        };
        let speed = ((target / est_latency) * 100.0).clamp(0.0, 100.0);
        let util = size_mb / budget_mb;
        let fit = if hw_match && util <= 0.70 {
            100.0
        } else if hw_match && util <= 0.98 {
            70.0
        } else if util <= 0.98 {
            if profile.backend.is_gpu() { 55.0 } else { 35.0 }
        } else {
            0.0
        };
        (
            Some(task.to_string()),
            Some(uc.to_string()),
            accel.to_string(),
            framework_label.to_string(),
            quality,
            speed,
            fit,
            if hw_match { 100.0 } else { 20.0 },
            size_mb,
        )
    } else {
        let use_case = classify_llm_use_case(&low);
        let size_mb = (params_total * 650.0).max(50.0);
        let util = size_mb / budget_mb;
        let quality = clamp_quality(48.0 + pop_bonus * 0.8).min(65.0);
        let est_tps = (420.0 / (params_active * 0.62).max(0.5)).clamp(2.0, 140.0);
        let speed = ((est_tps / 35.0) * 100.0).clamp(0.0, 100.0);
        let fit = if util <= 0.75 {
            100.0
        } else if util <= 0.85 {
            80.0
        } else if util <= 0.98 {
            55.0
        } else {
            0.0
        };
        (
            None,
            Some(use_case.to_string()),
            "GPU".to_string(),
            framework.to_string(),
            quality,
            speed,
            fit,
            20.0,
            size_mb,
        )
    };

    let wrong_runtime = kind == RepoKind::Npu
        && hw_match != 100.0
        && !(framework == "coreml" && profile.npu.coreml_available);
    let fits = size_mb <= budget_mb * 0.98;
    let runnable = fits && !wrong_runtime;
    let native = kind == RepoKind::Npu && hw_match == 100.0 && runnable;
    let fit_badge = if wrong_runtime {
        "Other runtime".to_string()
    } else if !runnable {
        "Too Tight".to_string()
    } else if kind == RepoKind::Npu {
        if native {
            let util = size_mb / budget_mb;
            if util <= 0.40 {
                "Perfect".to_string()
            } else if util <= 0.70 {
                "Good".to_string()
            } else {
                "Marginal".to_string()
            }
        } else if profile.backend.is_gpu() {
            "GPU fallback".to_string()
        } else {
            "CPU only".to_string()
        }
    } else {
        let util = size_mb / budget_mb;
        if util <= 0.60 {
            "Perfect".to_string()
        } else if util <= 0.85 {
            "Good".to_string()
        } else {
            "Marginal".to_string()
        }
    };
    let composite = if !runnable {
        0.0
    } else {
        0.40 * quality + 0.30 * speed_score + 0.20 * fit_score + 0.10 * hw_match
    };
    let speed_display = if kind == RepoKind::Npu {
        let lat: f64 = match npu_use_case.as_deref() {
            Some("npu_vision") => 4.0,
            Some("npu_speech") => 12.0,
            Some("npu_image") => 900.0,
            _ => 3.0,
        };
        format!("{:.1} inf/s", 1000.0 / lat)
    } else {
        let est_tps = (420.0 / (params_active * 0.62).max(0.5)).clamp(2.0, 140.0);
        format!("{est_tps:.1} tok/s")
    };
    let use_case = npu_use_case
        .clone()
        .unwrap_or_else(|| classify_llm_use_case(&low).to_string());
    let run_command = if kind == RepoKind::Npu {
        format!(
            "npulab pull {} && npulab bench-npu {} --auto-path",
            repo.id, id
        )
    } else {
        format!(
            "npulab pull {} && ollama run {}",
            repo.id,
            repo_name.to_lowercase()
        )
    };
    let row = CatalogRow {
        id,
        repo_id: repo.id.clone(),
        name: repo_name.replace(['-', '_'], " "),
        provider: author.clone(),
        family: author,
        accel,
        framework: framework_label,
        params_or_size: format!("{params_total:.1}B"),
        score: composite,
        speed_display,
        quant_or_unit: "AUTO".to_string(),
        disk_display: if size_mb >= 1024.0 {
            format!("{:.1} GB", size_mb / 1024.0)
        } else {
            format!("{size_mb:.0} MB")
        },
        mem_pct: (size_mb / budget_mb * 100.0).min(999.0),
        ctx_or_input: task.unwrap_or_else(|| use_case.clone()),
        date,
        fit_badge,
        runnable_on_host: runnable,
        native_on_host_npu: native,
        use_case,
        source: RowSource::SavedRemote,
        installed: false,
        run_command,
        quality,
        speed_score,
        fit_score,
        context_or_hw_score: hw_match,
        confidence: "unverified".to_string(),
    };
    DiscoveredModel {
        repo_id: repo.id.clone(),
        kind,
        framework: framework_label_for_row(&row),
        task: row_ctx_task(&row, kind),
        npu_use_case,
        row,
    }
}

fn framework_label_for_row(row: &CatalogRow) -> String {
    row.framework.clone()
}

fn row_ctx_task(row: &CatalogRow, kind: RepoKind) -> Option<String> {
    if kind == RepoKind::Npu {
        Some(row.ctx_or_input.clone())
    } else {
        None
    }
}

/// Search the remote hub and score hits, excluding IDs already in the local catalog.
pub fn search_remote(
    query: &str,
    limit: usize,
    client: &dyn RemoteSearchClient,
    profile: &SystemProfile,
    existing_ids: &BTreeSet<String>,
) -> Result<Vec<DiscoveredModel>, String> {
    let raw = client.search(query, limit)?;
    let repos = parse_hf_search_json(&raw)?;
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for repo in repos {
        let scored = score_discovered(&repo, profile);
        if existing_ids.contains(&scored.row.id) || !seen.insert(scored.row.id.clone()) {
            continue;
        }
        out.push(scored);
        if out.len() >= limit {
            break;
        }
    }
    Ok(out)
}

/// User-saved discovered models merged into the local catalog.
#[derive(Debug, Clone, Default)]
pub struct SavedModelsStore {
    pub path: PathBuf,
    pub models: Vec<DiscoveredModel>,
}

impl SavedModelsStore {
    pub fn default_path() -> PathBuf {
        if let Ok(custom) = std::env::var("NPULAB_SAVED_MODELS_FILE")
            && !custom.trim().is_empty()
        {
            return PathBuf::from(custom);
        }
        let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
        PathBuf::from(home)
            .join(".config")
            .join("npulab")
            .join("saved_models.json")
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        if !path.exists() {
            return Ok(Self {
                path: path.to_path_buf(),
                models: Vec::new(),
            });
        }
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("failed to read saved models {}: {e}", path.display()))?;
        if raw.trim().is_empty() {
            return Ok(Self {
                path: path.to_path_buf(),
                models: Vec::new(),
            });
        }
        let models: Vec<DiscoveredModel> = match serde_json::from_str(&raw) {
            Ok(models) => models,
            Err(e) => {
                let moved = crate::store::quarantine_corrupt(path)?;
                return Err(format!(
                    "invalid saved models JSON {} (moved to {}): {e}",
                    path.display(),
                    moved.display()
                ));
            }
        };
        Ok(Self {
            path: path.to_path_buf(),
            models,
        })
    }

    pub fn save(&self) -> Result<(), String> {
        if let Some(parent) = self.path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
        }
        let json = serde_json::to_string_pretty(&self.models)
            .map_err(|e| format!("failed to serialize saved models: {e}"))?;
        crate::store::write_atomic(&self.path, &json)
    }

    pub fn add(&mut self, model: DiscoveredModel) {
        if let Some(existing) = self.models.iter_mut().find(|m| m.repo_id == model.repo_id) {
            *existing = model;
        } else {
            self.models.push(model);
        }
    }

    pub fn rows(&self) -> Vec<CatalogRow> {
        self.models.iter().map(|m| m.row.clone()).collect()
    }

    pub fn len(&self) -> usize {
        self.models.len()
    }

    pub fn is_empty(&self) -> bool {
        self.models.is_empty()
    }
}
