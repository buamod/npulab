use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::catalog::Model;
use crate::fit::Quantization;
use crate::hardware::SystemProfile;
use crate::runtime::{self, DEFAULT_LLAMACPP_URL, DEFAULT_OLLAMA_URL, RuntimeMeasurement};
use crate::score::BenchLookup;

/// Default deterministic benchmark prompt.
pub const DEFAULT_BENCH_PROMPT: &str =
    "Explain what a neural processing unit is in exactly one sentence.";

/// One persisted benchmark measurement.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchRecord {
    pub hardware_fingerprint: String,
    pub model_id: String,
    pub ollama_tag: String,
    pub quantization: String,
    pub context: u64,
    pub tps: f64,
    pub prompt_tps: Option<f64>,
    pub runtime: String,
    pub measured_at_unix: u64,
}

impl BenchRecord {
    pub fn key(&self) -> (&str, &str, &str, u64) {
        (
            self.hardware_fingerprint.as_str(),
            self.model_id.as_str(),
            self.quantization.as_str(),
            self.context,
        )
    }
}

/// Which runtime to benchmark against.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BenchRuntime {
    Ollama,
    LlamaCpp,
}

impl BenchRuntime {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_lowercase().as_str() {
            "ollama" => Ok(BenchRuntime::Ollama),
            "llama.cpp" | "llamacpp" | "llama-server" => Ok(BenchRuntime::LlamaCpp),
            other => Err(format!(
                "unknown runtime {other:?} (expected ollama or llama.cpp)"
            )),
        }
    }
}

/// Persisted benchmark store.
#[derive(Debug, Clone, Default)]
pub struct BenchStore {
    pub path: PathBuf,
    pub records: Vec<BenchRecord>,
}

impl BenchStore {
    /// Default path: `$NPULAB_BENCH_FILE`, else `~/.config/npulab/benchmarks.v2.json`.
    pub fn default_path() -> PathBuf {
        if let Ok(custom) = std::env::var("NPULAB_BENCH_FILE")
            && !custom.trim().is_empty()
        {
            return PathBuf::from(custom);
        }
        let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
        PathBuf::from(home)
            .join(".config")
            .join("npulab")
            .join("benchmarks.v2.json")
    }

    /// Load records from a path. Missing file → empty store.
    pub fn load(path: &Path) -> Result<Self, String> {
        if !path.exists() {
            return Ok(Self {
                path: path.to_path_buf(),
                records: Vec::new(),
            });
        }
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("failed to read benchmarks {}: {e}", path.display()))?;
        if raw.trim().is_empty() {
            return Ok(Self {
                path: path.to_path_buf(),
                records: Vec::new(),
            });
        }
        let records: Vec<BenchRecord> = match serde_json::from_str(&raw) {
            Ok(records) => records,
            Err(e) => {
                let moved = crate::store::quarantine_corrupt(path)?;
                return Err(format!(
                    "invalid benchmarks JSON {} (moved to {}): {e}",
                    path.display(),
                    moved.display()
                ));
            }
        };
        Ok(Self {
            path: path.to_path_buf(),
            records,
        })
    }

    /// Load from the default path.
    pub fn load_default() -> Result<Self, String> {
        Self::load(&Self::default_path())
    }

    /// Persist records as pretty JSON, creating parent directories.
    pub fn save(&self) -> Result<(), String> {
        if let Some(parent) = self.path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
        }
        let json = serde_json::to_string_pretty(&self.records)
            .map_err(|e| format!("failed to serialize benchmarks: {e}"))?;
        crate::store::write_atomic(&self.path, &json)
    }

    /// Insert or replace a record keyed by hardware + model + quant + context.
    pub fn upsert(&mut self, record: BenchRecord) {
        if let Some(existing) = self.records.iter_mut().find(|r| r.key() == record.key()) {
            *existing = record;
        } else {
            self.records.push(record);
        }
    }

    /// Number of stored measurements.
    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }
}

impl BenchLookup for BenchStore {
    fn measured_tps(&self, fp: &str, model_id: &str, quant: &str, context: u64) -> Option<f64> {
        self.records
            .iter()
            .find(|r| {
                r.hardware_fingerprint == fp
                    && r.model_id == model_id
                    && r.quantization == quant
                    && r.context == context
            })
            .map(|r| r.tps)
    }
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Build a record from a measurement and hardware/model context.
pub fn build_record(
    profile: &SystemProfile,
    model: &Model,
    quantization: Quantization,
    context: u64,
    measurement: &RuntimeMeasurement,
) -> BenchRecord {
    BenchRecord {
        hardware_fingerprint: profile.fingerprint(),
        model_id: model.id.clone(),
        ollama_tag: model.ollama_tag.clone(),
        quantization: quantization.label().to_string(),
        context,
        tps: measurement.tps,
        prompt_tps: measurement.prompt_tps,
        runtime: measurement.runtime.clone(),
        measured_at_unix: unix_now(),
    }
}

/// Confirm the loaded GGUF file is the requested model and return its quantization.
pub fn check_loaded_model(model: &Model, file_name: &str) -> Result<String, String> {
    let squash = |s: &str| -> String {
        s.chars()
            .filter(char::is_ascii_alphanumeric)
            .collect::<String>()
            .to_lowercase()
    };
    let file = squash(file_name);
    if !file.contains(&squash(&model.id)) && !file.contains(&squash(&model.name)) {
        return Err(format!(
            "llama-server has {file_name:?} loaded, which does not look like {}; load that model first",
            model.id
        ));
    }
    Quantization::LADDER
        .iter()
        .map(|q| q.label())
        .find(|label| file.contains(&squash(label)))
        .map(str::to_string)
        .ok_or_else(|| format!("cannot tell the quantization from the file name {file_name:?}"))
}

/// Run a benchmark against the chosen runtime and return the record.
pub fn run_benchmark(
    profile: &SystemProfile,
    model: &Model,
    quantization: Quantization,
    context: u64,
    runtime: BenchRuntime,
    base_url: &str,
    prompt: &str,
) -> Result<BenchRecord, String> {
    let (measurement, actual_quant, actual_context) = match runtime {
        BenchRuntime::Ollama => {
            let base = if base_url.is_empty() {
                DEFAULT_OLLAMA_URL
            } else {
                base_url
            };
            let actual = runtime::ollama::quantization(base, &model.ollama_tag)?;
            let measurement =
                runtime::ollama::generate(base, &model.ollama_tag, prompt, Some(context), 300)?;
            (measurement, actual, context)
        }
        BenchRuntime::LlamaCpp => {
            let base = if base_url.is_empty() {
                DEFAULT_LLAMACPP_URL
            } else {
                base_url
            };
            let loaded = runtime::llamacpp::loaded_model(base)?;
            let actual = check_loaded_model(model, &loaded.file_name)?;
            let measurement = runtime::llamacpp::benchmark(base, prompt, 300)?;
            (measurement, actual, loaded.context)
        }
    };
    let mut record = build_record(profile, model, quantization, actual_context, &measurement);
    record.quantization = actual_quant;
    Ok(record)
}

/// Record a benchmark result into the default store and persist it.
pub fn record_benchmark(store: &mut BenchStore, record: BenchRecord) -> Result<(), String> {
    store.upsert(record);
    store.save()
}
