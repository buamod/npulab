use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::hardware::SystemProfile;
use crate::npu::ComputeUnit;
use crate::npu::score::NpuBenchLookup;
use crate::runtime::coreml::{CoreMlRunner, CoreMlUnitResult, bench_coreml};

/// One persisted NPU benchmark measurement (runtime = "coreml").
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NpuBenchRecord {
    pub hardware_fingerprint: String,
    pub model_id: String,
    pub runtime: String,
    pub compute_unit: ComputeUnit,
    pub median_latency_ms: f64,
    pub throughput_ips: f64,
    pub iterations: u32,
    pub measured_at_unix: u64,
}

impl NpuBenchRecord {
    pub fn key(&self) -> (&str, &str, &str, &str) {
        (
            self.hardware_fingerprint.as_str(),
            self.model_id.as_str(),
            self.runtime.as_str(),
            self.compute_unit.label(),
        )
    }
}

/// Persisted NPU benchmark store.
#[derive(Debug, Clone, Default)]
pub struct NpuBenchStore {
    pub path: PathBuf,
    pub records: Vec<NpuBenchRecord>,
}

impl NpuBenchStore {
    /// `$NPULAB_NPU_BENCH_FILE`, else `~/.config/npulab/npu_benchmarks.v2.json`.
    pub fn default_path() -> PathBuf {
        if let Ok(custom) = std::env::var("NPULAB_NPU_BENCH_FILE")
            && !custom.trim().is_empty()
        {
            return PathBuf::from(custom);
        }
        let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
        PathBuf::from(home)
            .join(".config")
            .join("npulab")
            .join("npu_benchmarks.v2.json")
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        if !path.exists() {
            return Ok(Self {
                path: path.to_path_buf(),
                records: Vec::new(),
            });
        }
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("failed to read NPU benchmarks {}: {e}", path.display()))?;
        if raw.trim().is_empty() {
            return Ok(Self {
                path: path.to_path_buf(),
                records: Vec::new(),
            });
        }
        let records: Vec<NpuBenchRecord> = match serde_json::from_str(&raw) {
            Ok(records) => records,
            Err(e) => {
                let moved = crate::store::quarantine_corrupt(path)?;
                return Err(format!(
                    "invalid NPU benchmarks JSON {} (moved to {}): {e}",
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

    pub fn load_default() -> Result<Self, String> {
        Self::load(&Self::default_path())
    }

    pub fn save(&self) -> Result<(), String> {
        if let Some(parent) = self.path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
        }
        let json = serde_json::to_string_pretty(&self.records)
            .map_err(|e| format!("failed to serialize NPU benchmarks: {e}"))?;
        crate::store::write_atomic(&self.path, &json)
    }

    pub fn upsert(&mut self, record: NpuBenchRecord) {
        if let Some(existing) = self.records.iter_mut().find(|r| r.key() == record.key()) {
            *existing = record;
        } else {
            self.records.push(record);
        }
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }
}

impl NpuBenchLookup for NpuBenchStore {
    fn measured_latency_ms(&self, fp: &str, model_id: &str, compute_unit: &str) -> Option<f64> {
        self.records
            .iter()
            .find(|r| {
                r.runtime == "coreml"
                    && r.hardware_fingerprint == fp
                    && r.model_id == model_id
                    && r.compute_unit.label() == compute_unit
            })
            .map(|r| r.median_latency_ms)
    }
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Build a persisted NPU benchmark record from one Core ML unit result.
pub fn build_npu_record(
    profile: &SystemProfile,
    model_id: &str,
    result: &CoreMlUnitResult,
) -> NpuBenchRecord {
    NpuBenchRecord {
        hardware_fingerprint: profile.fingerprint(),
        model_id: model_id.to_string(),
        runtime: "coreml".to_string(),
        compute_unit: result.compute_unit,
        median_latency_ms: result.median_latency_ms,
        throughput_ips: if result.median_latency_ms > 0.0 {
            1000.0 / result.median_latency_ms
        } else {
            0.0
        },
        iterations: result.iterations,
        measured_at_unix: unix_now(),
    }
}

/// Run the Core ML benchmark for a model path and return persistable records.
pub fn benchmark_npu_model(
    profile: &SystemProfile,
    model_id: &str,
    model_path: &Path,
    units: &[ComputeUnit],
    iterations: u32,
    warmup: u32,
    runner: &dyn CoreMlRunner,
) -> Result<Vec<NpuBenchRecord>, String> {
    let results = bench_coreml(model_path, units, iterations, warmup, runner)?;
    Ok(results
        .iter()
        .map(|r| build_npu_record(profile, model_id, r))
        .collect())
}

/// Upsert records into a store and persist them.
pub fn record_npu_benchmarks(
    store: &mut NpuBenchStore,
    records: Vec<NpuBenchRecord>,
) -> Result<(), String> {
    for r in records {
        store.upsert(r);
    }
    store.save()
}
