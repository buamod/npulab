use serde::{Deserialize, Serialize};

use super::npu::NpuStatus;

/// Acceleration backend used for local inference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Backend {
    Metal,
    Cuda,
    Rocm,
    CpuArm,
    CpuX86,
}

impl Backend {
    pub fn label(self) -> &'static str {
        match self {
            Backend::Metal => "Metal (Apple GPU)",
            Backend::Cuda => "CUDA (NVIDIA)",
            Backend::Rocm => "ROCm (AMD)",
            Backend::CpuArm => "CPU (ARM)",
            Backend::CpuX86 => "CPU (x86)",
        }
    }

    pub fn is_gpu(self) -> bool {
        matches!(self, Backend::Metal | Backend::Cuda | Backend::Rocm)
    }

    pub fn fallback_bandwidth_gbps(self) -> f64 {
        match self {
            Backend::Metal => 100.0,
            Backend::Cuda => 400.0,
            Backend::Rocm => 400.0,
            Backend::CpuArm => 60.0,
            Backend::CpuX86 => 50.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BandwidthSource {
    Table,
    Fallback,
    Override,
}

/// Hardware profile used by the fit and score engines.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SystemProfile {
    pub chip_name: String,
    pub arch: String,
    pub cpu_cores_total: u32,
    pub cpu_cores_perf: Option<u32>,
    pub ram_total_gb: f64,
    pub ram_available_gb: f64,
    pub gpu_name: String,
    pub gpu_cores: Option<u32>,
    pub gpu_count: u32,
    /// Usable model memory pool in GB. Apple Silicon: RAM * 0.75 (macOS wired reserve).
    pub vram_pool_gb: f64,
    pub unified_memory: bool,
    pub backend: Backend,
    /// Neural Engine detected. Informational only: Ollama/llama.cpp don't run on the ANE.
    pub ane_present: bool,
    /// First-class neural accelerator capability (Apple ANE, Intel NPU, AMD XDNA, Qualcomm Hexagon).
    pub npu: NpuStatus,
    pub memory_bandwidth_gbps: f64,
    pub bandwidth_source: BandwidthSource,
}

/// User overrides for hardware values (CLI `--memory`, `--ram`, `--cpu-cores`, `--bandwidth`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Overrides {
    pub memory_gb: Option<f64>,
    pub ram_gb: Option<f64>,
    pub cpu_cores: Option<u32>,
    pub bandwidth_gbps: Option<f64>,
}

impl SystemProfile {
    /// Apply CLI overrides in place and refresh the hardware fingerprint.
    pub fn apply_overrides(&mut self, ov: &Overrides) {
        if let Some(ram) = ov.ram_gb {
            self.ram_total_gb = ram;
            self.ram_available_gb = ram.min(self.ram_available_gb.max(ram * 0.75));
            if self.unified_memory {
                self.vram_pool_gb = ram * 0.75;
            }
        }
        if let Some(mem) = ov.memory_gb {
            self.vram_pool_gb = mem;
        }
        if let Some(cores) = ov.cpu_cores {
            self.cpu_cores_total = cores;
        }
        if let Some(bw) = ov.bandwidth_gbps {
            self.memory_bandwidth_gbps = bw;
            self.bandwidth_source = BandwidthSource::Override;
        }
    }

    /// Stable hardware fingerprint used to key measured benchmarks.
    pub fn fingerprint(&self) -> String {
        let ane = if self.ane_present { "ane1" } else { "ane0" };
        format!(
            "{}|{}|{}|{}c|{:.1}GB|{}:{}g|{}GB/s|{}",
            self.chip_name,
            self.arch,
            self.backend.label(),
            self.cpu_cores_total,
            self.ram_total_gb,
            self.gpu_name,
            self.gpu_count,
            self.memory_bandwidth_gbps.round(),
            ane
        )
    }
}

/// Bandwidth lookup table (GB/s) for known Apple chips and GPUs.
pub fn lookup_bandwidth(name: &str, gpu_cores: Option<u32>) -> Option<f64> {
    let n = name.to_lowercase();
    // Apple Silicon configurations with multiple tiers.
    if let Some(chip) = n.strip_prefix("apple ") {
        return apple_bandwidth(chip, gpu_cores);
    }
    discrete_gpu_bandwidth(&n)
}

fn apple_bandwidth(chip: &str, gpu_cores: Option<u32>) -> Option<f64> {
    let n = chip;
    if n.contains("m4 max") {
        return Some(if gpu_cores.unwrap_or(32) >= 40 {
            546.0
        } else {
            410.0
        });
    }
    if n.contains("m4 pro") {
        return Some(273.0);
    }
    if n == "m4" {
        return Some(120.0);
    }
    if n.contains("m3 ultra") {
        return Some(800.0);
    }
    if n.contains("m3 max") {
        return Some(if gpu_cores.unwrap_or(40) >= 40 {
            400.0
        } else {
            300.0
        });
    }
    if n.contains("m3 pro") {
        return Some(150.0);
    }
    if n == "m3" {
        return Some(100.0);
    }
    if n.contains("m2 ultra") {
        return Some(800.0);
    }
    if n.contains("m2 max") {
        return Some(400.0);
    }
    if n.contains("m2 pro") {
        return Some(200.0);
    }
    if n == "m2" {
        return Some(100.0);
    }
    if n.contains("m1 ultra") {
        return Some(800.0);
    }
    if n.contains("m1 max") {
        return Some(400.0);
    }
    if n.contains("m1 pro") {
        return Some(200.0);
    }
    if n == "m1" {
        return Some(68.0);
    }
    None
}

fn discrete_gpu_bandwidth(n: &str) -> Option<f64> {
    // NVIDIA
    let entries: &[(&str, f64)] = &[
        ("rtx 5090", 1792.0),
        ("rtx 5080", 960.0),
        ("rtx 5070 ti", 896.0),
        ("rtx 5070", 672.0),
        ("rtx 4090", 1008.0),
        ("rtx 4080 super", 736.0),
        ("rtx 4080", 717.0),
        ("rtx 4070 ti super", 672.0),
        ("rtx 4070 ti", 504.0),
        ("rtx 4070 super", 504.0),
        ("rtx 4070", 504.0),
        ("rtx 4060 ti", 288.0),
        ("rtx 4060", 272.0),
        ("rtx 3090 ti", 1008.0),
        ("rtx 3090", 936.0),
        ("rtx 3080 ti", 912.0),
        ("rtx 3080", 760.0),
        ("rtx 3070 ti", 608.0),
        ("rtx 3070", 448.0),
        ("rtx 3060 ti", 448.0),
        ("rtx 3060", 360.0),
        ("rtx 2080 ti", 616.0),
        ("rtx 2080", 448.0),
        ("a100", 1555.0),
        ("h100", 3350.0),
        ("l40s", 864.0),
        ("a10", 600.0),
        // AMD
        ("rx 7900 xtx", 960.0),
        ("rx 7900 xt", 800.0),
        ("rx 7900 gre", 576.0),
        ("rx 7800 xt", 624.0),
        ("rx 7700 xt", 432.0),
        ("rx 7600", 288.0),
        ("rx 6900 xt", 512.0),
        ("rx 6800 xt", 512.0),
        ("rx 6700 xt", 384.0),
    ];
    for (needle, bw) in entries {
        if n.contains(needle) {
            return Some(*bw);
        }
    }
    None
}
