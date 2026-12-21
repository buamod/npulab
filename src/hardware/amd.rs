use super::npu::NpuStatus;
use super::types::{Backend, BandwidthSource, SystemProfile, lookup_bandwidth};

/// One AMD GPU row parsed from `rocm-smi --showmeminfo vram --csv`.
#[derive(Debug, Clone, PartialEq)]
pub struct RocmGpu {
    pub device: String,
    pub vram_total_bytes: f64,
}

/// Parse `rocm-smi --showmeminfo vram --csv` output:
/// header line then rows like `card0,17163091968,123`.
pub fn parse_rocm_smi_csv(output: &str) -> Result<Vec<RocmGpu>, String> {
    let mut gpus = Vec::new();
    for line in output.lines() {
        let line = line.trim();
        if line.is_empty() || line.to_lowercase().starts_with("device") {
            continue;
        }
        let mut parts = line.split(',');
        let device = parts
            .next()
            .ok_or_else(|| format!("bad rocm-smi line: {line:?}"))?
            .trim()
            .to_string();
        let total_raw = parts
            .next()
            .ok_or_else(|| format!("missing VRAM total in rocm-smi line: {line:?}"))?
            .trim();
        let vram_total_bytes: f64 = total_raw
            .parse()
            .map_err(|_| format!("bad VRAM total {total_raw:?} in rocm-smi line"))?;
        gpus.push(RocmGpu {
            device,
            vram_total_bytes,
        });
    }
    if gpus.is_empty() {
        return Err("no AMD GPUs reported by rocm-smi".to_string());
    }
    Ok(gpus)
}

/// Build a ROCm profile from parsed GPUs and host info.
pub fn build_rocm_profile(
    gpus: &[RocmGpu],
    cpu_cores_total: u32,
    ram_total_gb: f64,
    arch: &str,
) -> SystemProfile {
    let vram_gb: f64 = gpus.iter().map(|g| g.vram_total_bytes / 1e9).sum();
    let gpu_name = "AMD GPU (ROCm)".to_string();
    let (bw, src) = (
        Backend::Rocm.fallback_bandwidth_gbps(),
        BandwidthSource::Fallback,
    );
    SystemProfile {
        chip_name: format!("Host CPU ({arch})"),
        arch: arch.to_string(),
        cpu_cores_total,
        cpu_cores_perf: None,
        ram_total_gb,
        ram_available_gb: ram_total_gb,
        gpu_name: gpu_name.clone(),
        gpu_cores: None,
        gpu_count: gpus.len() as u32,
        vram_pool_gb: vram_gb,
        unified_memory: false,
        backend: Backend::Rocm,
        ane_present: false,
        npu: NpuStatus::none(),
        memory_bandwidth_gbps: lookup_bandwidth(&gpu_name, None).unwrap_or(bw),
        bandwidth_source: src,
    }
}
