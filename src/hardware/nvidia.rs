use super::npu::NpuStatus;
use super::types::{Backend, BandwidthSource, SystemProfile, lookup_bandwidth};

#[derive(Debug, Clone, PartialEq)]
pub struct GpuInfo {
    pub name: String,
    pub memory_total_mb: f64,
}

/// Parse `nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits`.
pub fn parse_nvidia_smi_csv(output: &str) -> Result<Vec<GpuInfo>, String> {
    let mut gpus = Vec::new();
    for line in output.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split(',');
        let name = parts
            .next()
            .ok_or_else(|| format!("bad nvidia-smi line: {line:?}"))?
            .trim()
            .to_string();
        let mem_raw = parts
            .next()
            .ok_or_else(|| format!("missing memory in nvidia-smi line: {line:?}"))?
            .trim();
        let memory_total_mb: f64 = mem_raw
            .parse()
            .map_err(|_| format!("bad memory value {mem_raw:?} in nvidia-smi line"))?;
        gpus.push(GpuInfo {
            name,
            memory_total_mb,
        });
    }
    if gpus.is_empty() {
        return Err("no NVIDIA GPUs reported by nvidia-smi".to_string());
    }
    Ok(gpus)
}

/// Build a CUDA profile from parsed GPUs and host info.
pub fn build_nvidia_profile(
    gpus: &[GpuInfo],
    cpu_cores_total: u32,
    ram_total_gb: f64,
    arch: &str,
) -> SystemProfile {
    let vram_gb: f64 = gpus.iter().map(|g| g.memory_total_mb / 1024.0).sum();
    let gpu_name = gpus
        .iter()
        .map(|g| g.name.as_str())
        .collect::<Vec<_>>()
        .join(" + ");
    let first = &gpus[0];
    let (bw, src) = match lookup_bandwidth(&first.name, None) {
        Some(b) => (b, BandwidthSource::Table),
        None => (
            Backend::Cuda.fallback_bandwidth_gbps(),
            BandwidthSource::Fallback,
        ),
    };
    SystemProfile {
        chip_name: format!("Host CPU ({arch})"),
        arch: arch.to_string(),
        cpu_cores_total,
        cpu_cores_perf: None,
        ram_total_gb,
        ram_available_gb: ram_total_gb,
        gpu_name,
        gpu_cores: None,
        gpu_count: gpus.len() as u32,
        vram_pool_gb: vram_gb,
        unified_memory: false,
        backend: Backend::Cuda,
        ane_present: false,
        npu: NpuStatus::none(),
        memory_bandwidth_gbps: bw,
        bandwidth_source: src,
    }
}
