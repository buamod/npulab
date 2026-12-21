use super::npu::parse_apple_npu;
use super::types::{Backend, BandwidthSource, SystemProfile, lookup_bandwidth};

/// Parse a human memory string like `"36 GB"` into GB.
pub fn parse_memory_gb(raw: &str) -> Result<f64, String> {
    let cleaned = raw.trim();
    let mut parts = cleaned.split_whitespace();
    let number = parts
        .next()
        .ok_or_else(|| format!("empty memory string: {raw:?}"))?;
    let value: f64 = number
        .parse()
        .map_err(|_| format!("invalid memory number: {raw:?}"))?;
    let unit = parts.next().unwrap_or("GB").to_uppercase();
    let gb = match unit.as_str() {
        "GB" => value,
        "TB" => value * 1024.0,
        "MB" => value / 1024.0,
        _ => return Err(format!("unsupported memory unit in {raw:?}")),
    };
    Ok(gb)
}

/// Parse `system_profiler SPHardwareDataType -json`.
/// Returns `(chip_name, cpu_cores_total, cpu_cores_perf, ram_total_gb)`.
pub fn parse_sp_hardware_json(json: &str) -> Result<(String, u32, Option<u32>, f64), String> {
    let value: serde_json::Value =
        serde_json::from_str(json).map_err(|e| format!("invalid hardware JSON: {e}"))?;
    let item = value
        .get("SPHardwareDataType")
        .and_then(|v| v.as_array())
        .and_then(|a| a.first())
        .ok_or_else(|| "SPHardwareDataType array missing".to_string())?;

    let chip = item
        .get("chip_type")
        .and_then(|v| v.as_str())
        .or_else(|| item.get("machine_name").and_then(|v| v.as_str()))
        .ok_or_else(|| "chip_type missing".to_string())?
        .to_string();

    let mem_raw = item
        .get("physical_memory")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "physical_memory missing".to_string())?;
    let ram_gb = parse_memory_gb(mem_raw)?;

    // number_processors is like "proc 14:10:4" (total:perf:efficiency).
    let mut total = 0u32;
    let mut perf = None;
    if let Some(np) = item.get("number_processors").and_then(|v| v.as_str()) {
        let spec = np.trim_start_matches("proc").trim();
        let nums: Vec<u32> = spec
            .split(':')
            .filter_map(|p| p.trim().parse::<u32>().ok())
            .collect();
        if let Some(t) = nums.first() {
            total = *t;
        }
        if let Some(p) = nums.get(1) {
            perf = Some(*p);
        }
    }
    if total == 0 {
        total = item
            .get("number_processor_cores")
            .and_then(|v| v.as_u64())
            .or_else(|| {
                item.get("packages")
                    .and_then(|v| v.as_str())
                    .and_then(|s| s.split_whitespace().next())
                    .and_then(|s| s.parse::<u64>().ok())
            })
            .unwrap_or(1) as u32;
    }
    Ok((chip, total, perf, ram_gb))
}

/// Parse `system_profiler SPDisplaysDataType -json`.
/// Returns `(gpu_name, gpu_cores, metal_supported)`.
pub fn parse_sp_displays_json(json: &str) -> Result<(String, Option<u32>, bool), String> {
    let value: serde_json::Value =
        serde_json::from_str(json).map_err(|e| format!("invalid displays JSON: {e}"))?;
    let items = value
        .get("SPDisplaysDataType")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "SPDisplaysDataType array missing".to_string())?;
    for item in items {
        let name = item
            .get("sppci_model")
            .and_then(|v| v.as_str())
            .unwrap_or("Apple GPU")
            .to_string();
        let cores = item
            .get("sppci_cores")
            .and_then(|v| v.as_str())
            .and_then(|s| s.trim().parse::<u32>().ok());
        // Newer macOS reports `spdisplays_mtlgpufamilysupport` (e.g. "spdisplays_metal4");
        // older releases reported `spdisplays_metal` (e.g. "Metal 4").
        let metal = item
            .get("spdisplays_mtlgpufamilysupport")
            .and_then(|v| v.as_str())
            .map(|s| s.to_lowercase().contains("metal"))
            .or_else(|| {
                item.get("spdisplays_metal")
                    .and_then(|v| v.as_str())
                    .map(|s| {
                        !s.trim().is_empty()
                            && !s.eq_ignore_ascii_case("na")
                            && !s.eq_ignore_ascii_case("no")
                    })
            })
            .unwrap_or(false);
        if cores.is_some() || metal || !name.is_empty() {
            return Ok((name, cores, metal));
        }
    }
    Err("no display/GPU entries found".to_string())
}

/// Detect the Apple Neural Engine from `ioreg -l` / `ioreg -c ANEHWDevice` output.
pub fn parse_ioreg_ane(output: &str) -> bool {
    [
        "ANEHWDevice",
        "ANEDriver",
        "ANEScheduler",
        "ANEClientDevice",
    ]
    .iter()
    .any(|marker| output.contains(marker))
}

/// Build an Apple Silicon profile from raw probe outputs (pure; unit-testable).
pub fn build_apple_profile(
    hardware_json: &str,
    displays_json: &str,
    ioreg: &str,
    arch: &str,
) -> Result<SystemProfile, String> {
    let (chip_name, cpu_cores_total, cpu_cores_perf, ram_total_gb) =
        parse_sp_hardware_json(hardware_json)?;
    let (gpu_name, gpu_cores, metal) = parse_sp_displays_json(displays_json)?;
    let ane_present = parse_ioreg_ane(ioreg);
    // Fixture profiles describe Apple Silicon targets; live probing overrides
    // this with the actual host Core ML availability.
    let npu = parse_apple_npu(&chip_name, ioreg, true);
    let backend = if metal {
        Backend::Metal
    } else {
        Backend::CpuArm
    };
    let vram_pool_gb = ram_total_gb * 0.75;
    let (memory_bandwidth_gbps, bandwidth_source) = match lookup_bandwidth(&chip_name, gpu_cores) {
        Some(bw) => (bw, BandwidthSource::Table),
        None => (backend.fallback_bandwidth_gbps(), BandwidthSource::Fallback),
    };
    Ok(SystemProfile {
        chip_name,
        arch: arch.to_string(),
        cpu_cores_total,
        cpu_cores_perf,
        ram_total_gb,
        ram_available_gb: ram_total_gb * 0.75,
        gpu_name,
        gpu_cores,
        gpu_count: u32::from(backend.is_gpu()),
        vram_pool_gb,
        unified_memory: true,
        backend,
        ane_present,
        npu,
        memory_bandwidth_gbps,
        bandwidth_source,
    })
}
