use std::process::Command;

use super::amd::{build_rocm_profile, parse_rocm_smi_csv};
use super::apple::build_apple_profile;
use super::npu::{NpuStatus, coreml_available, parse_other_npu};
use super::nvidia::{build_nvidia_profile, parse_nvidia_smi_csv};
use super::types::{Backend, BandwidthSource, SystemProfile};

/// Abstraction over command execution so detection can be tested without a GPU.
pub trait ProbeRunner {
    fn run(&self, program: &str, args: &[&str]) -> Result<String, String>;
}

/// Real OS command runner.
pub struct LiveProbeRunner;

impl ProbeRunner for LiveProbeRunner {
    fn run(&self, program: &str, args: &[&str]) -> Result<String, String> {
        let output = Command::new(program)
            .args(args)
            .output()
            .map_err(|e| format!("failed to run {program}: {e}"))?;
        if !output.status.success() {
            return Err(format!(
                "{program} exited with {}: {}",
                output.status,
                String::from_utf8_lossy(&output.stderr).trim()
            ));
        }
        Ok(String::from_utf8_lossy(&output.stdout).to_string())
    }
}

/// Host CPU/RAM via `sysinfo`.
fn host_info() -> (u32, f64, f64) {
    let mut sys = sysinfo::System::new_all();
    sys.refresh_memory();
    sys.refresh_cpu_all();
    let cores = sys.cpus().len().max(1) as u32;
    let total_gb = sys.total_memory() as f64 / 1e9;
    let mut avail_gb = sys.available_memory() as f64 / 1e9;
    if avail_gb <= 0.0 {
        avail_gb = total_gb * 0.75;
    }
    (cores, total_gb, avail_gb)
}

pub fn host_arch() -> String {
    std::env::consts::ARCH.to_string()
}

pub fn cpu_only_profile(
    cores: u32,
    ram_total_gb: f64,
    ram_available_gb: f64,
    arch: &str,
) -> SystemProfile {
    let backend = if arch.contains("aarch64") || arch.contains("arm") {
        Backend::CpuArm
    } else {
        Backend::CpuX86
    };
    SystemProfile {
        chip_name: format!("CPU only ({arch})"),
        arch: arch.to_string(),
        cpu_cores_total: cores,
        cpu_cores_perf: None,
        ram_total_gb,
        ram_available_gb,
        gpu_name: "None".to_string(),
        gpu_cores: None,
        gpu_count: 0,
        vram_pool_gb: ram_total_gb * 0.75,
        unified_memory: false,
        backend,
        ane_present: false,
        npu: NpuStatus::none(),
        memory_bandwidth_gbps: backend.fallback_bandwidth_gbps(),
        bandwidth_source: BandwidthSource::Fallback,
    }
}

fn accel_driver_names() -> String {
    let Ok(entries) = std::fs::read_dir("/sys/class/accel") else {
        return String::new();
    };
    let mut names = Vec::new();
    for entry in entries.flatten() {
        let link = entry.path().join("device/driver");
        if let Ok(target) = std::fs::read_link(&link) {
            if let Some(name) = target.file_name() {
                names.push(name.to_string_lossy().to_string());
            }
        }
    }
    names.join("\n")
}

fn linux_npu_status(runner: &dyn ProbeRunner) -> NpuStatus {
    let lspci = runner.run("lspci", &[]).unwrap_or_else(|_| String::new());
    let accel_drivers = accel_driver_names();
    let xrt_smi = runner
        .run("xrt-smi", &["examine"])
        .unwrap_or_else(|_| String::new());
    let dt_model = std::fs::read_to_string("/sys/firmware/devicetree/base/model")
        .unwrap_or_else(|_| String::new());
    parse_other_npu(&lspci, &accel_drivers, &xrt_smi, &dt_model)
}

/// Detect hardware using the supplied command runner.
pub fn detect_with(runner: &dyn ProbeRunner) -> SystemProfile {
    let (cores, ram_total, ram_avail) = host_info();
    let arch = host_arch();

    if cfg!(target_os = "macos") {
        let hw = runner.run("system_profiler", &["SPHardwareDataType", "-json"]);
        let disp = runner.run("system_profiler", &["SPDisplaysDataType", "-json"]);
        if let (Ok(hw), Ok(disp)) = (hw, disp) {
            let ioreg = runner
                .run("ioreg", &["-c", "ANEHWDevice"])
                .unwrap_or_default();
            let combined = if ioreg.len() > 16 {
                ioreg
            } else {
                runner.run("ioreg", &["-l"]).unwrap_or_default()
            };
            if let Ok(mut profile) = build_apple_profile(&hw, &disp, &combined, &arch) {
                // Fixture parsing assumes Core ML; live probing uses the host truth.
                profile.npu.coreml_available = coreml_available();
                profile.ane_present =
                    profile.npu.present && profile.npu.vendor == super::npu::NpuVendor::AppleAne;
                // Prefer live RAM total if the probe reported zero.
                if profile.ram_total_gb <= 0.0 {
                    profile.ram_total_gb = ram_total;
                    profile.vram_pool_gb = ram_total * 0.75;
                }
                profile.ram_available_gb = if ram_avail > 0.0 {
                    ram_avail.min(profile.ram_total_gb)
                } else {
                    profile.ram_total_gb * 0.75
                };
                return profile;
            }
        }
    }

    // NVIDIA
    if let Ok(out) = runner.run(
        "nvidia-smi",
        &[
            "--query-gpu=name,memory.total",
            "--format=csv,noheader,nounits",
        ],
    ) && let Ok(gpus) = parse_nvidia_smi_csv(&out)
    {
        let mut profile = build_nvidia_profile(&gpus, cores, ram_total, &arch);
        profile.npu = linux_npu_status(runner);
        return profile;
    }

    // AMD ROCm
    if let Ok(out) = runner.run("rocm-smi", &["--showmeminfo", "vram", "--csv"])
        && let Ok(gpus) = parse_rocm_smi_csv(&out)
    {
        let mut profile = build_rocm_profile(&gpus, cores, ram_total, &arch);
        profile.npu = linux_npu_status(runner);
        return profile;
    }

    let mut profile = cpu_only_profile(cores, ram_total, ram_avail, &arch);
    profile.npu = linux_npu_status(runner);
    profile
}

impl SystemProfile {
    /// Detect the current machine's hardware profile.
    pub fn detect() -> SystemProfile {
        detect_with(&LiveProbeRunner)
    }
}
