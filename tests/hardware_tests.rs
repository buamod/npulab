use npulab::hardware::amd::{build_rocm_profile, parse_rocm_smi_csv};
use npulab::hardware::apple::{build_apple_profile, parse_memory_gb};
use npulab::hardware::nvidia::{build_nvidia_profile, parse_nvidia_smi_csv};
use npulab::hardware::probe::cpu_only_profile;
use npulab::hardware::{Backend, BandwidthSource, Overrides, SystemProfile};

const M4_HW: &str = include_str!("fixtures/hardware/apple_m4_max_hardware.json");
const M4_DISP: &str = include_str!("fixtures/hardware/apple_m4_max_displays.json");
const M4_IOREG: &str = include_str!("fixtures/hardware/apple_m4_max_ioreg.txt");
const M3_HW: &str = include_str!("fixtures/hardware/apple_m3_16gb_hardware.json");
const M3_DISP: &str = include_str!("fixtures/hardware/apple_m3_16gb_displays.json");
const NV_CSV: &str = include_str!("fixtures/hardware/nvidia_two_3090.csv");
const ROCM_CSV: &str = include_str!("fixtures/hardware/rocm_smi.csv");

#[test]
fn m4_max_profile_matches_expected_hardware() {
    let p = build_apple_profile(M4_HW, M4_DISP, M4_IOREG, "aarch64").expect("profile");
    assert_eq!(p.chip_name, "Apple M4 Max");
    assert_eq!(p.cpu_cores_total, 14);
    assert_eq!(p.cpu_cores_perf, Some(10));
    assert_eq!(p.ram_total_gb, 36.0);
    assert_eq!(p.gpu_cores, Some(32));
    assert!(p.ane_present);
    assert!(p.unified_memory);
    assert_eq!(p.backend, Backend::Metal);
    assert_eq!(p.vram_pool_gb, 27.0);
    assert_eq!(p.memory_bandwidth_gbps, 410.0);
    assert_eq!(p.bandwidth_source, BandwidthSource::Table);
}

#[test]
fn m3_16gb_profile_uses_75_percent_pool() {
    let p = build_apple_profile(M3_HW, M3_DISP, "no engine here", "aarch64").expect("profile");
    assert_eq!(p.vram_pool_gb, 12.0);
    assert_eq!(p.memory_bandwidth_gbps, 100.0);
    assert_eq!(p.backend, Backend::Metal);
    assert!(!p.ane_present);
}

#[test]
fn nvidia_two_3090_aggregates_vram() {
    let gpus = parse_nvidia_smi_csv(NV_CSV).expect("gpus");
    assert_eq!(gpus.len(), 2);
    let p = build_nvidia_profile(&gpus, 16, 64.0, "x86_64");
    assert_eq!(p.backend, Backend::Cuda);
    assert_eq!(p.gpu_count, 2);
    assert_eq!(p.vram_pool_gb, 48.0);
    assert_eq!(p.memory_bandwidth_gbps, 936.0);
    assert!(!p.unified_memory);
    assert!(!p.ane_present);
}

#[test]
fn rocm_csv_parses_vram() {
    let gpus = parse_rocm_smi_csv(ROCM_CSV).expect("gpus");
    assert_eq!(gpus.len(), 1);
    let p = build_rocm_profile(&gpus, 8, 32.0, "x86_64");
    assert_eq!(p.backend, Backend::Rocm);
    assert!((p.vram_pool_gb - 17.163).abs() < 0.01);
}

#[test]
fn cpu_only_profile_is_not_gpu() {
    let p = cpu_only_profile(8, 16.0, 10.0, "x86_64");
    assert_eq!(p.backend, Backend::CpuX86);
    assert!(!p.ane_present);
    assert!(!p.backend.is_gpu());
    assert_eq!(p.vram_pool_gb, 12.0);
    assert_eq!(p.gpu_count, 0);
}

#[test]
fn memory_string_parser_handles_gb_and_tb() {
    assert_eq!(parse_memory_gb("36 GB").unwrap(), 36.0);
    assert_eq!(parse_memory_gb("1 TB").unwrap(), 1024.0);
    assert!(parse_memory_gb("lots").is_err());
}

#[test]
fn overrides_change_pool_cores_bandwidth_and_fingerprint() {
    let mut p = build_apple_profile(M4_HW, M4_DISP, M4_IOREG, "aarch64").expect("profile");
    let before = p.fingerprint();
    p.apply_overrides(&Overrides {
        memory_gb: Some(16.0),
        ram_gb: Some(24.0),
        cpu_cores: Some(10),
        bandwidth_gbps: Some(300.0),
    });
    assert_eq!(p.vram_pool_gb, 16.0);
    assert_eq!(p.cpu_cores_total, 10);
    assert_eq!(p.memory_bandwidth_gbps, 300.0);
    assert_eq!(p.bandwidth_source, BandwidthSource::Override);
    assert_ne!(p.fingerprint(), before);
}

#[test]
fn live_detection_returns_a_sane_profile() {
    let p = SystemProfile::detect();
    assert!(p.ram_total_gb > 0.0, "ram_total_gb must be positive");
    assert!(p.cpu_cores_total > 0);
    assert!(p.memory_bandwidth_gbps > 0.0);
    assert!(!p.fingerprint().is_empty());
}
#[test]
fn apple_bandwidth_does_not_match_discrete_gpu_model_numbers() {
    use npulab::hardware::lookup_bandwidth;

    assert_eq!(lookup_bandwidth("NVIDIA Tesla M40", None), None);
    assert_eq!(lookup_bandwidth("Apple M4", None), Some(120.0));
    assert_eq!(lookup_bandwidth("Apple M4 Max", Some(40)), Some(546.0));
}
