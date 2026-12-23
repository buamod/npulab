use npulab::hardware::apple::build_apple_profile;
use npulab::hardware::npu::{
    NpuStatus, NpuVendor, apple_tops, parse_amd_xdna, parse_apple_npu, parse_intel_npu,
    parse_other_npu, parse_qualcomm_npu,
};
use npulab::hardware::probe::cpu_only_profile;

const M4_HW: &str = include_str!("fixtures/hardware/apple_m4_max_hardware.json");
const M4_DISP: &str = include_str!("fixtures/hardware/apple_m4_max_displays.json");
const M4_IOREG: &str = include_str!("fixtures/hardware/apple_m4_max_ioreg.txt");
const INTEL_LSPCI: &str = include_str!("fixtures/hardware/intel_lunar_lake_lspci.txt");
const INTEL_DRIVERS: &str = include_str!("fixtures/hardware/intel_accel_drivers.txt");
const AMD_LSPCI: &str = include_str!("fixtures/hardware/amd_strix_lspci.txt");
const AMD_XRT: &str = include_str!("fixtures/hardware/amd_xrt_smi.txt");
const AMD_DRIVERS: &str = include_str!("fixtures/hardware/amd_accel_drivers.txt");
const QCOM_DT: &str = include_str!("fixtures/hardware/qualcomm_dt_model.txt");
const RTX_LSPCI: &str = include_str!("fixtures/hardware/desktop_rtx_3090_lspci.txt");

#[test]
fn apple_m4_max_profile_has_ane_npu_capability() {
    let p = build_apple_profile(M4_HW, M4_DISP, M4_IOREG, "aarch64").expect("profile");
    assert!(p.npu.present);
    assert_eq!(p.npu.vendor, NpuVendor::AppleAne);
    assert_eq!(p.npu.tops, Some(38.0));
    assert!(p.npu.coreml_available);
    assert!(p.npu.name.contains("Neural Engine"));
    assert_eq!(p.ane_present, p.npu.present);
    let note = p.npu.honest_note.to_lowercase();
    assert!(
        note.contains("gpu"),
        "honest note must mention GPU: {}",
        p.npu.honest_note
    );
    assert!(
        note.contains("neural engine") || note.contains("ane"),
        "honest note must mention ANE: {}",
        p.npu.honest_note
    );
    assert!(note.contains("ollama") || note.contains("llama.cpp"));
}

#[test]
fn apple_npu_without_ioreg_still_detected_from_chip_name() {
    let n = parse_apple_npu("Apple M3 Pro", "", true);
    assert!(n.present);
    assert_eq!(n.vendor, NpuVendor::AppleAne);
    assert_eq!(n.tops, Some(18.0));
    let none = parse_apple_npu("Intel Core i9", "", false);
    assert!(!none.present);
    assert_eq!(none.vendor, NpuVendor::None);
}

#[test]
fn intel_lunar_lake_npu_parses_with_tops() {
    let n = parse_intel_npu(INTEL_LSPCI, INTEL_DRIVERS).expect("intel npu");
    assert!(n.present);
    assert_eq!(n.vendor, NpuVendor::IntelNpu);
    assert_eq!(n.tops, Some(48.0));
    assert!(!n.coreml_available);
    assert!(n.name.contains("Lunar Lake"));
    assert!(n.runtime_hint.contains("OpenVINO"));
    assert!(parse_intel_npu(RTX_LSPCI, "").is_none());
}

#[test]
fn amd_xdna_strix_point_parses_with_tops() {
    let n = parse_amd_xdna(AMD_LSPCI, AMD_XRT, AMD_DRIVERS).expect("amd npu");
    assert!(n.present);
    assert_eq!(n.vendor, NpuVendor::AmdXdna);
    assert_eq!(n.tops, Some(50.0));
    assert!(!n.coreml_available);
    assert!(n.name.contains("Strix"));
    assert!(n.runtime_hint.contains("Ryzen AI"));
    assert!(parse_amd_xdna(RTX_LSPCI, "", "").is_none());
}

#[test]
fn qualcomm_hexagon_snapdragon_x_elite_parses() {
    let n = parse_qualcomm_npu(QCOM_DT, "").expect("qualcomm npu");
    assert!(n.present);
    assert_eq!(n.vendor, NpuVendor::QualcommHexagon);
    assert_eq!(n.tops, Some(45.0));
    assert!(!n.coreml_available);
    assert!(n.name.contains("Snapdragon X Elite"));
    assert!(parse_qualcomm_npu("", RTX_LSPCI).is_none());
}

#[test]
fn desktop_gpu_has_no_npu() {
    let n = parse_other_npu(RTX_LSPCI, "", "", "");
    assert!(!n.present);
    assert_eq!(n.vendor, NpuVendor::None);
    assert_eq!(n.tops, None);
    let cpu = cpu_only_profile(8, 16.0, 12.0, "x86_64");
    assert!(!cpu.npu.present);
    assert_eq!(cpu.npu.vendor, NpuVendor::None);
    assert!(!cpu.ane_present);
}

#[test]
fn apple_tops_table_has_expected_generations() {
    assert_eq!(apple_tops("Apple M1 Max"), Some(11.0));
    assert_eq!(apple_tops("Apple M2 Ultra"), Some(15.8));
    assert_eq!(apple_tops("Apple M3"), Some(18.0));
    assert_eq!(apple_tops("Apple M4 Max"), Some(38.0));
    assert_eq!(apple_tops("Something else"), None);
    let none = NpuStatus::none();
    assert!(!none.present);
    assert_eq!(none.vendor, NpuVendor::None);
}

#[test]
fn lookalike_pci_devices_do_not_report_an_npu() {
    for lspci in [
        "00:14.2 Signal processing controller: Intel Corporation Signal Processing Controller",
        "03:00.0 Processing accelerators: Advanced Micro Devices, Inc. [AMD/ATI] Instinct MI300X",
        "01:00.0 Network controller: Qualcomm Technologies, Inc QCNFA765 Wireless Network Adapter",
    ] {
        let n = parse_other_npu(lspci, "", "Input devices: none", "");
        assert!(!n.present, "false NPU for {lspci:?}: {}", n.name);
    }
}
