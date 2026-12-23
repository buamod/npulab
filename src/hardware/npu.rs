use std::path::Path;

use serde::{Deserialize, Serialize};

/// Neural accelerator vendor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NpuVendor {
    AppleAne,
    IntelNpu,
    AmdXdna,
    QualcommHexagon,
    None,
}

impl NpuVendor {
    pub fn label(self) -> &'static str {
        match self {
            NpuVendor::AppleAne => "Apple Neural Engine (ANE)",
            NpuVendor::IntelNpu => "Intel NPU (AI Boost)",
            NpuVendor::AmdXdna => "AMD XDNA NPU (Ryzen AI)",
            NpuVendor::QualcommHexagon => "Qualcomm Hexagon NPU",
            NpuVendor::None => "None detected",
        }
    }
}

/// Capability status of the host neural accelerator.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NpuStatus {
    pub present: bool,
    pub vendor: NpuVendor,
    pub name: String,
    pub tops: Option<f64>,
    pub coreml_available: bool,
    pub runtime_hint: String,
    pub honest_note: String,
}

impl NpuStatus {
    pub fn none() -> Self {
        Self {
            present: false,
            vendor: NpuVendor::None,
            name: "None detected".to_string(),
            tops: None,
            coreml_available: coreml_available(),
            runtime_hint: "No NPU execution path detected".to_string(),
            honest_note:
                "No neural accelerator detected. LLM chat runs on CPU/GPU via Ollama/llama.cpp."
                    .to_string(),
        }
    }
}

/// True when Core ML is available on this host (macOS with CoreML.framework).
pub fn coreml_available() -> bool {
    cfg!(target_os = "macos") && Path::new("/System/Library/Frameworks/CoreML.framework").exists()
}

fn contains_any(haystack: &str, needles: &[&str]) -> bool {
    let lower = haystack.to_lowercase();
    needles.iter().any(|n| lower.contains(n))
}

/// True when any needle appears as whole words, so "npu" does not match "input".
fn contains_word(haystack: &str, needles: &[&str]) -> bool {
    let words = |s: &str| {
        let spaced: String = s
            .to_lowercase()
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { ' ' })
            .collect();
        format!(
            " {} ",
            spaced.split_whitespace().collect::<Vec<_>>().join(" ")
        )
    };
    let hay = words(haystack);
    needles.iter().any(|n| hay.contains(&words(n)))
}

/// Apple Silicon ANE TOPS lookup by chip family.
pub fn apple_tops(chip_name: &str) -> Option<f64> {
    let c = chip_name.to_lowercase();
    if c.contains("m4") {
        Some(38.0)
    } else if c.contains("m3") {
        Some(18.0)
    } else if c.contains("m2") {
        Some(15.8)
    } else if c.contains("m1") {
        Some(11.0)
    } else {
        None
    }
}

/// Parse Apple Silicon NPU capability from chip name + ioreg output.
pub fn parse_apple_npu(chip_name: &str, ioreg: &str, coreml_framework_exists: bool) -> NpuStatus {
    let is_apple_silicon = chip_name.to_lowercase().contains("apple m");
    let markers = [
        "ANEHWDevice",
        "ANEDriver",
        "ANEScheduler",
        "ANEClientDevice",
    ];
    let ioreg_hit = markers.iter().any(|m| ioreg.contains(m));
    let present = is_apple_silicon || ioreg_hit;
    if !present {
        return NpuStatus::none();
    }
    NpuStatus {
        present: true,
        vendor: NpuVendor::AppleAne,
        name: format!("{chip_name} Neural Engine"),
        tops: apple_tops(chip_name),
        coreml_available: coreml_framework_exists,
        runtime_hint: "Core ML (MLComputeUnits CPU_AND_NE); coremltools for conversion".to_string(),
        honest_note: "ANE detected. Core ML tasks can target the Neural Engine; Ollama/llama.cpp LLM chat runs on the Metal GPU, not the Neural Engine.".to_string(),
    }
}

/// Parse Intel NPU from `lspci` output and accelerator driver names (e.g. `ivpu`).
pub fn parse_intel_npu(lspci: &str, accel_drivers: &str) -> Option<NpuStatus> {
    let combined = format!("{lspci}\n{accel_drivers}");
    let intel_line = lspci.lines().find(|l| {
        l.to_lowercase().contains("intel") && contains_word(l, &["npu", "vpu", "ai boost"])
    });
    let driver_hit = contains_any(accel_drivers, &["intel_vpu", "ivpu"]);
    if intel_line.is_none() && !driver_hit {
        return None;
    }
    let (name, tops) = if combined.to_lowercase().contains("lunar lake") {
        ("Intel Lunar Lake NPU".to_string(), Some(48.0))
    } else if combined.to_lowercase().contains("meteor lake") {
        ("Intel Meteor Lake NPU".to_string(), Some(11.0))
    } else if combined.to_lowercase().contains("arrow lake") {
        ("Intel Arrow Lake NPU".to_string(), Some(13.0))
    } else {
        ("Intel NPU (AI Boost)".to_string(), None)
    };
    Some(NpuStatus {
        present: true,
        vendor: NpuVendor::IntelNpu,
        name,
        tops,
        coreml_available: false,
        runtime_hint: "OpenVINO / ONNX Runtime with Intel NPU driver (ivpu)".to_string(),
        honest_note: "Intel NPU detected. NPU execution requires OpenVINO/ONNX Runtime with the ivpu driver; LLM chat runs on CPU/GPU via Ollama/llama.cpp.".to_string(),
    })
}

/// Parse AMD XDNA NPU from `lspci`, `xrt-smi` output and accelerator driver names.
pub fn parse_amd_xdna(lspci: &str, xrt_smi: &str, accel_drivers: &str) -> Option<NpuStatus> {
    let combined = format!("{lspci}\n{xrt_smi}\n{accel_drivers}");
    let lspci_hit = lspci.lines().any(|l| {
        l.to_lowercase().contains("amd")
            && contains_word(
                l,
                &[
                    "xdna",
                    "npu",
                    "ryzen ai",
                    "neural processing unit",
                    "ipu device",
                ],
            )
    });
    let driver_hit = contains_any(accel_drivers, &["amdxdna"]);
    let xrt_hit = contains_word(xrt_smi, &["ryzen ai", "npu", "xdna"]);
    if !lspci_hit && !driver_hit && !xrt_hit {
        return None;
    }
    let (name, tops) = if combined.to_lowercase().contains("strix") {
        ("AMD XDNA NPU (Strix Point)".to_string(), Some(50.0))
    } else if combined.to_lowercase().contains("krackan") {
        ("AMD XDNA NPU (Krackan Point)".to_string(), Some(40.0))
    } else if contains_any(&combined, &["phoenix", "hawk"]) {
        ("AMD XDNA NPU (Phoenix/Hawk Point)".to_string(), Some(16.0))
    } else {
        ("AMD XDNA NPU".to_string(), None)
    };
    Some(NpuStatus {
        present: true,
        vendor: NpuVendor::AmdXdna,
        name,
        tops,
        coreml_available: false,
        runtime_hint: "Ryzen AI / XRT (xrt-smi) / ONNX Runtime Vitis AI EP".to_string(),
        honest_note: "AMD XDNA NPU detected. NPU execution requires Ryzen AI/XRT or ONNX Runtime Vitis AI EP; LLM chat runs on CPU/GPU via Ollama/llama.cpp.".to_string(),
    })
}

/// Parse Qualcomm Hexagon NPU from device-tree model and `lspci` text.
pub fn parse_qualcomm_npu(dt_model: &str, lspci: &str) -> Option<NpuStatus> {
    let combined = format!("{dt_model}\n{lspci}");
    // A Qualcomm PCI card (Wi-Fi, modem) says nothing about the SoC.
    let is_qualcomm_soc = contains_any(dt_model, &["qualcomm", "snapdragon", "qcom"]);
    let lspci_npu = lspci
        .lines()
        .any(|l| contains_word(l, &["qualcomm"]) && contains_word(l, &["npu", "hexagon"]));
    if !is_qualcomm_soc && !lspci_npu {
        return None;
    }
    let name = if combined.to_lowercase().contains("x elite") {
        "Qualcomm Hexagon NPU (Snapdragon X Elite)".to_string()
    } else if combined.to_lowercase().contains("x plus") {
        "Qualcomm Hexagon NPU (Snapdragon X Plus)".to_string()
    } else {
        "Qualcomm Hexagon NPU".to_string()
    };
    Some(NpuStatus {
        present: true,
        vendor: NpuVendor::QualcommHexagon,
        name,
        tops: contains_word(&combined, &["x elite", "x plus"]).then_some(45.0),
        coreml_available: false,
        runtime_hint: "Qualcomm AI Engine Direct (QNN) / ONNX Runtime QNN EP".to_string(),
        honest_note: "Qualcomm Hexagon NPU detected. NPU execution requires QNN/ONNX Runtime QNN EP; LLM chat runs on CPU/GPU via Ollama/llama.cpp.".to_string(),
    })
}

/// Try all non-Apple parsers against raw probe text.
pub fn parse_other_npu(
    lspci: &str,
    accel_drivers: &str,
    xrt_smi: &str,
    dt_model: &str,
) -> NpuStatus {
    if let Some(n) = parse_intel_npu(lspci, accel_drivers) {
        return n;
    }
    if let Some(n) = parse_amd_xdna(lspci, xrt_smi, accel_drivers) {
        return n;
    }
    if let Some(n) = parse_qualcomm_npu(dt_model, lspci) {
        return n;
    }
    NpuStatus::none()
}
