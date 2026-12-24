use std::collections::HashMap;

use npulab::hardware::SystemProfile;
use npulab::hardware::apple::build_apple_profile;
use npulab::hardware::npu::parse_intel_npu;
use npulab::hardware::nvidia::{build_nvidia_profile, parse_nvidia_smi_csv};
use npulab::hardware::probe::cpu_only_profile;
use npulab::npu::catalog::{AneSupport, ComputeUnit, Framework, InputType, NpuModel, Task};
use npulab::npu::score::{
    ExecutionPath, NoNpuBench, NpuBenchLookup, NpuFitVerdict, best_npu_overall, best_npu_pick,
    execution_path, rank_npu_models, score_npu_model,
};
use npulab::npu::{NpuCatalog, NpuUseCase};
use npulab::score::Confidence;

const M4_HW: &str = include_str!("fixtures/hardware/apple_m4_max_hardware.json");
const M4_DISP: &str = include_str!("fixtures/hardware/apple_m4_max_displays.json");
const M4_IOREG: &str = include_str!("fixtures/hardware/apple_m4_max_ioreg.txt");
const NV_CSV: &str = include_str!("fixtures/hardware/nvidia_two_3090.csv");
const INTEL_LSPCI: &str = include_str!("fixtures/hardware/intel_lunar_lake_lspci.txt");
const INTEL_DRIVERS: &str = include_str!("fixtures/hardware/intel_accel_drivers.txt");

fn m4_max() -> SystemProfile {
    build_apple_profile(M4_HW, M4_DISP, M4_IOREG, "aarch64").expect("profile")
}

fn nvidia_host() -> SystemProfile {
    let gpus = parse_nvidia_smi_csv(NV_CSV).expect("gpus");
    build_nvidia_profile(&gpus, 16, 64.0, "x86_64")
}

#[derive(Default)]
struct MapNpuBench {
    entries: HashMap<(String, String, String), f64>,
}

impl NpuBenchLookup for MapNpuBench {
    fn measured_latency_ms(&self, fp: &str, model: &str, unit: &str) -> Option<f64> {
        self.entries
            .get(&(fp.to_string(), model.to_string(), unit.to_string()))
            .copied()
    }
}

#[test]
fn m4_max_picks_distinct_npu_winners_per_use_case() {
    let catalog = NpuCatalog::embedded().expect("catalog");
    let hw = m4_max();

    let vision = best_npu_pick(&catalog, &hw, NpuUseCase::NpuVision, &NoNpuBench, false)
        .expect("vision winner");
    let speech = best_npu_pick(&catalog, &hw, NpuUseCase::NpuSpeech, &NoNpuBench, false)
        .expect("speech winner");
    let image = best_npu_pick(&catalog, &hw, NpuUseCase::NpuImage, &NoNpuBench, false)
        .expect("image winner");
    let embed = best_npu_pick(&catalog, &hw, NpuUseCase::NpuEmbed, &NoNpuBench, false)
        .expect("embed winner");

    for (uc, w) in [
        (NpuUseCase::NpuVision, &vision),
        (NpuUseCase::NpuSpeech, &speech),
        (NpuUseCase::NpuImage, &image),
        (NpuUseCase::NpuEmbed, &embed),
    ] {
        assert_eq!(
            w.execution_path,
            ExecutionPath::Npu,
            "{} winner {} is not on NPU",
            uc.id(),
            w.model_id
        );
        assert_eq!(w.ane_supported, AneSupport::Yes);
        assert!(w.verdict == NpuFitVerdict::Perfect || w.verdict == NpuFitVerdict::Good);
        assert!(w.score.composite > 0.0);
    }

    assert_eq!(vision.model_id, "yolo11n-coreml");
    assert_eq!(speech.model_id, "whisper-small-coreml");
    assert_eq!(image.model_id, "realesrgan-x4-coreml");
    assert_eq!(embed.model_id, "bge-small-en-v1.5-coreml");

    let ids = [
        &vision.model_id,
        &speech.model_id,
        &image.model_id,
        &embed.model_id,
    ];
    let unique: std::collections::BTreeSet<&str> = ids.iter().map(|s| s.as_str()).collect();
    assert_eq!(
        unique.len(),
        4,
        "each NPU use case must have a distinct winner"
    );

    let overall = best_npu_overall(&catalog, &hw, &NoNpuBench, false).expect("overall");
    assert_eq!(overall.execution_path, ExecutionPath::Npu);
}

#[test]
fn host_without_npu_never_assigns_npu_execution_path() {
    let catalog = NpuCatalog::embedded().expect("catalog");
    for hw in [nvidia_host(), cpu_only_profile(8, 16.0, 12.0, "x86_64")] {
        assert!(!hw.npu.present);
        for uc in NpuUseCase::ALL {
            for r in rank_npu_models(&catalog, &hw, uc, &NoNpuBench, false) {
                assert_ne!(
                    r.execution_path,
                    ExecutionPath::Npu,
                    "{} got NPU path without NPU hardware",
                    r.model_id
                );
                assert_ne!(r.verdict, NpuFitVerdict::Perfect);
            }
        }
    }
}

#[test]
fn ane_no_and_unknown_models_never_get_npu_path_on_apple() {
    let catalog = NpuCatalog::embedded().expect("catalog");
    let hw = m4_max();
    for id in [
        "ppocr-mobile-openvino",
        "nomic-embed-v1.5-coreml",
        "openvino-yolov8n-intel",
    ] {
        let model = catalog.get(id).expect("model");
        let path = execution_path(model, &hw);
        assert_ne!(path, ExecutionPath::Npu, "{id} must not claim NPU path");
    }
    for r in rank_npu_models(&catalog, &hw, NpuUseCase::NpuVision, &NoNpuBench, true) {
        assert_eq!(r.ane_supported, AneSupport::Yes);
    }
}

#[test]
fn intel_host_runs_openvino_model_on_npu_path() {
    let catalog = NpuCatalog::embedded().expect("catalog");
    let mut hw = cpu_only_profile(12, 32.0, 24.0, "x86_64");
    hw.npu = parse_intel_npu(INTEL_LSPCI, INTEL_DRIVERS).expect("intel npu");
    let model = catalog.get("openvino-yolov8n-intel").expect("model");
    assert_eq!(execution_path(model, &hw), ExecutionPath::Npu);
    let ranked = score_npu_model(
        model,
        &hw,
        NpuUseCase::NpuVision,
        &NoNpuBench,
        &hw.fingerprint(),
    );
    assert_eq!(ranked.execution_path, ExecutionPath::Npu);
    assert!(ranked.score.hardware_match >= 100.0);

    let coreml = catalog.get("yolo11n-coreml").expect("model");
    assert_ne!(
        execution_path(coreml, &hw),
        ExecutionPath::Npu,
        "coreml model must not run on Intel NPU"
    );
}

#[test]
fn measured_coreml_latency_overrides_estimate_and_flips_confidence() {
    let catalog = NpuCatalog::embedded().expect("catalog");
    let hw = m4_max();
    let model = catalog.get("bge-small-en-v1.5-coreml").expect("model");
    let fp = hw.fingerprint();
    let uc = NpuUseCase::NpuEmbed;

    let est = score_npu_model(model, &hw, uc, &NoNpuBench, &fp);
    assert_eq!(est.score.confidence, Confidence::Estimated);
    assert_eq!(est.score.latency_measured_ms, None);
    assert_eq!(est.compute_unit, ComputeUnit::CpuAndNe);

    let mut bench = MapNpuBench::default();
    bench.entries.insert(
        (fp.clone(), model.id.clone(), "CPU_AND_NE".to_string()),
        0.5,
    );
    let measured = score_npu_model(model, &hw, uc, &bench, &fp);
    assert_eq!(measured.score.confidence, Confidence::MeasuredLocal);
    assert_eq!(measured.score.latency_ms, 0.5);
    assert_eq!(measured.score.latency_measured_ms, Some(0.5));
    assert!((measured.score.throughput_ips - 2000.0).abs() < 1e-9);
    assert!(measured.score.speed >= est.score.speed);
    assert!(measured.score.composite >= est.score.composite);
}

#[test]
fn oversized_model_is_unsupported_and_scored_zero() {
    let hw = m4_max();
    let big = NpuModel {
        id: "too-big".to_string(),
        name: "Too Big".to_string(),
        family: "Test".to_string(),
        task: Task::ImageGen,
        npu_use_case: NpuUseCase::NpuImage,
        framework: Framework::Coreml,
        input_types: vec![InputType::Text],
        size_mb: 90_000.0,
        memory_mb: 200_000.0,
        ane_supported: AneSupport::Yes,
        recommended_compute_unit: ComputeUnit::CpuAndNe,
        ref_latency_ms_38tops: 100.0,
        quality_score: 90.0,
        use_case_scores: NpuUseCase::ALL
            .iter()
            .map(|&u| (u, if u == NpuUseCase::NpuImage { 90.0 } else { 0.0 }))
            .collect(),
        example_command: "x".to_string(),
        hf_repo: String::new(),
        hf_artifact: None,
        release_date: String::new(),
    };
    let r = score_npu_model(
        &big,
        &hw,
        NpuUseCase::NpuImage,
        &NoNpuBench,
        &hw.fingerprint(),
    );
    assert_eq!(r.execution_path, ExecutionPath::Unsupported);
    assert_eq!(r.verdict, NpuFitVerdict::Unsupported);
    assert_eq!(r.score.composite, 0.0);
}
