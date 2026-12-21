use std::path::{Path, PathBuf};

use npulab::hardware::SystemProfile;
use npulab::hardware::apple::build_apple_profile;
use npulab::npu::bench::{
    NpuBenchRecord, NpuBenchStore, benchmark_npu_model, build_npu_record, record_npu_benchmarks,
};
use npulab::npu::score::{NoNpuBench, NpuBenchLookup, score_npu_model};
use npulab::npu::{ComputeUnit, NpuCatalog, NpuUseCase};
use npulab::runtime::coreml::{
    CoreMlRunner, LiveCoreMlRunner, ane_speedup_vs_cpu, bench_coreml, parse_coreml_bench_json,
};
use npulab::score::Confidence;
use tempfile::tempdir;

const M4_HW: &str = include_str!("fixtures/hardware/apple_m4_max_hardware.json");
const M4_DISP: &str = include_str!("fixtures/hardware/apple_m4_max_displays.json");
const M4_IOREG: &str = include_str!("fixtures/hardware/apple_m4_max_ioreg.txt");

const COREML_FIXTURE: &str = r#"{"results":[
  {"compute_unit":"CPU_ONLY","median_latency_ms":8.4,"iterations":20},
  {"compute_unit":"CPU_AND_GPU","median_latency_ms":2.6,"iterations":20},
  {"compute_unit":"CPU_AND_NE","median_latency_ms":0.95,"iterations":20}
]}"#;

fn m4_max() -> SystemProfile {
    build_apple_profile(M4_HW, M4_DISP, M4_IOREG, "aarch64").expect("profile")
}

struct MockCoreMlRunner {
    output: Result<String, String>,
}

impl CoreMlRunner for MockCoreMlRunner {
    fn run_coreml_bench(
        &self,
        _model_path: &Path,
        _units: &[ComputeUnit],
        _iterations: u32,
        _warmup: u32,
    ) -> Result<String, String> {
        self.output.clone()
    }
}

#[test]
fn parses_multi_unit_coreml_results_and_computes_speedup() {
    let results = parse_coreml_bench_json(COREML_FIXTURE).expect("parse");
    assert_eq!(results.len(), 3);
    assert_eq!(results[0].compute_unit, ComputeUnit::CpuOnly);
    assert_eq!(results[0].median_latency_ms, 8.4);
    assert_eq!(results[0].iterations, 20);
    assert_eq!(results[2].compute_unit, ComputeUnit::CpuAndNe);
    assert_eq!(results[2].median_latency_ms, 0.95);

    let speedup = ane_speedup_vs_cpu(&results).expect("speedup");
    assert!(
        (speedup - 8.842105263).abs() < 1e-6,
        "speedup was {speedup}"
    );

    let no_ne: Vec<_> = results
        .into_iter()
        .filter(|r| r.compute_unit != ComputeUnit::CpuAndNe)
        .collect();
    assert_eq!(ane_speedup_vs_cpu(&no_ne), None);
}

#[test]
fn malformed_coreml_output_is_rejected() {
    assert!(parse_coreml_bench_json("not json").is_err());
    assert!(parse_coreml_bench_json(r#"{"results":[]}"#).is_err());
    assert!(
        parse_coreml_bench_json(
            r#"{"results":[{"compute_unit":"BOGUS","median_latency_ms":1.0,"iterations":1}]}"#
        )
        .is_err()
    );
    assert!(
        parse_coreml_bench_json(
            r#"{"results":[{"compute_unit":"CPU_ONLY","median_latency_ms":0.0,"iterations":1}]}"#
        )
        .is_err()
    );
    assert!(
        parse_coreml_bench_json(
            r#"{"results":[{"compute_unit":"CPU_ONLY","median_latency_ms":1.0,"iterations":0}]}"#
        )
        .is_err()
    );
}

#[test]
fn store_roundtrip_and_score_integration_with_measured_coreml() {
    let dir = tempdir().expect("tempdir");
    let path = dir.path().join("nested").join("npu_benchmarks.json");
    let hw = m4_max();
    let results = parse_coreml_bench_json(COREML_FIXTURE).expect("parse");
    let records: Vec<NpuBenchRecord> = results
        .iter()
        .map(|r| build_npu_record(&hw, "bge-small-en-v1.5-coreml", r))
        .collect();
    assert!(records.iter().all(|r| r.runtime == "coreml"));
    assert_eq!(records[2].compute_unit, ComputeUnit::CpuAndNe);
    assert!((records[2].throughput_ips - (1000.0 / 0.95)).abs() < 1e-6);

    let mut store = NpuBenchStore::load(&path).expect("empty load");
    assert!(store.is_empty());
    record_npu_benchmarks(&mut store, records).expect("save");
    let reloaded = NpuBenchStore::load(&path).expect("reload");
    assert_eq!(reloaded.len(), 3);

    let fp = hw.fingerprint();
    assert_eq!(
        reloaded.measured_latency_ms(&fp, "bge-small-en-v1.5-coreml", "CPU_AND_NE"),
        Some(0.95)
    );
    assert_eq!(
        reloaded.measured_latency_ms(&fp, "bge-small-en-v1.5-coreml", "CPU_ONLY"),
        Some(8.4)
    );
    assert_eq!(
        reloaded.measured_latency_ms(&fp, "bge-small-en-v1.5-coreml", "CPU_AND_GPU"),
        Some(2.6)
    );
    assert_eq!(
        reloaded.measured_latency_ms("other-hw", "bge-small-en-v1.5-coreml", "CPU_AND_NE"),
        None
    );

    // Feed the store into the NPU score engine: measured CPU_AND_NE must beat estimate.
    let catalog = NpuCatalog::embedded().expect("catalog");
    let model = catalog.get("bge-small-en-v1.5-coreml").expect("model");
    let est = score_npu_model(model, &hw, NpuUseCase::NpuEmbed, &NoNpuBench, &fp);
    let measured = score_npu_model(model, &hw, NpuUseCase::NpuEmbed, &reloaded, &fp);
    assert_eq!(est.score.confidence, Confidence::Estimated);
    assert_eq!(measured.score.confidence, Confidence::MeasuredLocal);
    assert_eq!(measured.score.latency_ms, 0.95);
    assert_eq!(measured.score.latency_measured_ms, Some(0.95));
    assert!(measured.score.composite >= est.score.composite);
}

#[test]
fn benchmark_npu_model_builds_records_through_mock_runner() {
    let hw = m4_max();
    let runner = MockCoreMlRunner {
        output: Ok(COREML_FIXTURE.to_string()),
    };
    let records = benchmark_npu_model(
        &hw,
        "bge-small-en-v1.5-coreml",
        Path::new("unused.mlmodelc"),
        &ComputeUnit::ALL,
        20,
        2,
        &runner,
    )
    .expect("bench");
    assert_eq!(records.len(), 3);
    assert_eq!(records[2].runtime, "coreml");
    assert_eq!(records[2].compute_unit, ComputeUnit::CpuAndNe);
    assert_eq!(records[0].iterations, 20);
}

#[test]
fn runner_failure_is_clean_error_with_no_fabricated_records() {
    let hw = m4_max();
    let failing = MockCoreMlRunner {
        output: Err("Core ML benchmarking requires macOS".to_string()),
    };
    let err = benchmark_npu_model(
        &hw,
        "bge-small-en-v1.5-coreml",
        Path::new("unused.mlmodelc"),
        &[ComputeUnit::CpuAndNe],
        5,
        1,
        &failing,
    )
    .expect_err("must fail cleanly");
    assert!(err.contains("macOS"), "unexpected err: {err}");

    let bad_json = MockCoreMlRunner {
        output: Ok("garbage".to_string()),
    };
    let err = bench_coreml(
        Path::new("unused.mlmodelc"),
        &[ComputeUnit::CpuOnly],
        5,
        1,
        &bad_json,
    )
    .expect_err("bad json must fail");
    assert!(err.contains("invalid Core ML bench JSON"), "err: {err}");

    // Live runner on a nonexistent path must fail cleanly (never fabricate).
    let live = LiveCoreMlRunner;
    let err = live
        .run_coreml_bench(
            &PathBuf::from("/nonexistent/npulab/missing.mlmodelc"),
            &[ComputeUnit::CpuAndNe],
            5,
            1,
        )
        .expect_err("missing path must fail");
    assert!(
        err.contains("not found") || err.contains("requires macOS"),
        "unexpected err: {err}"
    );
}

#[test]
fn upsert_replaces_duplicate_key() {
    let hw = m4_max();
    let mut store = NpuBenchStore {
        path: PathBuf::from("unused.json"),
        records: Vec::new(),
    };
    let a = NpuBenchRecord {
        hardware_fingerprint: hw.fingerprint(),
        model_id: "m".to_string(),
        runtime: "coreml".to_string(),
        compute_unit: ComputeUnit::CpuAndNe,
        median_latency_ms: 1.0,
        throughput_ips: 1000.0,
        iterations: 10,
        measured_at_unix: 0,
    };
    let b = NpuBenchRecord {
        median_latency_ms: 0.5,
        throughput_ips: 2000.0,
        ..a.clone()
    };
    store.upsert(a);
    store.upsert(b);
    assert_eq!(store.len(), 1);
    assert_eq!(store.records[0].median_latency_ms, 0.5);
}
