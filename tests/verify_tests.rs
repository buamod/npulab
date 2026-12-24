use npulab::npu::ComputeUnit;
use npulab::verify::{VerificationReport, compare, parse_timing, read_report, save_report};

const RUN: &str = r#"{
  "schema_version": 1, "npulab_version": "0.1.2", "npulab_commit": null,
  "recorded_at_unix": 1798055347, "chip": "Apple M4 Max", "machine_id": "test-mac",
  "macos_version": "26.7.3", "artifact": "example.mlpackage", "artifact_sha256": "fixture",
  "download_source": null, "input_type": "synthetic_zero", "warmups": 1,
  "timing": {"compute_unit": "CPU_ONLY", "samples_ms": [3.0, 1.0],
    "planned_placement": {"status": "available", "operations": [
      {"path": "model/main/0", "operation": "conv", "preferred_device": "cpu", "supported_devices": ["cpu"]}
    ]}},
  "observed_placement": {"status": "not_observed", "reason": "no device trace"}
}"#;

#[test]
fn report_round_trips_without_overwriting_and_compares_raw_samples() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("report.json");
    let baseline: VerificationReport = serde_json::from_str(RUN).unwrap();
    save_report(&path, &baseline).unwrap();
    assert!(save_report(&path, &baseline).is_err());
    assert_eq!(read_report(&path).unwrap(), baseline);
    let mut candidate = read_report(&path).unwrap();
    candidate.timing.samples_ms = vec![2.0, 1.0];
    assert_eq!(compare(&baseline, &candidate).unwrap(), (2.0, 1.5));
    candidate.machine_id = "different-mac".into();
    assert!(compare(&baseline, &candidate).is_err());
}

#[test]
fn harness_output_must_match_policy_and_sample_count() {
    let report: VerificationReport = serde_json::from_str(RUN).unwrap();
    let output = serde_json::json!({"results": [&report.timing]}).to_string();
    assert_eq!(
        parse_timing(&output, ComputeUnit::CpuOnly, 2).unwrap(),
        report.timing
    );
    assert!(parse_timing(&output, ComputeUnit::CpuAndNe, 2).is_err());
    assert!(parse_timing(&output, ComputeUnit::CpuOnly, 3).is_err());
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
#[test]
fn verify_on_unsupported_hardware_does_not_write_a_report() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("report.json");
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_npulab"))
        .args([
            "verify",
            "fixture.mlmodel",
            "--machine-id",
            "fixture",
            "--report",
        ])
        .arg(&path)
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr)
            .contains("Skipped: live verification requires Apple Silicon")
    );
    assert!(!path.exists());
}
