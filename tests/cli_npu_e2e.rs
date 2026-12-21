use std::process::{Command, Output};

use serde_json::Value;
use tempfile::tempdir;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_npulab")
}

fn run_with_env(args: &[&str], npu_bench: &std::path::Path) -> Output {
    Command::new(bin())
        .args(args)
        .env(
            "NPULAB_BENCH_FILE",
            "/tmp/npulab-nonexistent-bench-npu-e2e.json",
        )
        .env("NPULAB_NPU_BENCH_FILE", npu_bench)
        .output()
        .expect("binary runs")
}

fn run(args: &[&str]) -> Output {
    run_with_env(
        args,
        std::path::Path::new("/tmp/npulab-nonexistent-npu-bench-e2e.json"),
    )
}

fn json_stdout(out: &Output) -> Value {
    assert!(
        out.status.success(),
        "command failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).expect("valid JSON stdout")
}

#[test]
fn best_npu_overall_and_specific_targets_json() {
    let overall = json_stdout(&run(&["best", "npu", "--json", "--memory", "24"]));
    assert_eq!(overall["use_case"], "npu");
    assert!(overall["best"].is_object());
    assert!(overall["best"]["model_id"].is_string());
    assert!(overall["best"]["score"]["composite"].as_f64().unwrap() > 0.0);
    assert_ne!(overall["best"]["execution_path"], "unsupported");
    assert!(overall["runner_ups"].is_array());

    let vision = json_stdout(&run(&["best", "npu-vision", "--json", "--memory", "24"]));
    assert_eq!(vision["use_case"], "npu-vision");
    assert_eq!(vision["best"]["npu_use_case"], "npu_vision");

    let speech = json_stdout(&run(&["best", "npu-speech", "--json", "--memory", "24"]));
    assert_eq!(speech["use_case"], "npu-speech");
    assert_eq!(speech["best"]["npu_use_case"], "npu_speech");

    let image = json_stdout(&run(&["best", "npu-image", "--json", "--memory", "24"]));
    assert_eq!(image["use_case"], "npu-image");
    assert_eq!(image["best"]["npu_use_case"], "npu_image");

    let embed = json_stdout(&run(&["best", "npu-embed", "--json", "--memory", "24"]));
    assert_eq!(embed["use_case"], "npu-embed");
    assert_eq!(embed["best"]["npu_use_case"], "npu_embed");

    assert_ne!(
        vision["best"]["model_id"], speech["best"]["model_id"],
        "vision and speech should pick different models"
    );
}

#[test]
fn recommend_npu_respects_ane_only_and_limit() {
    let v = json_stdout(&run(&[
        "recommend",
        "--use-case",
        "npu-vision",
        "--ane-only",
        "--limit",
        "3",
        "--json",
        "--memory",
        "24",
    ]));
    let rows = v.as_array().expect("array");
    assert!(!rows.is_empty());
    assert!(rows.len() <= 3);
    for r in rows {
        assert_eq!(r["ane_supported"], "yes");
        assert_eq!(r["npu_use_case"], "npu_vision");
        assert_ne!(r["verdict"], "unsupported");
    }

    let overall = json_stdout(&run(&[
        "recommend",
        "--use-case",
        "npu",
        "--limit",
        "4",
        "--json",
        "--memory",
        "24",
    ]));
    let orows = overall.as_array().expect("array");
    assert!(!orows.is_empty());
    assert!(orows.len() <= 4);
}

#[test]
fn fit_npu_ane_only_task_csv_and_sort() {
    let v = json_stdout(&run(&[
        "fit",
        "--npu",
        "--ane-only",
        "--json",
        "--memory",
        "24",
    ]));
    let rows = v.as_array().expect("array");
    assert!(!rows.is_empty());
    for r in rows {
        assert_eq!(r["ane_supported"], "yes");
        assert!(r["score"]["composite"].as_f64().unwrap() >= 0.0);
        assert!(r["execution_path"].is_string());
    }

    let det = json_stdout(&run(&[
        "fit",
        "--npu",
        "--task",
        "detection",
        "--json",
        "--memory",
        "24",
    ]));
    let drows = det.as_array().expect("array");
    assert!(!drows.is_empty());
    for r in drows {
        assert_eq!(r["task"], "detection");
    }

    let out = run(&["fit", "--npu", "--csv", "--memory", "24", "-n", "5"]);
    assert!(out.status.success());
    let text = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 6, "header + 5 rows");
    assert!(lines[0].starts_with("model,task,npu_use_case,framework,ane_supported"));

    let sorted = json_stdout(&run(&[
        "fit", "--npu", "--sort", "tps", "-n", "5", "--json", "--memory", "24",
    ]));
    let srows = sorted.as_array().unwrap();
    let ips: Vec<f64> = srows
        .iter()
        .filter(|r| r["verdict"] != "unsupported")
        .map(|r| r["score"]["throughput_ips"].as_f64().unwrap())
        .collect();
    assert!(
        ips.windows(2).all(|w| w[0] >= w[1]),
        "throughput not descending: {ips:?}"
    );
}

#[test]
fn info_finds_npu_models_and_still_finds_llm_models() {
    let v = json_stdout(&run(&[
        "info",
        "whisper-base-coreml",
        "--json",
        "--memory",
        "24",
    ]));
    assert_eq!(v["model"]["id"], "whisper-base-coreml");
    assert_eq!(v["use_case"], "npu-speech");
    assert_eq!(v["ranked"]["compute_unit"], "CPU_AND_NE");
    assert_eq!(v["model"]["task"], "speech_to_text");
    assert!(
        v["ranked"]["example_command"]
            .as_str()
            .unwrap()
            .contains("bench-npu")
    );
    assert!(v["ranked"]["score"]["composite"].as_f64().unwrap() > 0.0);

    let human = run(&["info", "whisper-base-coreml", "--memory", "24"]);
    assert!(human.status.success());
    let text = String::from_utf8_lossy(&human.stdout);
    assert!(text.contains("Whisper Base"));
    assert!(text.contains("ANE supported: yes"));
    assert!(text.contains("Next: npulab bench-npu"));

    let llm = json_stdout(&run(&[
        "info",
        "qwen2.5-coder-7b",
        "--use-case",
        "coder",
        "--json",
        "--memory",
        "24",
    ]));
    assert_eq!(llm["model"]["id"], "qwen2.5-coder-7b");
    assert_eq!(llm["use_case"], "coder");
}

#[test]
fn bench_npu_fails_cleanly_without_writing_fake_records() {
    let dir = tempdir().expect("tempdir");
    let store = dir.path().join("npu_benchmarks.json");

    let out = run_with_env(
        &[
            "bench-npu",
            "whisper-base-coreml",
            "--model-path",
            "/nonexistent/npulab/missing.mlmodelc",
            "--json",
        ],
        &store,
    );
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr).to_lowercase();
    assert!(
        err.contains("not found") || err.contains("requires macos"),
        "unexpected stderr: {err}"
    );
    assert!(!store.exists(), "failed bench must not write any records");

    let out = run_with_env(
        &[
            "bench-npu",
            "totally-unknown-npu-model",
            "--model-path",
            "whatever.mlmodelc",
        ],
        &store,
    );
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("NPU model not found"));

    let out = run_with_env(
        &[
            "bench-npu",
            "whisper-base-coreml",
            "--model-path",
            "/nonexistent/npulab/missing.mlmodelc",
            "--units",
            "BOGUS_UNIT",
        ],
        &store,
    );
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("unknown compute unit"));
    assert!(!store.exists());
}

#[test]
fn human_best_npu_shows_winner_card_and_next_command() {
    let out = run(&["best", "npu-vision", "--memory", "24"]);
    assert!(out.status.success());
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("BEST NPU-VISION MODEL"));
    assert!(text.contains("Path:"));
    assert!(text.contains("Score:"));
    assert!(text.contains("Next: npulab bench-npu"));
    assert!(text.contains("Runner-ups"));
}

#[test]
fn bare_npulab_non_tty_exits_and_prints_npu_gpu_summary() {
    let dir = tempdir().expect("tempdir");
    let out = Command::new(bin())
        .args([
            "--ollama-url",
            "http://127.0.0.1:1",
            "--llamacpp-url",
            "http://127.0.0.1:1",
        ])
        .env("NPULAB_BENCH_FILE", dir.path().join("benchmarks.json"))
        .env(
            "NPULAB_NPU_BENCH_FILE",
            dir.path().join("npu_benchmarks.json"),
        )
        .output()
        .expect("binary runs");
    assert!(
        out.status.success(),
        "bare npulab failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("NPU:"), "summary must mention NPU: {text}");
    assert!(text.contains("GPU"), "summary must mention GPU: {text}");
    assert!(
        text.contains("Ollama"),
        "summary must mention Ollama: {text}"
    );
}
