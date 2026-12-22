use std::process::{Command, Output};

use npulab::catalog::{Capability, Catalog};
use serde_json::Value;
use tempfile::tempdir;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_npulab")
}

fn run(args: &[&str]) -> Output {
    Command::new(bin())
        .args(args)
        .env(
            "NPULAB_BENCH_FILE",
            "/tmp/npulab-nonexistent-bench-e2e.json",
        )
        .output()
        .expect("binary runs")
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
fn system_json_has_hardware_and_runtimes() {
    let out = run(&[
        "system",
        "--json",
        "--ollama-url",
        "http://127.0.0.1:1",
        "--llamacpp-url",
        "http://127.0.0.1:1",
    ]);
    let v = json_stdout(&out);
    assert!(v["hardware"]["chip_name"].is_string());
    assert!(v["hardware"]["ram_total_gb"].as_f64().unwrap() > 0.0);
    assert!(v["hardware"]["cpu_cores_total"].as_u64().unwrap() > 0);
    assert!(v["runtimes"]["ollama_running"].is_boolean());
    assert!(v["runtimes"]["llamacpp_running"].is_boolean());
}

#[test]
fn best_chat_and_cyber_json_pick_run_ready_models() {
    // Pin memory + bandwidth so picks are identical on macOS Metal and Linux CI CPU-only hosts.
    let chat = json_stdout(&run(&[
        "best",
        "chat",
        "--json",
        "--memory",
        "24",
        "--bandwidth",
        "410",
    ]));
    let cyber = json_stdout(&run(&[
        "best",
        "cyber",
        "--json",
        "--memory",
        "24",
        "--bandwidth",
        "410",
    ]));
    let coder = json_stdout(&run(&[
        "best",
        "coder",
        "--json",
        "--memory",
        "24",
        "--bandwidth",
        "410",
    ]));

    assert_eq!(chat["use_case"], "chat");
    assert_eq!(chat["use_case_name"], "Chat");
    let chat_best = &chat["best"];
    assert!(chat_best["model_id"].is_string());
    assert!(chat_best["score"]["composite"].as_f64().unwrap() > 0.0);
    assert_ne!(chat_best["fit"]["verdict"], "too_tight");
    assert!(
        chat_best["run_command"]
            .as_str()
            .unwrap()
            .starts_with("ollama run ")
    );
    assert!(chat["runner_ups"].is_array());

    let chat_id = chat["best"]["model_id"].as_str().unwrap();
    let cyber_id = cyber["best"]["model_id"].as_str().unwrap();
    let coder_id = coder["best"]["model_id"].as_str().unwrap();
    assert_ne!(chat_id, cyber_id);
    assert_ne!(chat_id, coder_id);
    assert_ne!(cyber_id, coder_id);
    assert_eq!(cyber_id, "lily-cybersecurity-8b");

    let chat2 = json_stdout(&run(&[
        "best", "chat", "--json", "--memory", "24", "-n", "2",
    ]));
    assert!(chat2["runner_ups"].as_array().unwrap().len() <= 1);
}

#[test]
fn recommend_filters_min_fit_tool_use_and_limit() {
    let v = json_stdout(&run(&[
        "recommend",
        "--use-case",
        "coder",
        "--min-fit",
        "good",
        "--tool-use",
        "--limit",
        "3",
        "--json",
        "--memory",
        "24",
    ]));
    let rows = v.as_array().expect("array");
    assert!(!rows.is_empty());
    assert!(rows.len() <= 3);
    let catalog = Catalog::embedded().expect("catalog");
    for r in rows {
        let verdict = r["fit"]["verdict"].as_str().unwrap();
        assert!(
            verdict == "perfect" || verdict == "good",
            "verdict {verdict}"
        );
        let id = r["model_id"].as_str().unwrap();
        let model = catalog.get(id).expect("model exists");
        assert!(
            model.has_capability(Capability::ToolUse),
            "{id} lacks tool_use"
        );
    }
}

#[test]
fn fit_perfect_json_and_csv_and_limit() {
    let sys = json_stdout(&run(&[
        "system",
        "--json",
        "--ollama-url",
        "http://127.0.0.1:1",
        "--llamacpp-url",
        "http://127.0.0.1:1",
    ]));
    let has_gpu = matches!(
        sys["hardware"]["backend"].as_str(),
        Some("metal" | "cuda" | "rocm")
    );
    let v = json_stdout(&run(&["fit", "--perfect", "--json", "--memory", "24"]));
    let rows = v.as_array().expect("array");
    if has_gpu {
        assert!(!rows.is_empty());
    } else {
        // CPU-only hosts cap every runnable verdict at Good, so Perfect is honestly empty.
        assert!(rows.is_empty());
    }
    for r in rows {
        assert_eq!(r["fit"]["verdict"], "perfect");
        assert!(r["score"]["composite"].as_f64().unwrap() > 0.0);
    }

    let out = run(&["fit", "--csv", "--memory", "24", "-n", "5"]);
    assert!(out.status.success());
    let text = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 6, "header + 5 rows");
    assert!(lines[0].starts_with("model,quant,context,verdict,run_mode,tps,confidence,score"));

    let sorted = json_stdout(&run(&[
        "fit", "--sort", "tps", "-n", "3", "--json", "--memory", "24",
    ]));
    let srows = sorted.as_array().unwrap();
    assert_eq!(srows.len(), 3);
    let tps: Vec<f64> = srows
        .iter()
        .map(|r| r["score"]["tps"].as_f64().unwrap())
        .collect();
    assert!(
        tps.windows(2).all(|w| w[0] >= w[1]),
        "tps must be descending: {tps:?}"
    );
}

#[test]
fn info_json_shows_breakdown() {
    let v = json_stdout(&run(&[
        "info",
        "qwen2.5-coder-7b",
        "--use-case",
        "coder",
        "--json",
        "--memory",
        "24",
    ]));
    assert_eq!(v["model"]["id"], "qwen2.5-coder-7b");
    assert_eq!(v["use_case"], "coder");
    assert!(v["ranked"]["score"]["quality"].as_f64().unwrap() > 0.0);
    assert!(v["ranked"]["score"]["speed"].as_f64().unwrap() >= 0.0);
    assert!(v["ranked"]["fit"]["quantization"].is_string());
    assert!(v["ranked"]["run_command"].is_string());
}

#[test]
fn doctor_json_reports_catalog_and_bench_store() {
    let dir = tempdir().expect("tempdir");
    let bench_path = dir.path().join("benchmarks.json");
    let out = Command::new(bin())
        .args([
            "doctor",
            "--json",
            "--ollama-url",
            "http://127.0.0.1:1",
            "--llamacpp-url",
            "http://127.0.0.1:1",
        ])
        .env("NPULAB_BENCH_FILE", &bench_path)
        .output()
        .expect("run");
    let v = json_stdout(&out);
    assert_eq!(v["version"], npulab::VERSION);
    assert!(v["catalog_models"].as_u64().unwrap() >= 30);
    assert_eq!(v["bench_file"], bench_path.display().to_string());
    assert_eq!(v["bench_records"], 0);
    assert!(v["fingerprint"].as_str().unwrap().contains('|'));
}

#[test]
fn system_and_doctor_json_report_npu_capability_and_catalog() {
    let sys = json_stdout(&run(&[
        "system",
        "--json",
        "--ollama-url",
        "http://127.0.0.1:1",
        "--llamacpp-url",
        "http://127.0.0.1:1",
    ]));
    assert!(sys["npu"]["present"].is_boolean());
    assert!(sys["npu"]["vendor"].is_string());
    assert!(sys["npu"]["honest_note"].is_string());
    assert!(sys["hardware"]["npu"]["present"].is_boolean());
    assert!(sys["npu_catalog_models"].as_u64().unwrap() >= 20);

    let dir = tempdir().expect("tempdir");
    let npu_bench = dir.path().join("npu_benchmarks.json");
    let out = Command::new(bin())
        .args([
            "doctor",
            "--json",
            "--ollama-url",
            "http://127.0.0.1:1",
            "--llamacpp-url",
            "http://127.0.0.1:1",
        ])
        .env("NPULAB_BENCH_FILE", dir.path().join("benchmarks.json"))
        .env("NPULAB_NPU_BENCH_FILE", &npu_bench)
        .output()
        .expect("run");
    let doc = json_stdout(&out);
    assert!(doc["npu_catalog_models"].as_u64().unwrap() >= 20);
    assert_eq!(doc["npu_bench_file"], npu_bench.display().to_string());
    assert_eq!(doc["npu_bench_records"], 0);
    assert!(doc["hardware"]["npu"]["vendor"].is_string());
}

#[test]
fn invalid_model_and_invalid_flags_fail_nonzero_with_message() {
    let out = run(&["info", "totally-not-a-model"]);
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("model not found"), "stderr: {err}");

    let out = run(&["best", "nonsense-usecase"]);
    assert!(!out.status.success());

    let out = run(&["--definitely-not-a-flag"]);
    assert!(!out.status.success());

    let out = run(&["bench", "llama3.2-1b", "--runtime", "bogus"]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("unknown runtime"));
}

#[test]
fn human_output_best_has_winner_card_and_command() {
    let out = run(&["best", "cyber", "--memory", "24"]);
    assert!(out.status.success());
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("BEST CYBER MODEL"));
    assert!(text.contains("Score:"));
    assert!(text.contains("ollama run "));
    assert!(text.contains("Runner-ups"));
}
