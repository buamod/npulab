use std::process::{Command, Output};

use npulab::npu::ComputeUnit;
use npulab::npu::bench::NpuBenchRecord;
use npulab::output::render_bench_npu;
use serde_json::Value;
use tempfile::tempdir;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_npulab")
}

fn run_env(args: &[&str], dir: &std::path::Path) -> Output {
    Command::new(bin())
        .args(args)
        .env("NPULAB_BENCH_FILE", dir.join("benchmarks.json"))
        .env("NPULAB_NPU_BENCH_FILE", dir.join("npu_benchmarks.json"))
        .env("NPULAB_SAVED_MODELS_FILE", dir.join("saved_models.json"))
        .env("NPULAB_MODELS_DIR", dir.join("models"))
        .env("NPULAB_THEME_FILE", dir.join("theme"))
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
fn search_local_catalog_json_and_accel_filters() {
    let dir = tempdir().expect("tempdir");
    let all = json_stdout(&run_env(
        &["search", "whisper", "--json", "--memory", "24"],
        dir.path(),
    ));
    let rows = all.as_array().expect("array");
    assert!(!rows.is_empty());
    for r in rows {
        let hay = format!(
            "{} {} {} {}",
            r["id"].as_str().unwrap(),
            r["name"].as_str().unwrap(),
            r["provider"].as_str().unwrap(),
            r["use_case"].as_str().unwrap()
        )
        .to_lowercase();
        assert!(hay.contains("whisper"), "row does not match whisper: {hay}");
        assert!(r["fit_badge"].is_string());
        assert!(r["runnable_on_host"].is_boolean());
        assert_eq!(r["installed"], false);
    }

    let npu = json_stdout(&run_env(
        &[
            "search",
            "classification",
            "--npu",
            "--json",
            "--memory",
            "24",
            "-n",
            "5",
        ],
        dir.path(),
    ));
    let nrows = npu.as_array().expect("array");
    assert!(!nrows.is_empty());
    for r in nrows {
        let fw = r["framework"].as_str().unwrap();
        assert!(
            matches!(fw, "coreml" | "openvino" | "qnn" | "ryzen_ai"),
            "unexpected framework {fw}"
        );
    }

    let llm = json_stdout(&run_env(
        &[
            "search", "llama", "--llm", "--json", "--memory", "24", "-n", "5",
        ],
        dir.path(),
    ));
    let lrows = llm.as_array().expect("array");
    assert!(!lrows.is_empty());
    for r in lrows {
        assert_eq!(r["framework"], "gguf");
        assert_eq!(r["accel"], "GPU");
    }
}

fn system_json(dir: &std::path::Path) -> Value {
    json_stdout(&run_env(
        &[
            "system",
            "--json",
            "--ollama-url",
            "http://127.0.0.1:1",
            "--llamacpp-url",
            "http://127.0.0.1:1",
        ],
        dir,
    ))
}

#[test]
fn unified_fit_honors_explicit_use_case_perfect_and_sort() {
    let dir = tempdir().expect("tempdir");
    let mut args = [
        "fit",
        "--all",
        "--use-case",
        "coder",
        "--sort",
        "mem",
        "--json",
        "--memory",
        "24",
    ]
    .to_vec();
    let all = json_stdout(&run_env(&args, dir.path()));
    let rows = all.as_array().expect("rows");
    assert!(rows.len() > 1);
    assert!(
        rows.iter()
            .all(|r| r["use_case"] == "coder" && r["source"] == "llm_catalog")
    );
    assert!(rows.windows(2).all(|pair| {
        let first_runnable = pair[0]["runnable_on_host"].as_bool().unwrap();
        let second_runnable = pair[1]["runnable_on_host"].as_bool().unwrap();
        if first_runnable == second_runnable {
            pair[0]["mem_pct"].as_f64().unwrap() <= pair[1]["mem_pct"].as_f64().unwrap()
        } else {
            first_runnable
        }
    }));
    let expected: Vec<_> = rows
        .iter()
        .filter(|r| r["fit_badge"] == "Perfect")
        .cloned()
        .collect();
    assert!(
        expected.len() < rows.len(),
        "fixture must include non-perfect fits"
    );
    args.push("--perfect");
    assert_eq!(
        json_stdout(&run_env(&args, dir.path())),
        Value::Array(expected)
    );
}

/// Core ML exists on macOS; a plain Linux host has no runtime for any NPU-catalog model.
fn host_runs_npu_models() -> bool {
    cfg!(target_os = "macos")
}

fn has_npu(sys: &Value) -> bool {
    sys["npu"]["present"] == true
}

fn has_gpu_backend(sys: &Value) -> bool {
    matches!(
        sys["hardware"]["backend"].as_str(),
        Some("metal" | "cuda" | "rocm")
    )
}

#[test]
fn fit_unified_all_laptop_npu_perfect_filters() {
    let dir = tempdir().expect("tempdir");
    let sys = system_json(dir.path());
    let all = json_stdout(&run_env(
        &["fit", "--all", "--json", "--memory", "24"],
        dir.path(),
    ));
    let all_rows = all.as_array().expect("array");
    assert!(
        all_rows.len() >= 240,
        "expected >=240 rows for --all, got {}",
        all_rows.len()
    );
    assert!(all_rows.iter().any(|r| r["runnable_on_host"] == false));
    assert!(all_rows.iter().any(|r| r["framework"] == "coreml"));
    assert!(all_rows.iter().any(|r| r["framework"] == "gguf"));

    let laptop = json_stdout(&run_env(
        &["fit", "--fit", "laptop", "--json", "--memory", "24"],
        dir.path(),
    ));
    let lrows = laptop.as_array().expect("array");
    assert!(!lrows.is_empty());
    assert!(lrows.len() <= all_rows.len());
    assert!(lrows.iter().all(|r| r["runnable_on_host"] == true));

    let native = json_stdout(&run_env(
        &["fit", "--fit", "npu", "--json", "--memory", "24"],
        dir.path(),
    ));
    let nrows = native.as_array().expect("array");
    if has_npu(&sys) {
        assert!(!nrows.is_empty());
    } else {
        // Honesty: no NPU on this host => zero NPU-native claims.
        assert!(nrows.is_empty());
    }
    assert!(nrows.iter().all(|r| r["native_on_host_npu"] == true));
    assert!(nrows.len() <= lrows.len());

    let perfect = json_stdout(&run_env(
        &["fit", "--fit", "perfect", "--json", "--memory", "24"],
        dir.path(),
    ));
    let prows = perfect.as_array().expect("array");
    if has_gpu_backend(&sys) {
        assert!(!prows.is_empty());
    } else {
        // CPU-only hosts cap runnable verdicts at Good => no Perfect rows.
        assert!(prows.is_empty());
    }
    assert!(prows.iter().all(|r| r["fit_badge"] == "Perfect"));
}

#[test]
fn fit_unified_csv_header_and_limit() {
    let dir = tempdir().expect("tempdir");
    let out = run_env(&["fit", "--all", "--csv", "-n", "5"], dir.path());
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 6, "header + 5 rows");
    assert!(lines[0].starts_with("id,repo_id,provider,accel,framework"));
}

#[test]
fn guide_prints_search_pull_run_walkthrough_with_honest_scope() {
    let dir = tempdir().expect("tempdir");
    let out = run_env(
        &[
            "guide",
            "--ollama-url",
            "http://127.0.0.1:1",
            "--llamacpp-url",
            "http://127.0.0.1:1",
        ],
        dir.path(),
    );
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("Scope (honest)"));
    assert!(text.contains("NOT the Neural Engine"));
    assert!(text.contains("Ollama/llama.cpp LLM chat runs on the GPU"));
    assert!(text.contains("1. Search"));
    assert!(text.contains("2. Download"));
    assert!(text.contains("3. Run / benchmark"));
    assert!(text.contains("npulab search"));
    assert!(text.contains("npulab pull"));
    assert!(text.contains("npulab bench-npu"));
    assert!(text.contains("TUI quick keys"));

    let faster = run_env(&["guide", "fastvit-t8-coreml"], dir.path());
    let ftext = String::from_utf8_lossy(&faster.stdout);
    assert!(ftext.contains("npulab pull fastvit-t8-coreml"));
    assert!(ftext.contains("npulab bench-npu fastvit-t8-coreml --auto-path"));
    assert!(ftext.contains("NPU-native"));

    let llm = run_env(&["guide", "qwen2.5-coder-7b"], dir.path());
    let ltext = String::from_utf8_lossy(&llm.stdout);
    assert!(ltext.contains("ollama run qwen2.5-coder:7b"));
    assert!(ltext.contains("NOT the Neural Engine"));

    let js = json_stdout(&run_env(
        &[
            "guide",
            "--json",
            "--ollama-url",
            "http://127.0.0.1:1",
            "--llamacpp-url",
            "http://127.0.0.1:1",
        ],
        dir.path(),
    ));
    assert!(
        js["scope_note"]
            .as_str()
            .unwrap()
            .contains("NOT the Neural Engine")
    );
    assert_eq!(js["steps"].as_array().unwrap().len(), 3);
    assert!(js["hardware"].as_str().unwrap().contains("NPU"));
    assert!(js["model_commands"].is_array());
}

#[test]
fn bench_npu_auto_path_fails_cleanly_when_not_downloaded() {
    let dir = tempdir().expect("tempdir");
    let out = run_env(
        &[
            "bench-npu",
            "fastvit-t8-coreml",
            "--auto-path",
            "--ollama-url",
            "http://127.0.0.1:1",
        ],
        dir.path(),
    );
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("auto-detect"), "stderr: {err}");
    assert!(err.contains("npulab pull"), "stderr: {err}");
    assert!(!dir.path().join("npu_benchmarks.json").exists());
}

#[test]
fn invalid_theme_is_rejected_and_valid_theme_accepted() {
    let dir = tempdir().expect("tempdir");
    let bad = run_env(&["system", "--theme", "bogus-theme"], dir.path());
    assert!(!bad.status.success());
    assert!(String::from_utf8_lossy(&bad.stderr).contains("invalid --theme"));

    let ok = run_env(
        &[
            "system",
            "--theme",
            "dracula",
            "--json",
            "--ollama-url",
            "http://127.0.0.1:1",
            "--llamacpp-url",
            "http://127.0.0.1:1",
        ],
        dir.path(),
    );
    assert!(ok.status.success());
}

#[test]
fn bench_npu_render_card_shows_ane_speedup() {
    let rec = |unit, ms: f64| NpuBenchRecord {
        hardware_fingerprint: "hw".to_string(),
        model_id: "fastvit-t8-coreml".to_string(),
        runtime: "coreml".to_string(),
        compute_unit: unit,
        median_latency_ms: ms,
        throughput_ips: 1000.0 / ms,
        iterations: 20,
        measured_at_unix: 0,
    };
    let records = vec![
        rec(ComputeUnit::CpuOnly, 8.4),
        rec(ComputeUnit::CpuAndGpu, 2.6),
        rec(ComputeUnit::CpuAndNe, 0.95),
    ];
    let card = render_bench_npu(&records, "/tmp/npu.json");
    assert!(card.contains("Core ML compute-policy benchmark"));
    assert!(card.contains("actual placement was not measured"));
    assert!(card.contains("CPU_ONLY"));
    assert!(card.contains("CPU_AND_NE"));
    assert!(card.contains("8.84x"));
    assert!(card.contains("CPU_AND_NE speedup vs CPU_AND_GPU"));
    assert!(card.contains("Saved to /tmp/npu.json"));
}

#[test]
fn guide_and_info_show_real_run_commands_by_model_kind() {
    let dir = tempdir().expect("tempdir");
    let fast = run_env(&["guide", "fastvit-t8-coreml"], dir.path());
    let ftext = String::from_utf8_lossy(&fast.stdout);
    assert!(ftext.contains("npulab run fastvit-t8-coreml --input ./your-image.jpg"));

    let llm = run_env(&["guide", "qwen2.5-coder-7b"], dir.path());
    let ltext = String::from_utf8_lossy(&llm.stdout);
    assert!(ltext.contains("npulab run qwen2.5-coder-7b --prompt"));

    let info = json_stdout(&run_env(&["info", "qwen3-30b-a3b", "--json"], dir.path()));
    assert_eq!(info["model"]["id"], "qwen3-30b-a3b");
    assert_eq!(info["model"]["ollama_tag"], "qwen3:30b-a3b");

    let pipe = run_env(&["guide", "whisper-small-coreml"], dir.path());
    let ptext = String::from_utf8_lossy(&pipe.stdout);
    assert!(ptext.contains("run kind: pipeline"));
    assert!(ptext.contains("npulab bench-npu whisper-small-coreml --auto-path"));

    let info = run_env(&["info", "fastvit-t8-coreml"], dir.path());
    let itext = String::from_utf8_lossy(&info.stdout);
    assert!(itext.contains("Run:   npulab run fastvit-t8-coreml --input ./your-image.jpg"));
    assert!(itext.contains("Next: npulab bench-npu fastvit-t8-coreml --auto-path"));

    let info_pipe = run_env(&["info", "whisper-small-coreml"], dir.path());
    let pitext = String::from_utf8_lossy(&info_pipe.stdout);
    assert!(pitext.contains("pipeline/tokenizer model"));

    let info_third = run_env(&["info", "ppocr-mobile-openvino"], dir.path());
    let ttext = String::from_utf8_lossy(&info_third.stdout);
    assert!(ttext.contains("third-party NPU runtime"));
}

#[test]
fn stack_cli_json_and_human_for_profiles() {
    let dir = tempdir().expect("tempdir");
    let sys = system_json(dir.path());
    let v = json_stdout(&run_env(
        &["stack", "--profile", "cyber", "--json", "--memory", "24"],
        dir.path(),
    ));
    assert_eq!(v["profile"], "cyber");
    assert_eq!(v["profile_label"], "Cyber");
    let slots = v["slots"].as_array().expect("slots");
    if host_runs_npu_models() {
        assert!(slots.len() >= 4);
    } else {
        assert!(!slots.is_empty(), "the LLM slot still fits");
        assert!(
            slots.iter().all(|s| s["processor_kind"] == "gpu"),
            "no NPU slot is runnable without a runtime"
        );
    }
    assert!(slots.iter().any(|s| s["processor_kind"] == "gpu"));
    if has_npu(&sys) {
        assert!(slots.iter().any(|s| s["processor_kind"] == "npu"));
    } else {
        assert!(!slots.iter().any(|s| s["processor_kind"] == "npu"));
    }
    assert_eq!(v["memory_ok"], true);
    assert!(v["note"].as_str().unwrap().contains("Estimate only"));

    let human = run_env(
        &["stack", "--profile", "voice-agent", "--memory", "24"],
        dir.path(),
    );
    assert!(
        human.status.success(),
        "{}",
        String::from_utf8_lossy(&human.stderr)
    );
    let text = String::from_utf8_lossy(&human.stdout);
    assert!(text.contains("Workload stack estimate — VOICE AGENT profile"));
    assert!(text.contains("Accelerator task candidates"));
    assert!(text.contains("Primary LLM (CPU/GPU candidate)"));
    if host_runs_npu_models() {
        assert!(text.contains("Kokoro"));
    }
    assert!(text.contains("Estimated memory:"));
    assert!(!text.contains("no swap expected"));
    assert!(text.contains("npulab stack --profile voice-agent"));

    let bad = run_env(&["stack", "--profile", "bogus"], dir.path());
    assert!(!bad.status.success());
    assert!(String::from_utf8_lossy(&bad.stderr).contains("unknown stack profile"));
}
