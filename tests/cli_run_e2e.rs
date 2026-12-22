use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::process::{Command, Output, Stdio};
use std::thread;
use std::time::Duration;

use npulab::npu::{ComputeUnit, NpuCatalog, RunKind, run_kind};
use npulab::output::{NpuRunOutput, render_npu_run};
use npulab::runtime::coreml::CoreMlOutputValue;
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

struct MockServer {
    url: String,
    handle: thread::JoinHandle<()>,
}

impl MockServer {
    fn start(responses: Vec<(&'static str, String)>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().unwrap();
        let handle = thread::spawn(move || {
            for (ctype, body) in responses {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                let _ = stream.set_read_timeout(Some(Duration::from_secs(3)));
                let mut buf = Vec::new();
                let mut tmp = [0u8; 4096];
                loop {
                    match stream.read(&mut tmp) {
                        Ok(0) => break,
                        Ok(n) => {
                            buf.extend_from_slice(&tmp[..n]);
                            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                                let head = String::from_utf8_lossy(&buf[..pos]).to_string();
                                let mut content_len = 0usize;
                                for line in head.lines() {
                                    if let Some(v) =
                                        line.to_ascii_lowercase().strip_prefix("content-length:")
                                    {
                                        content_len = v.trim().parse().unwrap_or(0);
                                    }
                                }
                                if buf.len() >= pos + 4 + content_len {
                                    break;
                                }
                            }
                        }
                        Err(_) => break,
                    }
                }
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
            }
        });
        Self {
            url: format!("http://{addr}"),
            handle,
        }
    }

    fn finish(self) {
        let _ = self.handle.join();
    }
}

#[test]
fn run_kind_classifies_direct_pipeline_and_third_party_honestly() {
    let catalog = NpuCatalog::embedded().expect("catalog");
    assert_eq!(
        run_kind(catalog.get("fastvit-t8-coreml").unwrap()),
        RunKind::Direct
    );
    assert_eq!(
        run_kind(catalog.get("yolo11n-coreml").unwrap()),
        RunKind::Direct
    );
    assert_eq!(
        run_kind(catalog.get("whisper-small-coreml").unwrap()),
        RunKind::Pipeline
    );
    assert_eq!(
        run_kind(catalog.get("nomic-embed-v1.5-coreml").unwrap()),
        RunKind::Pipeline
    );
    assert_eq!(
        run_kind(catalog.get("sd15-palettized-6bit-coreml").unwrap()),
        RunKind::Pipeline
    );
    assert_eq!(
        run_kind(catalog.get("ppocr-mobile-openvino").unwrap()),
        RunKind::ThirdParty
    );
    assert_eq!(
        run_kind(catalog.get("bge-small-en-v1.5-coreml").unwrap()),
        RunKind::Pipeline
    );
}

#[test]
fn run_npu_refuses_pipeline_and_third_party_with_clear_messages() {
    let dir = tempdir().expect("tempdir");
    let pipe = run_env(
        &["run", "whisper-small-coreml", "--input", "x.jpg"],
        dir.path(),
    );
    assert!(!pipe.status.success());
    let err = String::from_utf8_lossy(&pipe.stderr).to_lowercase();
    assert!(err.contains("pipeline"), "stderr: {err}");
    assert!(err.contains("official runtime"), "stderr: {err}");

    let third = run_env(
        &["run", "ppocr-mobile-openvino", "--input", "x.jpg"],
        dir.path(),
    );
    assert!(!third.status.success());
    let err = String::from_utf8_lossy(&third.stderr).to_lowercase();
    assert!(err.contains("third-party"), "stderr: {err}");
    assert!(err.contains("cannot run on this host"), "stderr: {err}");
}

#[test]
fn run_npu_requires_download_then_input() {
    let dir = tempdir().expect("tempdir");
    let out = run_env(&["run", "fastvit-t8-coreml"], dir.path());
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("not downloaded"), "stderr: {err}");
    assert!(
        err.contains("npulab pull fastvit-t8-coreml"),
        "stderr: {err}"
    );

    // Create a fake cached bundle so auto-path resolves, then check --input requirement.
    let fake = dir
        .path()
        .join("models")
        .join("apple--coreml-FastViT-T8")
        .join("FastViTT8F16.mlmodelc");
    fs::create_dir_all(&fake).unwrap();
    let out = run_env(&["run", "fastvit-t8-coreml"], dir.path());
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("--input"), "stderr: {err}");
    assert!(err.contains("--demo"), "stderr: {err}");

    let unknown = run_env(&["run", "totally-unknown-model"], dir.path());
    assert!(!unknown.status.success());
    assert!(String::from_utf8_lossy(&unknown.stderr).contains("model not found"));
}

#[test]
fn run_llm_prompt_uses_ollama_and_reports_gpu_execution() {
    let dir = tempdir().expect("tempdir");
    let server = MockServer::start(vec![
        (
            "application/json",
            r#"{"models":[{"name":"llama3.2:3b"}]}"#.to_string(),
        ),
        (
            "application/json",
            r#"{"response":"NPUs accelerate fixed graphs.","done":true}"#.to_string(),
        ),
    ]);
    let out = run_env(
        &[
            "run",
            "llama3.2-3b",
            "--prompt",
            "What does an NPU do?",
            "--ollama-url",
            &server.url,
        ],
        dir.path(),
    );
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(
        text.contains("NPUs accelerate fixed graphs."),
        "stdout: {text}"
    );
    server.finish();

    let server = MockServer::start(vec![
        (
            "application/json",
            r#"{"models":[{"name":"llama3.2:3b"}]}"#.to_string(),
        ),
        (
            "application/json",
            r#"{"response":"json answer","done":true}"#.to_string(),
        ),
    ]);
    let out = run_env(
        &[
            "run",
            "llama3.2-3b",
            "--prompt",
            "hi",
            "--json",
            "--ollama-url",
            &server.url,
        ],
        dir.path(),
    );
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let v: Value = serde_json::from_slice(&out.stdout).expect("json");
    assert_eq!(v["response"], "json answer");
    assert_eq!(v["runtime"], "ollama");
    assert!(v["execution"].as_str().unwrap().contains("GPU"));
    server.finish();
}

#[test]
fn run_llm_not_pulled_and_offline_fail_cleanly() {
    let dir = tempdir().expect("tempdir");
    let server = MockServer::start(vec![("application/json", r#"{"models":[]}"#.to_string())]);
    let out = run_env(
        &[
            "run",
            "llama3.2-3b",
            "--prompt",
            "hi",
            "--ollama-url",
            &server.url,
        ],
        dir.path(),
    );
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("not pulled in Ollama"), "stderr: {err}");
    assert!(err.contains("npulab pull"), "stderr: {err}");
    server.finish();

    let out = run_env(
        &[
            "run",
            "llama3.2-3b",
            "--prompt",
            "hi",
            "--ollama-url",
            "http://127.0.0.1:1",
        ],
        dir.path(),
    );
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("Ollama is not reachable"), "stderr: {err}");
}

#[test]
fn run_llm_interactive_repl_reads_stdin_lines() {
    let dir = tempdir().expect("tempdir");
    let server = MockServer::start(vec![
        (
            "application/json",
            r#"{"models":[{"name":"llama3.2:3b"}]}"#.to_string(),
        ),
        (
            "application/json",
            r#"{"response":"repl answer","done":true}"#.to_string(),
        ),
    ]);
    let mut child = Command::new(bin())
        .args(["run", "llama3.2-3b", "--ollama-url", &server.url])
        .env("NPULAB_BENCH_FILE", dir.path().join("benchmarks.json"))
        .env(
            "NPULAB_NPU_BENCH_FILE",
            dir.path().join("npu_benchmarks.json"),
        )
        .env("NPULAB_MODELS_DIR", dir.path().join("models"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn");
    {
        let stdin = child.stdin.as_mut().expect("stdin");
        stdin.write_all(b"hello\n").unwrap();
    }
    let out = child.wait_with_output().expect("wait");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("npulab chat"), "stdout: {text}");
    assert!(text.contains("repl answer"), "stdout: {text}");
    server.finish();
}

#[test]
fn render_npu_run_card_shows_label_probabilities_and_latency() {
    let out = NpuRunOutput {
        model_id: "fastvit-t8-coreml".to_string(),
        name: "FastViT-T8 (Core ML)".to_string(),
        input: "dog.jpg".to_string(),
        compute_unit: ComputeUnit::CpuAndNe,
        latency_ms: 0.41,
        iterations: 5,
        outputs: vec![
            CoreMlOutputValue {
                name: "classLabel".to_string(),
                kind: "string".to_string(),
                value: Some("golden retriever".to_string()),
                top: None,
                shape: None,
                count: None,
                min: None,
                max: None,
            },
            CoreMlOutputValue {
                name: "classLabelProbs".to_string(),
                kind: "dictionary".to_string(),
                value: None,
                top: Some(vec![
                    ("golden retriever".to_string(), 0.912),
                    ("Labrador retriever".to_string(), 0.061),
                ]),
                shape: None,
                count: None,
                min: None,
                max: None,
            },
        ],
    };
    let card = render_npu_run(&out);
    assert!(card.contains("NPU / Core ML inference"));
    assert!(card.contains("Compute unit: CPU_AND_NE"));
    assert!(card.contains("Label: golden retriever"));
    assert!(card.contains("Top predictions:"));
    assert!(card.contains("#1"));
    assert!(card.contains("91.20%"));
    assert!(card.contains("Labrador retriever"));
    assert!(card.contains("Latency: 0.41 ms"));
}
