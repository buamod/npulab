use std::io::{Read, Write};
use std::net::TcpListener;
use std::thread;
use std::time::Duration;

use npulab::bench::{BenchRecord, BenchRuntime, BenchStore, build_record, run_benchmark};
use npulab::catalog::Catalog;
use npulab::fit::Quantization;
use npulab::hardware::SystemProfile;
use npulab::hardware::apple::build_apple_profile;
use npulab::runtime::{self, RuntimeMeasurement, RuntimeStatus};
use npulab::score::{BenchLookup, Confidence, NoBench, best_pick, score_model};
use npulab::usecase::{UseCase, UseCases};
use tempfile::tempdir;

const M4_HW: &str = include_str!("fixtures/hardware/apple_m4_max_hardware.json");
const M4_DISP: &str = include_str!("fixtures/hardware/apple_m4_max_displays.json");
const M4_IOREG: &str = include_str!("fixtures/hardware/apple_m4_max_ioreg.txt");

fn m4_max() -> SystemProfile {
    build_apple_profile(M4_HW, M4_DISP, M4_IOREG, "aarch64").expect("profile")
}

struct MockServer {
    url: String,
    handle: thread::JoinHandle<()>,
}

impl MockServer {
    /// Spawn a one-shot-per-response HTTP server. Each tuple is (status, content_type, body).
    fn start(responses: Vec<(u16, &'static str, String)>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let handle = thread::spawn(move || {
            for (status, ctype, body) in responses {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                let mut buf = Vec::new();
                let mut tmp = [0u8; 4096];
                loop {
                    match stream.read(&mut tmp) {
                        Ok(0) => break,
                        Ok(n) => {
                            buf.extend_from_slice(&tmp[..n]);
                            if buf.windows(4).any(|w| w == b"\r\n\r\n") {
                                break;
                            }
                        }
                        Err(_) => break,
                    }
                }
                // Drain body if Content-Length is present.
                let head = String::from_utf8_lossy(&buf).to_string();
                let mut content_len = 0usize;
                for line in head.lines() {
                    if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                        content_len = v.trim().parse().unwrap_or(0);
                    }
                }
                let header_end = buf
                    .windows(4)
                    .position(|w| w == b"\r\n\r\n")
                    .map(|p| p + 4)
                    .unwrap_or(buf.len());
                while buf.len() < header_end + content_len {
                    match stream.read(&mut tmp) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => buf.extend_from_slice(&tmp[..n]),
                    }
                }
                let reason = match status {
                    200 => "OK",
                    404 => "Not Found",
                    500 => "Internal Server Error",
                    _ => "Status",
                };
                let response = format!(
                    "HTTP/1.1 {status} {reason}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(response.as_bytes());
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
fn ollama_version_and_tags_parse_from_mock_http() {
    let version_server = MockServer::start(vec![(
        200,
        "application/json",
        r#"{"version":"0.40.16"}"#.to_string(),
    )]);
    let v = runtime::ollama::version(&version_server.url).expect("version");
    assert_eq!(v, "0.40.16");
    version_server.finish();

    let tags_server = MockServer::start(vec![(
        200,
        "application/json",
        r#"{"models":[{"name":"qwen2.5-coder:7b"},{"name":"llama3.1:8b"}]}"#.to_string(),
    )]);
    let models = runtime::ollama::list_models(&tags_server.url).expect("tags");
    assert_eq!(models.len(), 2);
    assert_eq!(models[0].name, "qwen2.5-coder:7b");
    tags_server.finish();
}

#[test]
fn ollama_streaming_benchmark_computes_exact_tps() {
    let ndjson = concat!(
        "{\"response\":\"A \",\"done\":false}\n",
        "{\"response\":\"NPU.\",\"done\":false}\n",
        "{\"response\":\"\",\"done\":true,\"eval_count\":100,\"eval_duration\":2000000000,",
        "\"prompt_eval_count\":20,\"prompt_eval_duration\":500000000}\n"
    );
    let server = MockServer::start(vec![(200, "application/x-ndjson", ndjson.to_string())]);
    let m =
        runtime::ollama::generate(&server.url, "llama3.1:8b", "hi", None, 10).expect("generate");
    assert_eq!(m.runtime, "ollama");
    assert_eq!(m.model, "llama3.1:8b");
    assert!((m.tps - 50.0).abs() < 1e-9, "tps was {}", m.tps);
    assert!((m.prompt_tps.unwrap() - 40.0).abs() < 1e-9);
    server.finish();
}

#[test]
fn llama_cpp_timings_parse_and_health_probe_works() {
    let body = r#"{"content":"ok","timings":{"prompt_n":10,"prompt_ms":250.0,"predicted_n":40,"predicted_ms":2000.0}}"#;
    let m = runtime::llamacpp::parse_completion_timings(body).expect("timings");
    assert_eq!(m.runtime, "llama.cpp");
    assert!((m.tps - 20.0).abs() < 1e-9);
    assert!((m.prompt_tps.unwrap() - 40.0).abs() < 1e-9);

    let server = MockServer::start(vec![(
        200,
        "application/json",
        r#"{"status":"ok"}"#.to_string(),
    )]);
    assert!(runtime::llamacpp::health(&server.url).expect("health"));
    server.finish();
}

#[test]
fn runtime_probe_reports_ollama_and_llamacpp_status() {
    let server = MockServer::start(vec![
        (
            200,
            "application/json",
            r#"{"version":"0.40.16"}"#.to_string(),
        ),
        (
            200,
            "application/json",
            r#"{"models":[{"name":"llama3.2:1b"}]}"#.to_string(),
        ),
        (200, "application/json", r#"{"status":"ok"}"#.to_string()),
    ]);
    let status: RuntimeStatus = runtime::probe_runtimes(&server.url, &server.url);
    assert_eq!(status.ollama_version.as_deref(), Some("0.40.16"));
    assert!(status.ollama_running);
    assert_eq!(status.ollama_models, 1);
    assert!(status.llamacpp_running);
    server.finish();
}

#[test]
fn offline_runtime_errors_are_clean_and_probe_does_not_panic() {
    let dead = "http://127.0.0.1:1";
    let err = runtime::ollama::generate(dead, "x", "hi", None, 2).expect_err("must fail offline");
    assert!(err.contains("failed"), "unexpected error: {err}");
    let status = runtime::probe_runtimes(dead, dead);
    assert!(!status.ollama_running);
    assert_eq!(status.ollama_version, None);
    assert_eq!(status.ollama_models, 0);
    assert!(!status.llamacpp_running);

    let body = r#"{"timings":{"predicted_n":0,"predicted_ms":0}}"#;
    assert!(runtime::llamacpp::parse_completion_timings(body).is_err());
}

#[test]
fn benchmark_roundtrip_persistence_uses_temp_file() {
    let dir = tempdir().expect("tempdir");
    let path = dir.path().join("nested").join("benchmarks.json");
    let mut store = BenchStore::load(&path).expect("missing file loads empty");
    assert!(store.is_empty());

    let hw = m4_max();
    let catalog = Catalog::embedded().expect("catalog");
    let model = catalog.get("qwen2.5-coder-7b").expect("model");
    let measurement = RuntimeMeasurement {
        tps: 42.5,
        prompt_tps: Some(120.0),
        runtime: "ollama".to_string(),
        model: model.ollama_tag.clone(),
    };
    let record = build_record(&hw, model, Quantization::Q8_0, 8192, &measurement);
    store.upsert(record);
    store.save().expect("save");

    let reloaded = BenchStore::load(&path).expect("reload");
    assert_eq!(reloaded.len(), 1);
    let fp = hw.fingerprint();
    assert_eq!(
        reloaded.measured_tps(&fp, "qwen2.5-coder-7b", "Q8_0", 8192),
        Some(42.5)
    );
    assert_eq!(
        reloaded.measured_tps(&fp, "qwen2.5-coder-7b", "Q8_0", 4096),
        None
    );
    assert_eq!(
        reloaded.measured_tps("other-hw", "qwen2.5-coder-7b", "Q8_0", 8192),
        None
    );
}

#[test]
fn benchmark_record_feeds_the_score_engine() {
    let hw = m4_max();
    let catalog = Catalog::embedded().expect("catalog");
    let profiles = UseCases::embedded().expect("profiles");
    let uc = profiles.get(UseCase::Chat);
    let model = catalog.get("llama3.1-8b").expect("model");
    let fit = npulab::fit::fit_model(model, &hw, uc, None);
    let fp = hw.fingerprint();

    let before = score_model(model, &hw, uc, &fit, &NoBench, &fp);
    assert_eq!(before.confidence, Confidence::Estimated);

    let mut store = BenchStore {
        path: std::path::PathBuf::from("unused.json"),
        records: vec![BenchRecord {
            hardware_fingerprint: fp.clone(),
            model_id: model.id.clone(),
            ollama_tag: model.ollama_tag.clone(),
            quantization: fit.quantization.label().to_string(),
            context: fit.context,
            tps: 500.0,
            prompt_tps: None,
            runtime: "ollama".to_string(),
            measured_at_unix: 0,
        }],
    };
    let after = score_model(model, &hw, uc, &fit, &store, &fp);
    assert_eq!(after.confidence, Confidence::MeasuredLocal);
    assert_eq!(after.tps, 500.0);
    assert!(after.composite > before.composite);

    let winner = best_pick(&catalog, &hw, &profiles, UseCase::Chat, &store, None).expect("winner");
    assert_eq!(winner.model_id, "llama3.1-8b");

    // upsert replaces the same key instead of duplicating
    let rec = BenchRecord {
        hardware_fingerprint: fp,
        model_id: model.id.clone(),
        ollama_tag: model.ollama_tag.clone(),
        quantization: fit.quantization.label().to_string(),
        context: fit.context,
        tps: 600.0,
        prompt_tps: None,
        runtime: "ollama".to_string(),
        measured_at_unix: 1,
    };
    store.upsert(rec);
    assert_eq!(store.len(), 1);
    assert_eq!(store.records[0].tps, 600.0);
}

#[test]
fn run_benchmark_against_mock_ollama_produces_record() {
    let ndjson =
        "{\"response\":\"ok\",\"done\":true,\"eval_count\":64,\"eval_duration\":1000000000}\n";
    let show = r#"{"details":{"quantization_level":"Q4_K_M"}}"#;
    let server = MockServer::start(vec![
        (200, "application/json", show.to_string()),
        (200, "application/x-ndjson", ndjson.to_string()),
    ]);
    let hw = m4_max();
    let catalog = Catalog::embedded().expect("catalog");
    let model = catalog.get("llama3.2-1b").expect("model");
    let rec = run_benchmark(
        &hw,
        model,
        Quantization::Q8_0,
        2048,
        BenchRuntime::Ollama,
        &server.url,
        "hello",
    )
    .expect("benchmark");
    assert!((rec.tps - 64.0).abs() < 1e-9);
    assert_eq!(rec.model_id, "llama3.2-1b");
    assert_eq!(rec.quantization, "Q4_K_M", "records what is installed");
    assert_eq!(rec.runtime, "ollama");
    server.finish();
}

#[test]
fn llama_cpp_benchmark_requires_the_requested_model_to_be_loaded() {
    let catalog = Catalog::embedded().expect("catalog");
    let model = catalog.get("llama3.1-8b").expect("model");
    let loaded = runtime::llamacpp::parse_props(
        r#"{"model_path":"/m/Llama-3.1-8B-Instruct-Q4_K_M.gguf","default_generation_settings":{"n_ctx":8192}}"#,
    )
    .expect("props");
    assert_eq!(loaded.context, 8192);
    assert_eq!(
        npulab::bench::check_loaded_model(model, &loaded.file_name).expect("match"),
        "Q4_K_M"
    );
    assert!(npulab::bench::check_loaded_model(model, "Qwen3-8B-Q4_K_M.gguf").is_err());
    assert!(npulab::bench::check_loaded_model(model, "Llama-3.1-8B.gguf").is_err());
}
