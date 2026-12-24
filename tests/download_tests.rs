use std::cell::RefCell;
use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::thread;

use npulab::download::{
    DownloadClient, InstalledIndex, download_hf_repo, encode_path, find_auto_model_path,
    ollama_pull, parse_hf_repo_files_json, select_artifact_files, select_bundle_files,
};
use npulab::unified::{CatalogRow, RowSource};
use tempfile::tempdir;

const FASTVIT_REPO_JSON: &str = r#"{
  "id": "apple/coreml-FastViT-T8",
  "sha": "0123456789abcdef0123456789abcdef01234567",
  "siblings": [
    {"rfilename": ".gitattributes"},
    {"rfilename": "README.md"},
    {"rfilename": "LICENSE"},
    {"rfilename": "FastViTT8F16.mlpackage/Manifest.json", "size": 3},
    {"rfilename": "FastViTT8F16.mlpackage/Data/com.apple.CoreML/model.mlmodel", "size": 3},
    {"rfilename": "FastViTT8F16.mlpackage/Data/com.apple.CoreML/weights/weight.bin", "size": 3,
     "lfs": {"sha256": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"}}
  ]
}"#;

const WHISPERKIT_REPO_JSON: &str = r#"{
  "id": "argmaxinc/whisperkit-coreml",
  "siblings": [
    {"rfilename": "README.md"},
    {"rfilename": "config.json"},
    {"rfilename": "openai_whisper-large-v3/AudioEncoder.mlmodelc/model.mil"},
    {"rfilename": "openai_whisper-large-v3/TextDecoder.mlmodelc/model.mil"},
    {"rfilename": "distil-whisper_distil-large-v3/AudioEncoder.mlmodelc/model.mil"},
    {"rfilename": "distil-whisper_distil-large-v3/MelSpectrogram.mlmodelc/model.mil"}
  ]
}"#;

struct MockDownloadClient {
    manifest: String,
    downloads: RefCell<Vec<(String, PathBuf)>>,
    fail_url_contains: Option<String>,
}

impl MockDownloadClient {
    fn new(manifest: &str) -> Self {
        Self {
            manifest: manifest.to_string(),
            downloads: RefCell::new(Vec::new()),
            fail_url_contains: None,
        }
    }
}

impl DownloadClient for MockDownloadClient {
    fn get_text(&self, _url: &str) -> Result<String, String> {
        Ok(self.manifest.clone())
    }

    fn download_to(&self, url: &str, dest: &Path) -> Result<u64, String> {
        if let Some(bad) = &self.fail_url_contains
            && url.contains(bad)
        {
            return Err(format!("simulated download failure for {url}"));
        }
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let payload = b"abc";
        fs::write(dest, payload).map_err(|e| e.to_string())?;
        self.downloads
            .borrow_mut()
            .push((url.to_string(), dest.to_path_buf()));
        Ok(payload.len() as u64)
    }
}

#[test]
fn parses_siblings_and_encodes_paths() {
    let files = parse_hf_repo_files_json(FASTVIT_REPO_JSON).expect("parse");
    assert_eq!(files.len(), 6);
    assert!(parse_hf_repo_files_json("{}").is_err());
    assert_eq!(encode_path("a b/model.mlmodel"), "a%20b/model.mlmodel");
    assert_eq!(encode_path("A/B_C-d.mlpackage"), "A/B_C-d.mlpackage");
}

#[test]
fn selects_mlpackage_bundle_and_skips_docs() {
    let files = parse_hf_repo_files_json(FASTVIT_REPO_JSON).unwrap();
    let selected = select_bundle_files(&files).expect("bundle");
    assert_eq!(selected.len(), 3);
    assert!(
        selected
            .iter()
            .all(|f| f.starts_with("FastViTT8F16.mlpackage/"))
    );
    assert!(
        !selected
            .iter()
            .any(|f| f.contains("README") || f.contains("LICENSE"))
    );
}

#[test]
fn requires_explicit_selection_between_nested_mlmodelc_artifacts() {
    let files = parse_hf_repo_files_json(WHISPERKIT_REPO_JSON).unwrap();
    let path = "openai_whisper-large-v3/AudioEncoder.mlmodelc";
    assert!(select_bundle_files(&files).unwrap_err().contains(path));
    assert_eq!(
        select_artifact_files(&files, Some(path)).unwrap(),
        [format!("{path}/model.mil")]
    );
}

#[test]
fn selects_single_mlmodel_and_rejects_formats_without_a_runtime() {
    let mlmodel = vec!["README.md".to_string(), "model.mlmodel".to_string()];
    assert_eq!(
        select_bundle_files(&mlmodel).unwrap(),
        vec!["model.mlmodel".to_string()]
    );
    let other = vec!["model.onnx".to_string(), "model.xml".to_string()];
    assert!(select_bundle_files(&other).is_err());
}

#[test]
fn downloads_bundle_into_cache_and_marks_installed() {
    let dir = tempdir().expect("tempdir");
    let models_dir = dir.path().join("models");
    let client = MockDownloadClient::new(FASTVIT_REPO_JSON);
    let pulled = download_hf_repo("apple/coreml-FastViT-T8", &models_dir, &client).expect("pull");
    assert_eq!(pulled.repo_id, "apple/coreml-FastViT-T8");
    assert_eq!(pulled.files.len(), 3);
    assert!(pulled.local_dir.ends_with("apple--coreml-FastViT-T8"));
    let entry = PathBuf::from(pulled.entry_path.expect("entry path"));
    assert!(entry.is_dir());
    assert!(entry.to_string_lossy().ends_with("FastViTT8F16.mlpackage"));
    assert!(entry.join("Manifest.json").is_file());
    assert!(
        entry
            .join("Data/com.apple.CoreML/weights/weight.bin")
            .is_file()
    );

    let downloads = client.downloads.borrow();
    assert_eq!(downloads.len(), 3);
    assert!(downloads.iter().all(|(url, _)| {
        url.starts_with("https://huggingface.co/apple/coreml-FastViT-T8/resolve/0123456789abcdef0123456789abcdef01234567/")
    }));

    let idx = InstalledIndex::scan(&models_dir);
    assert!(idx.is_installed("apple/coreml-FastViT-T8"));
    assert!(!idx.is_installed("argmaxinc/whisperkit-coreml"));
    let auto = idx
        .resolve_auto_path("apple/coreml-FastViT-T8")
        .expect("auto path");
    assert_eq!(auto.file_name().unwrap(), "FastViTT8F16.mlpackage");
    assert_eq!(
        find_auto_model_path(Path::new(&pulled.local_dir)).unwrap(),
        auto
    );

    let mut rows = vec![CatalogRow {
        id: "fastvit-t8-coreml".to_string(),
        repo_id: "apple/coreml-FastViT-T8".to_string(),
        name: "FastViT".to_string(),
        provider: "FastViT".to_string(),
        family: "FastViT".to_string(),
        accel: "ANE/CoreML".to_string(),
        framework: "coreml".to_string(),
        params_or_size: "45 MB".to_string(),
        score: 80.0,
        speed_display: "100 inf/s".to_string(),
        quant_or_unit: "CPU_AND_NE".to_string(),
        disk_display: "45 MB".to_string(),
        mem_pct: 1.0,
        ctx_or_input: "classification".to_string(),
        date: "-".to_string(),
        fit_badge: "Perfect".to_string(),
        runnable_on_host: true,
        native_on_host_npu: true,
        use_case: "npu_vision".to_string(),
        source: RowSource::NpuCatalog,
        installed: false,
        run_command: "x".to_string(),
        quality: 80.0,
        speed_score: 100.0,
        fit_score: 100.0,
        context_or_hw_score: 100.0,
        confidence: "estimated".to_string(),
    }];
    idx.mark_rows(&mut rows);
    assert!(rows[0].installed);
}

#[test]
fn interrupted_download_is_not_visible_in_the_cache() {
    let dir = tempdir().expect("tempdir");
    let mut client = MockDownloadClient::new(FASTVIT_REPO_JSON);
    client.fail_url_contains = Some("weight.bin".into());
    let repo = "apple/coreml-FastViT-T8";
    assert!(download_hf_repo(repo, dir.path(), &client).is_err());
    assert!(!InstalledIndex::scan(dir.path()).is_installed(repo));
    assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);

    client.fail_url_contains = None;
    assert!(download_hf_repo(repo, dir.path(), &client).is_ok());
    assert!(download_hf_repo(repo, dir.path(), &client).is_err());
    assert!(InstalledIndex::scan(dir.path()).is_installed(repo));
}

#[test]
fn refuses_a_same_size_file_with_the_wrong_lfs_checksum() {
    let dir = tempdir().expect("tempdir");
    let manifest = FASTVIT_REPO_JSON.replace("ba7816bf", "deadbeef");
    let client = MockDownloadClient::new(&manifest);
    let repo = "apple/coreml-FastViT-T8";
    assert!(
        download_hf_repo(repo, dir.path(), &client)
            .unwrap_err()
            .contains("SHA-256 mismatch")
    );
    assert!(!InstalledIndex::scan(dir.path()).is_installed(repo));
}

#[test]
fn ollama_tags_mark_installed_and_errors_are_clean() {
    let dir = tempdir().expect("tempdir");
    let idx = InstalledIndex::scan(&dir.path().join("missing")).with_ollama_tags(vec![
        "llama3.2:3b".to_string(),
        "qwen2.5-coder:7b".to_string(),
    ]);
    assert!(idx.is_installed("llama3.2:3b"));
    assert!(idx.is_installed("qwen2.5-coder"));
    assert!(!idx.is_installed("llama3.3:70b"));
    assert!(idx.resolve_auto_path("llama3.2:3b").is_none());

    let err = download_hf_repo(
        "noslash",
        &dir.path().join("models"),
        &MockDownloadClient::new(FASTVIT_REPO_JSON),
    )
    .expect_err("bad repo");
    assert!(err.contains("invalid Hugging Face repo"));
}

fn read_full_request(stream: &mut std::net::TcpStream) {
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
                        if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                            content_len = v.trim().parse().unwrap_or(0);
                        }
                    }
                    let expected = pos + 4 + content_len;
                    if buf.len() >= expected {
                        break;
                    }
                }
            }
            Err(_) => break,
        }
    }
}

#[test]
fn ollama_pull_streams_ndjson_success_and_reports_errors() {
    // Success mock server
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().unwrap();
    let handle = thread::spawn(move || {
        if let Ok((mut stream, _)) = listener.accept() {
            read_full_request(&mut stream);
            let body = "{\"status\":\"pulling manifest\"}\n{\"status\":\"success\"}\n";
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.flush();
        }
    });
    ollama_pull("llama3.2:3b", &format!("http://{addr}")).expect("pull ok");
    handle.join().unwrap();

    // Error mock server
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().unwrap();
    let handle = thread::spawn(move || {
        if let Ok((mut stream, _)) = listener.accept() {
            read_full_request(&mut stream);
            let body = "{\"error\":\"model not found\"}\n";
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.flush();
        }
    });
    let err = ollama_pull("missing:tag", &format!("http://{addr}")).expect_err("must fail");
    assert!(err.contains("model not found"), "err: {err}");
    handle.join().unwrap();
}
