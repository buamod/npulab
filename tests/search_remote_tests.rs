use std::collections::BTreeSet;

use npulab::hardware::SystemProfile;
use npulab::hardware::apple::build_apple_profile;
use npulab::search_remote::{
    LiveHfSearchClient, RemoteSearchClient, RepoKind, SavedModelsStore, encode_query,
    parse_hf_search_json, parse_params_from_name, score_discovered, search_remote,
};
use npulab::unified::{AccelFilter, CatalogRow, FitFilter, ProviderFilter, RowSource, filter_rows};
use tempfile::tempdir;

const M4_HW: &str = include_str!("fixtures/hardware/apple_m4_max_hardware.json");
const M4_DISP: &str = include_str!("fixtures/hardware/apple_m4_max_displays.json");
const M4_IOREG: &str = include_str!("fixtures/hardware/apple_m4_max_ioreg.txt");

const HF_FIXTURE: &str = r#"[
  {"id":"argmaxinc/whisperkit-coreml","author":"argmaxinc","createdAt":"2024-05-01T00:00:00.000Z","downloads":12000,"likes":80,"tags":["coreml","whisper","speech"]},
  {"id":"apple/coreml-FastViT-T8","author":"apple","createdAt":"2024-06-10T00:00:00.000Z","downloads":8000,"likes":50,"tags":["coreml","image-classification"]},
  {"id":"anemll/anemll-LLAMA32-1B-ctx1024","author":"anemll","createdAt":"2025-01-01T00:00:00.000Z","downloads":3000,"likes":20,"tags":["coreml","apple-neural-engine"]},
  {"id":"OpenVINO/yolov8-detection-int8-ov","author":"OpenVINO","createdAt":"2025-02-01T00:00:00.000Z","downloads":5000,"likes":10,"tags":["openvino","yolo","detection"]},
  {"id":"qualcomm/Whisper-Large-V3-Turbo","author":"qualcomm","createdAt":"2025-03-01T00:00:00.000Z","downloads":4000,"likes":25,"tags":["qnn","whisper"]},
  {"id":"amd/ryzen-ai-yolo-npu-int8","author":"amd","createdAt":"2025-04-01T00:00:00.000Z","downloads":2000,"likes":5,"tags":["ryzen-ai","npu","rai"]},
  {"id":"mlx-community/Qwen3-8B-4bit","author":"mlx-community","createdAt":"2025-05-01T00:00:00.000Z","downloads":50000,"likes":300,"tags":["mlx","4bit"]},
  {"id":"bartowski/Llama-3.1-8B-Instruct-GGUF","author":"bartowski","createdAt":"2025-06-01T00:00:00.000Z","downloads":90000,"likes":500,"tags":["gguf","llama"]}
]"#;

fn m4_max() -> SystemProfile {
    build_apple_profile(M4_HW, M4_DISP, M4_IOREG, "aarch64").expect("profile")
}

struct MockClient {
    body: Result<String, String>,
}

impl RemoteSearchClient for MockClient {
    fn search(&self, _query: &str, _limit: usize) -> Result<String, String> {
        self.body.clone()
    }
}

#[test]
fn query_encoding_handles_spaces_and_symbols() {
    assert_eq!(encode_query("whisper coreml"), "whisper%20coreml");
    assert_eq!(encode_query("Qwen3-8B"), "Qwen3-8B");
    assert_eq!(encode_query("a+b"), "a%2Bb");
}

#[test]
fn param_parser_handles_dense_moe_and_defaults() {
    assert_eq!(parse_params_from_name("Qwen3-8B"), (8.0, 8.0));
    assert_eq!(parse_params_from_name("Mixtral-8x7B-Instruct"), (56.0, 7.0));
    let (t, a) = parse_params_from_name("Qwen3-30B-A3B");
    assert_eq!(t, 30.0);
    assert_eq!(a, 3.0);
    let (t2, a2) = parse_params_from_name("mystery-model");
    assert_eq!(t2, 7.0);
    assert_eq!(a2, 7.0);
}

#[test]
fn fixture_search_classifies_npu_and_llm_repos_honestly_on_m4_max() {
    let hw = m4_max();
    let client = MockClient {
        body: Ok(HF_FIXTURE.to_string()),
    };
    let results = search_remote("models", 20, &client, &hw, &BTreeSet::new()).expect("search");
    assert_eq!(results.len(), 8);

    let by_repo = |needle: &str| {
        results
            .iter()
            .find(|r| r.repo_id.contains(needle))
            .expect(needle)
    };

    let whisper = by_repo("whisperkit");
    assert_eq!(whisper.kind, RepoKind::Npu);
    assert_eq!(whisper.framework, "coreml");
    assert_eq!(whisper.task.as_deref(), Some("speech_to_text"));
    assert!(whisper.row.native_on_host_npu);
    assert!(whisper.row.runnable_on_host);
    assert_eq!(whisper.row.source, RowSource::SavedRemote);
    assert_eq!(whisper.row.provider_group(), ProviderFilter::CoreMl);

    let fastvit = by_repo("FastViT");
    assert_eq!(fastvit.framework, "coreml");
    assert_eq!(fastvit.npu_use_case.as_deref(), Some("npu_vision"));
    assert!(fastvit.row.native_on_host_npu);

    let anemll = by_repo("anemll");
    assert_eq!(anemll.framework, "coreml");
    assert_eq!(anemll.row.provider_group(), ProviderFilter::Anemll);

    let ov = by_repo("OpenVINO");
    assert_eq!(ov.kind, RepoKind::Npu);
    assert_eq!(ov.framework, "openvino");
    assert!(!ov.row.native_on_host_npu, "OpenVINO is not Applen ANE");
    assert_eq!(ov.row.fit_badge, "Other runtime");
    assert!(!ov.row.runnable_on_host);
    assert_eq!(ov.row.provider_group(), ProviderFilter::OpenVino);

    let qc = by_repo("qualcomm");
    assert_eq!(qc.framework, "qnn");
    assert_eq!(qc.row.provider_group(), ProviderFilter::Qnn);
    assert!(!qc.row.native_on_host_npu);

    let amd = by_repo("ryzen-ai");
    assert_eq!(amd.framework, "ryzen_ai");
    assert_eq!(amd.row.provider_group(), ProviderFilter::RyzenAi);

    let mlx = by_repo("mlx-community");
    assert_eq!(mlx.kind, RepoKind::Llm);
    assert_eq!(mlx.framework, "mlx");
    assert!(!mlx.row.native_on_host_npu);
    assert_eq!(mlx.row.provider_group(), ProviderFilter::Mlx);

    let gguf = by_repo("bartowski");
    assert_eq!(gguf.kind, RepoKind::Llm);
    assert_eq!(gguf.framework, "gguf");
    assert_eq!(gguf.row.provider_group(), ProviderFilter::OllamaGguf);
    assert_eq!(gguf.row.use_case, "chat");
}

#[test]
fn search_deduplicates_against_existing_catalog_ids() {
    let hw = m4_max();
    let client = MockClient {
        body: Ok(HF_FIXTURE.to_string()),
    };
    let mut existing = BTreeSet::new();
    existing.insert("argmaxinc-whisperkit-coreml".to_string());
    let results = search_remote("coreml", 20, &client, &hw, &existing).expect("search");
    assert!(
        !results
            .iter()
            .any(|r| r.row.id == "argmaxinc-whisperkit-coreml")
    );
    assert_eq!(results.len(), 7);

    let limited = search_remote("coreml", 2, &client, &hw, &BTreeSet::new()).expect("limit");
    assert_eq!(limited.len(), 2);
}

#[test]
fn remote_search_errors_are_clean() {
    let hw = m4_max();
    let failing = MockClient {
        body: Err("GET https://huggingface.co failed: offline".to_string()),
    };
    let err = search_remote("whisper", 5, &failing, &hw, &BTreeSet::new()).expect_err("must fail");
    assert!(err.contains("offline"), "unexpected err: {err}");

    let bad_json = MockClient {
        body: Ok("not json".to_string()),
    };
    assert!(search_remote("whisper", 5, &bad_json, &hw, &BTreeSet::new()).is_err());
    assert!(parse_hf_search_json("{}").is_err());
}

#[test]
fn saved_models_store_roundtrips_and_merges_into_catalog_rows() {
    let dir = tempdir().expect("tempdir");
    let path = dir.path().join("nested").join("saved_models.json");
    let hw = m4_max();
    let repos = parse_hf_search_json(HF_FIXTURE).expect("fixture");
    let mut store = SavedModelsStore::load(&path).expect("empty");
    assert!(store.is_empty());

    for repo in &repos {
        store.add(score_discovered(repo, &hw));
    }
    assert_eq!(store.len(), 8);
    // Upsert same repo must replace, not duplicate.
    store.add(score_discovered(&repos[0], &hw));
    assert_eq!(store.len(), 8);
    store.save().expect("save");

    let reloaded = SavedModelsStore::load(&path).expect("reload");
    assert_eq!(reloaded.len(), 8);
    let rows: Vec<CatalogRow> = reloaded.rows();
    assert_eq!(rows.len(), 8);
    assert!(rows.iter().all(|r| r.source == RowSource::SavedRemote));
    let npu_only = filter_rows(
        &rows,
        FitFilter::AllPossible,
        AccelFilter::Npu,
        ProviderFilter::All,
        "",
    );
    assert_eq!(npu_only.len(), 6);
    let gguf = filter_rows(
        &rows,
        FitFilter::AllPossible,
        AccelFilter::All,
        ProviderFilter::OllamaGguf,
        "llama",
    );
    assert_eq!(gguf.len(), 1);
}

#[test]
fn live_client_type_exists_for_docs_and_compile_checks() {
    let _client = LiveHfSearchClient;
}
