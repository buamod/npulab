use std::collections::BTreeSet;

use npulab::catalog::Catalog;
use npulab::npu::{Framework, NpuCatalog};

#[test]
fn embedded_catalogs_reach_curated_scale_without_duplicates() {
    let npu = NpuCatalog::embedded().expect("npu catalog");
    let llm = Catalog::embedded().expect("llm catalog");
    assert!(
        npu.len() >= 150,
        "expected >=150 NPU models, got {}",
        npu.len()
    );
    assert!(
        llm.len() >= 120,
        "expected >=120 LLM models, got {}",
        llm.len()
    );
    let total = npu.len() + llm.len();
    assert!(
        (270..=600).contains(&total),
        "total {total} outside 270..=600"
    );

    let npu_ids: BTreeSet<&str> = npu.models().iter().map(|m| m.id.as_str()).collect();
    assert_eq!(npu_ids.len(), npu.len(), "duplicate NPU ids");
    let llm_ids: BTreeSet<&str> = llm.models().iter().map(|m| m.id.as_str()).collect();
    assert_eq!(llm_ids.len(), llm.len(), "duplicate LLM ids");
}

#[test]
fn npu_catalog_covers_all_vendor_frameworks_and_real_hf_repos() {
    let npu = NpuCatalog::embedded().expect("npu catalog");
    for fw in [
        Framework::Coreml,
        Framework::OpenVino,
        Framework::Qnn,
        Framework::RyzenAi,
    ] {
        let n = npu.models().iter().filter(|m| m.framework == fw).count();
        assert!(n >= 10, "expected >=10 models for {fw:?}, got {n}");
    }
    let with_repo = npu
        .models()
        .iter()
        .filter(|m| m.hf_repo.contains('/'))
        .count();
    assert!(
        with_repo >= 120,
        "expected >=120 NPU rows with real hf_repo, got {with_repo}"
    );
    let fastvit = npu.get("fastvit-t8-coreml").expect("fastvit");
    assert_eq!(fastvit.hf_repo, "apple/coreml-FastViT-T8");
    assert!(!fastvit.release_date.is_empty());

    let llm = Catalog::embedded().expect("llm catalog");
    let llm_repos = llm
        .models()
        .iter()
        .filter(|m| m.hf_repo.contains('/'))
        .count();
    assert!(
        llm_repos >= 100,
        "expected >=100 LLM rows with real hf_repo, got {llm_repos}"
    );
}

#[test]
fn classic_benchmarked_models_remain_in_catalog() {
    let llm = Catalog::embedded().expect("llm catalog");
    for id in [
        "qwen3-30b-a3b",
        "qwen2.5-coder-7b",
        "lily-cybersecurity-8b",
        "llama3.2-3b",
        "llama3.1-8b",
    ] {
        assert!(llm.get(id).is_some(), "missing classic model {id}");
    }
    let npu = NpuCatalog::embedded().expect("npu catalog");
    for id in [
        "yolo11n-coreml",
        "whisper-small-coreml",
        "realesrgan-x4-coreml",
        "bge-small-en-v1.5-coreml",
    ] {
        assert!(npu.get(id).is_some(), "missing classic NPU model {id}");
    }
}
