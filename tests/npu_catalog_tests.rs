use std::collections::BTreeSet;

use npulab::npu::{AneSupport, NpuCatalog, NpuUseCase};

#[test]
fn embedded_npu_catalog_is_valid_and_large_enough() {
    let catalog = NpuCatalog::embedded().expect("embedded NPU catalog must validate");
    assert!(
        catalog.len() >= 20,
        "expected >= 20 NPU models, got {}",
        catalog.len()
    );
    let unique: BTreeSet<&str> = catalog.models().iter().map(|m| m.id.as_str()).collect();
    assert_eq!(unique.len(), catalog.len());
}

#[test]
fn every_npu_use_case_has_at_least_three_candidates() {
    let catalog = NpuCatalog::embedded().expect("catalog");
    for uc in NpuUseCase::ALL {
        let eligible = catalog.eligible_for(uc);
        assert!(
            eligible.len() >= 3,
            "NPU use case {} only has {} candidates",
            uc.id(),
            eligible.len()
        );
    }
}

#[test]
fn catalog_contains_honest_no_and_unknown_ane_entries() {
    let catalog = NpuCatalog::embedded().expect("catalog");
    let no = catalog
        .models()
        .iter()
        .filter(|m| m.ane_supported == AneSupport::No)
        .count();
    let unknown = catalog
        .models()
        .iter()
        .filter(|m| m.ane_supported == AneSupport::Unknown)
        .count();
    assert!(no >= 2, "expected >=2 ane_supported=no models, got {no}");
    assert!(
        unknown >= 2,
        "expected >=2 ane_supported=unknown models, got {unknown}"
    );
}

#[test]
fn npu_catalog_lookup_by_id_and_find() {
    let catalog = NpuCatalog::embedded().expect("catalog");
    let m = catalog.get("whisper-base-coreml").expect("model");
    assert_eq!(m.task, npulab::npu::Task::SpeechToText);
    assert_eq!(m.npu_use_case, NpuUseCase::NpuSpeech);
    assert!(m.ane_yes());
    assert!(m.example_command.contains("npulab bench-npu"));
    assert!(catalog.find("Whisper Base").is_some());
    assert!(catalog.find("does-not-exist").is_none());
}

#[test]
fn malformed_npu_catalog_is_rejected() {
    let dup = r#"[
      {"id":"a","name":"A","family":"F","task":"detection","npu_use_case":"npu_vision","framework":"coreml","input_types":["image"],"size_mb":10,"memory_mb":20,"ane_supported":"yes","recommended_compute_unit":"CPU_AND_NE","ref_latency_ms_38tops":1.0,"quality_score":80,"use_case_scores":{"npu_vision":80,"npu_speech":0,"npu_image":0,"npu_embed":0},"example_command":"x"},
      {"id":"a","name":"A","family":"F","task":"detection","npu_use_case":"npu_vision","framework":"coreml","input_types":["image"],"size_mb":10,"memory_mb":20,"ane_supported":"yes","recommended_compute_unit":"CPU_AND_NE","ref_latency_ms_38tops":1.0,"quality_score":80,"use_case_scores":{"npu_vision":80,"npu_speech":0,"npu_image":0,"npu_embed":0},"example_command":"x"}
    ]"#;
    assert!(NpuCatalog::from_json(dup).is_err());

    let bad_mem = r#"[{"id":"a","name":"A","family":"F","task":"detection","npu_use_case":"npu_vision","framework":"coreml","input_types":["image"],"size_mb":100,"memory_mb":20,"ane_supported":"yes","recommended_compute_unit":"CPU_AND_NE","ref_latency_ms_38tops":1.0,"quality_score":80,"use_case_scores":{"npu_vision":80,"npu_speech":0,"npu_image":0,"npu_embed":0},"example_command":"x"}]"#;
    assert!(NpuCatalog::from_json(bad_mem).is_err());

    let bad_score = r#"[{"id":"a","name":"A","family":"F","task":"detection","npu_use_case":"npu_vision","framework":"coreml","input_types":["image"],"size_mb":10,"memory_mb":20,"ane_supported":"yes","recommended_compute_unit":"CPU_AND_NE","ref_latency_ms_38tops":1.0,"quality_score":180,"use_case_scores":{"npu_vision":80,"npu_speech":0,"npu_image":0,"npu_embed":0},"example_command":"x"}]"#;
    assert!(NpuCatalog::from_json(bad_score).is_err());
}

#[test]
fn npu_use_case_parses_cli_aliases() {
    use std::str::FromStr;
    assert_eq!(
        NpuUseCase::from_str("npu-vision").unwrap(),
        NpuUseCase::NpuVision
    );
    assert_eq!(
        NpuUseCase::from_str("npu-speech").unwrap(),
        NpuUseCase::NpuSpeech
    );
    assert_eq!(
        NpuUseCase::from_str("npu-image").unwrap(),
        NpuUseCase::NpuImage
    );
    assert_eq!(
        NpuUseCase::from_str("npu-embed").unwrap(),
        NpuUseCase::NpuEmbed
    );
    assert_eq!(
        NpuUseCase::from_str("vision").unwrap(),
        NpuUseCase::NpuVision
    );
    assert!(NpuUseCase::from_str("bogus").is_err());
}
