use npulab::catalog::{Capability, Catalog};
use npulab::usecase::{UseCase, UseCases};

#[test]
fn embedded_catalog_is_valid_and_large_enough() {
    let catalog = Catalog::embedded().expect("embedded catalog must validate");
    assert!(catalog.len() >= 30, "expected at least 30 models");
    let unique: std::collections::BTreeSet<&str> =
        catalog.models().iter().map(|m| m.id.as_str()).collect();
    assert_eq!(unique.len(), catalog.len());
}

#[test]
fn every_use_case_has_at_least_three_candidates() {
    let catalog = Catalog::embedded().expect("catalog");
    let profiles = UseCases::embedded().expect("use cases");
    for uc in UseCase::ALL {
        let eligible = catalog.eligible_for(uc, &profiles);
        assert!(
            eligible.len() >= 3,
            "use case {} only has {} candidates",
            uc.id(),
            eligible.len()
        );
    }
}

#[test]
fn use_case_weights_sum_to_one() {
    let profiles = UseCases::embedded().expect("use cases");
    assert_eq!(profiles.all().len(), UseCase::ALL.len());
    for p in profiles.all() {
        let sum = p.weights.sum();
        assert!(
            (sum - 1.0).abs() <= 1e-6,
            "weights for {} sum to {sum}",
            p.id
        );
        assert!(p.target_tps > 0.0);
        assert!(p.target_context > 0);
    }
}

#[test]
fn multimodal_and_embedding_gate_on_capability() {
    let catalog = Catalog::embedded().expect("catalog");
    let profiles = UseCases::embedded().expect("use cases");
    for m in catalog.eligible_for(UseCase::Multimodal, &profiles) {
        assert!(
            m.has_capability(Capability::Vision),
            "{} lacks vision",
            m.id
        );
    }
    for m in catalog.eligible_for(UseCase::Embedding, &profiles) {
        assert!(
            m.has_capability(Capability::Embedding),
            "{} lacks embedding",
            m.id
        );
    }
}

#[test]
fn catalog_rejects_duplicate_ids_and_bad_params() {
    let dup = r#"[
      {"id":"a","name":"A","family":"F","params_b":1.0,"active_params_b":1.0,"max_context":1024,"kv_bytes_per_token":1024,"capabilities":[],"ollama_tag":"a","use_case_scores":{"general":10,"chat":10,"coder":10,"cyber":10,"reasoning":10,"multimodal":0,"embedding":0}},
      {"id":"a","name":"B","family":"F","params_b":1.0,"active_params_b":1.0,"max_context":1024,"kv_bytes_per_token":1024,"capabilities":[],"ollama_tag":"b","use_case_scores":{"general":10,"chat":10,"coder":10,"cyber":10,"reasoning":10,"multimodal":0,"embedding":0}}
    ]"#;
    assert!(Catalog::from_json(dup).is_err());

    let bad_active = r#"[
      {"id":"a","name":"A","family":"F","params_b":1.0,"active_params_b":2.0,"max_context":1024,"kv_bytes_per_token":1024,"capabilities":[],"ollama_tag":"a","use_case_scores":{"general":10,"chat":10,"coder":10,"cyber":10,"reasoning":10,"multimodal":0,"embedding":0}}
    ]"#;
    assert!(Catalog::from_json(bad_active).is_err());
}

#[test]
fn catalog_lookup_works_by_id_and_ollama_tag() {
    let catalog = Catalog::embedded().expect("catalog");
    let m = catalog.find("qwen2.5-coder:7b").expect("ollama tag lookup");
    assert_eq!(m.id, "qwen2.5-coder-7b");
    assert_eq!(m.run_command(), "ollama run qwen2.5-coder:7b");
    assert!(catalog.find("does-not-exist").is_none());
}
