use std::collections::HashMap;

use npulab::catalog::{Catalog, Model};
use npulab::fit::{FitLevel, Quantization};
use npulab::hardware::SystemProfile;
use npulab::hardware::apple::build_apple_profile;
use npulab::hardware::probe::cpu_only_profile;
use npulab::score::{
    BenchLookup, Confidence, NoBench, best_pick, context_score, estimate_tps, fit_score,
    quant_penalty, rank_models, score_model, speed_score,
};
use npulab::usecase::{UseCase, UseCases};

const M4_HW: &str = include_str!("fixtures/hardware/apple_m4_max_hardware.json");
const M4_DISP: &str = include_str!("fixtures/hardware/apple_m4_max_displays.json");
const M4_IOREG: &str = include_str!("fixtures/hardware/apple_m4_max_ioreg.txt");

fn m4_max() -> SystemProfile {
    build_apple_profile(M4_HW, M4_DISP, M4_IOREG, "aarch64").expect("profile")
}

#[derive(Default)]
struct MapBench {
    entries: HashMap<(String, String, String, u64), f64>,
}

impl MapBench {
    fn insert(&mut self, fp: &str, model: &str, quant: &str, ctx: u64, tps: f64) {
        self.entries
            .insert((fp.into(), model.into(), quant.into(), ctx), tps);
    }
}

impl BenchLookup for MapBench {
    fn measured_tps(&self, fp: &str, model: &str, quant: &str, ctx: u64) -> Option<f64> {
        self.entries
            .get(&(fp.into(), model.into(), quant.into(), ctx))
            .copied()
    }
}

#[test]
fn quant_penalties_match_pinned_values() {
    assert_eq!(quant_penalty(Quantization::Q8_0), 0.0);
    assert_eq!(quant_penalty(Quantization::Q6K), 1.0);
    assert_eq!(quant_penalty(Quantization::Q5KM), 2.0);
    assert_eq!(quant_penalty(Quantization::Q4KM), 4.0);
    assert_eq!(quant_penalty(Quantization::Q3KM), 9.0);
    assert_eq!(quant_penalty(Quantization::Q2K), 16.0);
}

#[test]
fn speed_and_fit_and_context_scores_match_pinned_curves() {
    assert_eq!(speed_score(45.0, 45.0), 100.0);
    assert!((speed_score(22.5, 45.0) - 50.0).abs() < 1e-9);
    assert_eq!(speed_score(90.0, 45.0), 100.0);
    assert_eq!(speed_score(0.0, 45.0), 0.0);

    assert_eq!(fit_score(0.10), 80.0);
    assert!((fit_score(0.40) - 90.0).abs() < 1e-9);
    assert_eq!(fit_score(0.50), 100.0);
    assert_eq!(fit_score(0.75), 100.0);
    assert!((fit_score(0.85) - 70.0).abs() < 1e-9);
    assert!((fit_score(0.98) - 35.0).abs() < 1e-9);
    assert_eq!(fit_score(0.99), 0.0);

    assert_eq!(context_score(8192, 8192), 100.0);
    assert_eq!(context_score(4096, 8192), 50.0);
    assert_eq!(context_score(16384, 8192), 100.0);
}

#[test]
fn estimate_tps_uses_bandwidth_and_efficiency_for_dense_models() {
    let catalog = Catalog::embedded().expect("catalog");
    let model: &Model = catalog.get("llama3.1-8b").expect("model");
    let est = estimate_tps(model, Quantization::Q4KM, 8192, 410.0);
    let weights = 8.03 * (4.8 / 8.0);
    let expected = (410.0 / weights) * 0.55;
    assert!((est - expected).abs() < 1e-9);
}

#[test]
fn best_picks_differ_between_chat_coder_and_cyber_on_m4_max() {
    let catalog = Catalog::embedded().expect("catalog");
    let profiles = UseCases::embedded().expect("profiles");
    let hw = m4_max();

    let chat = best_pick(&catalog, &hw, &profiles, UseCase::Chat, &NoBench, None).expect("chat");
    let coder = best_pick(&catalog, &hw, &profiles, UseCase::Coder, &NoBench, None).expect("coder");
    let cyber = best_pick(&catalog, &hw, &profiles, UseCase::Cyber, &NoBench, None).expect("cyber");

    assert!(chat.fit.verdict.is_runnable());
    assert!(coder.fit.verdict.is_runnable());
    assert!(cyber.fit.verdict.is_runnable());

    assert_eq!(chat.model_id, "qwen3-30b-a3b", "chat pick");
    assert_eq!(coder.model_id, "qwen2.5-coder-7b", "coder pick");
    // No dedicated cyber model is published, so the coder model wins this use case.
    assert_eq!(cyber.model_id, "qwen2.5-coder-7b", "cyber pick");

    assert_ne!(chat.model_id, coder.model_id);
    assert_ne!(chat.model_id, cyber.model_id);
}

#[test]
fn measured_tps_overrides_estimate_and_flips_confidence() {
    let catalog = Catalog::embedded().expect("catalog");
    let profiles = UseCases::embedded().expect("profiles");
    let hw = m4_max();
    let uc = profiles.get(UseCase::Chat);
    let model = catalog.get("llama3.1-8b").expect("model");
    let fit = npulab::fit::fit_model(model, &hw, uc, None);
    let fp = hw.fingerprint();

    let no_bench = score_model(model, &hw, uc, &fit, &NoBench, &fp);
    assert_eq!(no_bench.confidence, Confidence::Estimated);
    assert_eq!(no_bench.tps_measured, None);

    let mut bench = MapBench::default();
    bench.insert(&fp, &model.id, fit.quantization.label(), fit.context, 200.0);
    let measured = score_model(model, &hw, uc, &fit, &bench, &fp);
    assert_eq!(measured.confidence, Confidence::MeasuredLocal);
    assert_eq!(measured.tps, 200.0);
    assert_eq!(measured.tps_measured, Some(200.0));
    assert!(measured.tps > no_bench.tps);
    assert!(measured.speed >= no_bench.speed);
    assert!(measured.composite >= no_bench.composite);
}

#[test]
fn measured_benchmark_can_change_the_winner() {
    let catalog = Catalog::embedded().expect("catalog");
    let profiles = UseCases::embedded().expect("profiles");
    let hw = m4_max();
    let fp = hw.fingerprint();

    let uc = profiles.get(UseCase::Chat);
    let chat_est = best_pick(&catalog, &hw, &profiles, UseCase::Chat, &NoBench, None).unwrap();

    // Give an 8B model a huge measured speed so speed-weighting lifts it to the top.
    let alt = catalog.get("llama3.1-8b").expect("model");
    let alt_fit = npulab::fit::fit_model(alt, &hw, uc, None);
    let mut bench = MapBench::default();
    bench.insert(
        &fp,
        &alt.id,
        alt_fit.quantization.label(),
        alt_fit.context,
        500.0,
    );
    let winner = best_pick(&catalog, &hw, &profiles, UseCase::Chat, &bench, None).unwrap();
    assert_eq!(winner.model_id, alt.id);
    assert_eq!(winner.score.confidence, Confidence::MeasuredLocal);
    assert_ne!(winner.model_id, chat_est.model_id);
}

#[test]
fn too_tight_models_are_scored_zero_and_never_win() {
    let catalog = Catalog::embedded().expect("catalog");
    let profiles = UseCases::embedded().expect("profiles");
    let tiny = cpu_only_profile(4, 4.0, 2.0, "x86_64");

    let ranked = rank_models(
        &catalog,
        &tiny,
        &profiles,
        UseCase::Reasoning,
        &NoBench,
        None,
    );
    assert!(!ranked.is_empty());
    let first = ranked.first().unwrap();
    assert!(first.fit.verdict.is_runnable());

    let mut seen_too_tight = false;
    let mut seen_runnable_after_too_tight = false;
    let mut last_was_too_tight = false;
    for r in &ranked {
        if r.fit.verdict == FitLevel::TooTight {
            seen_too_tight = true;
            last_was_too_tight = true;
            assert_eq!(r.score.composite, 0.0);
        } else {
            if last_was_too_tight {
                seen_runnable_after_too_tight = true;
            }
            last_was_too_tight = false;
        }
    }
    assert!(seen_too_tight, "expected some too-tight models on 4GB");
    assert!(
        !seen_runnable_after_too_tight,
        "runnable models must precede too-tight ones"
    );

    let best = best_pick(
        &catalog,
        &tiny,
        &profiles,
        UseCase::Reasoning,
        &NoBench,
        None,
    )
    .expect("at least one runnable model on 4GB");
    assert_ne!(best.fit.verdict, FitLevel::TooTight);
}

#[test]
fn multimodal_winner_supports_vision() {
    let catalog = Catalog::embedded().expect("catalog");
    let profiles = UseCases::embedded().expect("profiles");
    let hw = m4_max();
    let best = best_pick(
        &catalog,
        &hw,
        &profiles,
        UseCase::Multimodal,
        &NoBench,
        None,
    )
    .expect("multimodal pick");
    let model = catalog.get(&best.model_id).expect("model");
    assert!(model.has_capability(npulab::catalog::Capability::Vision));
}
