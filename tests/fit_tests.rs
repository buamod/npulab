use npulab::catalog::Catalog;
use npulab::fit::{
    FitLevel, Quantization, RunMode, cap_for_run_mode, evaluate_fit, fit_model, memory_footprint,
    verdict_for_utilization,
};
use npulab::hardware::apple::build_apple_profile;
use npulab::hardware::probe::cpu_only_profile;
use npulab::hardware::{Backend, BandwidthSource, SystemProfile};
use npulab::usecase::{UseCase, UseCases};

const M4_HW: &str = include_str!("fixtures/hardware/apple_m4_max_hardware.json");
const M4_DISP: &str = include_str!("fixtures/hardware/apple_m4_max_displays.json");
const M4_IOREG: &str = include_str!("fixtures/hardware/apple_m4_max_ioreg.txt");

fn m4_max() -> SystemProfile {
    build_apple_profile(M4_HW, M4_DISP, M4_IOREG, "aarch64").expect("profile")
}

fn metal_profile(pool_gb: f64, ram_gb: f64) -> SystemProfile {
    SystemProfile {
        chip_name: "Test Metal GPU".to_string(),
        arch: "aarch64".to_string(),
        cpu_cores_total: 14,
        cpu_cores_perf: Some(10),
        ram_total_gb: ram_gb,
        ram_available_gb: ram_gb,
        gpu_name: "Test GPU".to_string(),
        gpu_cores: Some(32),
        gpu_count: 1,
        vram_pool_gb: pool_gb,
        unified_memory: true,
        backend: Backend::Metal,
        ane_present: true,
        npu: npulab::hardware::NpuStatus::none(),
        memory_bandwidth_gbps: 410.0,
        bandwidth_source: BandwidthSource::Table,
    }
}

#[test]
fn verdict_boundaries_are_exact() {
    assert_eq!(verdict_for_utilization(0.0), FitLevel::Perfect);
    assert_eq!(verdict_for_utilization(0.60), FitLevel::Perfect);
    assert_eq!(verdict_for_utilization(0.6001), FitLevel::Good);
    assert_eq!(verdict_for_utilization(0.85), FitLevel::Good);
    assert_eq!(verdict_for_utilization(0.8501), FitLevel::Marginal);
    assert_eq!(verdict_for_utilization(0.98), FitLevel::Marginal);
    assert_eq!(verdict_for_utilization(0.9801), FitLevel::TooTight);
    assert_eq!(verdict_for_utilization(0.99), FitLevel::TooTight);
}

#[test]
fn non_gpu_run_modes_cap_perfect_at_good() {
    assert_eq!(
        cap_for_run_mode(FitLevel::Perfect, RunMode::Gpu),
        FitLevel::Perfect
    );
    assert_eq!(
        cap_for_run_mode(FitLevel::Perfect, RunMode::Cpu),
        FitLevel::Good
    );
    assert_eq!(
        cap_for_run_mode(FitLevel::Perfect, RunMode::CpuGpu),
        FitLevel::Good
    );
    assert_eq!(
        cap_for_run_mode(FitLevel::Perfect, RunMode::MoeOffload),
        FitLevel::Good
    );
    assert_eq!(
        cap_for_run_mode(FitLevel::Marginal, RunMode::Cpu),
        FitLevel::Marginal
    );
}

#[test]
fn memory_math_matches_pinned_formula() {
    let catalog = Catalog::embedded().expect("catalog");
    let model = catalog.get("llama3.1-8b").expect("model");
    let fp = memory_footprint(model, Quantization::Q4KM, 8192, model.params_b);
    let expected_weights = 8.03 * (4.8 / 8.0);
    let expected_kv = 8192.0 * 32768.0 / 1e9;
    assert!((fp.weights_gb - expected_weights).abs() < 1e-9);
    assert!((fp.kv_cache_gb - expected_kv).abs() < 1e-9);
    assert!((fp.total_gb - (expected_weights + expected_kv) * 1.10).abs() < 1e-9);
}

#[test]
fn seven_b_dense_on_m4_max_picks_q8_perfect_gpu() {
    let catalog = Catalog::embedded().expect("catalog");
    let profiles = UseCases::embedded().expect("profiles");
    let model = catalog.get("qwen2.5-7b").expect("model");
    let fit = fit_model(model, &m4_max(), profiles.get(UseCase::Chat), None);
    assert_eq!(fit.quantization, Quantization::Q8_0);
    assert_eq!(fit.run_mode, RunMode::Gpu);
    assert_eq!(fit.verdict, FitLevel::Perfect);
    assert_eq!(fit.context, 8192);
}

#[test]
fn thirty_two_b_dense_steps_down_on_27gb_pool() {
    let catalog = Catalog::embedded().expect("catalog");
    let profiles = UseCases::embedded().expect("profiles");
    let model = catalog.get("qwen2.5-32b").expect("model");
    let fit = fit_model(model, &m4_max(), profiles.get(UseCase::Coder), None);
    assert!(
        fit.quantization == Quantization::Q4KM || fit.quantization == Quantization::Q5KM,
        "expected step-down to Q4_K_M/Q5_K_M, got {:?}",
        fit.quantization
    );
    assert_eq!(fit.run_mode, RunMode::Gpu);
    assert!(fit.verdict.is_runnable());
    assert!(fit.verdict == FitLevel::Good || fit.verdict == FitLevel::Marginal);
}

#[test]
fn thirty_two_b_dense_on_38gb_pool_is_good() {
    let catalog = Catalog::embedded().expect("catalog");
    let profiles = UseCases::embedded().expect("profiles");
    let model = catalog.get("qwen2.5-32b").expect("model");
    let profile = metal_profile(38.0, 50.0);
    let fit = fit_model(model, &profile, profiles.get(UseCase::Coder), None);
    assert_eq!(fit.quantization, Quantization::Q6K);
    assert_eq!(fit.verdict, FitLevel::Good);
    assert_eq!(fit.run_mode, RunMode::Gpu);
}

#[test]
fn seventy_b_dense_on_8gb_ram_is_too_tight() {
    let catalog = Catalog::embedded().expect("catalog");
    let profiles = UseCases::embedded().expect("profiles");
    let model = catalog.get("llama3.3-70b").expect("model");
    let profile = cpu_only_profile(8, 8.0, 6.0, "x86_64");
    let fit = fit_model(model, &profile, profiles.get(UseCase::General), None);
    assert_eq!(fit.verdict, FitLevel::TooTight);
    assert!(!fit.verdict.is_runnable());
    assert_eq!(fit.quantization, Quantization::Q2K);
}

#[test]
fn moe_offload_uses_active_params_on_tight_pool_and_full_gpu_when_roomy() {
    let catalog = Catalog::embedded().expect("catalog");
    let profiles = UseCases::embedded().expect("profiles");
    let model = catalog.get("qwen3-30b-a3b").expect("model");
    assert!(model.is_moe());

    let tight = metal_profile(12.0, 36.0);
    let fit_tight = evaluate_fit(model, &tight, Quantization::Q4KM, 8192);
    assert_eq!(fit_tight.run_mode, RunMode::MoeOffload);
    assert!(fit_tight.verdict.is_runnable());

    let roomy = metal_profile(27.0, 36.0);
    let fit_roomy = evaluate_fit(model, &roomy, Quantization::Q4KM, 8192);
    assert_eq!(fit_roomy.run_mode, RunMode::Gpu);

    let best = fit_model(model, &roomy, profiles.get(UseCase::Coder), None);
    assert_eq!(best.run_mode, RunMode::Gpu);
    assert!(best.verdict.is_runnable());
}

#[test]
fn moe_on_tight_gpu_never_marks_gpu_perfect() {
    let catalog = Catalog::embedded().expect("catalog");
    let model = catalog.get("qwen3-235b-a22b").expect("model");
    let profile = metal_profile(16.0, 32.0);
    let fit = evaluate_fit(model, &profile, Quantization::Q2K, 8192);
    assert_ne!(fit.run_mode, RunMode::Gpu);
    if fit.verdict != FitLevel::TooTight {
        assert!(fit.verdict <= FitLevel::Good);
    }
}

#[test]
fn cpu_only_profile_caps_verdict_at_good() {
    let catalog = Catalog::embedded().expect("catalog");
    let profiles = UseCases::embedded().expect("profiles");
    let model = catalog.get("llama3.2-1b").expect("model");
    let profile = cpu_only_profile(8, 32.0, 24.0, "x86_64");
    let fit = fit_model(model, &profile, profiles.get(UseCase::Chat), None);
    assert_eq!(fit.run_mode, RunMode::Cpu);
    assert_eq!(fit.verdict, FitLevel::Good);
}

#[test]
fn max_context_override_caps_fit_context() {
    let catalog = Catalog::embedded().expect("catalog");
    let profiles = UseCases::embedded().expect("profiles");
    let model = catalog.get("qwen2.5-7b").expect("model");
    let fit = fit_model(model, &m4_max(), profiles.get(UseCase::Coder), Some(4096));
    assert!(fit.context <= 4096);
}
