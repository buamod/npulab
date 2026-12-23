use npulab::catalog::Catalog;
use npulab::hardware::SystemProfile;
use npulab::hardware::apple::build_apple_profile;
use npulab::npu::NpuCatalog;
use npulab::npu::score::{NoNpuBench, score_npu_model};
use npulab::score::{NoBench, score_one};
use npulab::unified::{
    AccelFilter, CatalogRow, FitFilter, ProviderFilter, RowSource, filter_rows, row_from_llm,
    row_from_npu,
};
use npulab::usecase::{UseCase, UseCases};

const M4_HW: &str = include_str!("fixtures/hardware/apple_m4_max_hardware.json");
const M4_DISP: &str = include_str!("fixtures/hardware/apple_m4_max_displays.json");
const M4_IOREG: &str = include_str!("fixtures/hardware/apple_m4_max_ioreg.txt");

fn m4_max() -> SystemProfile {
    build_apple_profile(M4_HW, M4_DISP, M4_IOREG, "aarch64").expect("profile")
}

fn npu_rows(hw: &SystemProfile) -> Vec<CatalogRow> {
    let catalog = NpuCatalog::embedded().expect("npu catalog");
    let fp = hw.fingerprint();
    catalog
        .models()
        .iter()
        .map(|m| {
            let ranked = score_npu_model(m, hw, m.npu_use_case, &NoNpuBench, &fp);
            row_from_npu(&ranked, hw, false)
        })
        .collect()
}

#[test]
fn all_possible_keeps_oversized_and_fallback_models_visible() {
    let mut tiny = m4_max();
    tiny.vram_pool_gb = 4.0; // 4096 MB budget
    let rows = npu_rows(&tiny);

    let sdxl = rows
        .iter()
        .find(|r| r.id == "sdxl-turbo-chunked-coreml")
        .expect("oversized model row must exist in AllPossible");
    assert!(!sdxl.runnable_on_host);
    assert_eq!(sdxl.fit_badge, "Too Tight");
    assert!(!sdxl.native_on_host_npu);

    let all = filter_rows(
        &rows,
        FitFilter::AllPossible,
        AccelFilter::All,
        ProviderFilter::All,
        "",
    );
    let laptop = filter_rows(
        &rows,
        FitFilter::FitsLaptop,
        AccelFilter::All,
        ProviderFilter::All,
        "",
    );
    assert!(
        all.len() > laptop.len(),
        "AllPossible must show more than FitsLaptop"
    );
    assert!(all.iter().any(|r| r.id == "sdxl-turbo-chunked-coreml"));
    assert!(!laptop.iter().any(|r| r.id == "sdxl-turbo-chunked-coreml"));
    assert!(laptop.iter().all(|r| r.runnable_on_host));
}

#[test]
fn fit_filters_narrow_monotonically_on_m4_max() {
    let hw = m4_max();
    let rows = npu_rows(&hw);
    let count = |f| filter_rows(&rows, f, AccelFilter::All, ProviderFilter::All, "").len();
    let all = count(FitFilter::AllPossible);
    let laptop = count(FitFilter::FitsLaptop);
    let native = count(FitFilter::MyNpuNative);
    let perfect = count(FitFilter::PerfectOnly);
    assert!(all >= laptop, "all {all} >= laptop {laptop}");
    assert!(laptop >= native, "laptop {laptop} >= native {native}");
    assert!(native > 0, "M4 Max must have NPU-native rows");
    assert!(perfect > 0, "M4 Max must have Perfect rows");
    assert!(perfect <= laptop);

    for r in filter_rows(
        &rows,
        FitFilter::MyNpuNative,
        AccelFilter::All,
        ProviderFilter::All,
        "",
    ) {
        assert!(r.native_on_host_npu);
    }
    for r in filter_rows(
        &rows,
        FitFilter::PerfectOnly,
        AccelFilter::All,
        ProviderFilter::All,
        "",
    ) {
        assert_eq!(r.fit_badge, "Perfect");
    }
}

#[test]
fn openvino_on_apple_needs_another_runtime_and_is_not_runnable() {
    let hw = m4_max();
    let rows = npu_rows(&hw);
    let ppocr = rows
        .iter()
        .find(|r| r.id == "ppocr-mobile-openvino")
        .expect("row");
    assert_eq!(ppocr.fit_badge, "Other runtime");
    assert!(!ppocr.runnable_on_host);
    assert!(!ppocr.native_on_host_npu);
    assert_eq!(ppocr.framework, "openvino");
    assert_eq!(ppocr.accel, "Intel NPU");
    assert!(
        !filter_rows(
            &rows,
            FitFilter::MyNpuNative,
            AccelFilter::All,
            ProviderFilter::All,
            ""
        )
        .iter()
        .any(|r| r.id == "ppocr-mobile-openvino")
    );
}

#[test]
fn accel_and_provider_filters_split_npu_and_llm_rows() {
    let hw = m4_max();
    let mut rows = npu_rows(&hw);

    let llm_catalog = Catalog::embedded().expect("llm catalog");
    let profiles = UseCases::embedded().expect("profiles");
    let coder = llm_catalog.get("qwen2.5-coder-7b").expect("model");
    let ranked = score_one(coder, &hw, &profiles, UseCase::Coder, &NoBench, None);
    let llm_row = row_from_llm(coder, &ranked, "coder", false);
    assert_eq!(llm_row.framework, "gguf");
    assert_eq!(llm_row.accel, "GPU");
    assert_eq!(llm_row.provider_group(), ProviderFilter::OllamaGguf);
    assert!(llm_row.runnable_on_host);
    assert!(!llm_row.native_on_host_npu);
    assert_eq!(llm_row.fit_badge, "Perfect");
    assert_eq!(llm_row.quant_or_unit, "Q8_0");
    assert_eq!(llm_row.params_or_size, "7.6B");
    assert_eq!(llm_row.source, RowSource::LlmCatalog);
    rows.push(llm_row);

    let npu_only = filter_rows(
        &rows,
        FitFilter::AllPossible,
        AccelFilter::Npu,
        ProviderFilter::All,
        "",
    );
    assert!(!npu_only.is_empty());
    assert!(npu_only.iter().all(|r| r.is_npu_framework()));

    let gpu_only = filter_rows(
        &rows,
        FitFilter::AllPossible,
        AccelFilter::LlmGpu,
        ProviderFilter::All,
        "",
    );
    assert_eq!(gpu_only.len(), 1);
    assert_eq!(gpu_only[0].id, "qwen2.5-coder-7b");

    let coreml = filter_rows(
        &rows,
        FitFilter::AllPossible,
        AccelFilter::Npu,
        ProviderFilter::CoreMl,
        "",
    );
    assert!(!coreml.is_empty());
    assert!(coreml.iter().all(|r| r.framework == "coreml"));

    let ov = filter_rows(
        &rows,
        FitFilter::AllPossible,
        AccelFilter::Npu,
        ProviderFilter::OpenVino,
        "",
    );
    assert!(!ov.is_empty());
    assert!(ov.iter().all(|r| r.framework == "openvino"));

    let gguf = filter_rows(
        &rows,
        FitFilter::AllPossible,
        AccelFilter::All,
        ProviderFilter::OllamaGguf,
        "",
    );
    assert_eq!(gguf.len(), 1);
    assert_eq!(gguf[0].id, "qwen2.5-coder-7b");
}

#[test]
fn query_filter_matches_name_id_provider_and_use_case() {
    let hw = m4_max();
    let rows = npu_rows(&hw);
    let whisper = filter_rows(
        &rows,
        FitFilter::AllPossible,
        AccelFilter::All,
        ProviderFilter::All,
        "whisper",
    );
    assert!(!whisper.is_empty());
    assert!(whisper.iter().all(|r| {
        format!("{} {} {}", r.id, r.name, r.provider)
            .to_lowercase()
            .contains("whisper")
    }));
    let empty = filter_rows(
        &rows,
        FitFilter::AllPossible,
        AccelFilter::All,
        ProviderFilter::All,
        "",
    );
    assert_eq!(empty.len(), rows.len());
    let none = filter_rows(
        &rows,
        FitFilter::AllPossible,
        AccelFilter::All,
        ProviderFilter::All,
        "zzzzzz",
    );
    assert!(none.is_empty());
}

#[test]
fn fit_filter_cycle_and_parse() {
    let mut f = FitFilter::AllPossible;
    let mut seen = vec![f];
    for _ in 0..3 {
        f = f.next();
        seen.push(f);
    }
    assert_eq!(seen.len(), 4);
    assert_eq!(f.next(), FitFilter::AllPossible);
    assert_eq!(FitFilter::parse("all").unwrap(), FitFilter::AllPossible);
    assert_eq!(FitFilter::parse("laptop").unwrap(), FitFilter::FitsLaptop);
    assert_eq!(
        FitFilter::parse("npu-native").unwrap(),
        FitFilter::MyNpuNative
    );
    assert_eq!(FitFilter::parse("perfect").unwrap(), FitFilter::PerfectOnly);
    assert!(FitFilter::parse("bogus").is_err());
}
