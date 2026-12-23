use serde::{Deserialize, Serialize};

use crate::catalog::{Catalog, Model};
use crate::hardware::SystemProfile;
use crate::npu::NpuCatalog;
use crate::npu::NpuUseCase;
use crate::npu::score::{ExecutionPath, NpuBenchLookup, RankedNpuModel, score_npu_model};
use crate::score::{BenchLookup, Confidence, RankedModel, score_one};
use crate::usecase::{UseCase, UseCases};

/// Laptop fit visibility mode. `AllPossible` never hides a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FitFilter {
    AllPossible,
    FitsLaptop,
    MyNpuNative,
    PerfectOnly,
}

impl FitFilter {
    pub const ALL: [FitFilter; 4] = [
        FitFilter::AllPossible,
        FitFilter::FitsLaptop,
        FitFilter::MyNpuNative,
        FitFilter::PerfectOnly,
    ];

    pub fn label(self) -> &'static str {
        match self {
            FitFilter::AllPossible => "All Possible",
            FitFilter::FitsLaptop => "Fits Laptop",
            FitFilter::MyNpuNative => "My NPU Native",
            FitFilter::PerfectOnly => "Perfect Only",
        }
    }

    /// Display label that makes the NPU-only scope explicit in the TUI.
    pub fn display_label(self) -> &'static str {
        match self {
            FitFilter::AllPossible => "All Possible",
            FitFilter::FitsLaptop => "Fits Laptop",
            FitFilter::MyNpuNative => "My NPU Native (NPU-only)",
            FitFilter::PerfectOnly => "Perfect Only",
        }
    }

    pub fn id(self) -> &'static str {
        match self {
            FitFilter::AllPossible => "all",
            FitFilter::FitsLaptop => "laptop",
            FitFilter::MyNpuNative => "npu",
            FitFilter::PerfectOnly => "perfect",
        }
    }

    pub fn next(self) -> Self {
        match self {
            FitFilter::AllPossible => FitFilter::FitsLaptop,
            FitFilter::FitsLaptop => FitFilter::MyNpuNative,
            FitFilter::MyNpuNative => FitFilter::PerfectOnly,
            FitFilter::PerfectOnly => FitFilter::AllPossible,
        }
    }

    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_lowercase().as_str() {
            "all" | "all-possible" | "all_possible" => Ok(FitFilter::AllPossible),
            "laptop" | "fits" | "fits-laptop" | "runnable" => Ok(FitFilter::FitsLaptop),
            "npu" | "npu-native" | "native" => Ok(FitFilter::MyNpuNative),
            "perfect" | "perfect-only" => Ok(FitFilter::PerfectOnly),
            other => Err(format!(
                "unknown fit filter {other:?} (expected all, laptop, npu or perfect)"
            )),
        }
    }
}

/// Accelerator category filter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AccelFilter {
    All,
    Npu,
    LlmGpu,
}

impl AccelFilter {
    pub const ALL: [AccelFilter; 3] = [AccelFilter::All, AccelFilter::Npu, AccelFilter::LlmGpu];

    pub fn label(self) -> &'static str {
        match self {
            AccelFilter::All => "All",
            AccelFilter::Npu => "NPU Only",
            AccelFilter::LlmGpu => "LLM/GPU Only",
        }
    }

    pub fn next(self) -> Self {
        match self {
            AccelFilter::All => AccelFilter::Npu,
            AccelFilter::Npu => AccelFilter::LlmGpu,
            AccelFilter::LlmGpu => AccelFilter::All,
        }
    }
}

/// Framework / provider family filter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderFilter {
    All,
    CoreMl,
    Anemll,
    OpenVino,
    Qnn,
    RyzenAi,
    OllamaGguf,
    Mlx,
}

impl ProviderFilter {
    pub const ALL: [ProviderFilter; 8] = [
        ProviderFilter::All,
        ProviderFilter::CoreMl,
        ProviderFilter::Anemll,
        ProviderFilter::OpenVino,
        ProviderFilter::Qnn,
        ProviderFilter::RyzenAi,
        ProviderFilter::OllamaGguf,
        ProviderFilter::Mlx,
    ];

    pub fn label(self) -> &'static str {
        match self {
            ProviderFilter::All => "All",
            ProviderFilter::CoreMl => "CoreML",
            ProviderFilter::Anemll => "ANEMLL",
            ProviderFilter::OpenVino => "OpenVINO",
            ProviderFilter::Qnn => "QNN",
            ProviderFilter::RyzenAi => "RyzenAI",
            ProviderFilter::OllamaGguf => "GGUF",
            ProviderFilter::Mlx => "MLX",
        }
    }

    pub fn next(self) -> Self {
        match self {
            ProviderFilter::All => ProviderFilter::CoreMl,
            ProviderFilter::CoreMl => ProviderFilter::Anemll,
            ProviderFilter::Anemll => ProviderFilter::OpenVino,
            ProviderFilter::OpenVino => ProviderFilter::Qnn,
            ProviderFilter::Qnn => ProviderFilter::RyzenAi,
            ProviderFilter::RyzenAi => ProviderFilter::OllamaGguf,
            ProviderFilter::OllamaGguf => ProviderFilter::Mlx,
            ProviderFilter::Mlx => ProviderFilter::All,
        }
    }
}

/// Origin of a catalog row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RowSource {
    NpuCatalog,
    LlmCatalog,
    SavedRemote,
}

/// Unified dense-table row rendered by the TUI.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CatalogRow {
    pub id: String,
    pub repo_id: String,
    pub name: String,
    pub provider: String,
    pub family: String,
    pub accel: String,
    pub framework: String,
    pub params_or_size: String,
    pub score: f64,
    pub speed_display: String,
    pub quant_or_unit: String,
    pub disk_display: String,
    pub mem_pct: f64,
    pub ctx_or_input: String,
    pub date: String,
    pub fit_badge: String,
    pub runnable_on_host: bool,
    pub native_on_host_npu: bool,
    pub use_case: String,
    pub source: RowSource,
    pub installed: bool,
    pub run_command: String,
    pub quality: f64,
    pub speed_score: f64,
    pub fit_score: f64,
    pub context_or_hw_score: f64,
    pub confidence: String,
}

impl CatalogRow {
    /// Framework/provider group used by the Provider filter.
    pub fn provider_group(&self) -> ProviderFilter {
        let family_lower = self.family.to_lowercase();
        let is_npu_fw = matches!(
            self.framework.as_str(),
            "coreml" | "openvino" | "qnn" | "ryzen_ai"
        );
        if is_npu_fw
            && (family_lower.contains("anemll") || self.provider.to_lowercase().contains("anemll"))
        {
            return ProviderFilter::Anemll;
        }
        match self.framework.as_str() {
            "coreml" => ProviderFilter::CoreMl,
            "openvino" => ProviderFilter::OpenVino,
            "qnn" => ProviderFilter::Qnn,
            "ryzen_ai" => ProviderFilter::RyzenAi,
            "mlx" => ProviderFilter::Mlx,
            "gguf" | "ollama" => ProviderFilter::OllamaGguf,
            _ => ProviderFilter::All,
        }
    }

    pub fn is_npu_framework(&self) -> bool {
        matches!(
            self.framework.as_str(),
            "coreml" | "openvino" | "qnn" | "ryzen_ai"
        )
    }

    pub fn matches_query(&self, q: &str) -> bool {
        let q = q.trim().to_lowercase();
        if q.is_empty() {
            return true;
        }
        let hay = format!(
            "{} {} {} {} {} {} {} {} {} {}",
            self.id,
            self.repo_id,
            self.name,
            self.provider,
            self.family,
            self.accel,
            self.framework,
            self.use_case,
            self.ctx_or_input,
            self.fit_badge
        )
        .to_lowercase();
        q.split_whitespace().all(|tok| hay.contains(tok))
    }
}

/// Convert a ranked NPU model into a unified table row.
pub fn row_from_npu(
    ranked: &RankedNpuModel,
    profile: &SystemProfile,
    installed: bool,
) -> CatalogRow {
    let budget_mb = crate::npu::score::npu_memory_budget_mb(profile).max(1.0);
    let accel = match ranked.framework {
        crate::npu::Framework::Coreml => "ANE/CoreML",
        crate::npu::Framework::OpenVino => "Intel NPU",
        crate::npu::Framework::RyzenAi => "AMD XDNA",
        crate::npu::Framework::Qnn => "Qualcomm Hexagon",
    };
    let fit_badge = match ranked.execution_path {
        ExecutionPath::Npu => ranked.verdict.label().to_string(),
        ExecutionPath::GpuFallback => "GPU fallback".to_string(),
        ExecutionPath::CpuOnly => "CPU only".to_string(),
        ExecutionPath::WrongRuntime => "Other runtime".to_string(),
        ExecutionPath::Unsupported => "Too Tight".to_string(),
    };
    let use_case = match ranked.npu_use_case {
        NpuUseCase::NpuVision => "npu_vision",
        NpuUseCase::NpuSpeech => "npu_speech",
        NpuUseCase::NpuImage => "npu_image",
        NpuUseCase::NpuEmbed => "npu_embed",
    };
    let run_command = match ranked.run_kind {
        crate::npu::RunKind::Direct => {
            format!("npulab run {} --input ./your-image.jpg", ranked.model_id)
        }
        crate::npu::RunKind::Pipeline => format!(
            "npulab run {} --demo   (pipeline model: use its official runtime for real inference; bench-npu for latency)",
            ranked.model_id
        ),
        crate::npu::RunKind::ThirdParty => format!(
            "vendor NPU runtime only ({}) — not runnable on this host",
            ranked.framework.label()
        ),
    };
    CatalogRow {
        id: ranked.model_id.clone(),
        repo_id: if ranked.hf_repo.is_empty() {
            ranked.model_id.clone()
        } else {
            ranked.hf_repo.clone()
        },
        name: ranked.name.clone(),
        provider: ranked.family.clone(),
        family: ranked.family.clone(),
        accel: accel.to_string(),
        framework: ranked.framework.label().to_string(),
        params_or_size: format!("{:.0} MB", ranked.memory_mb),
        score: ranked.score.composite,
        speed_display: format!("{:.1} inf/s", ranked.score.throughput_ips),
        quant_or_unit: ranked.compute_unit.label().to_string(),
        disk_display: format!("{:.0} MB", ranked.memory_mb),
        mem_pct: (ranked.memory_mb / budget_mb * 100.0).min(999.0),
        ctx_or_input: ranked.task.id().to_string(),
        date: "-".to_string(),
        fit_badge,
        runnable_on_host: ranked.verdict.is_runnable(),
        native_on_host_npu: ranked.execution_path == ExecutionPath::Npu,
        use_case: use_case.to_string(),
        source: RowSource::NpuCatalog,
        installed,
        run_command,
        quality: ranked.score.quality,
        speed_score: ranked.score.speed,
        fit_score: ranked.score.fit,
        context_or_hw_score: ranked.score.hardware_match,
        confidence: ranked.score.confidence.label().to_string(),
    }
}

/// Convert a ranked LLM model into a unified table row.
pub fn row_from_llm(
    model: &Model,
    ranked: &RankedModel,
    use_case: &str,
    installed: bool,
) -> CatalogRow {
    let fit_badge = if ranked.fit.verdict.is_runnable() {
        ranked.fit.verdict.label().to_string()
    } else {
        "Too Tight".to_string()
    };
    CatalogRow {
        id: ranked.model_id.clone(),
        repo_id: ranked.ollama_tag.clone(),
        name: ranked.name.clone(),
        provider: ranked.family.clone(),
        family: ranked.family.clone(),
        accel: "GPU".to_string(),
        framework: "gguf".to_string(),
        params_or_size: format!("{:.1}B", model.params_b),
        score: ranked.score.composite,
        speed_display: format!("{:.1} tok/s", ranked.score.tps),
        quant_or_unit: ranked.fit.quantization.label().to_string(),
        disk_display: format!("{:.1} GB", ranked.fit.required_gb),
        mem_pct: ranked.fit.utilization * 100.0,
        ctx_or_input: ranked.fit.context.to_string(),
        date: "-".to_string(),
        fit_badge,
        runnable_on_host: ranked.fit.verdict.is_runnable(),
        native_on_host_npu: false,
        use_case: use_case.to_string(),
        source: RowSource::LlmCatalog,
        installed,
        run_command: ranked.run_command.clone(),
        quality: ranked.score.quality,
        speed_score: ranked.score.speed,
        fit_score: ranked.score.fit,
        context_or_hw_score: ranked.score.context,
        confidence: match ranked.score.confidence {
            Confidence::MeasuredLocal => "measured".to_string(),
            Confidence::Estimated => "estimated".to_string(),
        },
    }
}

/// Build the unified catalog: every NPU model (scored on its own NPU task),
/// every LLM model (scored on its best LLM use case), plus saved remote rows.
#[allow(clippy::too_many_arguments)]
pub fn build_unified_rows(
    profile: &SystemProfile,
    npu_catalog: &NpuCatalog,
    npu_bench: &dyn NpuBenchLookup,
    llm_catalog: &Catalog,
    profiles: &UseCases,
    llm_bench: &dyn BenchLookup,
    max_context: Option<u64>,
    saved_rows: &[CatalogRow],
) -> Vec<CatalogRow> {
    let fp = profile.fingerprint();
    let mut rows: Vec<CatalogRow> = Vec::new();
    for m in npu_catalog.models() {
        let ranked = score_npu_model(m, profile, m.npu_use_case, npu_bench, &fp);
        rows.push(row_from_npu(&ranked, profile, false));
    }
    for m in llm_catalog.models() {
        let mut best: Option<(UseCase, RankedModel)> = None;
        for uc in UseCase::ALL {
            let ranked = score_one(m, profile, profiles, uc, llm_bench, max_context);
            let better = best
                .as_ref()
                .map(|(_, b)| ranked.score.composite > b.score.composite)
                .unwrap_or(true);
            if better {
                best = Some((uc, ranked));
            }
        }
        if let Some((uc, ranked)) = best {
            rows.push(row_from_llm(m, &ranked, uc.id(), false));
        }
    }
    for row in saved_rows {
        let mut r = row.clone();
        r.installed = false;
        rows.push(r);
    }
    rows
}

/// Apply Fit / Accel / Provider / search filters to unified rows.
pub fn filter_rows<'a>(
    rows: &'a [CatalogRow],
    fit: FitFilter,
    accel: AccelFilter,
    provider: ProviderFilter,
    query: &str,
) -> Vec<&'a CatalogRow> {
    rows.iter()
        .filter(|r| match fit {
            FitFilter::AllPossible => true,
            FitFilter::FitsLaptop => r.runnable_on_host,
            FitFilter::MyNpuNative => r.native_on_host_npu,
            FitFilter::PerfectOnly => r.fit_badge == "Perfect",
        })
        .filter(|r| match accel {
            AccelFilter::All => true,
            AccelFilter::Npu => r.is_npu_framework(),
            AccelFilter::LlmGpu => !r.is_npu_framework(),
        })
        .filter(|r| match provider {
            ProviderFilter::All => true,
            p => r.provider_group() == p,
        })
        .filter(|r| r.matches_query(query))
        .collect()
}

/// Helper to parse a fit filter value from a CLI/query string.
pub fn parse_fit_filter(raw: &str) -> Result<FitFilter, String> {
    FitFilter::parse(raw)
}
