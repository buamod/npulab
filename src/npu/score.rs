use serde::{Deserialize, Serialize};

use crate::hardware::{NpuVendor, SystemProfile};
use crate::npu::catalog::{
    AneSupport, ComputeUnit, Framework, NpuCatalog, NpuModel, NpuUseCase, RunKind, run_kind,
};
use crate::score::Confidence;

/// Where the model actually executes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionPath {
    Npu,
    GpuFallback,
    CpuOnly,
    /// The framework has no runtime on this host.
    WrongRuntime,
    Unsupported,
}

impl ExecutionPath {
    pub fn label(self) -> &'static str {
        match self {
            ExecutionPath::Npu => "NPU",
            ExecutionPath::GpuFallback => "GPU fallback",
            ExecutionPath::CpuOnly => "CPU only",
            ExecutionPath::WrongRuntime => "Needs other runtime",
            ExecutionPath::Unsupported => "Unsupported",
        }
    }

    pub fn is_npu(self) -> bool {
        self == ExecutionPath::Npu
    }
}

/// Fit verdict for an NPU model on this host.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NpuFitVerdict {
    Unsupported,
    Fallback,
    Marginal,
    Good,
    Perfect,
}

impl NpuFitVerdict {
    pub fn label(self) -> &'static str {
        match self {
            NpuFitVerdict::Perfect => "Perfect",
            NpuFitVerdict::Good => "Good",
            NpuFitVerdict::Marginal => "Marginal",
            NpuFitVerdict::Fallback => "Fallback",
            NpuFitVerdict::Unsupported => "Unsupported",
        }
    }

    pub fn is_runnable(self) -> bool {
        self != NpuFitVerdict::Unsupported
    }
}

/// Measurement lookup for NPU benchmarks (Core ML etc.).
pub trait NpuBenchLookup {
    fn measured_latency_ms(
        &self,
        fingerprint: &str,
        model_id: &str,
        compute_unit: &str,
    ) -> Option<f64>;
}

/// No measured NPU benchmarks available (formula estimates only).
#[derive(Debug, Clone, Copy, Default)]
pub struct NoNpuBench;

impl NpuBenchLookup for NoNpuBench {
    fn measured_latency_ms(&self, _: &str, _: &str, _: &str) -> Option<f64> {
        None
    }
}

/// Per-dimension NPU score (0..=100).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NpuScoreBreakdown {
    pub quality: f64,
    pub speed: f64,
    pub fit: f64,
    pub hardware_match: f64,
    pub composite: f64,
    pub latency_ms: f64,
    pub latency_estimated_ms: f64,
    pub latency_measured_ms: Option<f64>,
    pub throughput_ips: f64,
    pub confidence: Confidence,
}

/// A scored NPU model candidate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RankedNpuModel {
    pub model_id: String,
    pub name: String,
    pub family: String,
    pub task: crate::npu::catalog::Task,
    pub npu_use_case: NpuUseCase,
    pub framework: Framework,
    pub ane_supported: AneSupport,
    pub compute_unit: ComputeUnit,
    pub example_command: String,
    pub memory_mb: f64,
    pub execution_path: ExecutionPath,
    pub verdict: NpuFitVerdict,
    pub score: NpuScoreBreakdown,
    #[serde(default)]
    pub hf_repo: String,
    #[serde(default = "default_run_kind")]
    pub run_kind: RunKind,
}

fn default_run_kind() -> RunKind {
    RunKind::Pipeline
}

/// Memory budget in MB (uses the usable pool: unified/Gpu/CPU adjusted).
pub fn npu_memory_budget_mb(profile: &SystemProfile) -> f64 {
    profile.vram_pool_gb.max(0.0) * 1024.0
}

/// True when model framework + host NPU form a real NPU execution path.
pub fn npu_path_supported(model: &NpuModel, profile: &SystemProfile) -> bool {
    let npu = &profile.npu;
    if !npu.present {
        return false;
    }
    match model.framework {
        Framework::Coreml => {
            npu.vendor == NpuVendor::AppleAne
                && npu.coreml_available
                && model.ane_supported == AneSupport::Yes
        }
        Framework::OpenVino => npu.vendor == NpuVendor::IntelNpu,
        Framework::RyzenAi => npu.vendor == NpuVendor::AmdXdna,
        Framework::Qnn => npu.vendor == NpuVendor::QualcommHexagon,
    }
}

/// Determine where the model would execute on this host.
pub fn execution_path(model: &NpuModel, profile: &SystemProfile) -> ExecutionPath {
    let budget = npu_memory_budget_mb(profile);
    if budget <= 0.0 || model.memory_mb > budget * 0.98 {
        return ExecutionPath::Unsupported;
    }
    if npu_path_supported(model, profile) {
        ExecutionPath::Npu
    } else if model.framework != Framework::Coreml || !profile.npu.coreml_available {
        ExecutionPath::WrongRuntime
    } else if profile.backend.is_gpu() {
        ExecutionPath::GpuFallback
    } else {
        ExecutionPath::CpuOnly
    }
}

/// Fit verdict for the NPU model.
pub fn npu_fit_verdict(model: &NpuModel, profile: &SystemProfile) -> NpuFitVerdict {
    let path = execution_path(model, profile);
    if matches!(
        path,
        ExecutionPath::Unsupported | ExecutionPath::WrongRuntime
    ) {
        return NpuFitVerdict::Unsupported;
    }
    let budget = npu_memory_budget_mb(profile).max(1.0);
    let util = model.memory_mb / budget;
    match path {
        ExecutionPath::Npu => {
            if util <= 0.40 {
                NpuFitVerdict::Perfect
            } else if util <= 0.70 {
                NpuFitVerdict::Good
            } else if util <= 0.98 {
                NpuFitVerdict::Marginal
            } else {
                NpuFitVerdict::Unsupported
            }
        }
        ExecutionPath::GpuFallback | ExecutionPath::CpuOnly => NpuFitVerdict::Fallback,
        ExecutionPath::WrongRuntime | ExecutionPath::Unsupported => NpuFitVerdict::Unsupported,
    }
}

/// Target latency in ms per NPU use case (for speed scoring).
pub fn target_latency_ms(uc: NpuUseCase) -> f64 {
    match uc {
        NpuUseCase::NpuVision => 15.0,
        NpuUseCase::NpuSpeech => 40.0,
        NpuUseCase::NpuImage => 1500.0,
        NpuUseCase::NpuEmbed => 8.0,
    }
}

/// Hardware-match dimension: does the model framework align with host NPU?
pub fn hardware_match_score(model: &NpuModel, profile: &SystemProfile) -> f64 {
    let npu = &profile.npu;
    if !npu.present {
        return 20.0;
    }
    let matches = match model.framework {
        Framework::Coreml => npu.vendor == NpuVendor::AppleAne && npu.coreml_available,
        Framework::OpenVino => npu.vendor == NpuVendor::IntelNpu,
        Framework::RyzenAi => npu.vendor == NpuVendor::AmdXdna,
        Framework::Qnn => npu.vendor == NpuVendor::QualcommHexagon,
    };
    if matches { 100.0 } else { 20.0 }
}

/// Estimated latency in ms from 38-TOPS reference calibration.
pub fn estimate_latency_ms(model: &NpuModel, profile: &SystemProfile, path: ExecutionPath) -> f64 {
    let referenced = model.ref_latency_ms_38tops;
    match path {
        ExecutionPath::Npu => {
            let tops = profile.npu.tops.unwrap_or(38.0).max(1.0);
            referenced * (38.0 / tops)
        }
        ExecutionPath::GpuFallback => referenced * 3.0,
        ExecutionPath::CpuOnly | ExecutionPath::WrongRuntime | ExecutionPath::Unsupported => {
            referenced * 8.0
        }
    }
}

/// Score one NPU model for one NPU use case.
pub fn score_npu_model(
    model: &NpuModel,
    profile: &SystemProfile,
    use_case: NpuUseCase,
    bench: &dyn NpuBenchLookup,
    fingerprint: &str,
) -> RankedNpuModel {
    let path = execution_path(model, profile);
    let verdict = npu_fit_verdict(model, profile);
    let uc_score = model.score_for(use_case);

    let est_latency = estimate_latency_ms(model, profile, path);
    let measured = bench.measured_latency_ms(
        fingerprint,
        &model.id,
        model.recommended_compute_unit.label(),
    );
    let (latency_ms, confidence) = match measured {
        Some(m) if m > 0.0 => (m, Confidence::MeasuredLocal),
        _ => (est_latency, Confidence::Estimated),
    };

    let mut quality = uc_score;
    if model.ane_supported == AneSupport::Unknown {
        quality -= 10.0;
    }
    if path != ExecutionPath::Npu {
        quality -= 25.0;
    }
    let quality = quality.clamp(0.0, 100.0);

    let target = target_latency_ms(use_case);
    let speed = if latency_ms > 0.0 {
        ((target / latency_ms) * 100.0).clamp(0.0, 100.0)
    } else {
        0.0
    };

    let budget = npu_memory_budget_mb(profile).max(1.0);
    let util = model.memory_mb / budget;
    let fit = match path {
        ExecutionPath::Npu => {
            if util <= 0.70 {
                100.0
            } else if util <= 0.98 {
                70.0
            } else {
                0.0
            }
        }
        ExecutionPath::GpuFallback => 55.0,
        ExecutionPath::CpuOnly => 35.0,
        ExecutionPath::WrongRuntime | ExecutionPath::Unsupported => 0.0,
    };
    let hw_match = hardware_match_score(model, profile);

    let composite = if verdict == NpuFitVerdict::Unsupported {
        0.0
    } else {
        0.40 * quality + 0.30 * speed + 0.20 * fit + 0.10 * hw_match
    };
    let throughput_ips = if latency_ms > 0.0 {
        1000.0 / latency_ms
    } else {
        0.0
    };

    RankedNpuModel {
        model_id: model.id.clone(),
        name: model.name.clone(),
        family: model.family.clone(),
        task: model.task,
        npu_use_case: model.npu_use_case,
        framework: model.framework,
        ane_supported: model.ane_supported,
        compute_unit: model.recommended_compute_unit,
        example_command: model.example_command.clone(),
        memory_mb: model.memory_mb,
        execution_path: path,
        verdict,
        score: NpuScoreBreakdown {
            quality,
            speed,
            fit,
            hardware_match: hw_match,
            composite,
            latency_ms,
            latency_estimated_ms: est_latency,
            latency_measured_ms: measured.filter(|m| *m > 0.0),
            throughput_ips,
            confidence,
        },
        hf_repo: model.hf_repo.clone(),
        run_kind: run_kind(model),
    }
}

fn compare_ranked(a: &RankedNpuModel, b: &RankedNpuModel) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    let a_run = a.verdict.is_runnable();
    let b_run = b.verdict.is_runnable();
    match (a_run, b_run) {
        (false, true) => return Ordering::Greater,
        (true, false) => return Ordering::Less,
        _ => {}
    }
    let c = b
        .score
        .composite
        .partial_cmp(&a.score.composite)
        .unwrap_or(Ordering::Equal);
    if c != Ordering::Equal {
        return c;
    }
    let a_m = a.score.confidence == Confidence::MeasuredLocal;
    let b_m = b.score.confidence == Confidence::MeasuredLocal;
    match (a_m, b_m) {
        (true, false) => return Ordering::Less,
        (false, true) => return Ordering::Greater,
        _ => {}
    }
    a.score
        .latency_ms
        .partial_cmp(&b.score.latency_ms)
        .unwrap_or(Ordering::Equal)
        .then_with(|| a.model_id.cmp(&b.model_id))
}

/// Rank all eligible NPU models for a use case.
pub fn rank_npu_models(
    catalog: &NpuCatalog,
    profile: &SystemProfile,
    use_case: NpuUseCase,
    bench: &dyn NpuBenchLookup,
    ane_only: bool,
) -> Vec<RankedNpuModel> {
    let fp = profile.fingerprint();
    let mut ranked: Vec<RankedNpuModel> = catalog
        .eligible_for(use_case)
        .into_iter()
        .filter(|m| if ane_only { m.ane_yes() } else { true })
        .map(|m| score_npu_model(m, profile, use_case, bench, &fp))
        .collect();
    ranked.sort_by(compare_ranked);
    ranked
}

/// Best runnable NPU model for a use case. Never returns Unsupported.
pub fn best_npu_pick(
    catalog: &NpuCatalog,
    profile: &SystemProfile,
    use_case: NpuUseCase,
    bench: &dyn NpuBenchLookup,
    ane_only: bool,
) -> Option<RankedNpuModel> {
    rank_npu_models(catalog, profile, use_case, bench, ane_only)
        .into_iter()
        .find(|r| r.verdict.is_runnable())
}

/// Best overall NPU model across all four NPU use cases.
pub fn best_npu_overall(
    catalog: &NpuCatalog,
    profile: &SystemProfile,
    bench: &dyn NpuBenchLookup,
    ane_only: bool,
) -> Option<RankedNpuModel> {
    NpuUseCase::ALL
        .iter()
        .filter_map(|&uc| best_npu_pick(catalog, profile, uc, bench, ane_only))
        .max_by(|a, b| {
            a.score
                .composite
                .partial_cmp(&b.score.composite)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.model_id.cmp(&a.model_id))
        })
}
