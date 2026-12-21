use serde::{Deserialize, Serialize};

use crate::catalog::Model;
use crate::hardware::SystemProfile;
use crate::usecase::UseCaseProfile;

/// Runtime overhead factor applied to weights + KV cache.
pub const OVERHEAD_FACTOR: f64 = 1.10;
/// Minimum context retried when the target context does not fit.
pub const MIN_RETRY_CONTEXT: u64 = 2048;
/// Fraction of total RAM usable for CPU+GPU / MoE offload run modes.
pub const RAM_POOL_FRACTION: f64 = 0.90;
/// Apple Silicon usable unified memory fraction (macOS wired reserve).
pub const APPLE_POOL_FRACTION: f64 = 0.75;

/// GGUF quantization ladder, highest quality first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Quantization {
    #[serde(rename = "Q8_0")]
    Q8_0,
    #[serde(rename = "Q6_K")]
    Q6K,
    #[serde(rename = "Q5_K_M")]
    Q5KM,
    #[serde(rename = "Q4_K_M")]
    Q4KM,
    #[serde(rename = "Q3_K_M")]
    Q3KM,
    #[serde(rename = "Q2_K")]
    Q2K,
}

impl Quantization {
    /// Ladder ordered from best quality to smallest footprint.
    pub const LADDER: [Quantization; 6] = [
        Quantization::Q8_0,
        Quantization::Q6K,
        Quantization::Q5KM,
        Quantization::Q4KM,
        Quantization::Q3KM,
        Quantization::Q2K,
    ];

    /// Bits per weight.
    pub fn bpw(self) -> f64 {
        match self {
            Quantization::Q8_0 => 8.5,
            Quantization::Q6K => 6.6,
            Quantization::Q5KM => 5.7,
            Quantization::Q4KM => 4.8,
            Quantization::Q3KM => 3.9,
            Quantization::Q2K => 3.0,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Quantization::Q8_0 => "Q8_0",
            Quantization::Q6K => "Q6_K",
            Quantization::Q5KM => "Q5_K_M",
            Quantization::Q4KM => "Q4_K_M",
            Quantization::Q3KM => "Q3_K_M",
            Quantization::Q2K => "Q2_K",
        }
    }
}

/// How the model runs on this machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunMode {
    Gpu,
    MoeOffload,
    CpuGpu,
    Cpu,
}

impl RunMode {
    pub fn label(self) -> &'static str {
        match self {
            RunMode::Gpu => "GPU",
            RunMode::MoeOffload => "MoE offload",
            RunMode::CpuGpu => "CPU+GPU",
            RunMode::Cpu => "CPU",
        }
    }

    pub fn is_full_gpu(self) -> bool {
        self == RunMode::Gpu
    }
}

/// Fit verdict from memory pool utilization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FitLevel {
    TooTight,
    Marginal,
    Good,
    Perfect,
}

impl FitLevel {
    pub fn label(self) -> &'static str {
        match self {
            FitLevel::Perfect => "Perfect",
            FitLevel::Good => "Good",
            FitLevel::Marginal => "Marginal",
            FitLevel::TooTight => "Too Tight",
        }
    }

    pub fn is_runnable(self) -> bool {
        self != FitLevel::TooTight
    }
}

/// Memory footprint for a model at a quantization and context size (GB).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MemoryFootprint {
    pub weights_gb: f64,
    pub kv_cache_gb: f64,
    pub total_gb: f64,
}

/// Pure memory math. `params_b` is the parameter count that must be resident.
pub fn memory_footprint(
    model: &Model,
    quant: Quantization,
    context_tokens: u64,
    params_b: f64,
) -> MemoryFootprint {
    let weights_gb = params_b * (quant.bpw() / 8.0);
    let kv_cache_gb = context_tokens as f64 * model.kv_bytes_per_token / 1e9;
    let total_gb = (weights_gb + kv_cache_gb) * OVERHEAD_FACTOR;
    MemoryFootprint {
        weights_gb,
        kv_cache_gb,
        total_gb,
    }
}

/// Verdict from a utilization ratio.
pub fn verdict_for_utilization(utilization: f64) -> FitLevel {
    if utilization <= 0.60 {
        FitLevel::Perfect
    } else if utilization <= 0.85 {
        FitLevel::Good
    } else if utilization <= 0.98 {
        FitLevel::Marginal
    } else {
        FitLevel::TooTight
    }
}

/// Non-GPU run modes can never be Perfect (Perfect means fits in GPU VRAM with room).
pub fn cap_for_run_mode(verdict: FitLevel, run_mode: RunMode) -> FitLevel {
    match run_mode {
        RunMode::Gpu => verdict,
        RunMode::MoeOffload | RunMode::CpuGpu | RunMode::Cpu => {
            if verdict == FitLevel::Perfect {
                FitLevel::Good
            } else {
                verdict
            }
        }
    }
}

/// Result of fitting one model on one hardware profile at a use-case context target.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FitResult {
    pub model_id: String,
    pub quantization: Quantization,
    pub context: u64,
    pub run_mode: RunMode,
    pub weights_gb: f64,
    pub kv_cache_gb: f64,
    pub required_gb: f64,
    pub utilization: f64,
    pub verdict: FitLevel,
}

/// Evaluate one (quant, context) combination and classify run mode + verdict.
pub fn evaluate_fit(
    model: &Model,
    profile: &SystemProfile,
    quant: Quantization,
    context: u64,
) -> FitResult {
    let full = memory_footprint(model, quant, context, model.params_b);
    let pool = profile.vram_pool_gb.max(0.001);
    let ram_pool = (profile.ram_total_gb * RAM_POOL_FRACTION).max(0.001);

    let (run_mode, required_gb, utilization, raw_verdict) =
        if full.total_gb <= pool && profile.backend.is_gpu() {
            let util = full.total_gb / pool;
            (
                RunMode::Gpu,
                full.total_gb,
                util,
                verdict_for_utilization(util),
            )
        } else if model.is_moe() && profile.backend.is_gpu() {
            let active = memory_footprint(model, quant, context, model.active_params_b);
            if active.total_gb <= pool && full.total_gb <= ram_pool {
                let util = active.total_gb / pool;
                (
                    RunMode::MoeOffload,
                    full.total_gb,
                    util,
                    verdict_for_utilization(util),
                )
            } else if full.total_gb <= ram_pool {
                let util = full.total_gb / ram_pool;
                (
                    RunMode::CpuGpu,
                    full.total_gb,
                    util,
                    verdict_for_utilization(util),
                )
            } else {
                let util = full.total_gb / ram_pool;
                (RunMode::CpuGpu, full.total_gb, util, FitLevel::TooTight)
            }
        } else if profile.backend.is_gpu() {
            if full.total_gb <= ram_pool {
                let util = full.total_gb / ram_pool;
                (
                    RunMode::CpuGpu,
                    full.total_gb,
                    util,
                    verdict_for_utilization(util),
                )
            } else {
                let util = full.total_gb / ram_pool;
                (RunMode::CpuGpu, full.total_gb, util, FitLevel::TooTight)
            }
        } else if full.total_gb <= pool {
            let util = full.total_gb / pool;
            (
                RunMode::Cpu,
                full.total_gb,
                util,
                verdict_for_utilization(util),
            )
        } else {
            let util = full.total_gb / pool;
            (RunMode::Cpu, full.total_gb, util, FitLevel::TooTight)
        };

    let verdict = if raw_verdict == FitLevel::TooTight {
        FitLevel::TooTight
    } else {
        cap_for_run_mode(raw_verdict, run_mode)
    };

    FitResult {
        model_id: model.id.clone(),
        quantization: quant,
        context,
        run_mode,
        weights_gb: full.weights_gb,
        kv_cache_gb: full.kv_cache_gb,
        required_gb,
        utilization,
        verdict,
    }
}

/// Choose the highest-quality quantization that fits at the target context,
/// falling back to half context (min 2048) when nothing fits.
pub fn fit_model(
    model: &Model,
    profile: &SystemProfile,
    use_case: &UseCaseProfile,
    max_context_override: Option<u64>,
) -> FitResult {
    let mut target = use_case.target_context.min(model.max_context);
    if let Some(cap) = max_context_override {
        target = target.min(cap);
    }
    target = target.max(MIN_RETRY_CONTEXT).min(model.max_context);

    let mut contexts = vec![target];
    let half = (target / 2).max(MIN_RETRY_CONTEXT);
    if half < target {
        contexts.push(half);
    }
    if MIN_RETRY_CONTEXT < half {
        contexts.push(MIN_RETRY_CONTEXT);
    }

    for ctx in contexts {
        // Prefer the highest-quality quantization that fits fully in the GPU pool
        // (or CPU pool on CPU-only machines); keep the best spill-mode candidate
        // as a fallback if no smaller quant reaches a full-GPU fit.
        let mut spill_candidate: Option<FitResult> = None;
        for quant in Quantization::LADDER {
            let res = evaluate_fit(model, profile, quant, ctx);
            if !res.verdict.is_runnable() {
                continue;
            }
            if res.run_mode == RunMode::Gpu || !profile.backend.is_gpu() {
                return res;
            }
            if spill_candidate.is_none() {
                spill_candidate = Some(res);
            }
        }
        if let Some(candidate) = spill_candidate {
            return candidate;
        }
    }

    // Nothing fits: report the smallest possible footprint as Too Tight.
    let ctx = MIN_RETRY_CONTEXT.min(model.max_context);
    let mut res = evaluate_fit(model, profile, Quantization::Q2K, ctx);
    res.verdict = FitLevel::TooTight;
    res
}

/// Fit every model in the catalog for a use-case profile.
pub fn fit_all<'a, I>(
    models: I,
    profile: &SystemProfile,
    use_case: &UseCaseProfile,
    max_context_override: Option<u64>,
) -> Vec<FitResult>
where
    I: IntoIterator<Item = &'a Model>,
{
    models
        .into_iter()
        .map(|m| fit_model(m, profile, use_case, max_context_override))
        .collect()
}
