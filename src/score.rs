use serde::{Deserialize, Serialize};

use crate::catalog::{Catalog, Model};
use crate::fit::{FitLevel, FitResult, Quantization, RunMode, fit_model, memory_footprint};
use crate::hardware::SystemProfile;
use crate::usecase::{UseCase, UseCaseProfile, UseCases};

/// Where the tokens/sec number came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Confidence {
    MeasuredLocal,
    Estimated,
}

impl Confidence {
    pub fn label(self) -> &'static str {
        match self {
            Confidence::MeasuredLocal => "measured_local",
            Confidence::Estimated => "estimated",
        }
    }
}

/// Per-dimension scores (0..=100) and the weighted composite.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScoreBreakdown {
    pub quality: f64,
    pub speed: f64,
    pub fit: f64,
    pub context: f64,
    pub composite: f64,
    pub tps: f64,
    pub tps_estimated: f64,
    pub tps_measured: Option<f64>,
    pub confidence: Confidence,
}

/// A scored model/quant/context candidate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RankedModel {
    pub model_id: String,
    pub name: String,
    pub family: String,
    pub ollama_tag: String,
    pub run_command: String,
    pub fit: FitResult,
    pub score: ScoreBreakdown,
}

/// Measurement lookup implemented by the benchmark store.
pub trait BenchLookup {
    fn measured_tps(
        &self,
        fingerprint: &str,
        model_id: &str,
        quant: &str,
        context: u64,
    ) -> Option<f64>;
}

/// No measurements available (formula estimates only).
#[derive(Debug, Clone, Copy, Default)]
pub struct NoBench;

impl BenchLookup for NoBench {
    fn measured_tps(&self, _: &str, _: &str, _: &str, _: u64) -> Option<f64> {
        None
    }
}

/// Quality penalty for quantization loss.
pub fn quant_penalty(quant: Quantization) -> f64 {
    match quant {
        Quantization::Q8_0 => 0.0,
        Quantization::Q6K => 1.0,
        Quantization::Q5KM => 2.0,
        Quantization::Q4KM => 4.0,
        Quantization::Q3KM => 9.0,
        Quantization::Q2K => 16.0,
    }
}

/// Estimated tokens/sec formula: (bandwidth / weights) * efficiency 0.55.
/// Mixture-of-Experts models stream only active parameters per token.
pub fn estimate_tps(model: &Model, quant: Quantization, context: u64, bandwidth_gbps: f64) -> f64 {
    let params = if model.is_moe() {
        model.active_params_b
    } else {
        model.params_b
    };
    let fp = memory_footprint(model, quant, context, params);
    if fp.weights_gb <= 0.0 {
        return 0.0;
    }
    (bandwidth_gbps / fp.weights_gb) * 0.55
}

/// Speed dimension: (tps / target) * 100 clamped to 0..100.
pub fn speed_score(tps: f64, target_tps: f64) -> f64 {
    if target_tps <= 0.0 {
        return 0.0;
    }
    ((tps / target_tps) * 100.0).clamp(0.0, 100.0)
}

/// Fit dimension: sweet spot 50-75% utilization, tapers on both sides.
pub fn fit_score(utilization: f64) -> f64 {
    if utilization > 0.98 {
        0.0
    } else if utilization < 0.30 {
        80.0
    } else if utilization < 0.50 {
        80.0 + (utilization - 0.30) / 0.20 * 20.0
    } else if utilization <= 0.75 {
        100.0
    } else if utilization <= 0.85 {
        100.0 - (utilization - 0.75) / 0.10 * 30.0
    } else {
        70.0 - (utilization - 0.85) / 0.13 * 35.0
    }
}

/// Context dimension: usable context / target context.
pub fn context_score(usable_context: u64, target_context: u64) -> f64 {
    if target_context == 0 {
        return 0.0;
    }
    ((usable_context as f64 / target_context as f64).min(1.0)) * 100.0
}

/// Score a model for a use case. Returns composite 0 for Too Tight models.
pub fn score_model(
    model: &Model,
    profile: &SystemProfile,
    use_case: &UseCaseProfile,
    fit: &FitResult,
    bench: &dyn BenchLookup,
    fingerprint: &str,
) -> ScoreBreakdown {
    let quant = fit.quantization;
    let est = estimate_tps(model, quant, fit.context, profile.memory_bandwidth_gbps);
    let measured = bench.measured_tps(fingerprint, &model.id, quant.label(), fit.context);
    let (tps, confidence) = match measured {
        Some(m) if m > 0.0 => (m, Confidence::MeasuredLocal),
        _ => (est, Confidence::Estimated),
    };

    let quality = (model.quality(use_case.id) - quant_penalty(quant)).clamp(0.0, 100.0);
    let speed = speed_score(tps, use_case.target_tps);
    let fit_dim = if fit.verdict == FitLevel::TooTight {
        0.0
    } else {
        fit_score(fit.utilization)
    };
    let context = context_score(fit.context, use_case.target_context);

    let w = &use_case.weights;
    let composite = if fit.verdict == FitLevel::TooTight {
        0.0
    } else {
        w.quality * quality + w.speed * speed + w.fit * fit_dim + w.context * context
    };

    ScoreBreakdown {
        quality,
        speed,
        fit: fit_dim,
        context,
        composite,
        tps,
        tps_estimated: est,
        tps_measured: measured.filter(|m| *m > 0.0),
        confidence,
    }
}

fn to_ranked(model: &Model, fit: FitResult, score: ScoreBreakdown) -> RankedModel {
    RankedModel {
        model_id: model.id.clone(),
        name: model.name.clone(),
        family: model.family.clone(),
        ollama_tag: model.ollama_tag.clone(),
        run_command: model.run_command(),
        fit,
        score,
    }
}

fn compare_ranked(a: &RankedModel, b: &RankedModel) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    let a_runnable = a.fit.verdict.is_runnable();
    let b_runnable = b.fit.verdict.is_runnable();
    // Too Tight always last.
    match (a_runnable, b_runnable) {
        (false, true) => return Ordering::Greater,
        (true, false) => return Ordering::Less,
        _ => {}
    }
    // Higher composite first.
    let c = b
        .score
        .composite
        .partial_cmp(&a.score.composite)
        .unwrap_or(Ordering::Equal);
    if c != Ordering::Equal {
        return c;
    }
    // Measured beats estimated on ties.
    let a_conf = a.score.confidence == Confidence::MeasuredLocal;
    let b_conf = b.score.confidence == Confidence::MeasuredLocal;
    match (a_conf, b_conf) {
        (true, false) => return Ordering::Less,
        (false, true) => return Ordering::Greater,
        _ => {}
    }
    // Higher tok/s, then lower memory footprint, then stable id order.
    b.score
        .tps
        .partial_cmp(&a.score.tps)
        .unwrap_or(Ordering::Equal)
        .then_with(|| {
            a.fit
                .required_gb
                .partial_cmp(&b.fit.required_gb)
                .unwrap_or(Ordering::Equal)
        })
        .then_with(|| a.model_id.cmp(&b.model_id))
}

/// Rank all eligible models for a use case, runnable best first.
pub fn rank_models(
    catalog: &Catalog,
    profile: &SystemProfile,
    profiles: &UseCases,
    use_case: UseCase,
    bench: &dyn BenchLookup,
    max_context_override: Option<u64>,
) -> Vec<RankedModel> {
    let uc = profiles.get(use_case);
    let fingerprint = profile.fingerprint();
    let mut ranked: Vec<RankedModel> = catalog
        .eligible_for(use_case, profiles)
        .into_iter()
        .map(|model| {
            let fit = fit_model(model, profile, uc, max_context_override);
            let score = score_model(model, profile, uc, &fit, bench, &fingerprint);
            to_ranked(model, fit, score)
        })
        .collect();
    ranked.sort_by(compare_ranked);
    ranked
}

/// Score a single model for a use case, returning its ranked entry.
pub fn score_one(
    model: &Model,
    profile: &SystemProfile,
    profiles: &UseCases,
    use_case: UseCase,
    bench: &dyn BenchLookup,
    max_context_override: Option<u64>,
) -> RankedModel {
    let uc = profiles.get(use_case);
    let fit = fit_model(model, profile, uc, max_context_override);
    let score = score_model(model, profile, uc, &fit, bench, &profile.fingerprint());
    to_ranked(model, fit, score)
}

/// The single best pick for a use case. Never returns a Too Tight model.
pub fn best_pick(
    catalog: &Catalog,
    profile: &SystemProfile,
    profiles: &UseCases,
    use_case: UseCase,
    bench: &dyn BenchLookup,
    max_context_override: Option<u64>,
) -> Option<RankedModel> {
    rank_models(
        catalog,
        profile,
        profiles,
        use_case,
        bench,
        max_context_override,
    )
    .into_iter()
    .find(|r| r.fit.verdict.is_runnable())
}

/// Convenience: best pick for every use case.
pub fn best_for_all(
    catalog: &Catalog,
    profile: &SystemProfile,
    profiles: &UseCases,
    bench: &dyn BenchLookup,
    max_context_override: Option<u64>,
) -> Vec<(UseCase, Option<RankedModel>)> {
    UseCase::ALL
        .iter()
        .map(|&uc| {
            (
                uc,
                best_pick(catalog, profile, profiles, uc, bench, max_context_override),
            )
        })
        .collect()
}

// Keep clippy quiet about an unused helper that external callers might use.
#[allow(dead_code)]
fn _mode_label(mode: RunMode) -> &'static str {
    mode.label()
}
