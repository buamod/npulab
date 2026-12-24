use serde::Serialize;

use crate::bench::BenchRecord;
use crate::catalog::Model;
use crate::hardware::SystemProfile;
use crate::npu::bench::NpuBenchRecord;
use crate::npu::catalog::{ComputeUnit, NpuModel};
use crate::npu::score::RankedNpuModel;
use crate::runtime::RuntimeStatus;
use crate::runtime::coreml::CoreMlOutputValue;
use crate::score::{Confidence, RankedModel};
use crate::stack::{SlotProcessor, StackPlan};
use crate::unified::CatalogRow;
use crate::usecase::UseCase;

/// JSON envelope for `best`.
#[derive(Debug, Clone, Serialize)]
pub struct BestOutput {
    pub use_case: UseCase,
    pub use_case_name: String,
    pub hardware: SystemProfile,
    pub best: Option<RankedModel>,
    pub runner_ups: Vec<RankedModel>,
}

/// JSON envelope for `info`.
#[derive(Debug, Clone, Serialize)]
pub struct InfoOutput {
    pub use_case: UseCase,
    pub hardware: SystemProfile,
    pub model: Model,
    pub ranked: RankedModel,
}

/// JSON envelope for NPU `best`.
#[derive(Debug, Clone, Serialize)]
pub struct BestNpuOutput {
    pub use_case: String,
    pub use_case_name: String,
    pub hardware: SystemProfile,
    pub best: Option<RankedNpuModel>,
    pub runner_ups: Vec<RankedNpuModel>,
}

/// JSON output for `npulab run` on a direct NPU Core ML model.
#[derive(Debug, Clone, Serialize)]
pub struct NpuRunOutput {
    pub model_id: String,
    pub name: String,
    pub input: String,
    pub compute_unit: ComputeUnit,
    pub latency_ms: f64,
    pub iterations: u32,
    pub outputs: Vec<CoreMlOutputValue>,
}

/// Render a real NPU inference result card.
pub fn render_npu_run(out: &NpuRunOutput) -> String {
    let mut s = String::new();
    s.push_str(&format!(
        "NPU / Core ML inference — {} ({})\n",
        out.name, out.model_id
    ));
    s.push_str(&format!(
        "Compute unit: {} · Input: {}\n",
        out.compute_unit.label(),
        out.input
    ));
    let mut printed_probs = false;
    for o in &out.outputs {
        match o.kind.as_str() {
            "string" => {
                if let Some(v) = &o.value {
                    if o.name == "classLabel" {
                        s.push_str(&format!("Label: {v}\n"));
                    } else {
                        s.push_str(&format!("{}: {v}\n", o.name));
                    }
                }
            }
            "dictionary" => {
                if let Some(top) = &o.top
                    && !top.is_empty()
                {
                    printed_probs = true;
                    s.push_str("Top predictions:\n");
                    for (i, (label, score)) in top.iter().enumerate() {
                        s.push_str(&format!(
                            "  #{:<2} {:<32} {:>6.2}%\n",
                            i + 1,
                            label,
                            score * 100.0
                        ));
                    }
                }
            }
            "multiArray" => {
                s.push_str(&format!(
                    "{}: multiArray shape {:?} · count {} · min {:.4} · max {:.4}\n",
                    o.name,
                    o.shape.clone().unwrap_or_default(),
                    o.count.unwrap_or(0),
                    o.min.unwrap_or(0.0),
                    o.max.unwrap_or(0.0)
                ));
            }
            "double" | "int64" => {
                if let Some(v) = &o.value {
                    s.push_str(&format!("{}: {v}\n", o.name));
                }
            }
            _ => {}
        }
    }
    if !printed_probs
        && out
            .outputs
            .iter()
            .all(|o| o.kind != "dictionary" && o.kind != "string")
    {
        s.push_str("Outputs: (see multiArray summary above)\n");
    }
    s.push_str(&format!(
        "Latency: {:.2} ms (measured, coreml · {} runs)\n",
        out.latency_ms, out.iterations
    ));
    s
}

/// Render a simultaneous CPU + GPU + NPU stack plan.
pub fn render_stack(plan: &StackPlan) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "Workload stack estimate — {} profile\n",
        plan.profile_label.to_uppercase()
    ));
    out.push_str(&format!("{}\n", plan.description));
    out.push_str(&format!("Hardware: {}\n", plan.hardware_chip));
    out.push_str(&format!("  NPU: {}\n", plan.npu_summary));
    out.push_str(&format!("  GPU: {}\n\n", plan.gpu_summary));

    let npu_slots: Vec<_> = plan
        .slots
        .iter()
        .filter(|s| s.processor_kind != SlotProcessor::Gpu)
        .collect();
    let gpu_slots: Vec<_> = plan
        .slots
        .iter()
        .filter(|s| s.processor_kind == SlotProcessor::Gpu)
        .collect();

    out.push_str("Accelerator task candidates:\n");
    if npu_slots.is_empty() {
        out.push_str("  (none available for this profile)\n");
    }
    for s in &npu_slots {
        out.push_str(&format!(
            "  • [{}] {} ({})\n",
            s.role, s.model_name, s.model_id
        ));
        out.push_str(&format!(
            "      processor: {} · {} · {:.0} MB · fit: {}\n",
            s.processor, s.framework, s.memory_mb, s.fit_badge
        ));
        out.push_str(&format!("      $ {}\n", s.command));
        out.push_str(&format!("      {}\n", s.note));
    }
    out.push('\n');
    out.push_str("Primary LLM (CPU/GPU candidate):\n");
    if gpu_slots.is_empty() {
        out.push_str("  (no runnable LLM found)\n");
    }
    for s in &gpu_slots {
        out.push_str(&format!(
            "  • [{}] {} ({})\n",
            s.role, s.model_name, s.model_id
        ));
        out.push_str(&format!(
            "      processor: {} · {} · {:.1} GB · fit: {}\n",
            s.processor,
            s.framework,
            s.memory_mb / 1024.0,
            s.fit_badge
        ));
        out.push_str(&format!("      $ {}\n", s.command));
    }
    out.push('\n');
    out.push_str(&format!(
        "Estimated memory: tasks {:.2} GB + LLM {:.2} GB = {:.2} GB / {:.1} GB budget — {}\n",
        plan.total_npu_mb / 1024.0,
        plan.total_gpu_gb,
        plan.total_combined_gb,
        plan.gpu_pool_gb,
        if plan.memory_ok {
            "within estimated budget"
        } else {
            "✗ over budget"
        }
    ));
    out.push_str(&format!("Note: {}\n", plan.note));
    out.push_str(&format!(
        "Re-run: npulab stack --profile {}   ·   TUI: press c\n",
        plan.profile.id()
    ));
    out
}

/// JSON envelope for NPU `info`.
#[derive(Debug, Clone, Serialize)]
pub struct NpuInfoOutput {
    pub use_case: String,
    pub hardware: SystemProfile,
    pub model: NpuModel,
    pub ranked: RankedNpuModel,
}

/// JSON envelope for `doctor`.
#[derive(Debug, Clone, Serialize)]
pub struct DoctorOutput {
    pub version: String,
    pub fingerprint: String,
    pub hardware: SystemProfile,
    pub runtimes: RuntimeStatus,
    pub catalog_models: usize,
    pub bench_file: String,
    pub bench_records: usize,
    pub npu_catalog_models: usize,
    pub npu_bench_file: String,
    pub npu_bench_records: usize,
}

fn pad(s: &str, width: usize) -> String {
    let len = s.chars().count();
    if len >= width {
        s.to_string()
    } else {
        format!("{s}{}", " ".repeat(width - len))
    }
}

/// Render an aligned plain-text table.
pub fn format_table(headers: &[&str], rows: &[Vec<String>]) -> String {
    let cols = headers.len();
    let mut widths: Vec<usize> = headers.iter().map(|h| h.chars().count()).collect();
    for row in rows {
        for (i, cell) in row.iter().enumerate().take(cols) {
            widths[i] = widths[i].max(cell.chars().count());
        }
    }
    let mut out = String::new();
    let header_line: Vec<String> = headers
        .iter()
        .enumerate()
        .map(|(i, h)| pad(h, widths[i]))
        .collect();
    out.push_str(header_line.join("  ").trim_end());
    out.push('\n');
    let sep: Vec<String> = widths.iter().map(|w| "-".repeat(*w)).collect();
    out.push_str(&sep.join("  "));
    out.push('\n');
    for row in rows {
        let cells: Vec<String> = row
            .iter()
            .enumerate()
            .map(|(i, c)| pad(c, widths.get(i).copied().unwrap_or(0)))
            .collect();
        out.push_str(cells.join("  ").trim_end());
        out.push('\n');
    }
    out
}

fn confidence_label(c: Confidence) -> &'static str {
    match c {
        Confidence::Estimated => "estimated",
        Confidence::MeasuredLocal => "measured",
    }
}

/// Rows for ranked-model tables.
pub fn ranked_rows(ranked: &[RankedModel]) -> Vec<Vec<String>> {
    ranked
        .iter()
        .enumerate()
        .map(|(i, r)| {
            vec![
                format!("#{}", i + 1),
                r.name.clone(),
                r.fit.quantization.label().to_string(),
                r.fit.context.to_string(),
                r.fit.verdict.label().to_string(),
                r.fit.run_mode.label().to_string(),
                format!(
                    "{:.1} ({})",
                    r.score.tps,
                    confidence_label(r.score.confidence)
                ),
                format!("{:.1}", r.score.composite),
            ]
        })
        .collect()
}

pub fn render_ranked_table(ranked: &[RankedModel]) -> String {
    let headers = [
        "#", "Model", "Quant", "Ctx", "Fit", "Mode", "tok/s", "Score",
    ];
    format_table(&headers, &ranked_rows(ranked))
}

/// Render `npulab system`.
pub fn render_system(profile: &SystemProfile, runtimes: &RuntimeStatus) -> String {
    let mut out = String::new();
    let npu = &profile.npu;
    out.push_str("NPU / Neural Accelerator\n");
    out.push_str(&format!(
        "  Status:      {} — {}{}\n",
        npu.vendor.label(),
        npu.name,
        npu.tops
            .map(|t| format!(" ({t:.1} TOPS)"))
            .unwrap_or_default()
    ));
    out.push_str(&format!(
        "  Present:     {}\n",
        if npu.present { "yes" } else { "no" }
    ));
    out.push_str(&format!(
        "  Core ML:     {}\n",
        if npu.coreml_available {
            "available"
        } else {
            "unavailable"
        }
    ));
    out.push_str(&format!("  Runtime:     {}\n", npu.runtime_hint));
    out.push_str(&format!("  Note:        {}\n", npu.honest_note));
    out.push_str("\nHardware\n");
    out.push_str(&format!(
        "  Chip:        {} ({})\n",
        profile.chip_name, profile.arch
    ));
    out.push_str(&format!(
        "  CPU:         {} cores{}\n",
        profile.cpu_cores_total,
        profile
            .cpu_cores_perf
            .map(|p| format!(" ({p} performance)"))
            .unwrap_or_default()
    ));
    out.push_str(&format!(
        "  GPU (LLM path): {}{} · {}\n",
        profile.gpu_name,
        profile
            .gpu_cores
            .map(|c| format!(" · {c} cores"))
            .unwrap_or_default(),
        profile.backend.label()
    ));
    out.push_str(&format!(
        "  Memory:      {:.1} GB RAM (usable pool {:.1} GB{})\n",
        profile.ram_total_gb,
        profile.vram_pool_gb,
        if profile.unified_memory {
            ", unified"
        } else {
            ""
        }
    ));
    out.push_str(&format!(
        "  Bandwidth:   {:.0} GB/s ({:?})\n",
        profile.memory_bandwidth_gbps, profile.bandwidth_source
    ));
    out.push_str(&format!("  Fingerprint: {}\n", profile.fingerprint()));
    out.push_str("\nRuntimes\n");
    match &runtimes.ollama_version {
        Some(v) => out.push_str(&format!(
            "  Ollama:      {v} ({} models) at {}\n",
            runtimes.ollama_models, runtimes.ollama_url
        )),
        None => out.push_str(&format!(
            "  Ollama:      not running at {}\n",
            runtimes.ollama_url
        )),
    }
    out.push_str(&format!(
        "  llama.cpp:   {} at {}\n",
        if runtimes.llamacpp_running {
            "running"
        } else {
            "not running"
        },
        runtimes.llamacpp_url
    ));
    out
}

/// Render `npulab best` human output.
pub fn render_best(use_case: UseCase, ranked: &[RankedModel], profile: &SystemProfile) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "Hardware: {} · {:.1} GB pool · {:.0} GB/s\n\n",
        profile.chip_name, profile.vram_pool_gb, profile.memory_bandwidth_gbps
    ));
    let Some(winner) = ranked.first() else {
        out.push_str(&format!(
            "No runnable model found for use case {}.\n",
            use_case.label()
        ));
        return out;
    };
    out.push_str(&format!(
        "★ BEST {} MODEL — {} ({})\n",
        use_case.label().to_uppercase(),
        winner.name,
        winner.model_id
    ));
    out.push_str(&format!(
        "  Quant: {} · Context: {} · Run mode: {} · Fit: {}\n",
        winner.fit.quantization.label(),
        winner.fit.context,
        winner.fit.run_mode.label(),
        winner.fit.verdict.label()
    ));
    out.push_str(&format!(
        "  Score: {:.1}/100 (quality {:.1} · speed {:.1} · fit {:.1} · context {:.1})\n",
        winner.score.composite,
        winner.score.quality,
        winner.score.speed,
        winner.score.fit,
        winner.score.context
    ));
    out.push_str(&format!(
        "  Speed: {:.1} tok/s ({}) · Memory: {:.2} GB / {:.1} GB ({:.0}%)\n",
        winner.score.tps,
        confidence_label(winner.score.confidence),
        winner.fit.required_gb,
        profile.vram_pool_gb,
        winner.fit.utilization * 100.0
    ));
    out.push_str(&format!("  Run:   {}\n", winner.run_command));

    if ranked.len() > 1 {
        out.push_str("\nRunner-ups\n");
        let rest: Vec<RankedModel> = ranked[1..].to_vec();
        let shifted: Vec<RankedModel> = rest;
        let mut rows = Vec::new();
        for (i, r) in shifted.iter().enumerate() {
            rows.push(vec![
                format!("#{}", i + 2),
                r.name.clone(),
                r.fit.quantization.label().to_string(),
                r.fit.context.to_string(),
                r.fit.verdict.label().to_string(),
                r.fit.run_mode.label().to_string(),
                format!(
                    "{:.1} ({})",
                    r.score.tps,
                    confidence_label(r.score.confidence)
                ),
                format!("{:.1}", r.score.composite),
            ]);
        }
        let headers = [
            "#", "Model", "Quant", "Ctx", "Fit", "Mode", "tok/s", "Score",
        ];
        out.push_str(&format_table(&headers, &rows));
    }
    out
}

/// Render `npulab recommend` human output.
pub fn render_recommend(use_case: UseCase, ranked: &[RankedModel]) -> String {
    let mut out = format!("Recommended models for {}:\n\n", use_case.label());
    out.push_str(&render_ranked_table(ranked));
    out
}

/// Quote a CSV field when it contains a delimiter, quote or newline (RFC 4180).
fn csv_field(value: &impl std::fmt::Display) -> String {
    let value = value.to_string();
    if value.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", value.replace('"', "\"\""))
    } else {
        value
    }
}

/// Render `npulab fit --csv`.
pub fn render_fit_csv(ranked: &[RankedModel]) -> String {
    let mut out = String::from(
        "model,quant,context,verdict,run_mode,tps,confidence,score,required_gb,utilization\n",
    );
    for r in ranked {
        out.push_str(&format!(
            "{},{},{},{},{},{:.2},{},{:.2},{:.2},{:.3}\n",
            csv_field(&r.model_id),
            csv_field(&r.fit.quantization.label()),
            r.fit.context,
            csv_field(&r.fit.verdict.label()),
            csv_field(&r.fit.run_mode.label()),
            r.score.tps,
            csv_field(&r.score.confidence.label()),
            r.score.composite,
            r.fit.required_gb,
            r.fit.utilization
        ));
    }
    out
}

/// Render `npulab info` human output.
pub fn render_info(info: &InfoOutput) -> String {
    let r = &info.ranked;
    let m = &info.model;
    let mut out = String::new();
    out.push_str(&format!("{} ({}) · {}\n", m.name, m.id, m.family));
    out.push_str(&format!(
        "  Params: {:.2}B total{} · max context {}\n",
        m.params_b,
        if m.is_moe() {
            format!(" / {:.2}B active (MoE)", m.active_params_b)
        } else {
            String::new()
        },
        m.max_context
    ));
    out.push_str(&format!(
        "  Capabilities: {}\n",
        if m.capabilities.is_empty() {
            "none".to_string()
        } else {
            m.capabilities
                .iter()
                .map(|c| c.id().to_string())
                .collect::<Vec<_>>()
                .join(", ")
        }
    ));
    out.push_str(&format!(
        "  Use case: {} · Fit: {} · Quant: {} · Context: {} · Mode: {}\n",
        info.use_case.label(),
        r.fit.verdict.label(),
        r.fit.quantization.label(),
        r.fit.context,
        r.fit.run_mode.label()
    ));
    out.push_str(&format!(
        "  Memory: {:.2} GB required / {:.1} GB pool ({:.0}%)\n",
        r.fit.required_gb,
        info.hardware.vram_pool_gb,
        r.fit.utilization * 100.0
    ));
    out.push_str(&format!(
        "  Score: {:.1}/100 (quality {:.1} · speed {:.1} · fit {:.1} · context {:.1})\n",
        r.score.composite, r.score.quality, r.score.speed, r.score.fit, r.score.context
    ));
    out.push_str(&format!(
        "  Speed: {:.1} tok/s ({}) · estimated {:.1} tok/s\n",
        r.score.tps,
        confidence_label(r.score.confidence),
        r.score.tps_estimated
    ));
    out.push_str(&format!("  Run:   {}\n", r.run_command));
    out
}

/// Render `npulab bench` human output.
pub fn render_bench(record: &BenchRecord, store_path: &str) -> String {
    format!(
        "Benchmarked {} ({} @ {} ctx): {:.1} tok/s{} via {}\nSaved to {}\n",
        record.ollama_tag,
        record.quantization,
        record.context,
        record.tps,
        record
            .prompt_tps
            .map(|p| format!(" · prompt {p:.1} tok/s"))
            .unwrap_or_default(),
        record.runtime,
        store_path
    )
}

fn npu_rows(ranked: &[RankedNpuModel], start_rank: usize) -> Vec<Vec<String>> {
    ranked
        .iter()
        .enumerate()
        .map(|(i, r)| {
            vec![
                format!("#{}", start_rank + i),
                r.name.clone(),
                r.task.id().to_string(),
                r.execution_path.label().to_string(),
                r.ane_supported.label().to_string(),
                r.compute_unit.label().to_string(),
                format!("{:.2}", r.score.latency_ms),
                format!("{:.1}", r.score.throughput_ips),
                format!("{:.1}", r.score.composite),
            ]
        })
        .collect()
}

/// NPU ranked table.
pub fn render_npu_table(ranked: &[RankedNpuModel]) -> String {
    let headers = [
        "#", "Model", "Task", "Path", "ANE", "Unit", "ms", "inf/s", "Score",
    ];
    format_table(&headers, &npu_rows(ranked, 1))
}

/// Render `npulab best npu*` human output.
pub fn render_best_npu(
    use_case_name: &str,
    ranked: &[RankedNpuModel],
    profile: &SystemProfile,
) -> String {
    let mut out = String::new();
    let npu = &profile.npu;
    out.push_str(&format!(
        "Hardware: {} · NPU: {} — {}{} · Core ML: {}\n\n",
        profile.chip_name,
        npu.vendor.label(),
        npu.name,
        npu.tops
            .map(|t| format!(" ({t:.1} TOPS)"))
            .unwrap_or_default(),
        if npu.coreml_available {
            "available"
        } else {
            "unavailable"
        }
    ));
    let Some(winner) = ranked.first() else {
        out.push_str(&format!(
            "No runnable NPU model found for {use_case_name}.\n"
        ));
        return out;
    };
    out.push_str(&format!(
        "★ BEST {} MODEL — {} ({})\n",
        use_case_name.to_uppercase(),
        winner.name,
        winner.model_id
    ));
    out.push_str(&format!(
        "  Task: {} · Framework: {} · ANE: {} · Unit: {}\n",
        winner.task.id(),
        winner.framework.label(),
        winner.ane_supported.label(),
        winner.compute_unit.label()
    ));
    out.push_str(&format!(
        "  Path: {} · Verdict: {} · Memory: {:.0} MB\n",
        winner.execution_path.label(),
        winner.verdict.label(),
        winner.memory_mb
    ));
    out.push_str(&format!(
        "  Score: {:.1}/100 (quality {:.1} · speed {:.1} · fit {:.1} · hw {:.1})\n",
        winner.score.composite,
        winner.score.quality,
        winner.score.speed,
        winner.score.fit,
        winner.score.hardware_match
    ));
    out.push_str(&format!(
        "  Latency: {:.2} ms ({}) · {:.1} inf/s\n",
        winner.score.latency_ms,
        confidence_label(winner.score.confidence),
        winner.score.throughput_ips
    ));
    out.push_str(&format!("  Next: {}\n", winner.example_command));

    if ranked.len() > 1 {
        out.push_str("\nRunner-ups\n");
        let headers = [
            "#", "Model", "Task", "Path", "ANE", "Unit", "ms", "inf/s", "Score",
        ];
        out.push_str(&format_table(&headers, &npu_rows(&ranked[1..], 2)));
    }
    out
}

/// Render `npulab fit --npu --csv`.
pub fn render_npu_csv(ranked: &[RankedNpuModel]) -> String {
    let mut out = String::from(
        "model,task,npu_use_case,framework,ane_supported,compute_unit,execution_path,verdict,latency_ms,throughput_ips,score,memory_mb\n",
    );
    for r in ranked {
        out.push_str(&format!(
            "{},{},{},{},{},{},{},{},{:.2},{:.2},{:.2},{:.1}\n",
            csv_field(&r.model_id),
            r.task.id(),
            r.npu_use_case.id(),
            csv_field(&r.framework.label()),
            r.ane_supported.label(),
            r.compute_unit.label(),
            csv_field(&r.execution_path.label()),
            csv_field(&r.verdict.label()),
            r.score.latency_ms,
            r.score.throughput_ips,
            r.score.composite,
            r.memory_mb
        ));
    }
    out
}

/// Render NPU `npulab info <id>` human output.
pub fn render_npu_info(info: &NpuInfoOutput) -> String {
    let m = &info.model;
    let r = &info.ranked;
    let mut out = String::new();
    out.push_str(&format!("{} ({}) · {}\n", m.name, m.id, m.family));
    out.push_str(&format!(
        "  Task: {} · NPU use case: {} · Framework: {}\n",
        m.task.id(),
        m.npu_use_case.id(),
        m.framework.label()
    ));
    out.push_str(&format!(
        "  Inputs: {} · Size: {:.1} MB · Memory: {:.1} MB\n",
        m.input_types
            .iter()
            .map(|i| format!("{i:?}").to_lowercase())
            .collect::<Vec<_>>()
            .join(", "),
        m.size_mb,
        m.memory_mb
    ));
    out.push_str(&format!(
        "  ANE supported: {} · Recommended unit: {}\n",
        m.ane_supported.label(),
        m.recommended_compute_unit.label()
    ));
    out.push_str(&format!(
        "  Execution path: {} · Verdict: {}\n",
        r.execution_path.label(),
        r.verdict.label()
    ));
    out.push_str(&format!(
        "  Score: {:.1}/100 (quality {:.1} · speed {:.1} · fit {:.1} · hw {:.1})\n",
        r.score.composite, r.score.quality, r.score.speed, r.score.fit, r.score.hardware_match
    ));
    out.push_str(&format!(
        "  Latency: {:.2} ms ({}) · estimated {:.2} ms · {:.1} inf/s\n",
        r.score.latency_ms,
        confidence_label(r.score.confidence),
        r.score.latency_estimated_ms,
        r.score.throughput_ips
    ));
    out.push_str(
        "  Data: catalog metadata is curated/heuristic; measured benchmarks override estimated latency\n",
    );
    match crate::npu::run_kind(m) {
        crate::npu::RunKind::Direct => out.push_str(&format!(
            "  Run:   npulab run {} --input ./your-image.jpg\n",
            m.id
        )),
        crate::npu::RunKind::Pipeline => out.push_str(
            "  Run:   pipeline/tokenizer model — use its official runtime (WhisperKit / ml-stable-diffusion / ANEMLL / tokenizer pipeline)\n",
        ),
        crate::npu::RunKind::ThirdParty => out.push_str(&format!(
            "  Run:   third-party NPU runtime ({}) — not runnable on this host\n",
            m.framework.label()
        )),
    }
    out.push_str(&format!("  Next: npulab bench-npu {} --auto-path\n", m.id));
    out
}

/// Render measured latencies and ratios by Core ML compute policy.
pub fn render_bench_npu(records: &[NpuBenchRecord], store_path: &str) -> String {
    let mut out = String::new();
    out.push_str("Core ML compute-policy benchmark\n");
    out.push_str("Policies allow devices; actual placement was not measured.\n");
    out.push_str("------------------------------------------------------------\n");
    let slowest = records
        .iter()
        .map(|r| r.median_latency_ms)
        .fold(0.0f64, f64::max)
        .max(0.0001);
    out.push_str(&format!(
        "  {:<12} {:>11} {:>14}  {}\n",
        "Compute policy", "Latency", "Throughput", "Relative latency"
    ));
    for r in records {
        let cells = ((r.median_latency_ms / slowest) * 10.0)
            .clamp(1.0, 10.0)
            .round() as usize;
        let mut bar = String::new();
        for _ in 0..cells {
            bar.push('█');
        }
        for _ in cells..10 {
            bar.push('░');
        }
        out.push_str(&format!(
            "  {:<12} {:>8.2} ms {:>11.1} inf/s  {} ({})\n",
            r.compute_unit.label(),
            r.median_latency_ms,
            r.throughput_ips,
            bar,
            r.runtime
        ));
    }
    let cpu = records
        .iter()
        .find(|r| r.compute_unit == ComputeUnit::CpuOnly);
    let gpu = records
        .iter()
        .find(|r| r.compute_unit == ComputeUnit::CpuAndGpu);
    let ne = records
        .iter()
        .find(|r| r.compute_unit == ComputeUnit::CpuAndNe);
    if let (Some(c), Some(n)) = (cpu, ne)
        && c.median_latency_ms > 0.0
        && n.median_latency_ms > 0.0
    {
        out.push_str("------------------------------------------------------------\n");
        out.push_str(&format!(
            "CPU_AND_NE speedup vs CPU_ONLY: {:.2}x\n",
            c.median_latency_ms / n.median_latency_ms
        ));
        if let Some(g) = gpu
            && g.median_latency_ms > 0.0
        {
            out.push_str(&format!(
                "CPU_AND_NE speedup vs CPU_AND_GPU: {:.2}x\n",
                g.median_latency_ms / n.median_latency_ms
            ));
        }
    }
    out.push_str(&format!("Saved to {store_path}\n"));
    out
}

/// Unified catalog table rows used by `search` and `fit --fit`.
pub fn unified_rows(rows: &[CatalogRow]) -> Vec<Vec<String>> {
    rows.iter()
        .enumerate()
        .map(|(i, r)| {
            vec![
                format!("#{}", i + 1),
                if r.installed {
                    "✓".to_string()
                } else {
                    "·".to_string()
                },
                if r.source == crate::unified::RowSource::SavedRemote {
                    format!("{} [unverified]", r.name)
                } else {
                    r.name.clone()
                },
                r.accel.clone(),
                r.framework.clone(),
                r.params_or_size.clone(),
                format!("{:.1}", r.score),
                r.speed_display.clone(),
                r.fit_badge.clone(),
                r.use_case.clone(),
            ]
        })
        .collect()
}

/// Render unified catalog/search rows as a table.
pub fn render_unified_table(rows: &[CatalogRow]) -> String {
    let headers = [
        "#", "Inst", "Model", "Accel", "Fw", "Size", "Score", "Speed", "Fit", "Use Case",
    ];
    format_table(&headers, &unified_rows(rows))
}

/// Render unified catalog rows as CSV.
pub fn render_unified_csv(rows: &[CatalogRow]) -> String {
    let mut out = String::from(
        "id,repo_id,provider,accel,framework,params_or_size,score,speed,quant_or_unit,disk,mem_pct,ctx_or_task,date,fit,use_case,installed,runnable,npu_native\n",
    );
    for r in rows {
        out.push_str(&format!(
            "{},{},{},{},{},{},{:.2},{},{},{},{:.1},{},{},{},{},{},{},{}\n",
            csv_field(&r.id),
            csv_field(&r.repo_id),
            csv_field(&r.provider),
            csv_field(&r.accel),
            csv_field(&r.framework),
            csv_field(&r.params_or_size),
            r.score,
            csv_field(&r.speed_display),
            csv_field(&r.quant_or_unit),
            csv_field(&r.disk_display),
            r.mem_pct,
            csv_field(&r.ctx_or_input),
            csv_field(&r.date),
            csv_field(&r.fit_badge),
            csv_field(&r.use_case),
            r.installed,
            r.runnable_on_host,
            r.native_on_host_npu
        ));
    }
    out
}

/// One walkthrough step in `npulab guide`.
#[derive(Debug, Clone, Serialize)]
pub struct GuideStep {
    pub title: String,
    pub commands: Vec<String>,
    pub note: String,
}

/// Structured guide output shared by human and JSON modes.
#[derive(Debug, Clone, Serialize)]
pub struct GuideOutput {
    pub title: String,
    pub scope_note: String,
    pub hardware: String,
    pub steps: Vec<GuideStep>,
    pub model_commands: Vec<String>,
    pub model_note: Option<String>,
}

/// Render the guide walkthrough.
pub fn render_guide(g: &GuideOutput) -> String {
    let mut out = String::new();
    out.push_str(&format!("{}\n\n", g.title));
    out.push_str(&format!("Scope (honest): {}\n", g.scope_note));
    out.push_str(&format!("Hardware: {}\n\n", g.hardware));
    for (i, step) in g.steps.iter().enumerate() {
        out.push_str(&format!("{}. {}\n", i + 1, step.title));
        for c in &step.commands {
            out.push_str(&format!("   $ {c}\n"));
        }
        out.push_str(&format!("   {}\n\n", step.note));
    }
    if !g.model_commands.is_empty() {
        out.push_str("This model\n");
        for c in &g.model_commands {
            out.push_str(&format!("   $ {c}\n"));
        }
        if let Some(note) = &g.model_note {
            out.push_str(&format!("   {note}\n"));
        }
        out.push('\n');
    }
    out.push_str("TUI quick keys:  / local search   S search Hugging Face   f fit filter   t theme   w guide\n");
    out
}

/// Render `npulab doctor` human output.
pub fn render_doctor(d: &DoctorOutput) -> String {
    let mut out = String::new();
    out.push_str(&format!("npulab doctor (v{})\n\n", d.version));
    out.push_str(&render_system(&d.hardware, &d.runtimes));
    out.push_str(&format!(
        "\nCatalogs:   LLM {} models · NPU {} models\nBenchmarks: LLM {} records at {}\n            NPU {} records at {}\n",
        d.catalog_models,
        d.npu_catalog_models,
        d.bench_records,
        d.bench_file,
        d.npu_bench_records,
        d.npu_bench_file
    ));
    out
}
