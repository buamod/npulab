use serde::{Deserialize, Serialize};

use crate::catalog::Catalog;
use crate::hardware::SystemProfile;
use crate::npu::score::{
    ExecutionPath, NoNpuBench, NpuBenchLookup, rank_npu_models, score_npu_model,
};
use crate::npu::{NpuCatalog, NpuUseCase, RunKind};
use crate::score::{BenchLookup, NoBench, rank_models};
use crate::usecase::{UseCase, UseCases};

/// Workload profiles for the simultaneous CPU + GPU + NPU stack planner.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StackProfile {
    Cyber,
    Coder,
    VoiceAgent,
    Creator,
}

impl StackProfile {
    pub const ALL: [StackProfile; 4] = [
        StackProfile::Cyber,
        StackProfile::Coder,
        StackProfile::VoiceAgent,
        StackProfile::Creator,
    ];

    pub fn id(self) -> &'static str {
        match self {
            StackProfile::Cyber => "cyber",
            StackProfile::Coder => "coder",
            StackProfile::VoiceAgent => "voice-agent",
            StackProfile::Creator => "creator",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            StackProfile::Cyber => "Cyber",
            StackProfile::Coder => "Coder",
            StackProfile::VoiceAgent => "Voice Agent",
            StackProfile::Creator => "Creator",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            StackProfile::Cyber => "Local SOC triage: language model, speech, OCR and embeddings.",
            StackProfile::Coder => {
                "Local coding assistant: coder model, codebase embeddings and voice notes."
            }
            StackProfile::VoiceAgent => {
                "Local voice assistant: speech-to-text, TTS, memory embeddings and chat."
            }
            StackProfile::Creator => {
                "Local media lab: upscaling, depth/vision, transcription and a general language model."
            }
        }
    }

    pub fn primary_use_case(self) -> UseCase {
        match self {
            StackProfile::Cyber => UseCase::Cyber,
            StackProfile::Coder => UseCase::Coder,
            StackProfile::VoiceAgent => UseCase::Chat,
            StackProfile::Creator => UseCase::General,
        }
    }

    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_lowercase().replace('_', "-").as_str() {
            "cyber" | "security" | "soc" => Ok(StackProfile::Cyber),
            "coder" | "coding" | "code" => Ok(StackProfile::Coder),
            "voice-agent" | "voice" | "voiceagent" | "audio" => Ok(StackProfile::VoiceAgent),
            "creator" | "media" | "creative" => Ok(StackProfile::Creator),
            other => Err(format!(
                "unknown stack profile {other:?} (expected cyber, coder, voice-agent or creator)"
            )),
        }
    }
}

impl std::fmt::Display for StackProfile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.id())
    }
}

/// Which processor actually executes a stack slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SlotProcessor {
    Npu,
    Gpu,
    Cpu,
    Fallback,
}

impl SlotProcessor {
    pub fn label(self) -> &'static str {
        match self {
            SlotProcessor::Npu => "NPU",
            SlotProcessor::Gpu => "GPU",
            SlotProcessor::Cpu => "CPU",
            SlotProcessor::Fallback => "fallback",
        }
    }
}

/// One model assignment in the simultaneous stack.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StackSlot {
    pub role: String,
    pub processor: String,
    pub processor_kind: SlotProcessor,
    pub model_id: String,
    pub model_name: String,
    pub framework: String,
    pub fit_badge: String,
    pub memory_mb: f64,
    pub command: String,
    pub note: String,
}

/// Complete stack plan for a profile on the detected hardware.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StackPlan {
    pub profile: StackProfile,
    pub profile_label: String,
    pub description: String,
    pub hardware_chip: String,
    pub npu_summary: String,
    pub gpu_summary: String,
    pub gpu_pool_gb: f64,
    pub slots: Vec<StackSlot>,
    pub total_npu_mb: f64,
    pub total_gpu_gb: f64,
    pub total_combined_gb: f64,
    pub memory_ok: bool,
    pub note: String,
}

struct RoleSpec {
    role: &'static str,
    use_case: NpuUseCase,
    preferred_id: &'static str,
}

fn roles_for(profile: StackProfile) -> Vec<RoleSpec> {
    match profile {
        StackProfile::Cyber => vec![
            RoleSpec {
                role: "Speech-to-Text",
                use_case: NpuUseCase::NpuSpeech,
                preferred_id: "whisper-small-coreml",
            },
            RoleSpec {
                role: "Embeddings / RAG",
                use_case: NpuUseCase::NpuEmbed,
                preferred_id: "bge-small-en-v1.5-coreml",
            },
            RoleSpec {
                role: "OCR / Log Vision",
                use_case: NpuUseCase::NpuVision,
                preferred_id: "trocr-small-coreml",
            },
        ],
        StackProfile::Coder => vec![
            RoleSpec {
                role: "Codebase Embeddings",
                use_case: NpuUseCase::NpuEmbed,
                preferred_id: "bge-small-en-v1.5-coreml",
            },
            RoleSpec {
                role: "Voice Notes STT",
                use_case: NpuUseCase::NpuSpeech,
                preferred_id: "whisper-small-coreml",
            },
            RoleSpec {
                role: "Screenshot Vision",
                use_case: NpuUseCase::NpuVision,
                preferred_id: "yolo11n-coreml",
            },
        ],
        StackProfile::VoiceAgent => vec![
            RoleSpec {
                role: "Speech-to-Text",
                use_case: NpuUseCase::NpuSpeech,
                preferred_id: "whisper-small-coreml",
            },
            RoleSpec {
                role: "Text-to-Speech",
                use_case: NpuUseCase::NpuSpeech,
                preferred_id: "kokoro-82m-tts-coreml",
            },
            RoleSpec {
                role: "Embeddings / Memory",
                use_case: NpuUseCase::NpuEmbed,
                preferred_id: "bge-small-en-v1.5-coreml",
            },
        ],
        StackProfile::Creator => vec![
            RoleSpec {
                role: "Image Upscaling",
                use_case: NpuUseCase::NpuImage,
                preferred_id: "realesrgan-x4-coreml",
            },
            RoleSpec {
                role: "Vision / Depth",
                use_case: NpuUseCase::NpuVision,
                preferred_id: "depthanything-v2-small-coreml",
            },
            RoleSpec {
                role: "Speech-to-Text",
                use_case: NpuUseCase::NpuSpeech,
                preferred_id: "whisper-small-coreml",
            },
        ],
    }
}

fn npu_command(model_id: &str, kind: RunKind) -> String {
    match kind {
        RunKind::Direct => format!("npulab run {model_id} --input ./your-image.jpg"),
        RunKind::Pipeline => format!(
            "npulab bench-npu {model_id} --auto-path   # pipeline model: use official runtime for inference"
        ),
        RunKind::ThirdParty => format!("npulab info {model_id}"),
    }
}

fn build_npu_slot(
    spec: &RoleSpec,
    catalog: &NpuCatalog,
    profile: &SystemProfile,
    bench: &dyn NpuBenchLookup,
) -> Option<StackSlot> {
    let fp = profile.fingerprint();
    let mut ranked = catalog
        .get(spec.preferred_id)
        .map(|m| score_npu_model(m, profile, spec.use_case, bench, &fp));
    if !ranked
        .as_ref()
        .map(|r| r.verdict.is_runnable())
        .unwrap_or(false)
    {
        ranked = rank_npu_models(catalog, profile, spec.use_case, bench, false)
            .into_iter()
            .find(|r| r.verdict.is_runnable());
    }
    let ranked = ranked?;
    let (processor_kind, processor) = match ranked.execution_path {
        ExecutionPath::Npu => {
            let tops = profile
                .npu
                .tops
                .map(|t| format!(" · {t:.0} TOPS"))
                .unwrap_or_default();
            (
                SlotProcessor::Npu,
                format!("NPU ({}{tops})", profile.npu.name),
            )
        }
        ExecutionPath::GpuFallback => (
            SlotProcessor::Fallback,
            format!("GPU fallback ({})", profile.backend.label()),
        ),
        ExecutionPath::CpuOnly => (SlotProcessor::Cpu, "CPU".to_string()),
        ExecutionPath::WrongRuntime | ExecutionPath::Unsupported => return None,
    };
    let kind = ranked.run_kind;
    let has_source = !ranked.hf_repo.is_empty();
    let command = if has_source {
        npu_command(&ranked.model_id, kind)
    } else {
        format!("npulab info {}", ranked.model_id)
    };
    let note = match kind {
        _ if !has_source => "No catalog download source is configured for this candidate.".to_string(),
        RunKind::Direct => "Core ML image inference with CPU_AND_NE allowed; placement is unverified.".to_string(),
        RunKind::Pipeline => {
            "Core ML pipeline/tokenizer model — benchmark latency with bench-npu; use its official runtime for inference".to_string()
        }
        RunKind::ThirdParty => "Vendor NPU runtime only".to_string(),
    };
    Some(StackSlot {
        role: spec.role.to_string(),
        processor,
        processor_kind,
        model_id: ranked.model_id,
        model_name: ranked.name,
        framework: ranked.framework.label().to_string(),
        fit_badge: ranked.verdict.label().to_string(),
        memory_mb: ranked.memory_mb,
        command,
        note,
    })
}

fn build_gpu_slot(
    profile: &SystemProfile,
    stack_profile: StackProfile,
    llm_catalog: &Catalog,
    profiles: &UseCases,
    bench: &dyn BenchLookup,
    max_context: Option<u64>,
) -> Option<StackSlot> {
    let uc = stack_profile.primary_use_case();
    let ranked = rank_models(llm_catalog, profile, profiles, uc, bench, max_context)
        .into_iter()
        .find(|r| r.fit.verdict.is_runnable())?;
    let command = format!("npulab run {} --prompt \"...\"", ranked.model_id);
    Some(StackSlot {
        role: format!("LLM / {} (primary reasoning)", stack_profile.label()),
        processor: format!("GPU ({})", profile.backend.label()),
        processor_kind: SlotProcessor::Gpu,
        model_id: ranked.model_id,
        model_name: ranked.name,
        framework: "gguf".to_string(),
        fit_badge: ranked.fit.verdict.label().to_string(),
        memory_mb: ranked.fit.required_gb * 1024.0,
        command,
        note: "Runs on the GPU via Ollama/llama.cpp — NOT the Neural Engine".to_string(),
    })
}

/// Build a simultaneous CPU + GPU + NPU stack plan for a profile.
#[allow(clippy::too_many_arguments)]
pub fn build_stack(
    profile: &SystemProfile,
    stack_profile: StackProfile,
    npu_catalog: &NpuCatalog,
    llm_catalog: &Catalog,
    profiles: &UseCases,
    llm_bench: &dyn BenchLookup,
    npu_bench: &dyn NpuBenchLookup,
    max_context: Option<u64>,
) -> StackPlan {
    let mut slots: Vec<StackSlot> = Vec::new();
    for spec in roles_for(stack_profile) {
        if let Some(slot) = build_npu_slot(&spec, npu_catalog, profile, npu_bench) {
            slots.push(slot);
        }
    }
    if let Some(gpu) = build_gpu_slot(
        profile,
        stack_profile,
        llm_catalog,
        profiles,
        llm_bench,
        max_context,
    ) {
        slots.push(gpu);
    }

    let total_npu_mb: f64 = slots
        .iter()
        .filter(|s| s.processor_kind != SlotProcessor::Gpu)
        .map(|s| s.memory_mb)
        .sum();
    let total_gpu_gb: f64 = slots
        .iter()
        .filter(|s| s.processor_kind == SlotProcessor::Gpu)
        .map(|s| s.memory_mb / 1024.0)
        .sum();
    let total_combined_gb = (total_npu_mb / 1024.0) + total_gpu_gb;
    let safe_pool_gb = profile.vram_pool_gb.max(0.0);
    let memory_ok = total_combined_gb <= safe_pool_gb * 0.98;

    let npu_summary = if profile.npu.present {
        format!(
            "{} — {}{}",
            profile.npu.vendor.label(),
            profile.npu.name,
            profile
                .npu
                .tops
                .map(|t| format!(" ({t:.0} TOPS)"))
                .unwrap_or_default()
        )
    } else {
        "none detected (NPU slots will fall back honestly)".to_string()
    };
    let gpu_summary = format!(
        "{} · {} · {:.1} GB pool · {:.0} GB/s",
        profile.gpu_name,
        profile.backend.label(),
        profile.vram_pool_gb,
        profile.memory_bandwidth_gbps
    );
    let note = if memory_ok {
        format!(
            "Estimate only, not measured: combined memory {:.1} GB <= {:.1} GB safe pool. Placement and swapping are not verified.",
            total_combined_gb, safe_pool_gb
        )
    } else {
        format!(
            "Combined memory {:.1} GB exceeds the {:.1} GB safe pool — reduce LLM context or pick a smaller LLM.",
            total_combined_gb, safe_pool_gb
        )
    };

    StackPlan {
        profile: stack_profile,
        profile_label: stack_profile.label().to_string(),
        description: stack_profile.description().to_string(),
        hardware_chip: format!("{} ({})", profile.chip_name, profile.arch),
        npu_summary,
        gpu_summary,
        gpu_pool_gb: safe_pool_gb,
        slots,
        total_npu_mb,
        total_gpu_gb,
        total_combined_gb,
        memory_ok,
        note,
    }
}

/// Convenience: build a stack using empty benchmark caches (used by tests/TUI defaults).
pub fn build_stack_no_bench(
    profile: &SystemProfile,
    stack_profile: StackProfile,
    npu_catalog: &NpuCatalog,
    llm_catalog: &Catalog,
    profiles: &UseCases,
) -> StackPlan {
    build_stack(
        profile,
        stack_profile,
        npu_catalog,
        llm_catalog,
        profiles,
        &NoBench,
        &NoNpuBench,
        None,
    )
}
