use std::collections::{BTreeMap, BTreeSet};
use std::str::FromStr;

use serde::{Deserialize, Serialize};

/// High-level NPU use cases (the primary NPU-first tabs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NpuUseCase {
    NpuVision,
    NpuSpeech,
    NpuImage,
    NpuEmbed,
}

impl NpuUseCase {
    pub const ALL: [NpuUseCase; 4] = [
        NpuUseCase::NpuVision,
        NpuUseCase::NpuSpeech,
        NpuUseCase::NpuImage,
        NpuUseCase::NpuEmbed,
    ];

    pub fn id(self) -> &'static str {
        match self {
            NpuUseCase::NpuVision => "npu_vision",
            NpuUseCase::NpuSpeech => "npu_speech",
            NpuUseCase::NpuImage => "npu_image",
            NpuUseCase::NpuEmbed => "npu_embed",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            NpuUseCase::NpuVision => "Vision",
            NpuUseCase::NpuSpeech => "Speech/Audio",
            NpuUseCase::NpuImage => "Image/Gen",
            NpuUseCase::NpuEmbed => "Classify/Embed",
        }
    }

    /// Short CLI slug, e.g. `npu-vision`.
    pub fn cli_slug(self) -> &'static str {
        match self {
            NpuUseCase::NpuVision => "npu-vision",
            NpuUseCase::NpuSpeech => "npu-speech",
            NpuUseCase::NpuImage => "npu-image",
            NpuUseCase::NpuEmbed => "npu-embed",
        }
    }
}

impl FromStr for NpuUseCase {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_lowercase().as_str() {
            "npu-vision" | "npu_vision" | "vision" => Ok(NpuUseCase::NpuVision),
            "npu-speech" | "npu_speech" | "speech" | "audio" | "npu-audio" => {
                Ok(NpuUseCase::NpuSpeech)
            }
            "npu-image" | "npu_image" | "image" | "image-gen" => Ok(NpuUseCase::NpuImage),
            "npu-embed" | "npu_embed" | "embed" | "classify" | "npu-classify" => {
                Ok(NpuUseCase::NpuEmbed)
            }
            other => Err(format!("unknown NPU use case: {other}")),
        }
    }
}

impl std::fmt::Display for NpuUseCase {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.cli_slug())
    }
}

/// Model task supported by the NPU catalog.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Task {
    Classification,
    Detection,
    Segmentation,
    Depth,
    Ocr,
    SpeechToText,
    Tts,
    ImageGen,
    Upscaling,
    Embedding,
    TextGeneration,
}

impl Task {
    pub fn id(self) -> &'static str {
        match self {
            Task::Classification => "classification",
            Task::Detection => "detection",
            Task::Segmentation => "segmentation",
            Task::Depth => "depth",
            Task::Ocr => "ocr",
            Task::SpeechToText => "speech_to_text",
            Task::Tts => "tts",
            Task::ImageGen => "image_gen",
            Task::Upscaling => "upscaling",
            Task::Embedding => "embedding",
            Task::TextGeneration => "text_generation",
        }
    }
}

/// Runtime framework for NPU models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Framework {
    #[serde(rename = "coreml")]
    Coreml,
    #[serde(rename = "openvino")]
    OpenVino,
    #[serde(rename = "qnn")]
    Qnn,
    #[serde(rename = "ryzen_ai")]
    RyzenAi,
}

impl Framework {
    pub fn label(self) -> &'static str {
        match self {
            Framework::Coreml => "coreml",
            Framework::OpenVino => "openvino",
            Framework::Qnn => "qnn",
            Framework::RyzenAi => "ryzen_ai",
        }
    }
}

/// Input modality accepted by a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputType {
    Image,
    Audio,
    Text,
    Tensor,
}

/// Whether the model is known to run on the Apple Neural Engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AneSupport {
    Yes,
    No,
    Unknown,
}

impl AneSupport {
    pub fn label(self) -> &'static str {
        match self {
            AneSupport::Yes => "yes",
            AneSupport::No => "no",
            AneSupport::Unknown => "unknown",
        }
    }
}

/// Core ML compute units (also used for benchmark paths).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ComputeUnit {
    CpuOnly,
    CpuAndGpu,
    CpuAndNe,
}

impl ComputeUnit {
    pub const ALL: [ComputeUnit; 3] = [
        ComputeUnit::CpuOnly,
        ComputeUnit::CpuAndGpu,
        ComputeUnit::CpuAndNe,
    ];

    pub fn label(self) -> &'static str {
        match self {
            ComputeUnit::CpuOnly => "CPU_ONLY",
            ComputeUnit::CpuAndGpu => "CPU_AND_GPU",
            ComputeUnit::CpuAndNe => "CPU_AND_NE",
        }
    }

    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_uppercase().as_str() {
            "CPU_ONLY" | "CPU" => Ok(ComputeUnit::CpuOnly),
            "CPU_AND_GPU" | "GPU" => Ok(ComputeUnit::CpuAndGpu),
            "CPU_AND_NE" | "NE" | "ANE" => Ok(ComputeUnit::CpuAndNe),
            other => Err(format!(
                "unknown compute unit {other:?} (expected CPU_ONLY, CPU_AND_GPU or CPU_AND_NE)"
            )),
        }
    }
}

impl std::fmt::Display for ComputeUnit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.label())
    }
}

/// How a catalog model can be executed in practice (honest classification).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunKind {
    /// Single Core ML bundle with image-only input; `npulab run --input image` works.
    Direct,
    /// Multi-component pipeline or text/tokenizer model; requires its official runtime.
    Pipeline,
    /// Non-Apple vendor NPU runtime (OpenVINO / QNN / Ryzen AI).
    ThirdParty,
}

impl RunKind {
    pub fn label(self) -> &'static str {
        match self {
            RunKind::Direct => "direct (image Core ML)",
            RunKind::Pipeline => "pipeline / tokenizer runtime",
            RunKind::ThirdParty => "third-party NPU runtime",
        }
    }
}

/// Classify how an NPU model can actually be run.
pub fn run_kind(model: &NpuModel) -> RunKind {
    use Framework as F;
    use Task as T;
    match model.framework {
        F::OpenVino | F::Qnn | F::RyzenAi => RunKind::ThirdParty,
        F::Coreml => {
            let image_only = !model.input_types.is_empty()
                && model.input_types.iter().all(|i| *i == InputType::Image);
            let direct_task = matches!(
                model.task,
                T::Classification | T::Detection | T::Segmentation | T::Depth | T::Upscaling
            );
            if image_only && direct_task {
                RunKind::Direct
            } else {
                RunKind::Pipeline
            }
        }
    }
}

/// One NPU-native model entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NpuModel {
    pub id: String,
    pub name: String,
    pub family: String,
    pub task: Task,
    pub npu_use_case: NpuUseCase,
    pub framework: Framework,
    pub input_types: Vec<InputType>,
    pub size_mb: f64,
    pub memory_mb: f64,
    pub ane_supported: AneSupport,
    pub recommended_compute_unit: ComputeUnit,
    pub ref_latency_ms_38tops: f64,
    pub quality_score: f64,
    pub use_case_scores: BTreeMap<NpuUseCase, f64>,
    pub example_command: String,
    #[serde(default)]
    pub hf_repo: String,
    /// Repository-relative Core ML artifact to pull when the repository contains variants.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hf_artifact: Option<String>,
    #[serde(default)]
    pub release_date: String,
}

impl NpuModel {
    pub fn score_for(&self, uc: NpuUseCase) -> f64 {
        self.use_case_scores.get(&uc).copied().unwrap_or(0.0)
    }

    pub fn ane_yes(&self) -> bool {
        self.ane_supported == AneSupport::Yes
    }
}

/// Embedded NPU model catalog.
#[derive(Debug, Clone)]
pub struct NpuCatalog {
    models: Vec<NpuModel>,
}

impl NpuCatalog {
    /// Empty catalog fallback (used only if embedded data failed to load).
    pub fn empty() -> Self {
        Self { models: Vec::new() }
    }

    pub fn embedded() -> Result<Self, String> {
        Self::from_json(include_str!("../../data/npu_models.json"))
    }

    pub fn from_json(raw: &str) -> Result<Self, String> {
        let models: Vec<NpuModel> =
            serde_json::from_str(raw).map_err(|e| format!("invalid npu_models.json: {e}"))?;
        let mut seen = BTreeSet::new();
        let mut per_uc: BTreeMap<NpuUseCase, usize> = BTreeMap::new();

        for m in &models {
            if m.id.trim().is_empty() {
                return Err("NPU model with empty id".to_string());
            }
            if !seen.insert(m.id.clone()) {
                return Err(format!("duplicate NPU model id: {}", m.id));
            }
            if m.name.trim().is_empty() || m.family.trim().is_empty() {
                return Err(format!("NPU model {} missing name/family", m.id));
            }
            if m.size_mb <= 0.0 || m.memory_mb < m.size_mb {
                return Err(format!("invalid size/memory for {}", m.id));
            }
            if m.ref_latency_ms_38tops <= 0.0 {
                return Err(format!(
                    "ref_latency_ms_38tops must be positive for {}",
                    m.id
                ));
            }
            if !(0.0..=100.0).contains(&m.quality_score) {
                return Err(format!("quality_score out of range for {}", m.id));
            }
            if m.input_types.is_empty() {
                return Err(format!("input_types must not be empty for {}", m.id));
            }
            if m.example_command.trim().is_empty() {
                return Err(format!("example_command missing for {}", m.id));
            }
            for uc in NpuUseCase::ALL {
                match m.use_case_scores.get(&uc) {
                    None => {
                        return Err(format!(
                            "NPU model {} missing use_case_scores.{}",
                            m.id,
                            uc.id()
                        ));
                    }
                    Some(score) if !(0.0..=100.0).contains(score) => {
                        return Err(format!(
                            "NPU model {} score for {} out of 0..=100",
                            m.id,
                            uc.id()
                        ));
                    }
                    _ => {}
                }
            }
            *per_uc.entry(m.npu_use_case).or_insert(0) += 1;
        }

        if models.len() < 20 {
            return Err(format!(
                "NPU catalog needs at least 20 models, found {}",
                models.len()
            ));
        }
        for uc in NpuUseCase::ALL {
            let count = per_uc.get(&uc).copied().unwrap_or(0);
            if count < 3 {
                return Err(format!(
                    "NPU use case {} needs at least 3 candidates, found {count}",
                    uc.id()
                ));
            }
        }

        Ok(Self { models })
    }

    pub fn models(&self) -> &[NpuModel] {
        &self.models
    }

    pub fn len(&self) -> usize {
        self.models.len()
    }

    pub fn is_empty(&self) -> bool {
        self.models.is_empty()
    }

    pub fn get(&self, id: &str) -> Option<&NpuModel> {
        self.models.iter().find(|m| m.id == id)
    }

    pub fn find(&self, query: &str) -> Option<&NpuModel> {
        let q = query.trim().to_lowercase();
        if q.is_empty() {
            return None;
        }
        self.models
            .iter()
            .find(|m| m.id.to_lowercase() == q)
            .or_else(|| {
                self.models.iter().find(|m| {
                    m.id.to_lowercase().contains(&q)
                        || m.name.to_lowercase().contains(&q)
                        || m.family.to_lowercase().contains(&q)
                })
            })
    }

    pub fn eligible_for(&self, uc: NpuUseCase) -> Vec<&NpuModel> {
        self.models
            .iter()
            .filter(|m| m.score_for(uc) > 0.0)
            .collect()
    }
}
