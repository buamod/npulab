use std::str::FromStr;

use clap::{Parser, Subcommand, ValueEnum};

use crate::npu::NpuUseCase;
use crate::usecase::UseCase;

/// A `best` / `recommend` / `info` target: either an NPU target or an LLM use case.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Target {
    Npu(NpuUseCase),
    NpuOverall,
    Llm(UseCase),
}

impl FromStr for Target {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if let Ok(uc) = NpuUseCase::from_str(s) {
            return Ok(Target::Npu(uc));
        }
        if s.trim().to_lowercase() == "npu" {
            return Ok(Target::NpuOverall);
        }
        if let Ok(uc) = UseCase::from_str(s) {
            return Ok(Target::Llm(uc));
        }
        Err(format!(
            "unknown target {s:?} (expected npu, npu-vision, npu-speech, npu-image, npu-embed, or one of: chat, coder, cyber, reasoning, general, multimodal, embedding)"
        ))
    }
}

impl std::fmt::Display for Target {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Target::Npu(uc) => f.write_str(uc.cli_slug()),
            Target::NpuOverall => f.write_str("npu"),
            Target::Llm(uc) => f.write_str(uc.id()),
        }
    }
}

/// Minimum fit level accepted by `recommend`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum MinFit {
    Perfect,
    Good,
    Marginal,
}

/// Sort order for `fit`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum SortBy {
    Score,
    Tps,
    Mem,
}

#[derive(Parser, Debug)]
#[command(
    name = "npulab",
    version,
    about = "Local AI hardware lab: fit open models and pick the best one per use case"
)]
pub struct Cli {
    /// Override usable model memory pool in GB
    #[arg(long, global = true)]
    pub memory: Option<f64>,

    /// Override total system RAM in GB
    #[arg(long, global = true)]
    pub ram: Option<f64>,

    /// Override CPU core count
    #[arg(long, global = true)]
    pub cpu_cores: Option<u32>,

    /// Override memory bandwidth in GB/s
    #[arg(long, global = true)]
    pub bandwidth: Option<f64>,

    /// Cap the context window used for fitting
    #[arg(long, global = true)]
    pub max_context: Option<u64>,

    /// Ollama endpoint
    #[arg(long, global = true, default_value = crate::runtime::DEFAULT_OLLAMA_URL)]
    pub ollama_url: String,

    /// llama.cpp server endpoint
    #[arg(long, global = true, default_value = crate::runtime::DEFAULT_LLAMACPP_URL)]
    pub llamacpp_url: String,

    /// Emit machine-readable JSON
    #[arg(long, global = true)]
    pub json: bool,

    #[command(subcommand)]
    pub command: Option<Commands>,
}

#[derive(Subcommand, Debug)]
pub enum Commands {
    /// Show detected hardware and runtime status
    System,

    /// Pick the single best model for a target (NPU task or LLM use case)
    Best {
        /// Target: npu, npu-vision, npu-speech, npu-image, npu-embed, chat, coder, cyber, reasoning, general, multimodal, embedding
        target: Target,
        /// How many ranked models to show (winner + runner-ups)
        #[arg(short = 'n', long, default_value_t = 3)]
        limit: usize,
    },

    /// List top models for a target (llmfit-compatible)
    Recommend {
        #[arg(long, default_value = "general")]
        use_case: Target,
        #[arg(long, value_enum, default_value_t = MinFit::Marginal)]
        min_fit: MinFit,
        /// Only models supporting tool use / function calling (LLM targets)
        #[arg(long)]
        tool_use: bool,
        /// Only models declared ANE-supported (NPU targets)
        #[arg(long)]
        ane_only: bool,
        #[arg(long, default_value_t = 5)]
        limit: usize,
    },

    /// Table of models that fit this hardware
    Fit {
        #[arg(short = 'n', long, default_value_t = 20)]
        limit: usize,
        /// Only Perfect fits
        #[arg(long)]
        perfect: bool,
        #[arg(long, value_enum, default_value_t = SortBy::Score)]
        sort: SortBy,
        /// Emit CSV instead of a table
        #[arg(long)]
        csv: bool,
        /// Target use case (LLM or NPU)
        #[arg(long, default_value = "general")]
        use_case: Target,
        /// Use the NPU model catalog instead of the LLM catalog
        #[arg(long)]
        npu: bool,
        /// Filter NPU models by task (e.g. detection, speech_to_text, embedding)
        #[arg(long)]
        task: Option<String>,
        /// Only NPU models declared ANE-supported
        #[arg(long)]
        ane_only: bool,
    },

    /// Show one model's fit and score breakdown (NPU catalog searched first)
    Info {
        /// Model id, name, or Ollama tag
        model: String,
        #[arg(long, default_value = "general")]
        use_case: Target,
    },

    /// Benchmark an NPU model via Core ML across compute units
    BenchNpu {
        /// NPU model id from the NPU catalog
        model: String,
        /// Path to a .mlmodel, .mlpackage or .mlmodelc file
        #[arg(long)]
        model_path: String,
        /// Comma-separated compute units
        #[arg(long, default_value = "CPU_ONLY,CPU_AND_GPU,CPU_AND_NE")]
        units: String,
        #[arg(long, default_value_t = 20)]
        iterations: u32,
        #[arg(long, default_value_t = 5)]
        warmup: u32,
    },

    /// Measure real tok/s against Ollama or llama.cpp and save it
    Bench {
        /// Model id, name, or Ollama tag
        model: String,
        /// Override runtime endpoint
        #[arg(long)]
        endpoint: Option<String>,
        /// Custom benchmark prompt
        #[arg(long)]
        prompt: Option<String>,
        /// Runtime: ollama or llama.cpp
        #[arg(long, default_value = "ollama")]
        runtime: String,
        #[arg(long, default_value = "general")]
        use_case: UseCase,
    },

    /// Diagnostic hardware/runtime dump for bug reports
    Doctor,
}
