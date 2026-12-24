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

    /// TUI theme (default, dracula, nord, solarized, monokai, gruvbox, tokyonight, catppuccin-latte, catppuccin-frappe, catppuccin-mocha)
    #[arg(long, global = true)]
    pub theme: Option<String>,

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

    /// List top models for a target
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

    /// Search the curated catalog (and optionally live Hugging Face Hub)
    Search {
        /// Query string (model name, task, provider, use case)
        query: String,
        /// Also query the live Hugging Face Hub for more models
        #[arg(long)]
        remote: bool,
        /// Only NPU-native models
        #[arg(long, conflicts_with = "llm")]
        npu: bool,
        /// Only GPU LLM models
        #[arg(long)]
        llm: bool,
        /// Fit visibility: all, laptop, npu, perfect
        #[arg(long, default_value = "all")]
        fit: String,
        /// Save a discovered remote model to your catalog (id or org/repo)
        #[arg(long)]
        save: Option<String>,
        #[arg(short = 'n', long, default_value_t = 20)]
        limit: usize,
    },

    /// Download a model: Hugging Face bundle for NPU models, Ollama pull for LLMs
    Pull {
        /// Model id, Ollama tag, or org/repo Hugging Face repo
        model: String,
        /// Exact repository-relative path to a Core ML artifact
        #[arg(long)]
        artifact: Option<String>,
    },

    /// Walkthrough: how to search, download and run/benchmark models on this machine
    Guide {
        /// Optional model id or org/repo for tailored commands
        model: Option<String>,
    },

    /// Suggest a workload stack and estimate its memory needs
    Stack {
        /// Profile: cyber, coder, voice-agent, creator
        #[arg(long, default_value = "cyber")]
        profile: String,
    },

    /// Run a downloaded model: real Core ML image inference or Ollama LLM chat
    Run {
        /// NPU model id or LLM model id
        model: String,
        /// Input image path for direct NPU Core ML models
        #[arg(long)]
        input: Option<String>,
        /// Prompt for one-shot LLM generation via Ollama (omit for interactive chat)
        #[arg(long)]
        prompt: Option<String>,
        /// Core ML compute unit: CPU_ONLY, CPU_AND_GPU, CPU_AND_NE
        #[arg(long, default_value = "CPU_AND_NE")]
        compute_unit: String,
        /// Smoke-test directly with synthetic input instead of a real input file
        #[arg(long)]
        demo: bool,
        /// Warmup iterations before timing
        #[arg(long, default_value_t = 2)]
        warmup: u32,
    },

    /// Table of models that fit this hardware
    Fit {
        #[arg(short = 'n', long, default_value_t = 500)]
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
        #[arg(long)]
        use_case: Option<Target>,
        /// Use the NPU model catalog instead of the LLM catalog
        #[arg(long)]
        npu: bool,
        /// Filter NPU models by task (e.g. detection, speech_to_text, embedding)
        #[arg(long)]
        task: Option<String>,
        /// Only NPU models declared ANE-supported
        #[arg(long)]
        ane_only: bool,
        /// Unified fit filter: all, laptop, npu, perfect (includes NPU + LLM rows)
        #[arg(long)]
        fit: Option<String>,
        /// Show all models (alias for --fit all)
        #[arg(long)]
        all: bool,
    },

    /// Show one model's fit and score breakdown (exact IDs take priority)
    Info {
        /// Model id, name, or Ollama tag
        model: String,
        #[arg(long, default_value = "general")]
        use_case: Target,
    },

    /// Record a Core ML compute plan and raw latency samples on Apple Silicon
    Verify {
        /// Path to a Core ML model or compiled graph
        model_path: std::path::PathBuf,
        /// Stable, non-sensitive label you assign to this physical Mac
        #[arg(long)]
        machine_id: String,
        /// Save this run to a new JSON file
        #[arg(long)]
        report: std::path::PathBuf,
        #[arg(long, default_value = "CPU_AND_NE")]
        compute_unit: String,
        #[arg(long, default_value_t = 20)]
        iterations: u32,
        #[arg(long, default_value_t = 5)]
        warmups: u32,
    },

    /// Compare matching verification reports using their raw latency samples
    Compare {
        baseline: std::path::PathBuf,
        candidate: std::path::PathBuf,
    },

    /// Benchmark an NPU model via Core ML across compute units
    BenchNpu {
        /// NPU model id from the NPU catalog
        model: String,
        /// Path to a .mlmodel, .mlpackage or .mlmodelc file
        #[arg(long, required_unless_present = "auto_path")]
        model_path: Option<String>,
        /// Resolve the downloaded model path from cache automatically
        #[arg(long)]
        auto_path: bool,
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
