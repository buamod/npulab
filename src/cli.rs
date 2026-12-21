use clap::{Parser, Subcommand, ValueEnum};

use crate::usecase::UseCase;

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

    /// Pick the single best model for a use case
    Best {
        /// Use case: chat, coder, cyber, reasoning, general, multimodal, embedding
        use_case: UseCase,
        /// How many ranked models to show (winner + runner-ups)
        #[arg(short = 'n', long, default_value_t = 3)]
        limit: usize,
    },

    /// List top models for a use case (llmfit-compatible)
    Recommend {
        #[arg(long, default_value = "general")]
        use_case: UseCase,
        #[arg(long, value_enum, default_value_t = MinFit::Marginal)]
        min_fit: MinFit,
        /// Only models supporting tool use / function calling
        #[arg(long)]
        tool_use: bool,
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
        #[arg(long, default_value = "general")]
        use_case: UseCase,
    },

    /// Show one model's fit and score breakdown
    Info {
        /// Model id, name, or Ollama tag
        model: String,
        #[arg(long, default_value = "general")]
        use_case: UseCase,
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
