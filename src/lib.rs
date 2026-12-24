//! npulab — local AI hardware lab.
//!
//! Pure Rust: detect hardware, fit open models across quantizations, score them
//! per use case, and pick the best model to run.

pub mod bench;
pub mod catalog;
pub mod cli;
pub mod download;
pub mod fit;
pub mod hardware;
pub mod npu;
pub mod output;
pub mod runtime;
pub mod score;
pub mod search_remote;
pub mod stack;
pub mod store;
pub mod tui;
pub mod unified;
pub mod usecase;
pub mod verify;

/// Crate version reported by the CLI.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
