pub mod coreml;
pub mod llamacpp;
pub mod ollama;

use std::time::Duration;

use serde::{Deserialize, Serialize};

/// Default local Ollama endpoint.
pub const DEFAULT_OLLAMA_URL: &str = "http://127.0.0.1:11434";
/// Default local llama.cpp server endpoint.
pub const DEFAULT_LLAMACPP_URL: &str = "http://127.0.0.1:8080";

/// Parsed benchmark result from a runtime.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RuntimeMeasurement {
    pub tps: f64,
    pub prompt_tps: Option<f64>,
    pub runtime: String,
    pub model: String,
}

/// Status of local inference runtimes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RuntimeStatus {
    pub ollama_version: Option<String>,
    pub ollama_running: bool,
    pub ollama_models: usize,
    pub llamacpp_running: bool,
    pub ollama_url: String,
    pub llamacpp_url: String,
}

/// Probe local runtimes. Never fails: unreachable runtimes are reported as false/None.
pub fn probe_runtimes(ollama_url: &str, llamacpp_url: &str) -> RuntimeStatus {
    let version = ollama::version(ollama_url).ok();
    let ollama_running = version.is_some();
    let ollama_models = if ollama_running {
        ollama::list_models(ollama_url)
            .map(|m| m.len())
            .unwrap_or(0)
    } else {
        0
    };
    let llamacpp_running = llamacpp::health(llamacpp_url).unwrap_or(false);
    RuntimeStatus {
        ollama_version: version,
        ollama_running,
        ollama_models,
        llamacpp_running,
        ollama_url: ollama_url.to_string(),
        llamacpp_url: llamacpp_url.to_string(),
    }
}

/// Short-timeout HTTP GET used by probes.
pub(crate) fn http_get(url: &str, timeout_secs: u64) -> Result<String, String> {
    let response = ureq::get(url)
        .timeout(Duration::from_secs(timeout_secs))
        .call()
        .map_err(|e| format!("GET {url} failed: {e}"))?;
    response
        .into_string()
        .map_err(|e| format!("reading response from {url} failed: {e}"))
}
