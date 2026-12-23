use std::io::{BufRead, BufReader};
use std::time::Duration;

use serde::Deserialize;

use super::RuntimeMeasurement;

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct OllamaModel {
    pub name: String,
}

#[derive(Debug, Deserialize)]
struct TagsResponse {
    #[serde(default)]
    models: Vec<OllamaModel>,
}

#[derive(Debug, Deserialize)]
struct GenerateChunk {
    #[serde(default)]
    done: bool,
    #[serde(default)]
    eval_count: Option<u64>,
    #[serde(default)]
    eval_duration: Option<u64>,
    #[serde(default)]
    prompt_eval_count: Option<u64>,
    #[serde(default)]
    prompt_eval_duration: Option<u64>,
}

/// GET /api/version → version string.
pub fn version(base_url: &str) -> Result<String, String> {
    let url = format!("{}/api/version", base_url.trim_end_matches('/'));
    let body = super::http_get(&url, 3)?;
    let value: serde_json::Value =
        serde_json::from_str(&body).map_err(|e| format!("invalid Ollama version JSON: {e}"))?;
    value
        .get("version")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .ok_or_else(|| "Ollama version response missing 'version'".to_string())
}

/// GET /api/tags → installed models.
pub fn list_models(base_url: &str) -> Result<Vec<OllamaModel>, String> {
    let url = format!("{}/api/tags", base_url.trim_end_matches('/'));
    let body = super::http_get(&url, 3)?;
    let tags: TagsResponse =
        serde_json::from_str(&body).map_err(|e| format!("invalid Ollama tags JSON: {e}"))?;
    Ok(tags.models)
}

/// Convert proc-ai style count/nanoseconds pair into tokens/sec.
pub fn tps_from_count(count: u64, duration_ns: u64) -> Result<f64, String> {
    if count == 0 {
        return Err("runtime reported zero evaluated tokens".to_string());
    }
    if duration_ns == 0 {
        return Err("runtime reported zero eval duration".to_string());
    }
    Ok(count as f64 / (duration_ns as f64 / 1e9))
}

/// Parse Ollama streaming NDJSON bodies into a measurement (final `done` chunk wins).
pub fn parse_generate_stream(body: &str, model: &str) -> Result<RuntimeMeasurement, String> {
    let mut final_chunk: Option<GenerateChunk> = None;
    for line in body.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let chunk: GenerateChunk = serde_json::from_str(line)
            .map_err(|e| format!("invalid Ollama NDJSON line {line:?}: {e}"))?;
        if chunk.done {
            final_chunk = Some(chunk);
        }
    }
    let chunk =
        final_chunk.ok_or_else(|| "Ollama stream ended without a done chunk".to_string())?;
    let count = chunk
        .eval_count
        .ok_or_else(|| "Ollama done chunk missing eval_count".to_string())?;
    let duration = chunk
        .eval_duration
        .ok_or_else(|| "Ollama done chunk missing eval_duration".to_string())?;
    let tps = tps_from_count(count, duration)?;
    let prompt_tps = match (chunk.prompt_eval_count, chunk.prompt_eval_duration) {
        (Some(c), Some(d)) if c > 0 && d > 0 => Some(c as f64 / (d as f64 / 1e9)),
        _ => None,
    };
    Ok(RuntimeMeasurement {
        tps,
        prompt_tps,
        runtime: "ollama".to_string(),
        model: model.to_string(),
    })
}

/// POST /api/generate with stream=false and return the generated response text.
pub fn generate_text(
    base_url: &str,
    model: &str,
    prompt: &str,
    timeout_secs: u64,
) -> Result<String, String> {
    let url = format!("{}/api/generate", base_url.trim_end_matches('/'));
    let payload = serde_json::json!({
        "model": model,
        "prompt": prompt,
        "stream": false,
        "options": { "temperature": 0.7 }
    });
    let response = ureq::post(&url)
        .timeout(Duration::from_secs(timeout_secs))
        .set("Content-Type", "application/json")
        .send_string(&payload.to_string())
        .map_err(|e| format!("POST {url} failed: {e}"))?;
    let body = response
        .into_string()
        .map_err(|e| format!("reading Ollama response failed: {e}"))?;
    let value: serde_json::Value =
        serde_json::from_str(&body).map_err(|e| format!("invalid Ollama generate JSON: {e}"))?;
    if let Some(err) = value.get("error").and_then(|v| v.as_str()) {
        return Err(format!("Ollama generation failed for {model}: {err}"));
    }
    value
        .get("response")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .ok_or_else(|| "Ollama generate response missing 'response'".to_string())
}

/// Quantization of the installed model, as reported by `/api/show`.
pub fn quantization(base_url: &str, model: &str) -> Result<String, String> {
    let url = format!("{}/api/show", base_url.trim_end_matches('/'));
    let body = ureq::post(&url)
        .timeout(Duration::from_secs(10))
        .set("Content-Type", "application/json")
        .send_string(&serde_json::json!({ "model": model }).to_string())
        .map_err(|e| format!("POST {url} failed: {e}"))?
        .into_string()
        .map_err(|e| format!("reading response from {url} failed: {e}"))?;
    serde_json::from_str::<serde_json::Value>(&body)
        .ok()
        .and_then(|v| {
            v["details"]["quantization_level"]
                .as_str()
                .map(|q| q.to_uppercase())
        })
        .filter(|q| !q.is_empty())
        .ok_or_else(|| format!("Ollama did not report a quantization for {model}"))
}

/// POST /api/generate with stream=true and parse the streaming NDJSON result.
pub fn generate(
    base_url: &str,
    model: &str,
    prompt: &str,
    context: Option<u64>,
    timeout_secs: u64,
) -> Result<RuntimeMeasurement, String> {
    let url = format!("{}/api/generate", base_url.trim_end_matches('/'));
    let mut payload = serde_json::json!({
        "model": model,
        "prompt": prompt,
        "stream": true,
        "options": { "num_predict": 128, "temperature": 0 }
    });
    if let Some(context) = context {
        payload["options"]["num_ctx"] = context.into();
    }
    let response = ureq::post(&url)
        .timeout(Duration::from_secs(timeout_secs))
        .set("Content-Type", "application/json")
        .send_string(&payload.to_string())
        .map_err(|e| format!("POST {url} failed: {e}"))?;
    let mut body = String::new();
    let reader = response.into_reader();
    for line in BufReader::new(reader).lines() {
        let line = line.map_err(|e| format!("reading Ollama stream failed: {e}"))?;
        if line.trim().is_empty() {
            continue;
        }
        body.push_str(&line);
        body.push('\n');
        // Stop early once the done chunk arrives.
        if line.contains("\"done\":true") || line.contains("\"done\": true") {
            break;
        }
    }
    parse_generate_stream(&body, model)
}
