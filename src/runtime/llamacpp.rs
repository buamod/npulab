use std::time::Duration;

use super::RuntimeMeasurement;

/// GET /health → true when the server responds 200 with an ok status.
pub fn health(base_url: &str) -> Result<bool, String> {
    let url = format!("{}/health", base_url.trim_end_matches('/'));
    let body = super::http_get(&url, 3)?;
    let value: serde_json::Value = serde_json::from_str(&body)
        .map_err(|e| format!("invalid llama-server health JSON: {e}"))?;
    Ok(value
        .get("status")
        .and_then(|v| v.as_str())
        .map(|s| s.eq_ignore_ascii_case("ok"))
        .unwrap_or(false))
}

/// What llama-server currently has loaded.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadedModel {
    pub file_name: String,
    pub context: u64,
}

/// Parse llama-server `/props`.
pub fn parse_props(body: &str) -> Result<LoadedModel, String> {
    let value: serde_json::Value =
        serde_json::from_str(body).map_err(|e| format!("invalid llama-server JSON: {e}"))?;
    let path = value["model_path"]
        .as_str()
        .ok_or_else(|| "llama-server /props missing 'model_path'".to_string())?;
    let context = value["default_generation_settings"]["n_ctx"]
        .as_u64()
        .ok_or_else(|| "llama-server /props missing 'n_ctx'".to_string())?;
    Ok(LoadedModel {
        file_name: path.rsplit(['/', '\\']).next().unwrap_or(path).to_string(),
        context,
    })
}

/// GET /props from a local llama-server.
pub fn loaded_model(base_url: &str) -> Result<LoadedModel, String> {
    let url = format!("{}/props", base_url.trim_end_matches('/'));
    parse_props(&super::http_get(&url, 5)?)
}

/// Parse llama-server `/completion` timings JSON into tokens/sec.
pub fn parse_completion_timings(body: &str) -> Result<RuntimeMeasurement, String> {
    let value: serde_json::Value =
        serde_json::from_str(body).map_err(|e| format!("invalid llama-server JSON: {e}"))?;
    let timings = value
        .get("timings")
        .ok_or_else(|| "llama-server response missing 'timings'".to_string())?;
    let predicted_n = timings
        .get("predicted_n")
        .and_then(|v| v.as_f64())
        .ok_or_else(|| "timings missing predicted_n".to_string())?;
    let predicted_ms = timings
        .get("predicted_ms")
        .and_then(|v| v.as_f64())
        .ok_or_else(|| "timings missing predicted_ms".to_string())?;
    if predicted_n <= 0.0 || predicted_ms <= 0.0 {
        return Err("llama-server returned zero prediction timing".to_string());
    }
    let tps = predicted_n / (predicted_ms / 1000.0);
    let prompt_tps = match (
        timings.get("prompt_n").and_then(|v| v.as_f64()),
        timings.get("prompt_ms").and_then(|v| v.as_f64()),
    ) {
        (Some(n), Some(ms)) if n > 0.0 && ms > 0.0 => Some(n / (ms / 1000.0)),
        _ => None,
    };
    Ok(RuntimeMeasurement {
        tps,
        prompt_tps,
        runtime: "llama.cpp".to_string(),
        model: "llama-server".to_string(),
    })
}

/// POST /completion to a local llama-server and parse timings.
pub fn benchmark(
    base_url: &str,
    prompt: &str,
    timeout_secs: u64,
) -> Result<RuntimeMeasurement, String> {
    let url = format!("{}/completion", base_url.trim_end_matches('/'));
    let payload = serde_json::json!({
        "prompt": prompt,
        "n_predict": 128,
        "temperature": 0,
        "stream": false
    });
    let response = ureq::post(&url)
        .timeout(Duration::from_secs(timeout_secs))
        .set("Content-Type", "application/json")
        .send_string(&payload.to_string())
        .map_err(|e| format!("POST {url} failed: {e}"))?;
    let body = response
        .into_string()
        .map_err(|e| format!("reading llama-server response failed: {e}"))?;
    parse_completion_timings(&body)
}
