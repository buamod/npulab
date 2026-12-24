use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::usecase::{UseCase, UseCases};

/// Optional capability tags used to gate use-case candidates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Capability {
    ToolUse,
    Vision,
    Embedding,
}

impl Capability {
    pub fn id(self) -> &'static str {
        match self {
            Capability::ToolUse => "tool_use",
            Capability::Vision => "vision",
            Capability::Embedding => "embedding",
        }
    }
}

/// A model entry in the embedded catalog.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Model {
    pub id: String,
    pub name: String,
    pub family: String,
    pub params_b: f64,
    pub active_params_b: f64,
    pub max_context: u64,
    pub kv_bytes_per_token: f64,
    #[serde(default)]
    pub capabilities: Vec<Capability>,
    pub ollama_tag: String,
    pub use_case_scores: BTreeMap<UseCase, f64>,
    #[serde(default)]
    pub hf_repo: String,
    #[serde(default)]
    pub release_date: String,
}

impl Model {
    /// True when the model uses fewer active parameters than total (Mixture-of-Experts).
    pub fn is_moe(&self) -> bool {
        self.active_params_b < self.params_b - 1e-9
    }

    pub fn has_capability(&self, cap: Capability) -> bool {
        self.capabilities.contains(&cap)
    }

    /// Curated quality score (0..100) for a use case.
    pub fn quality(&self, use_case: UseCase) -> f64 {
        self.use_case_scores.get(&use_case).copied().unwrap_or(0.0)
    }

    /// Ollama command to run the winning tag.
    pub fn run_command(&self) -> String {
        format!("ollama run {}", self.ollama_tag)
    }
}

/// Embedded model catalog.
#[derive(Debug, Clone)]
pub struct Catalog {
    models: Vec<Model>,
}

impl Catalog {
    /// Load and validate the embedded catalog.
    pub fn embedded() -> Result<Self, String> {
        let raw = include_str!("../data/models.json");
        Self::from_json(raw)
    }

    pub fn from_json(raw: &str) -> Result<Self, String> {
        let models: Vec<Model> =
            serde_json::from_str(raw).map_err(|e| format!("invalid models.json: {e}"))?;
        let mut seen = BTreeSet::new();
        for m in &models {
            if m.id.trim().is_empty() {
                return Err("model with empty id".to_string());
            }
            if !seen.insert(m.id.clone()) {
                return Err(format!("duplicate model id: {}", m.id));
            }
            if m.params_b <= 0.0 || m.active_params_b <= 0.0 {
                return Err(format!("invalid param count for {}", m.id));
            }
            if m.active_params_b > m.params_b + 1e-9 {
                return Err(format!("active_params_b exceeds params_b for {}", m.id));
            }
            if m.max_context < 512 {
                return Err(format!("max_context too small for {}", m.id));
            }
            if m.kv_bytes_per_token <= 0.0 {
                return Err(format!("kv_bytes_per_token must be positive for {}", m.id));
            }
            if m.ollama_tag.trim().is_empty() {
                return Err(format!("empty ollama_tag for {}", m.id));
            }
            for uc in UseCase::ALL {
                match m.use_case_scores.get(&uc) {
                    None => {
                        return Err(format!(
                            "model {} missing use_case_scores.{}",
                            m.id,
                            uc.id()
                        ));
                    }
                    Some(score) if !(0.0..=100.0).contains(score) => {
                        return Err(format!(
                            "model {} score for {} out of 0..=100",
                            m.id,
                            uc.id()
                        ));
                    }
                    _ => {}
                }
            }
        }
        Ok(Self { models })
    }

    pub fn models(&self) -> &[Model] {
        &self.models
    }

    pub fn len(&self) -> usize {
        self.models.len()
    }

    pub fn is_empty(&self) -> bool {
        self.models.is_empty()
    }

    /// Case-insensitive lookup, preferring an exact ID over names and partial IDs.
    pub fn find(&self, query: &str) -> Option<&Model> {
        let q = query.trim().to_lowercase();
        if q.is_empty() {
            return None;
        }
        self.models
            .iter()
            .find(|m| m.id.to_lowercase() == q)
            .or_else(|| {
                self.models
                    .iter()
                    .find(|m| m.name.to_lowercase() == q || m.ollama_tag.to_lowercase() == q)
            })
            .or_else(|| {
                self.models
                    .iter()
                    .find(|m| m.id.to_lowercase().contains(&q))
            })
    }

    pub fn get(&self, id: &str) -> Option<&Model> {
        self.models.iter().find(|m| m.id == id)
    }

    /// Models eligible for a use case (respecting required capability and a minimum nonzero score).
    pub fn eligible_for<'a>(&'a self, use_case: UseCase, profiles: &UseCases) -> Vec<&'a Model> {
        let profile = profiles.get(use_case);
        self.models
            .iter()
            .filter(|m| {
                if let Some(req) = profile.required_capability {
                    m.has_capability(req)
                } else {
                    m.quality(use_case) > 0.0
                }
            })
            .collect()
    }
}
