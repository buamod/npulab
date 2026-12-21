use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::catalog::Capability;

/// The seven scoring profiles supported by npulab.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UseCase {
    Chat,
    Coder,
    Cyber,
    Reasoning,
    General,
    Multimodal,
    Embedding,
}

impl UseCase {
    pub const ALL: [UseCase; 7] = [
        UseCase::Chat,
        UseCase::Coder,
        UseCase::Cyber,
        UseCase::Reasoning,
        UseCase::General,
        UseCase::Multimodal,
        UseCase::Embedding,
    ];

    pub fn id(self) -> &'static str {
        match self {
            UseCase::Chat => "chat",
            UseCase::Coder => "coder",
            UseCase::Cyber => "cyber",
            UseCase::Reasoning => "reasoning",
            UseCase::General => "general",
            UseCase::Multimodal => "multimodal",
            UseCase::Embedding => "embedding",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            UseCase::Chat => "Chat",
            UseCase::Coder => "Coder",
            UseCase::Cyber => "Cyber",
            UseCase::Reasoning => "Reasoning",
            UseCase::General => "General",
            UseCase::Multimodal => "Multimodal",
            UseCase::Embedding => "Embedding",
        }
    }
}

impl FromStr for UseCase {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_lowercase().as_str() {
            "chat" => Ok(UseCase::Chat),
            "coder" | "coding" | "code" => Ok(UseCase::Coder),
            "cyber" | "security" => Ok(UseCase::Cyber),
            "reasoning" | "reason" => Ok(UseCase::Reasoning),
            "general" => Ok(UseCase::General),
            "multimodal" | "vision" => Ok(UseCase::Multimodal),
            "embedding" | "embed" => Ok(UseCase::Embedding),
            other => Err(format!(
                "unknown use case {other:?} (expected one of: chat, coder, cyber, reasoning, general, multimodal, embedding)"
            )),
        }
    }
}

impl std::fmt::Display for UseCase {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.id())
    }
}

/// Score weights. Must sum to 1.00.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Weights {
    pub quality: f64,
    pub speed: f64,
    pub fit: f64,
    pub context: f64,
}

impl Weights {
    pub fn sum(&self) -> f64 {
        self.quality + self.speed + self.fit + self.context
    }
}

/// A use-case scoring profile.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UseCaseProfile {
    pub id: UseCase,
    pub name: String,
    pub weights: Weights,
    pub target_context: u64,
    pub target_tps: f64,
    #[serde(default)]
    pub required_capability: Option<Capability>,
}

/// All embedded use-case profiles.
#[derive(Debug, Clone)]
pub struct UseCases {
    profiles: Vec<UseCaseProfile>,
}

impl UseCases {
    /// Load and validate the embedded use-case profiles.
    pub fn embedded() -> Result<Self, String> {
        let raw = include_str!("../data/use_cases.json");
        Self::from_json(raw)
    }

    pub fn from_json(raw: &str) -> Result<Self, String> {
        let profiles: Vec<UseCaseProfile> =
            serde_json::from_str(raw).map_err(|e| format!("invalid use_cases.json: {e}"))?;
        let mut seen = std::collections::BTreeSet::new();
        for p in &profiles {
            if !seen.insert(p.id) {
                return Err(format!("duplicate use case profile: {}", p.id));
            }
            let sum = p.weights.sum();
            if (sum - 1.0).abs() > 1e-6 {
                return Err(format!(
                    "weights for use case {} sum to {sum}, expected 1.0",
                    p.id
                ));
            }
            if p.weights.quality < 0.0
                || p.weights.speed < 0.0
                || p.weights.fit < 0.0
                || p.weights.context < 0.0
            {
                return Err(format!("negative weight in use case {}", p.id));
            }
            if p.target_context == 0 || p.target_tps <= 0.0 {
                return Err(format!("invalid targets in use case {}", p.id));
            }
        }
        for id in UseCase::ALL {
            if !seen.contains(&id) {
                return Err(format!("missing use case profile: {id}"));
            }
        }
        Ok(Self { profiles })
    }

    pub fn get(&self, id: UseCase) -> &UseCaseProfile {
        self.profiles
            .iter()
            .find(|p| p.id == id)
            .expect("validated: every UseCase has a profile")
    }

    pub fn all(&self) -> &[UseCaseProfile] {
        &self.profiles
    }
}
