//! Repository hygiene guardrails.
//!
//! The public repo must stay pure code: no markdown notes and no AI agent configs.
//! Private key material is blocked by a generic header scan.

use std::fs;
use std::path::{Path, PathBuf};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn walk_all(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        if name == ".git" || name == "target" {
            continue;
        }
        if path.is_dir() {
            walk_all(&path, out);
        } else {
            out.push(path);
        }
    }
}

fn all_files() -> Vec<PathBuf> {
    let mut out = Vec::new();
    walk_all(&repo_root(), &mut out);
    out
}

fn rel(path: &Path) -> String {
    path.strip_prefix(repo_root())
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/")
}

#[test]
fn required_open_source_files_exist() {
    let required = [
        "Cargo.toml",
        "Cargo.lock",
        "README.md",
        "install.sh",
        "Dockerfile",
        "LICENSE-MIT",
        "LICENSE-APACHE",
        ".gitignore",
        ".editorconfig",
        "rustfmt.toml",
        ".github/workflows/ci.yml",
        ".github/workflows/release.yml",
        ".github/workflows/docker.yml",
    ];
    for file in required {
        let path = repo_root().join(file);
        assert!(path.is_file(), "missing required file: {file}");
        assert!(
            fs::metadata(&path).map(|m| m.len() > 0).unwrap_or(false),
            "required file is empty: {file}"
        );
    }
}

#[test]
fn repo_contains_only_the_public_readme_markdown_file() {
    let offenders: Vec<String> = all_files()
        .into_iter()
        .filter(|p| {
            p.extension()
                .and_then(|e| e.to_str())
                .map(|e| e.eq_ignore_ascii_case("md") || e.eq_ignore_ascii_case("markdown"))
                .unwrap_or(false)
        })
        .map(|p| rel(&p))
        .filter(|r| r != "README.md")
        .collect();
    assert!(
        offenders.is_empty(),
        "only the root README.md is allowed; other markdown files are forbidden: {offenders:?}"
    );
}

#[test]
fn readme_has_honest_positioning_at_the_top() {
    let path = repo_root().join("README.md");
    assert!(
        path.is_file(),
        "root README.md must exist for GitHub landing page"
    );
    let content = std::fs::read_to_string(&path).expect("README readable");
    let head: String = content.chars().take(2200).collect();
    for needle in [
        "Who it is for",
        "M1–M4 Macs",
        "Intel Lunar Lake",
        "AMD Ryzen AI",
        "Snapdragon X",
        "38–50 TOPS NPU",
        "what should I run on this thing, and how fast is it really?",
        "NOT the Neural Engine",
        "The local NPU & AI hardware lab",
        "does not yet verify placement",
        "npulab run",
    ] {
        assert!(
            head.contains(needle),
            "README top section missing required positioning line: {needle:?}"
        );
    }
    // Brand must stand on its own: never name another tool in the landing page.
    let other_tool = concat!("llm", "fit");
    assert!(
        !content.to_lowercase().contains(other_tool),
        "README must not reference {other_tool:?}; npulab stands on its own"
    );
    assert!(
        content.contains("npulab run fastvit-t8-coreml --input"),
        "README must show real run command with input"
    );
    assert!(
        content.contains("npulab bench-npu fastvit-t8-coreml --auto-path"),
        "README must show real benchmark command"
    );
    assert!(
        content.contains("MIT OR Apache-2.0"),
        "README must state license"
    );
    for needle in [
        "curl -fsSL https://raw.githubusercontent.com/buamod/npulab/main/install.sh | sh",
        "cargo install npulab",
        "ghcr.io/buamod/npulab",
        "aarch64-unknown-linux-gnu",
        "actions/workflows/ci.yml/badge.svg",
        "img.shields.io/crates/v/npulab.svg",
    ] {
        assert!(
            content.contains(needle),
            "README missing install/badge reference: {needle:?}"
        );
    }
}

#[test]
fn repo_contains_no_ai_agent_configs_or_docs() {
    let forbidden_dirs = [
        ".opencode",
        ".claude",
        ".agents",
        ".cursor",
        ".aider",
        ".continue",
        ".codex",
        "docs",
        "plans",
    ];
    let forbidden_names = [
        ".opencode.json",
        ".opencode.jsonc",
        "opencode.json",
        "AGENTS.md",
        "CLAUDE.md",
        "GEMINI.md",
        "copilot-instructions.md",
        ".aider.conf.yml",
    ];
    for path in all_files() {
        let r = rel(&path);
        for part in r.split('/') {
            assert!(
                !forbidden_dirs.contains(&part),
                "forbidden directory in repo: {r}"
            );
            assert!(
                !forbidden_names.contains(&part),
                "forbidden AI/doc file in repo: {r}"
            );
            assert!(
                !part.starts_with(".aider"),
                "forbidden aider file in repo: {r}"
            );
        }
    }
}

#[test]
fn repo_contains_no_private_keys() {
    let key_headers = [
        concat!("-----BEGIN ", "OPENSSH PRIVATE KEY", "-----"),
        concat!("-----BEGIN ", "RSA PRIVATE KEY", "-----"),
        concat!("-----BEGIN ", "EC PRIVATE KEY", "-----"),
        concat!("-----BEGIN ", "PRIVATE KEY", "-----"),
    ];

    for path in all_files() {
        let r = rel(&path);
        let Ok(content) = fs::read_to_string(&path) else {
            continue;
        };
        for header in key_headers {
            assert!(!content.contains(header), "private key material in {r}");
        }
    }
}
