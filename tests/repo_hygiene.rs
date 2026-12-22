//! Repository hygiene guardrails.
//!
//! The public repo must stay pure code: no markdown notes, no AI agent configs,
//! no personal/corporate secrets, and repo-local commit identity only.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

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
        "9.35",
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
fn repo_contains_no_private_keys_or_work_identity() {
    // Build forbidden needles dynamically so this test's own source stays clean.
    let work_domain = "example.invalid";
    let work_mail = format!("user@{}", work_domain);
    let corporate_user = "exampleuser";
    let other_tool = concat!("llm", "fit");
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
        let lower = content.to_lowercase();
        assert!(!lower.contains(work_domain), "work domain leaked in {r}");
        assert!(!lower.contains(&work_mail), "work email leaked in {r}");
        assert!(
            !lower.contains(corporate_user),
            "work username leaked in {r}"
        );
        assert!(
            !lower.contains(other_tool),
            "brand must stand on its own: reference to another tool in {r}"
        );
        for header in key_headers {
            assert!(!content.contains(header), "private key material in {r}");
        }
    }
}

#[test]
fn git_identity_is_repo_local_personal() {
    // GitHub Actions checkout does not carry a repo-local git identity; guard locally/containers.
    if std::env::var("GITHUB_ACTIONS").is_ok() {
        return;
    }
    // Minimal containers may not ship git at all; identity cannot be checked there.
    if Command::new("git")
        .arg("--version")
        .output()
        .map(|o| !o.status.success())
        .unwrap_or(true)
    {
        return;
    }
    let root = repo_root();
    if !root.join(".git").exists() {
        return;
    }
    let email = git_config(&root, "user.email");
    let name = git_config(&root, "user.name");
    assert_eq!(
        email.as_deref(),
        Some("user@example.invalid"),
        "repo-local git user.email must be example"
    );
    assert_eq!(
        name.as_deref(),
        Some("example"),
        "repo-local git user.name must be example"
    );
}

fn git_config(root: &Path, key: &str) -> Option<String> {
    let output = Command::new("git")
        .args(["-c", "safe.directory=*", "config", "--local", "--get", key])
        .current_dir(root)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&output.stdout).trim().to_string())
}
