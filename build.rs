use std::process::Command;

fn main() {
    println!("cargo:rerun-if-env-changed=NPULAB_BUILD_COMMIT");
    println!("cargo:rerun-if-changed=build.rs");
    if let Ok(head) = std::fs::read_to_string(".git/HEAD") {
        println!("cargo:rerun-if-changed=.git/HEAD");
        if let Some(reference) = head.trim().strip_prefix("ref: ") {
            println!("cargo:rerun-if-changed=.git/{reference}");
        }
    }
    let commit = std::env::var("NPULAB_BUILD_COMMIT").ok().or_else(|| {
        if let Ok(raw) = std::fs::read_to_string(".cargo_vcs_info.json") {
            // Cargo includes this in packaged sources even when .git is absent.
            for line in raw.lines() {
                if let Some((key, value)) = line.split_once(':')
                    && key.trim() == "\"sha1\""
                {
                    return Some(
                        value
                            .trim()
                            .trim_end_matches(',')
                            .trim_matches('"')
                            .to_owned(),
                    );
                }
            }
        }
        if !std::path::Path::new(".git").exists() {
            return None;
        }
        let output = Command::new("git")
            .args(["rev-parse", "HEAD"])
            .output()
            .ok()?;
        output
            .status
            .success()
            .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
    });
    if let Some(commit) =
        commit.filter(|s| s.len() == 40 && s.bytes().all(|b| b.is_ascii_hexdigit()))
    {
        println!("cargo:rustc-env=NPULAB_BUILD_COMMIT={commit}");
    }
}
