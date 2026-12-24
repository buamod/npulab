# Contributing to NPULab

NPULab focuses on local accelerator discovery and verification. Changes should distinguish **detected hardware**, **runtime availability**, **allowed compute policies**, and **measured results**. A benchmark can compare Core ML policies without showing where each operation ran.

## Build and test

Use Rust 1.88 or later. From the repository root:

```sh
rustup component add rustfmt clippy
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
```

Linux can run the fixture and CLI tests without an NPU. For a live Core ML result, report the Apple hardware, macOS version, exact model artifact and revision, compute policy, inputs, and how you measured it.

## Submit a change

- For detection bugs, include a minimal probe output with hostnames, usernames, serial numbers, and private paths removed. Add a fixture under `tests/fixtures/hardware/` when it helps reproduce the issue.
- For catalog changes, link the exact upstream artifact or Ollama tag. Separate verified metadata from estimates. A repository link alone does not show that a model can run.
- For a regression, include the command or key sequence and the expected and actual results. For terminal layout changes, include the terminal dimensions.
- Keep credentials, private keys, and local agent configuration out of the repository.
