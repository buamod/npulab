![NPU Lab](https://raw.githubusercontent.com/buamod/npulab/main/assets/npu-lab-banner.png)

<p align="center">
  <a href="https://github.com/buamod/npulab/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/buamod/npulab/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://crates.io/crates/npulab"><img alt="Crates.io" src="https://img.shields.io/crates/v/npulab.svg"></a>
  <a href="#license"><img alt="License" src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg"></a>
  <a href="https://github.com/buamod/npulab/pkgs/container/npulab"><img alt="GHCR" src="https://img.shields.io/badge/ghcr.io-buamod%2Fnpulab-2496ED?logo=docker&logoColor=white"></a>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/buamod/npulab/main/assets/npulab-demo.gif" alt="npulab demo" width="900">
</p>

# npulab

**The local NPU & AI hardware lab, written in pure Rust.**

> Most local AI tools ignore your laptop's Neural Processing Unit — `Ollama` and `llama.cpp` run LLM chat on your GPU, **NOT the Neural Engine**.
> `npulab` detects your NPU, scores what *actually* runs on it (`Core ML`, `WhisperKit`, `OpenVINO`, `QNN`, `Ryzen AI`), downloads ready-to-run bundles, and benchmarks real `CPU` vs `GPU` vs `NPU` speedups on your chip.

**Who it is for:** owners of M1–M4 Macs, Intel Lunar Lake, AMD Ryzen AI, and Snapdragon X laptops who see “38–50 TOPS NPU” on the box and want a trustworthy answer to “what should I run on this thing, and how fast is it really?”

## Real proof — Apple M4 Max, 38-TOPS Neural Engine

`apple/coreml-FastViT-T8` pulled and benchmarked by `npulab` on an M4 Max (36 GB, 32-core GPU):

| Compute units allowed | Median latency (range of 3 runs, 50 iterations) |
|---|---|
| `CPU_ONLY` | 3.14 – 3.40 ms |
| `CPU_AND_GPU` | 0.99 – 1.81 ms |
| `CPU_AND_NE` | **0.35 – 0.36 ms** |

**8.7–9.7× faster than CPU_ONLY with the Neural Engine allowed.** `CPU_AND_NE` excludes the GPU, but Core ML still decides where each operation runs, and this benchmark does not check placement. `npulab verify` reports planned placement from `MLComputePlan` (macOS 14.4+); it does not observe runtime placement.

Inference smoke test with the same model (reproducible with the bundled synthetic circle graphic `assets/sample-photo.png`, which ImageNet classifies as `ping-pong ball`; pass any `.jpg`/`.png` photo of your own):

```text
$ npulab run fastvit-t8-coreml --input assets/sample-photo.png
NPU / Core ML inference — FastViT-T8 (Core ML) (fastvit-t8-coreml)
Compute unit: CPU_AND_NE · Input: assets/sample-photo.png
Label: ping-pong ball
Top predictions:
  #1  ping-pong ball                    44.29%
  #2  envelope                           4.46%
  #3  balloon                            3.58%
  #4  joystick                           1.53%
  #5  wall clock                         1.07%
Latency: 0.48 ms (measured, coreml · 5 runs)
```

Real LLM chat on the GPU (honest: Ollama, **not** the Neural Engine):

```text
$ npulab run llama3.2-3b --prompt "Explain what a neural processing unit is in exactly one sentence."
A neural processing unit (NPU) is a specialized integrated circuit designed to accelerate artificial intelligence (AI) and machine learning (ML) tasks...
```

## Why this is not another llama.cpp wrapper

- Ollama/llama.cpp never touch the Neural Engine — `npulab` never claims they do.
- It detects **Apple ANE, Intel NPU, AMD XDNA, Qualcomm Hexagon** and labels every model honestly:
  `NPU` · `GPU fallback` · `CPU only` · `Other runtime` · `Too Tight`.
- It keeps NPU-native tasks and GPU LLM chat in **one dense browser** with
  `Fit [f]: All Possible ⇄ Fits Laptop ⇄ My NPU Native ⇄ Perfect Only`.
- **`npulab stack`** suggests accelerator tasks and a language model, then estimates their combined memory needs.
- Real Core ML compute-unit benchmarking (`CPU_ONLY` vs `CPU_AND_GPU` vs `CPU_AND_NE`) and real `npulab run` inference — not just catalog estimates.

## Features

- **NPU-first hardware detection**: Apple ANE + Core ML, Intel NPU (`ivpu`), AMD XDNA (`amdxdna`), Qualcomm Hexagon; honest TOPS lookup table.
- **246 catalog models** (206 NPU-native + 40 LLM whose Ollama tags resolved on the registry); live Hugging Face search for more (`npulab search --remote`, TUI `S`).
- **Two explainable scoring engines**: NPU 4D score (`quality · speed · fit · hardware_match` with strict `ExecutionPath` honesty) and LLM 4D score (`quality · speed · fit · context`) with quant ladder and measured-over-estimated confidence.
- **Use cases**: NPU Vision / Speech / Image / Classify-Embed + LLM Chat / Coder / Cyber / Reasoning / General / Multimodal / Embedding.
- **Search → Pull → Run**: pure-Rust Hugging Face `.mlpackage`/`.mlmodelc` bundle downloader, Ollama pull for LLMs, real Core ML image inference, interactive Ollama chat.
- **Core ML benchmark card**: median latency, throughput and speed ratios across compute policies. It does not check where operations ran; `npulab verify` reports planned placement only.
- **Interactive TUI**: full-width dense table, 10 themes, boxed filter strip, Action Card, HF search modal, Guide modal, Stack planner modal, help overlay.
- **Pure Rust binary** — zero Python/Node runtime dependencies; fixture-based parsers tested on Linux CI.

## Install

Requires Rust 1.88+ (edition 2024) only when building from source.

### One-line install (macOS & Linux)

```bash
curl -fsSL https://raw.githubusercontent.com/buamod/npulab/main/install.sh | sh
```

The installer detects your OS/CPU (`aarch64`/`x86_64` on macOS and Linux), downloads the matching GitHub Release tarball, verifies its SHA-256 checksum, and installs `npulab` to `~/.local/bin` (or `/usr/local/bin` as root).

```bash
# pin a release
curl -fsSL https://raw.githubusercontent.com/buamod/npulab/main/install.sh | NPULAB_VERSION=v0.1.3 sh

# custom install directory
curl -fsSL https://raw.githubusercontent.com/buamod/npulab/main/install.sh | NPULAB_INSTALL_DIR="$HOME/bin" sh
```

If `~/.local/bin` is not on your PATH, the script prints the `export PATH=...` line to add.

### Cargo (crates.io)

```bash
cargo install npulab
```

### Prebuilt release tarballs

Download from [Releases](https://github.com/buamod/npulab/releases): `npulab-<target>.tar.gz` + `.sha256` for `aarch64-apple-darwin`, `x86_64-apple-darwin`, `x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu`.

```bash
curl -LO https://github.com/buamod/npulab/releases/download/v0.1.3/npulab-aarch64-apple-darwin.tar.gz
curl -LO https://github.com/buamod/npulab/releases/download/v0.1.3/npulab-aarch64-apple-darwin.tar.gz.sha256
shasum -a 256 -c npulab-aarch64-apple-darwin.tar.gz.sha256
tar xzf npulab-aarch64-apple-darwin.tar.gz
sudo mv npulab /usr/local/bin/
```

### Docker (GHCR)

```bash
docker pull ghcr.io/buamod/npulab:latest
docker run --rm ghcr.io/buamod/npulab:latest --help
docker run --rm ghcr.io/buamod/npulab:latest guide
docker run --rm --add-host=host.docker.internal:host-gateway \
  ghcr.io/buamod/npulab:latest --ollama-url http://host.docker.internal:11434 best chat
```

Container scope (honest): the Linux container works for catalog/search/guide/fitting and LLM benchmarks against a reachable Ollama. Core ML `bench-npu` / `run` require native macOS (Metal/ANE is not exposed inside Docker).

### Build from source

```bash
git clone https://github.com/buamod/npulab.git
cd npulab
cargo build --release
./target/release/npulab --help
```

- macOS with full Xcode (`xcrun coremlcompiler`) is required for Core ML benchmarking/running (standalone Command Line Tools do not include `coremlcompiler`).
- Ollama is optional and used only for LLM chat/benchmarks on the GPU.
- Apple Silicon M4 Max is the reference machine for live Core ML validation. Hardware covered only by parser fixtures is **Needs contributor validation**. NPULab execution on OpenVINO, QNN, and Ryzen AI is **Unsupported**: no runtime adapter is implemented. Linux catalog and CLI tests do not validate accelerator execution.

## Quickstart — Search → Pull → Run

```bash
# 0. Hardware + honest scope + walkthrough
npulab system
npulab guide

# 1. Search
npulab search "whisper" --npu
npulab search "coreml" --remote            # live Hugging Face Hub
npulab fit --all                           # show all 246 models, nothing hidden

# 2. Pull
npulab pull fastvit-t8-coreml              # downloads apple/coreml-FastViT-T8 .mlpackage bundle
npulab pull llama3.2-3b                    # streams `ollama pull llama3.2:3b`

# 3. Run / benchmark
npulab run fastvit-t8-coreml --input ./photo.jpg     # real NPU inference on CPU_AND_NE
npulab bench-npu fastvit-t8-coreml --auto-path       # compare CPU_ONLY, CPU_AND_GPU and CPU_AND_NE
npulab run llama3.2-3b --prompt "What is an NPU?"    # LLM answer via Ollama (GPU, not ANE)
npulab run llama3.2-3b                                # interactive chat REPL

# Picks by use case
npulab best npu-vision
npulab best npu-speech
npulab best cyber
npulab info fastvit-t8-coreml

# Estimate memory for a workload stack
npulab stack --profile cyber         # or coder / voice-agent / creator

# Interactive TUI (default: All Possible models)
npulab
```

## Workload stack estimate (`npulab stack`)

`npulab stack` suggests workloads and estimates their combined memory budget. It does not run the workloads or verify device placement or swapping.

- **NPU (Apple ANE / vendor NPU):** small static-graph tasks — speech-to-text (`whisper-small-coreml`), TTS (`kokoro-82m-tts-coreml`), OCR/vision (`yolo11n-coreml`, `trocr-small-coreml`), embeddings (`bge-small-en-v1.5-coreml`), upscaling (`realesrgan-x4-coreml`).
- **GPU (Metal/CUDA/ROCm):** the primary LLM for the profile (`qwen2.5-coder-7b` for `coder` and `cyber` (there is no dedicated cyber model yet), `qwen3-30b-a3b` for `voice-agent`, etc.).
- Prints copy-paste commands for every slot and checks `NPU MB + GPU LLM GB <= safe pool` as a memory estimate (not a measured concurrent run).

```bash
npulab stack --profile cyber
# Accelerator task candidates:
#   • [Speech-to-Text] Whisper Small (Core ML ANE) (whisper-small-coreml) · 500 MB · Perfect
#   • [Embeddings / RAG] BGE Small EN v1.5 (Core ML ANE) (bge-small-en-v1.5-coreml) · 130 MB · Perfect
#   • [OCR / Log Vision] TrOCR Small (Core ML) (trocr-small-coreml) · 140 MB · Perfect
# Primary LLM (CPU/GPU candidate):
#   • [LLM / Cyber (primary reasoning)] Qwen2.5 Coder 7B (qwen2.5-coder-7b) · 9.7 GB · Perfect
# Estimated memory: tasks and LLM compared with the configured budget
```

TUI: press **`c`** for the Stack planner modal.

The BGE Small EN v1.5 entry pulls the `fp16/model_128.mlmodelc` artifact. `bench-npu` times that Core ML graph with synthetic inputs; it does not tokenize text or produce end-to-end embedding timings.

### What gets run, honestly

| Model kind | How it runs |
|---|---|
| Core ML direct image model (FastViT, MobileNet, YOLO, DETR, DeepLab, Depth, Real-ESRGAN) | `npulab run <id> --input image.jpg` → real inference on `CPU_AND_NE` (or `--compute-unit CPU_ONLY / CPU_AND_GPU`) |
| Core ML pipeline / tokenizer model (WhisperKit, Stable Diffusion chunks, ANEMLL, text embeddings) | Use its official pipeline runtime for real inference; `npulab bench-npu <id> --auto-path` measures Core ML latency honestly |
| OpenVINO / QNN / Ryzen AI model | Requires Intel NPU / Qualcomm Hexagon / AMD XDNA vendor runtime; shown as `Other runtime` (not runnable) on Apple Silicon and refused by `run` with a clear message |
| Ollama LLM (`llama3.2:3b`, `qwen2.5:7b`, cyber/coder models, …) | `npulab run <id> --prompt "..."` or `ollama run <tag>` — runs on the Metal/CUDA/ROCm **GPU**, never the Neural Engine |

## TUI keys

| Key | Action |
|---|---|
| `/` | Local search (Enter apply, Esc cancel) |
| `S` | Search Hugging Face for more models (Enter = live search, `+` = save result) |
| `f` | Fit filter: `All Possible` → `Fits Laptop` → `My NPU Native` → `Perfect Only` |
| `m` | Accelerator filter: `All` → `NPU Only` → `LLM/GPU Only` |
| `p` | Provider filter: CoreML → ANEMLL → OpenVINO → QNN → RyzenAI → GGUF → MLX |
| `u` / `Tab` | Use-case filter cycle (All, NPU tasks, LLM use cases) |
| `a` | Installed only (models with `✓` / cached bundles) |
| `s` | Sort: score → speed → memory |
| `t` | Cycle 10 themes (persisted to `~/.config/npulab/theme`) |
| `w` | Guide modal — how to search, download and run |
| `Enter` | Action card: score breakdown, `Run:` and `Pull:` commands |
| `x` | Clear all filters (Fit, Accel, Provider, Use Case, Installed, Search) |
| `c` | Stack planner modal — workload and memory estimates |
| `?` | Keybindings help |
| `q` / `Esc` | Quit / close overlay |

### Fit filter & NPU vs GPU use cases

`Fit [f]` cycles four modes:

1. **All Possible** (default) — every model in the catalog (246), badged honestly (`Perfect`, `Good`, `Marginal`, `GPU fallback`, `CPU only`, `Other runtime`, `Too Tight`). Nothing hidden.
2. **Fits Laptop** — only rows runnable on this machine (`runnable_on_host`); hides `Too Tight` and unsupported rows.
3. **My NPU Native (NPU-only)** — only models with a real NPU execution path on this host (Core ML on Apple ANE): **Vision, Speech/Audio, Image/Gen, Classify/Embed** tasks.
4. **Perfect Only** — rows with the top fit verdict (`Perfect`); includes both NPU and GPU LLM rows that fit well (it is a memory-fit verdict, not an NPU-only filter).

Use-case labels show their scope: `Vision (NPU)`, `Speech/Audio (NPU)`, `Image/Gen (NPU)`, `Classify/Embed (NPU)` vs `Chat (GPU)`, `Coder (GPU)`, `Cyber (GPU)`, `Reasoning (GPU)`, `General (GPU)`, `Multimodal (GPU)`, `Embedding (GPU)`.

**My NPU Native + Coder = 0 is intentional:** coding/chat LLMs run on the GPU via Ollama/llama.cpp, **NOT the Neural Engine**. Press `f` → `Fits Laptop` / `All Possible` to see GPU coder models, `u` → `All` / `Vision` for NPU-native tasks, or `x` to clear all filters. When `S` (Search Hugging Face) merges results, hiding filters are automatically relaxed and a banner reports `Added N Hugging Face results for "..."`.

## Honesty invariants

- `ExecutionPath::Npu` is assigned **only** when framework + host NPU vendor + Core ML availability + `ane_supported=yes` truly match.
- A Mac with no ANE, or an Intel OpenVINO model on a Mac, never gets an NPU claim.
- Benchmarks never fabricate numbers: missing model path / Core ML / Swift / Ollama fails cleanly and writes no records.
- Measured latency/tokens-per-second overrides estimated values and is labeled `measured` vs `estimated`.
- Catalog metadata beyond curated entries is heuristic — `npulab info` states it; measured benchmarks override estimates.

## Roadmap

- Background full Hugging Face sync (`15k+` models) with cache refresh
- In-TUI threaded download progress and inline run panel
- Windows DirectML and Linux `xrt-smi` NPU benchmark harnesses
- Homebrew tap
- 30-second demo GIF

## Contributing

See [Contributing](CONTRIBUTING.md) for build, test, and fixture guidance.

## License

Licensed under either of Apache License, Version 2.0 or MIT license at your option (`MIT OR Apache-2.0`).
Whisper and Kokoro require their upstream pipelines. Timing a single downloaded Core ML graph does not measure transcription or speech synthesis. TrOCR Small has no matching catalog artifact verified for NPULab. Live Hugging Face search results are **unverified**.

### Apple Silicon verification reports

```bash
npulab pull fastvit-t8-coreml --json
npulab pull bge-small-en-v1.5-coreml --json
npulab verify /path/to/model.mlpackage --machine-id reference-m4-max --report run-1.json
npulab verify /path/to/model.mlpackage --machine-id reference-m4-max --report run-2.json
npulab compare run-1.json run-2.json
```

Use the `entry_path` printed by `pull`. The M4 Max reference examples are FastViT with `CPU_AND_NE` allowed and BGE with `--compute-unit CPU_ONLY`; the checked BGE build emitted an ANE compiler diagnostic when run with `CPU_AND_NE`. Use a different non-sensitive `--machine-id` for each physical Mac and reuse it across runs on that machine. Reports contain raw synthetic prediction timings, the exact local artifact fingerprint, the upstream revision for new NPULab downloads, the build commit when available, and the operation preferences exposed by `MLComputePlan`. Observed placement is recorded as **not observed** because the command does not collect a runtime device trace. On hosts without Apple Silicon, live verification is skipped and produces no report. Hosted CI tests report parsing and CLI behavior without running models or enforcing timing thresholds.
