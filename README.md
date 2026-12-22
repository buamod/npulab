![NPU Lab](assets/npu-lab-banner.png)

# npulab

**Honest NPU-first local AI hardware lab** — the complement to [`llmfit`](https://github.com/AlexsJones/llmfit).

> Ollama and llama.cpp run LLM chat on your GPU (Metal/CUDA/ROCm), **NOT the Neural Engine**.
> `npulab` shows what actually runs on your NPU (`Core ML`, `WhisperKit`, `OpenVINO`, `QNN`, `Ryzen AI`),
> how well each model fits, and benchmarks real Core ML compute units.

**Who it is for:** owners of M1–M4 Macs, Intel Lunar Lake, AMD Ryzen AI, and Snapdragon X laptops who see “38–50 TOPS NPU” on the box and want a trustworthy answer to “what should I run on this thing, and how fast is it really?”

## Real proof — Apple M4 Max, 38-TOPS Neural Engine

`apple/coreml-FastViT-T8` pulled and benchmarked by `npulab` on an M4 Max (36 GB, 32-core GPU):

| Compute unit | Median latency | Throughput |
|---|---|---|
| `CPU_ONLY` | 3.15 ms | 317.1 inf/s |
| `CPU_AND_GPU` | 1.26 ms | 794.6 inf/s |
| `CPU_AND_NE` | **0.34 ms** | **2966.3 inf/s** |

**9.35× ANE speedup vs CPU_ONLY · 3.73× vs CPU_AND_GPU** — measured, not estimated.

Real inference on a real image with the same model:

```text
$ npulab run fastvit-t8-coreml --input ./photo.jpg
NPU / Core ML inference — FastViT-T8 (Core ML) (fastvit-t8-coreml)
Compute unit: CPU_AND_NE · Input: ./photo.jpg
Label: balloon
Top predictions:
  #1  balloon                           15.42%
  #2  theater curtain, theatre curtain  10.83%
  #3  ballplayer, baseball player        8.62%
  #4  military uniform                   5.92%
  #5  volleyball                         4.99%
Latency: 0.36 ms (measured, coreml · 5 runs)
```

Real LLM chat on the GPU (honest: Ollama, **not** the Neural Engine):

```text
$ npulab run llama3.2-3b --prompt "Explain what a neural processing unit is in exactly one sentence."
A neural processing unit (NPU) is a specialized integrated circuit designed to accelerate artificial intelligence (AI) and machine learning (ML) tasks...
```

## Why this is not another llama.cpp wrapper

- Ollama/llama.cpp never touch the Neural Engine — `npulab` never claims they do.
- It detects **Apple ANE, Intel NPU, AMD XDNA, Qualcomm Hexagon** and labels every model honestly:
  `NPU` · `GPU fallback` · `CPU only` · `Too Tight`.
- It keeps NPU-native tasks and GPU LLM chat in **one `llmfit`-style dense browser** with
  `Fit [f]: All Possible ⇄ Fits Laptop ⇄ My NPU Native ⇄ Perfect Only`.
- Real Core ML compute-unit benchmarking (`CPU_ONLY` vs `CPU_AND_GPU` vs `CPU_AND_NE`) and real `npulab run` inference — not just catalog estimates.

## Features

- **NPU-first hardware detection**: Apple ANE + Core ML, Intel NPU (`ivpu`), AMD XDNA (`amdxdna`), Qualcomm Hexagon; honest TOPS lookup table.
- **401 curated models** (206 NPU-native + 195 LLM), deduplicated with real Hugging Face repo mapping; live Hugging Face search for more (`npulab search --remote`, TUI `S`).
- **Two explainable scoring engines**: NPU 4D score (`quality · speed · fit · hardware_match` with strict `ExecutionPath` honesty) and LLM 4D score (`quality · speed · fit · context`) with quant ladder and measured-over-estimated confidence.
- **Use cases**: NPU Vision / Speech / Image / Classify-Embed + LLM Chat / Coder / Cyber / Reasoning / General / Multimodal / Embedding.
- **Search → Pull → Run**: pure-Rust Hugging Face `.mlpackage`/`.mlmodelc` bundle downloader, Ollama pull for LLMs, real Core ML image inference, interactive Ollama chat.
- **Real ANE benchmark card**: median latency per compute unit, throughput, and `ANE speedup vs CPU_ONLY`.
- **`llmfit`-style interactive TUI**: full-width dense table, 10 themes, boxed filter strip, Action Card, HF search modal, Guide modal, help overlay.
- **Pure Rust binary** — zero Python/Node runtime dependencies; fixture-based parsers tested on Linux CI.

## Install

Requires Rust 1.85+ (edition 2024).

```bash
git clone https://github.com/buamod/npulab.git
cd npulab
cargo build --release
./target/release/npulab --help
```

- macOS with Xcode/Swift (`xcrun coremlcompiler`) is required for Core ML benchmarking/running.
- Ollama is optional and used only for LLM chat/benchmarks on the GPU.
- Linux/Windows support hardware detection and LLM fitting; Core ML paths fail cleanly off macOS.

## Quickstart — Search → Pull → Run

```bash
# 0. Hardware + honest scope + walkthrough
npulab system
npulab guide

# 1. Search
npulab search "whisper" --npu
npulab search "coreml" --remote            # live Hugging Face Hub
npulab fit --all                           # show all 401 models, nothing hidden

# 2. Pull
npulab pull fastvit-t8-coreml              # downloads apple/coreml-FastViT-T8 .mlpackage bundle
npulab pull llama3.2-3b                    # streams `ollama pull llama3.2:3b`

# 3. Run / benchmark
npulab run fastvit-t8-coreml --input ./photo.jpg     # real NPU inference on CPU_AND_NE
npulab bench-npu fastvit-t8-coreml --auto-path       # CPU_ONLY vs CPU_AND_GPU vs CPU_AND_NE + ANE speedup
npulab run llama3.2-3b --prompt "What is an NPU?"    # LLM answer via Ollama (GPU, not ANE)
npulab run llama3.2-3b                                # interactive chat REPL

# Picks by use case
npulab best npu-vision
npulab best npu-speech
npulab best cyber
npulab info fastvit-t8-coreml

# Interactive TUI (default: All Possible models)
npulab
```

### What gets run, honestly

| Model kind | How it runs |
|---|---|
| Core ML direct image model (FastViT, MobileNet, YOLO, DETR, DeepLab, Depth, Real-ESRGAN) | `npulab run <id> --input image.jpg` → real inference on `CPU_AND_NE` (or `--compute-unit CPU_ONLY / CPU_AND_GPU`) |
| Core ML pipeline / tokenizer model (WhisperKit, Stable Diffusion chunks, ANEMLL, text embeddings) | Use its official pipeline runtime for real inference; `npulab bench-npu <id> --auto-path` measures Core ML latency honestly |
| OpenVINO / QNN / Ryzen AI model | Requires Intel NPU / Qualcomm Hexagon / AMD XDNA vendor runtime; shown as `GPU fallback` on Apple Silicon and refused by `run` with a clear message |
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
| `?` | Keybindings help |
| `q` / `Esc` | Quit / close overlay |

### Fit filter & NPU vs GPU use cases

`Fit [f]` cycles four modes:

1. **All Possible** (default) — every model in the catalog (401), badged honestly (`Perfect`, `Good`, `Marginal`, `GPU fallback`, `CPU only`, `Too Tight`). Nothing hidden.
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
- Homebrew tap and crates.io publish
- 30-second demo GIF

## License

Licensed under either of Apache License, Version 2.0 or MIT license at your option (`MIT OR Apache-2.0`).
