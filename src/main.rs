use std::cmp::Ordering;
use std::collections::BTreeSet;
use std::io::IsTerminal;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;

use npulab::bench::{
    BenchRuntime, BenchStore, DEFAULT_BENCH_PROMPT, record_benchmark, run_benchmark,
};
use npulab::catalog::{Capability, Catalog};
use npulab::cli::{Cli, Commands, MinFit, SortBy, Target};
use npulab::download::{
    InstalledIndex, LiveHttpDownloadClient, default_models_dir, download_hf_artifact, ollama_pull,
};
use npulab::fit::FitLevel;
use npulab::hardware::{Overrides, SystemProfile};
use npulab::npu::bench::{NpuBenchStore, benchmark_npu_model, record_npu_benchmarks};
use npulab::npu::score::{
    NpuBenchLookup, NpuFitVerdict, RankedNpuModel, rank_npu_models, score_npu_model,
};
use npulab::npu::{ComputeUnit, NpuCatalog, RunKind, run_kind};
use npulab::output::{
    BestNpuOutput, BestOutput, DoctorOutput, GuideOutput, GuideStep, InfoOutput, NpuInfoOutput,
    NpuRunOutput, render_bench, render_bench_npu, render_best, render_best_npu, render_doctor,
    render_fit_csv, render_guide, render_info, render_npu_csv, render_npu_info, render_npu_run,
    render_npu_table, render_ranked_table, render_recommend, render_stack, render_system,
    render_unified_csv, render_unified_table,
};
use npulab::runtime::coreml::{LiveCoreMlInferRunner, LiveCoreMlRunner, infer_coreml};
use npulab::runtime::ollama;
use npulab::runtime::probe_runtimes;
use npulab::score::{RankedModel, rank_models, score_one};
use npulab::search_remote::{LiveHfSearchClient, SavedModelsStore, search_remote};
use npulab::stack::{StackProfile, build_stack};
use npulab::tui::TuiState;
use npulab::tui::theme::Theme;
use npulab::unified::{AccelFilter, CatalogRow, FitFilter, ProviderFilter, filter_rows};
use npulab::usecase::{UseCase, UseCases};

fn reject_overrides_for_measurement(cli: &Cli) -> Result<(), String> {
    let set = [
        ("--memory", cli.memory.is_some()),
        ("--ram", cli.ram.is_some()),
        ("--cpu-cores", cli.cpu_cores.is_some()),
        ("--bandwidth", cli.bandwidth.is_some()),
    ];
    let used: Vec<&str> = set.iter().filter(|(_, on)| *on).map(|(n, _)| *n).collect();
    if used.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "benchmarks must run on real hardware; remove {} (simulated values would be saved as measured)",
            used.join(", ")
        ))
    }
}

fn detect_profile(cli: &Cli) -> SystemProfile {
    let mut profile = SystemProfile::detect();
    profile.apply_overrides(&Overrides {
        memory_gb: cli.memory,
        ram_gb: cli.ram,
        cpu_cores: cli.cpu_cores,
        bandwidth_gbps: cli.bandwidth,
    });
    profile
}

fn find_npu_model<'a>(
    npu: &'a NpuCatalog,
    llm: &Catalog,
    query: &str,
) -> Option<&'a npulab::npu::NpuModel> {
    let query = query.trim();
    if let Some(model) = npu.get(&query.to_lowercase()) {
        return Some(model);
    }
    if llm.find(query).is_some_and(|model| {
        model.id.eq_ignore_ascii_case(query) || model.ollama_tag.eq_ignore_ascii_case(query)
    }) {
        return None;
    }
    npu.find(query)
}

fn print_json<T: serde::Serialize>(value: &T) -> Result<(), String> {
    let text = serde_json::to_string_pretty(value)
        .map_err(|e| format!("failed to serialize JSON: {e}"))?;
    println!("{text}");
    Ok(())
}

/// Build unified NPU + LLM + saved-remote catalog rows for this machine.
fn local_catalog_rows(profile: &SystemProfile, cli: &Cli) -> Result<Vec<CatalogRow>, String> {
    let npu_catalog = NpuCatalog::embedded()?;
    let npu_bench = NpuBenchStore::load_default().unwrap_or_default();
    let llm_catalog = Catalog::embedded()?;
    let profiles = UseCases::embedded()?;
    let llm_bench = BenchStore::load_default().unwrap_or_default();
    let saved_rows = SavedModelsStore::load(&SavedModelsStore::default_path())
        .map(|s| s.rows())
        .unwrap_or_default();
    let mut rows = npulab::unified::build_unified_rows(
        profile,
        &npu_catalog,
        &npu_bench,
        &llm_catalog,
        &profiles,
        &llm_bench,
        cli.max_context,
        &saved_rows,
    );
    let installed = InstalledIndex::detect_live(&default_models_dir(), &cli.ollama_url);
    installed.mark_rows(&mut rows);
    Ok(rows)
}

fn build_guide(
    profile: &SystemProfile,
    runtimes: &npulab::runtime::RuntimeStatus,
    model: Option<&str>,
    catalog: &Catalog,
    npu_catalog: &NpuCatalog,
) -> GuideOutput {
    let npu = &profile.npu;
    let hardware = format!(
        "{} ({}) · NPU: {} — {}{} · Core ML: {} · GPU (LLM path): {} ({} · {:.0} GB pool · {:.0} GB/s) · Ollama: {}",
        profile.chip_name,
        profile.arch,
        npu.vendor.label(),
        npu.name,
        npu.tops
            .map(|t| format!(" ({t:.0} TOPS)"))
            .unwrap_or_default(),
        if npu.coreml_available {
            "available"
        } else {
            "unavailable"
        },
        profile.gpu_name,
        profile.backend.label(),
        profile.vram_pool_gb,
        profile.memory_bandwidth_gbps,
        match &runtimes.ollama_version {
            Some(v) => format!("{v} ({} models)", runtimes.ollama_models),
            None => "not running".to_string(),
        }
    );
    let scope_note = "Ollama/llama.cpp LLM chat runs on the GPU (Metal/CUDA/ROCm), NOT the Neural Engine. NPU-native models (Core ML / OpenVINO / QNN / Ryzen AI) can target the NPU and are scored with honest execution paths.".to_string();
    let steps = vec![
        GuideStep {
            title: "Search — local curated catalog (246 models) or live Hugging Face Hub".to_string(),
            commands: vec![
                "npulab search \"whisper\"".to_string(),
                "npulab search \"whisper\" --remote".to_string(),
                "npulab search \"detection\" --npu --fit laptop".to_string(),
            ],
            note: "TUI: press / for local search, S to search Hugging Face, f toggles Fit (All Possible ⇄ Fits Laptop ⇄ My NPU Native ⇄ Perfect).".to_string(),
        },
        GuideStep {
            title: "Download — Hugging Face bundle for NPU models, Ollama pull for LLMs".to_string(),
            commands: vec![
                "npulab pull fastvit-t8-coreml".to_string(),
                "npulab pull qwen2.5-coder-7b".to_string(),
            ],
            note: "NPU bundles (.mlpackage/.mlmodelc) land in ~/.cache/npulab/models/<org>--<repo>; LLM ids stream `ollama pull <tag>`.".to_string(),
        },
        GuideStep {
            title: "Run / benchmark — real inference on real input, or Core ML speed test".to_string(),
            commands: vec![
                "npulab run fastvit-t8-coreml --input ./dog.jpg".to_string(),
                "npulab run llama3.2-3b --prompt \"Explain what an NPU is in one sentence\"".to_string(),
                "npulab bench-npu fastvit-t8-coreml --auto-path".to_string(),
            ],
            note: "run performs real Core ML image inference on CPU_AND_NE for direct models and real Ollama chat for LLMs; pipeline models (WhisperKit/SD/ANEMLL) and non-Apple NPU runtimes get an honest official-runtime command. bench-npu measures CPU_ONLY vs CPU_AND_GPU vs CPU_AND_NE; LLM chat stays on the GPU.".to_string(),
        },
    ];

    let mut model_commands = Vec::new();
    let mut model_note = None;
    if let Some(q) = model {
        if let Some(m) = find_npu_model(npu_catalog, catalog, q) {
            model_commands.push(format!("npulab pull {}", m.id));
            match run_kind(m) {
                RunKind::Direct => {
                    model_commands.push(format!("npulab run {} --input ./your-image.jpg", m.id));
                    model_commands.push(format!("npulab bench-npu {} --auto-path", m.id));
                }
                RunKind::Pipeline => {
                    model_commands.push(format!("npulab bench-npu {} --auto-path", m.id));
                    model_commands.push(format!("npulab info {}", m.id));
                }
                RunKind::ThirdParty => {
                    model_commands.push(format!("npulab info {}", m.id));
                }
            }
            model_note = Some(format!(
                "NPU-native {} model via {} (ANE: {}, run kind: {}). Pull downloads the bundle from {}. {}",
                m.task.id(),
                m.framework.label(),
                m.ane_supported.label(),
                run_kind(m).label(),
                if m.hf_repo.is_empty() {
                    "Hugging Face"
                } else {
                    &m.hf_repo
                },
                match run_kind(m) {
                    RunKind::Direct =>
                        "run performs real image inference on Core ML; bench-npu measures CPU_ONLY / CPU_AND_GPU / CPU_AND_NE.",
                    RunKind::Pipeline =>
                        "Pipeline/tokenizer model: use its official runtime for real inference; bench-npu measures latency.",
                    RunKind::ThirdParty =>
                        "Third-party NPU runtime only — not runnable on this host.",
                }
            ));
        } else if let Some(m) = catalog.find(q) {
            model_commands.push(format!("npulab pull {}", m.id));
            model_commands.push(format!(
                "npulab run {} --prompt \"Explain what an NPU is in one sentence\"",
                m.id
            ));
            model_commands.push(format!("ollama run {}", m.ollama_tag));
            model_commands.push(format!("npulab bench {}", m.id));
            model_note = Some(format!(
                "LLM model — runs on the GPU via Ollama/llama.cpp, NOT the Neural Engine (ollama tag {}). `npulab run` streams a real answer from Ollama (or interactive chat without --prompt).",
                m.ollama_tag
            ));
        } else if q.contains('/') {
            model_commands.push(format!("npulab pull {q}"));
            model_commands.push(format!("npulab search \"{q}\" --remote"));
            model_note = Some(
                "Treating as a Hugging Face repo; pull downloads the runnable NPU bundle if one is found."
                    .to_string(),
            );
        } else {
            model_note = Some(format!(
                "Model {q:?} not found in local catalogs. Try `npulab search \"{q}\" --remote`."
            ));
        }
    }

    GuideOutput {
        title: "NPU LAB — how to search, download and run a model".to_string(),
        scope_note,
        hardware,
        steps,
        model_commands,
        model_note,
    }
}

fn npu_sort_cmp(a: &RankedNpuModel, b: &RankedNpuModel) -> Ordering {
    let a_run = a.verdict.is_runnable();
    let b_run = b.verdict.is_runnable();
    match (a_run, b_run) {
        (false, true) => return Ordering::Greater,
        (true, false) => return Ordering::Less,
        _ => {}
    }
    b.score
        .composite
        .partial_cmp(&a.score.composite)
        .unwrap_or(Ordering::Equal)
        .then_with(|| {
            a.score
                .latency_ms
                .partial_cmp(&b.score.latency_ms)
                .unwrap_or(Ordering::Equal)
        })
        .then_with(|| a.model_id.cmp(&b.model_id))
}

/// Score NPU catalog rows for `fit --npu` / overall NPU rankings.
fn score_npu_fit_rows(
    catalog: &NpuCatalog,
    profile: &SystemProfile,
    bench: &dyn NpuBenchLookup,
    target: Target,
    ane_only: bool,
    task_filter: Option<&str>,
) -> Vec<RankedNpuModel> {
    let fp = profile.fingerprint();
    let mut rows: Vec<RankedNpuModel> = catalog
        .models()
        .iter()
        .filter(|m| !ane_only || m.ane_yes())
        .filter(|m| match task_filter {
            Some(t) => m.task.id().eq_ignore_ascii_case(t.trim()),
            None => true,
        })
        .filter(|m| match target {
            Target::Npu(uc) => m.score_for(uc) > 0.0,
            _ => true,
        })
        .map(|m| {
            let uc = match target {
                Target::Npu(uc) => uc,
                _ => m.npu_use_case,
            };
            score_npu_model(m, profile, uc, bench, &fp)
        })
        .collect();
    rows.sort_by(npu_sort_cmp);
    rows
}

fn build_tui_state(cli: &Cli) -> Result<TuiState, String> {
    let profile = detect_profile(cli);
    let runtimes = probe_runtimes(&cli.ollama_url, &cli.llamacpp_url);
    let catalog = Catalog::embedded()?;
    let profiles = UseCases::embedded()?;
    let bench = BenchStore::load_default().unwrap_or_default();
    let npu_bench = NpuBenchStore::load_default().unwrap_or_default();
    let theme = if let Some(raw) = &cli.theme {
        raw.parse::<Theme>()
            .map_err(|e| format!("invalid --theme: {e}"))?
    } else {
        Theme::load()
    };
    let mut state =
        TuiState::new_unified(profile, runtimes, catalog, profiles, bench, cli.max_context);
    state.set_npu_bench(npu_bench);
    let profile = state.profile.clone();
    let rows = local_catalog_rows(&profile, cli)?;
    state.set_unified_rows(rows);
    state.set_theme(theme);
    Ok(state)
}

fn print_non_tty_summary(cli: &Cli) -> Result<(), String> {
    let profile = detect_profile(cli);
    let runtimes = probe_runtimes(&cli.ollama_url, &cli.llamacpp_url);
    let npu = &profile.npu;
    let ollama = match &runtimes.ollama_version {
        Some(v) => format!("{v} ({} models)", runtimes.ollama_models),
        None => "not running".to_string(),
    };
    if cli.json {
        print_json(&serde_json::json!({
            "fingerprint": profile.fingerprint(),
            "npu": npu,
            "hardware": profile,
            "runtimes": runtimes,
        }))?;
    } else {
        println!(
            "npulab {} — NPU: {}{} · GPU (LLM path): {} ({}) · RAM {:.0} GB · Ollama: {} · llama.cpp: {}",
            npulab::VERSION,
            npu.vendor.label(),
            npu.tops
                .map(|t| format!(" ({t:.0} TOPS)"))
                .unwrap_or_default(),
            profile.gpu_name,
            profile.backend.label(),
            profile.ram_total_gb,
            ollama,
            if runtimes.llamacpp_running {
                "running"
            } else {
                "not running"
            }
        );
        println!(
            "Run `npulab best npu` or `npulab best chat` in a terminal for the interactive TUI."
        );
    }
    Ok(())
}

fn run(cli: &Cli) -> Result<(), String> {
    let Some(command) = &cli.command else {
        if std::io::stdout().is_terminal() {
            let state = build_tui_state(cli)?;
            return npulab::tui::runner::run_tui(state);
        }
        return print_non_tty_summary(cli);
    };

    if let Some(raw) = &cli.theme {
        raw.parse::<Theme>()
            .map_err(|e| format!("invalid --theme: {e}"))?;
    }

    let catalog = Catalog::embedded()?;
    let profiles = UseCases::embedded()?;

    match command {
        Commands::Search {
            query,
            remote,
            npu,
            llm,
            fit,
            save,
            limit,
        } => {
            if save.is_some() && !*remote {
                return Err(
                    "--save requires --remote (search live Hugging Face results first)".to_string(),
                );
            }
            let profile = detect_profile(cli);
            let fit_filter = FitFilter::parse(fit)?;
            let accel = if *npu {
                AccelFilter::Npu
            } else if *llm {
                AccelFilter::LlmGpu
            } else {
                AccelFilter::All
            };
            let local = local_catalog_rows(&profile, cli)?;
            let mut matching: Vec<CatalogRow> =
                filter_rows(&local, fit_filter, accel, ProviderFilter::All, query)
                    .into_iter()
                    .cloned()
                    .collect();
            let mut saved_note = None;
            if *remote {
                let existing: BTreeSet<String> = local.iter().map(|r| r.id.clone()).collect();
                let discovered = search_remote(
                    query,
                    (*limit).max(1),
                    &LiveHfSearchClient,
                    &profile,
                    &existing,
                )?;
                if let Some(save_id) = save {
                    if let Some(found) = discovered
                        .iter()
                        .find(|d| d.row.id == *save_id || d.repo_id == *save_id)
                    {
                        let path = SavedModelsStore::default_path();
                        let mut store =
                            SavedModelsStore::load(&path).unwrap_or_else(|_| SavedModelsStore {
                                path: path.clone(),
                                models: Vec::new(),
                            });
                        store.add(found.clone());
                        store.save()?;
                        saved_note = Some(format!("Saved {} to {}", found.repo_id, path.display()));
                    } else {
                        return Err(format!(
                            "--save target {save_id:?} not found in remote results"
                        ));
                    }
                }
                let remote_rows: Vec<CatalogRow> = discovered.into_iter().map(|d| d.row).collect();
                let mut filtered_remote: Vec<CatalogRow> =
                    filter_rows(&remote_rows, fit_filter, accel, ProviderFilter::All, "")
                        .into_iter()
                        .cloned()
                        .collect();
                // An explicit remote search shows live matches before filling with local ones.
                filtered_remote.append(&mut matching);
                matching = filtered_remote;
            }
            matching.truncate(*limit);
            if cli.json {
                print_json(&matching)?;
            } else {
                println!(
                    "{} models · filter: Fit={}{}{}",
                    matching.len(),
                    fit_filter.label(),
                    if *remote { " · remote HF search" } else { "" },
                    if *npu {
                        " · NPU only"
                    } else if *llm {
                        " · LLM/GPU only"
                    } else {
                        ""
                    }
                );
                print!("{}", render_unified_table(&matching));
                if let Some(note) = saved_note {
                    println!("{note}");
                }
            }
            Ok(())
        }

        Commands::Pull { model, artifact } => {
            let npu_catalog = NpuCatalog::embedded()?;
            if let Some(m) = find_npu_model(&npu_catalog, &catalog, model) {
                if m.hf_repo.is_empty() {
                    return Err(format!(
                        "NPU model {} has no hf_repo metadata; pass an explicit org/repo instead",
                        m.id
                    ));
                }
                let pulled = download_hf_artifact(
                    &m.hf_repo,
                    artifact.as_deref().or(m.hf_artifact.as_deref()),
                    &default_models_dir(),
                    &LiveHttpDownloadClient,
                )?;
                if cli.json {
                    print_json(&pulled)?;
                } else {
                    println!(
                        "Downloaded {} → {}\nFiles: {}\nNext: npulab bench-npu {} --auto-path",
                        pulled.repo_id,
                        pulled.local_dir,
                        pulled.files.len(),
                        m.id
                    );
                }
                return Ok(());
            }
            if let Some(m) = catalog.find(model) {
                if artifact.is_some() {
                    return Err(
                        "--artifact is only supported for Hugging Face Core ML downloads".into(),
                    );
                }
                ollama_pull(&m.ollama_tag, &cli.ollama_url)?;
                if cli.json {
                    print_json(&serde_json::json!({
                        "model_id": m.id,
                        "ollama_tag": m.ollama_tag,
                        "runtime": "ollama",
                        "pulled": true,
                    }))?;
                } else {
                    println!(
                        "Pulled {} via Ollama.\nNext: ollama run {}",
                        m.ollama_tag, m.ollama_tag
                    );
                }
                return Ok(());
            }
            if model.contains('/') {
                let pulled = download_hf_artifact(
                    model,
                    artifact.as_deref(),
                    &default_models_dir(),
                    &LiveHttpDownloadClient,
                )?;
                if cli.json {
                    print_json(&pulled)?;
                } else {
                    println!(
                        "Downloaded {} → {}\nFiles: {}",
                        pulled.repo_id,
                        pulled.local_dir,
                        pulled.files.len()
                    );
                    if let Some(entry) = &pulled.entry_path {
                        println!("Entry: {entry}");
                    }
                }
                return Ok(());
            }
            Err(format!(
                "model not found: {model:?} (use `npulab search {model}` or pass an org/repo)"
            ))
        }

        Commands::Guide { model } => {
            let profile = detect_profile(cli);
            let runtimes = probe_runtimes(&cli.ollama_url, &cli.llamacpp_url);
            let npu_catalog = NpuCatalog::embedded()?;
            let out = build_guide(
                &profile,
                &runtimes,
                model.as_deref(),
                &catalog,
                &npu_catalog,
            );
            if cli.json {
                print_json(&out)?;
            } else {
                print!("{}", render_guide(&out));
            }
            Ok(())
        }

        Commands::Stack {
            profile: stack_profile,
        } => {
            let sp = StackProfile::parse(stack_profile)?;
            let profile_hw = detect_profile(cli);
            let npu_catalog = NpuCatalog::embedded()?;
            let llm_bench = BenchStore::load_default().unwrap_or_default();
            let npu_bench = NpuBenchStore::load_default().unwrap_or_default();
            let plan = build_stack(
                &profile_hw,
                sp,
                &npu_catalog,
                &catalog,
                &profiles,
                &llm_bench,
                &npu_bench,
                cli.max_context,
            );
            if cli.json {
                print_json(&plan)?;
            } else {
                print!("{}", render_stack(&plan));
            }
            Ok(())
        }

        Commands::Run {
            model,
            input,
            prompt,
            compute_unit,
            demo,
            warmup,
        } => {
            let unit = ComputeUnit::parse(compute_unit)?;
            let npu_catalog = NpuCatalog::embedded()?;
            let profile = detect_profile(cli);

            if let Some(found) = find_npu_model(&npu_catalog, &catalog, model) {
                let kind = run_kind(found);
                match kind {
                    RunKind::ThirdParty => {
                        return Err(format!(
                            "{} ({}) is a third-party NPU model ({}) — it cannot run on this host's runtime. Use the vendor runtime (OpenVINO / QNN / Ryzen AI) on matching hardware, or `npulab bench-npu` only supports Apple Core ML.",
                            found.name,
                            found.id,
                            found.framework.label()
                        ));
                    }
                    RunKind::Pipeline => {
                        return Err(format!(
                            "{} ({}) is a multi-component pipeline/tokenizer model — generic single-model inference is not supported. Use its official runtime (WhisperKit / ml-stable-diffusion / ANEMLL / vendor pipeline), or run `npulab bench-npu {} --auto-path` for Core ML latency.",
                            found.name, found.id, found.id
                        ));
                    }
                    RunKind::Direct => {}
                }

                let idx = InstalledIndex::detect_live(&default_models_dir(), &cli.ollama_url);
                let repo_key = if found.hf_repo.is_empty() {
                    found.id.clone()
                } else {
                    found.hf_repo.clone()
                };
                let resolved = idx
                    .resolve_auto_path(&repo_key)
                    .or_else(|| idx.resolve_auto_path(&found.id))
                    .ok_or_else(|| {
                        format!(
                            "model {} is not downloaded; run `npulab pull {}` first",
                            found.id, found.id
                        )
                    })?;

                if *demo {
                    let records = benchmark_npu_model(
                        &profile,
                        &found.id,
                        &resolved,
                        &ComputeUnit::ALL,
                        20,
                        *warmup,
                        &LiveCoreMlRunner,
                    )?;
                    let path = NpuBenchStore::default_path();
                    let mut store = NpuBenchStore::load(&path).unwrap_or_else(|_| NpuBenchStore {
                        path: path.clone(),
                        records: Vec::new(),
                    });
                    record_npu_benchmarks(&mut store, records.clone())?;
                    if cli.json {
                        print_json(&records)?;
                    } else {
                        print!(
                            "{}",
                            render_bench_npu(&records, &path.display().to_string())
                        );
                    }
                    return Ok(());
                }

                let input_path = input
                    .as_deref()
                    .ok_or_else(|| {
                        format!(
                            "--input <image> is required to run {} (or use --demo for synthetic smoke test)",
                            found.id
                        )
                    })?;
                let result = infer_coreml(
                    &resolved,
                    PathBuf::from(input_path).as_path(),
                    unit,
                    *warmup,
                    &LiveCoreMlInferRunner,
                )?;
                let out = NpuRunOutput {
                    model_id: found.id.clone(),
                    name: found.name.clone(),
                    input: input_path.to_string(),
                    compute_unit: result.compute_unit,
                    latency_ms: result.latency_ms,
                    iterations: result.iterations,
                    outputs: result.outputs,
                };
                if cli.json {
                    print_json(&out)?;
                } else {
                    print!("{}", render_npu_run(&out));
                }
                return Ok(());
            }

            if let Some(found) = catalog.find(model) {
                let models = ollama::list_models(&cli.ollama_url).map_err(|e| {
                    format!(
                        "Ollama is not reachable at {} ({e}); start Ollama (`ollama serve`) or pass --ollama-url",
                        cli.ollama_url
                    )
                })?;
                let tag = &found.ollama_tag;
                let installed = models.iter().any(|m| {
                    m.name == *tag
                        || m.name == format!("{tag}:latest")
                        || m.name == tag.split(':').next().unwrap_or(tag)
                });
                if !installed {
                    return Err(format!(
                        "{} ({}) is not pulled in Ollama. Run `npulab pull {}` first (ollama tag {}). If that pull fails, this model may not exist in Ollama's registry — use llama.cpp/MLX for raw Hugging Face GGUF.",
                        found.name, found.id, found.id, tag
                    ));
                }
                match prompt {
                    Some(p) => {
                        let response = ollama::generate_text(&cli.ollama_url, tag, p, 300)?;
                        if cli.json {
                            print_json(&serde_json::json!({
                                "model_id": found.id,
                                "ollama_tag": tag,
                                "prompt": p,
                                "response": response,
                                "runtime": "ollama",
                                "execution": "GPU (not the Neural Engine)",
                            }))?;
                        } else {
                            println!("{response}");
                        }
                    }
                    None => {
                        use std::io::Write;
                        println!(
                            "npulab chat — {} ({tag}) via Ollama on GPU (not the Neural Engine). Ctrl-D to exit.",
                            found.name
                        );
                        let stdin = std::io::stdin();
                        for line in stdin.lines() {
                            let line = line.map_err(|e| format!("stdin read error: {e}"))?;
                            let q = line.trim();
                            if q.is_empty() {
                                continue;
                            }
                            let response = ollama::generate_text(&cli.ollama_url, tag, q, 300)?;
                            println!("{response}\n");
                            let _ = std::io::stdout().flush();
                        }
                    }
                }
                return Ok(());
            }

            Err(format!(
                "model not found: {model:?} (search with `npulab search {model}`, or pass an NPU/LLM catalog id)"
            ))
        }
        Commands::System => {
            let profile = detect_profile(cli);
            let runtimes = probe_runtimes(&cli.ollama_url, &cli.llamacpp_url);
            if cli.json {
                print_json(&serde_json::json!({
                    "fingerprint": profile.fingerprint(),
                    "npu": profile.npu,
                    "npu_catalog_models": NpuCatalog::embedded()?.len(),
                    "hardware": profile,
                    "runtimes": runtimes,
                }))?;
            } else {
                print!("{}", render_system(&profile, &runtimes));
            }
            Ok(())
        }

        Commands::Best { target, limit } => {
            let profile = detect_profile(cli);
            let limit = (*limit).max(1);
            match target {
                Target::Llm(use_case) => {
                    let store = BenchStore::load_default().unwrap_or_default();
                    let ranked: Vec<RankedModel> = rank_models(
                        &catalog,
                        &profile,
                        &profiles,
                        *use_case,
                        &store,
                        cli.max_context,
                    )
                    .into_iter()
                    .filter(|r| r.fit.verdict.is_runnable())
                    .take(limit)
                    .collect();
                    if cli.json {
                        let out = BestOutput {
                            use_case: *use_case,
                            use_case_name: use_case.label().to_string(),
                            hardware: profile,
                            best: ranked.first().cloned(),
                            runner_ups: ranked.iter().skip(1).cloned().collect(),
                        };
                        print_json(&out)?;
                    } else {
                        print!("{}", render_best(*use_case, &ranked, &profile));
                    }
                }
                Target::Npu(npu_uc) => {
                    let npu_catalog = NpuCatalog::embedded()?;
                    let store = NpuBenchStore::load_default().unwrap_or_default();
                    let ranked: Vec<RankedNpuModel> =
                        rank_npu_models(&npu_catalog, &profile, *npu_uc, &store, false)
                            .into_iter()
                            .filter(|r| r.verdict.is_runnable())
                            .take(limit)
                            .collect();
                    if cli.json {
                        let out = BestNpuOutput {
                            use_case: npu_uc.cli_slug().to_string(),
                            use_case_name: npu_uc.label().to_string(),
                            hardware: profile,
                            best: ranked.first().cloned(),
                            runner_ups: ranked.iter().skip(1).cloned().collect(),
                        };
                        print_json(&out)?;
                    } else {
                        print!("{}", render_best_npu(npu_uc.cli_slug(), &ranked, &profile));
                    }
                }
                Target::NpuOverall => {
                    let npu_catalog = NpuCatalog::embedded()?;
                    let store = NpuBenchStore::load_default().unwrap_or_default();
                    let ranked: Vec<RankedNpuModel> = score_npu_fit_rows(
                        &npu_catalog,
                        &profile,
                        &store,
                        Target::NpuOverall,
                        false,
                        None,
                    )
                    .into_iter()
                    .filter(|r| r.verdict.is_runnable())
                    .take(limit)
                    .collect();
                    if cli.json {
                        let out = BestNpuOutput {
                            use_case: "npu".to_string(),
                            use_case_name: "NPU".to_string(),
                            hardware: profile,
                            best: ranked.first().cloned(),
                            runner_ups: ranked.iter().skip(1).cloned().collect(),
                        };
                        print_json(&out)?;
                    } else {
                        print!("{}", render_best_npu("NPU", &ranked, &profile));
                    }
                }
            }
            Ok(())
        }

        Commands::Recommend {
            use_case,
            min_fit,
            tool_use,
            ane_only,
            limit,
        } => {
            let profile = detect_profile(cli);
            match use_case {
                Target::Llm(uc) => {
                    let store = BenchStore::load_default().unwrap_or_default();
                    let rows: Vec<RankedModel> =
                        rank_models(&catalog, &profile, &profiles, *uc, &store, cli.max_context)
                            .into_iter()
                            .filter(|r| r.fit.verdict.is_runnable())
                            .filter(|r| match min_fit {
                                MinFit::Perfect => r.fit.verdict == FitLevel::Perfect,
                                MinFit::Good => {
                                    r.fit.verdict == FitLevel::Perfect
                                        || r.fit.verdict == FitLevel::Good
                                }
                                MinFit::Marginal => true,
                            })
                            .filter(|r| {
                                if *tool_use {
                                    catalog
                                        .get(&r.model_id)
                                        .map(|m| m.has_capability(Capability::ToolUse))
                                        .unwrap_or(false)
                                } else {
                                    true
                                }
                            })
                            .take(*limit)
                            .collect();
                    if cli.json {
                        print_json(&rows)?;
                    } else {
                        print!("{}", render_recommend(*uc, &rows));
                    }
                }
                Target::Npu(npu_uc) => {
                    let npu_catalog = NpuCatalog::embedded()?;
                    let store = NpuBenchStore::load_default().unwrap_or_default();
                    let rows: Vec<RankedNpuModel> =
                        rank_npu_models(&npu_catalog, &profile, *npu_uc, &store, *ane_only)
                            .into_iter()
                            .filter(|r| r.verdict.is_runnable())
                            .filter(|r| match min_fit {
                                MinFit::Perfect => r.verdict == NpuFitVerdict::Perfect,
                                MinFit::Good => {
                                    r.verdict == NpuFitVerdict::Perfect
                                        || r.verdict == NpuFitVerdict::Good
                                }
                                MinFit::Marginal => true,
                            })
                            .take(*limit)
                            .collect();
                    if cli.json {
                        print_json(&rows)?;
                    } else {
                        print!("{}", render_npu_table(&rows));
                    }
                }
                Target::NpuOverall => {
                    let npu_catalog = NpuCatalog::embedded()?;
                    let store = NpuBenchStore::load_default().unwrap_or_default();
                    let rows: Vec<RankedNpuModel> = score_npu_fit_rows(
                        &npu_catalog,
                        &profile,
                        &store,
                        Target::NpuOverall,
                        *ane_only,
                        None,
                    )
                    .into_iter()
                    .filter(|r| r.verdict.is_runnable())
                    .filter(|r| match min_fit {
                        MinFit::Perfect => r.verdict == NpuFitVerdict::Perfect,
                        MinFit::Good => {
                            r.verdict == NpuFitVerdict::Perfect || r.verdict == NpuFitVerdict::Good
                        }
                        MinFit::Marginal => true,
                    })
                    .take(*limit)
                    .collect();
                    if cli.json {
                        print_json(&rows)?;
                    } else {
                        print!("{}", render_npu_table(&rows));
                    }
                }
            }
            Ok(())
        }

        Commands::Fit {
            limit,
            perfect,
            sort,
            csv,
            use_case,
            npu,
            task,
            ane_only,
            fit,
            all,
        } => {
            let profile = detect_profile(cli);
            let unified_filter = if *all {
                Some(FitFilter::AllPossible)
            } else {
                fit.as_deref().map(FitFilter::parse).transpose()?
            };
            if let Some(ff) = unified_filter {
                let mut all_rows = local_catalog_rows(&profile, cli)?;
                let accel = if *npu
                    || *ane_only
                    || task.is_some()
                    || matches!(use_case, Some(Target::Npu(_) | Target::NpuOverall))
                {
                    AccelFilter::Npu
                } else if matches!(use_case, Some(Target::Llm(_))) {
                    AccelFilter::LlmGpu
                } else {
                    AccelFilter::All
                };
                if let (AccelFilter::LlmGpu, Some(Target::Llm(uc))) = (accel, use_case) {
                    let store = BenchStore::load_default().unwrap_or_default();
                    for row in all_rows
                        .iter_mut()
                        .filter(|r| r.source == npulab::unified::RowSource::LlmCatalog)
                    {
                        if let Some(model) = catalog.get(&row.id) {
                            let ranked =
                                score_one(model, &profile, &profiles, *uc, &store, cli.max_context);
                            *row = npulab::unified::row_from_llm(
                                model,
                                &ranked,
                                uc.id(),
                                row.installed,
                            );
                        }
                    }
                }
                let mut rows: Vec<CatalogRow> =
                    filter_rows(&all_rows, ff, accel, ProviderFilter::All, "")
                        .into_iter()
                        .cloned()
                        .collect();
                if *ane_only {
                    rows.retain(|r| r.native_on_host_npu);
                }
                if *perfect {
                    rows.retain(|r| r.fit_badge == "Perfect");
                }
                if let Some(task) = task {
                    rows.retain(|r| r.ctx_or_input.eq_ignore_ascii_case(task.trim()));
                }
                match use_case {
                    Some(Target::Npu(uc)) => rows.retain(|r| r.use_case == uc.id()),
                    Some(Target::Llm(uc)) if accel == AccelFilter::LlmGpu => {
                        rows.retain(|r| r.use_case == uc.id())
                    }
                    _ => {}
                }
                rows.sort_by(|a, b| {
                    b.runnable_on_host
                        .cmp(&a.runnable_on_host)
                        .then_with(|| match sort {
                            SortBy::Score => Ordering::Equal,
                            // Scores normalize unlike units (tokens/s and inferences/s).
                            SortBy::Tps => b.speed_score.total_cmp(&a.speed_score),
                            SortBy::Mem => a.mem_pct.total_cmp(&b.mem_pct),
                        })
                        .then_with(|| b.score.total_cmp(&a.score))
                        .then_with(|| a.id.cmp(&b.id))
                });
                rows.truncate(*limit);
                if cli.json {
                    print_json(&rows)?;
                } else if *csv {
                    print!("{}", render_unified_csv(&rows));
                } else {
                    let hidden = all_rows.len().saturating_sub(rows.len());
                    println!(
                        "{} / {} models shown · Fit={}{}",
                        rows.len(),
                        all_rows.len(),
                        ff.label(),
                        if hidden > 0 {
                            format!(" · {hidden} hidden (use --fit all to show everything)")
                        } else {
                            String::new()
                        }
                    );
                    print!("{}", render_unified_table(&rows));
                }
                return Ok(());
            }
            let npu_mode = *npu
                || *ane_only
                || task.is_some()
                || matches!(use_case, Some(Target::Npu(_) | Target::NpuOverall));
            if npu_mode {
                let npu_catalog = NpuCatalog::embedded()?;
                let store = NpuBenchStore::load_default().unwrap_or_default();
                let target = match use_case {
                    Some(Target::Npu(uc)) => Target::Npu(*uc),
                    _ => Target::NpuOverall,
                };
                let mut rows = score_npu_fit_rows(
                    &npu_catalog,
                    &profile,
                    &store,
                    target,
                    *ane_only,
                    task.as_deref(),
                );
                if *perfect {
                    rows.retain(|r| r.verdict == NpuFitVerdict::Perfect);
                }
                if *sort != SortBy::Score {
                    rows.sort_by(|a, b| {
                        let a_run = a.verdict.is_runnable();
                        let b_run = b.verdict.is_runnable();
                        if a_run != b_run {
                            return b_run.cmp(&a_run);
                        }
                        match sort {
                            SortBy::Tps => b
                                .score
                                .throughput_ips
                                .partial_cmp(&a.score.throughput_ips)
                                .unwrap_or(Ordering::Equal),
                            SortBy::Mem => a
                                .memory_mb
                                .partial_cmp(&b.memory_mb)
                                .unwrap_or(Ordering::Equal),
                            SortBy::Score => Ordering::Equal,
                        }
                        .then_with(|| {
                            b.score
                                .composite
                                .partial_cmp(&a.score.composite)
                                .unwrap_or(Ordering::Equal)
                        })
                        .then_with(|| a.model_id.cmp(&b.model_id))
                    });
                }
                rows.truncate(*limit);
                if cli.json {
                    print_json(&rows)?;
                } else if *csv {
                    print!("{}", render_npu_csv(&rows));
                } else {
                    print!("{}", render_npu_table(&rows));
                }
                return Ok(());
            }

            let uc = match use_case {
                Some(Target::Llm(uc)) => *uc,
                None => UseCase::General,
                _ => return Err("invalid LLM use case".to_string()),
            };
            let store = BenchStore::load_default().unwrap_or_default();
            let mut rows = rank_models(&catalog, &profile, &profiles, uc, &store, cli.max_context);
            if *perfect {
                rows.retain(|r| r.fit.verdict == FitLevel::Perfect);
            }
            if *sort != SortBy::Score {
                rows.sort_by(|a, b| {
                    let a_run = a.fit.verdict.is_runnable();
                    let b_run = b.fit.verdict.is_runnable();
                    if a_run != b_run {
                        return b_run.cmp(&a_run);
                    }
                    match sort {
                        SortBy::Tps => b
                            .score
                            .tps
                            .partial_cmp(&a.score.tps)
                            .unwrap_or(Ordering::Equal)
                            .then_with(|| {
                                b.score
                                    .composite
                                    .partial_cmp(&a.score.composite)
                                    .unwrap_or(Ordering::Equal)
                            }),
                        SortBy::Mem => a
                            .fit
                            .required_gb
                            .partial_cmp(&b.fit.required_gb)
                            .unwrap_or(Ordering::Equal)
                            .then_with(|| {
                                b.score
                                    .composite
                                    .partial_cmp(&a.score.composite)
                                    .unwrap_or(Ordering::Equal)
                            }),
                        SortBy::Score => Ordering::Equal,
                    }
                    .then_with(|| a.model_id.cmp(&b.model_id))
                });
            }
            rows.truncate(*limit);
            if cli.json {
                print_json(&rows)?;
            } else if *csv {
                print!("{}", render_fit_csv(&rows));
            } else {
                print!("{}", render_ranked_table(&rows));
            }
            Ok(())
        }

        Commands::Info { model, use_case } => {
            let profile = detect_profile(cli);
            let npu_catalog = NpuCatalog::embedded()?;
            if let Some(found) = find_npu_model(&npu_catalog, &catalog, model) {
                let store = NpuBenchStore::load_default().unwrap_or_default();
                let uc = match use_case {
                    Target::Npu(uc) => *uc,
                    _ => found.npu_use_case,
                };
                let ranked = score_npu_model(found, &profile, uc, &store, &profile.fingerprint());
                let out = NpuInfoOutput {
                    use_case: uc.cli_slug().to_string(),
                    hardware: profile,
                    model: found.clone(),
                    ranked,
                };
                if cli.json {
                    print_json(&out)?;
                } else {
                    print!("{}", render_npu_info(&out));
                }
                return Ok(());
            }

            let store = BenchStore::load_default().unwrap_or_default();
            let found = catalog.find(model).ok_or_else(|| {
                format!(
                    "model not found: {model:?} (try `npulab fit` or `npulab fit --npu` to list models)"
                )
            })?;
            let llm_uc = match use_case {
                Target::Llm(uc) => *uc,
                _ => UseCase::General,
            };
            let ranked = score_one(found, &profile, &profiles, llm_uc, &store, cli.max_context);
            let out = InfoOutput {
                use_case: llm_uc,
                hardware: profile,
                model: found.clone(),
                ranked,
            };
            if cli.json {
                print_json(&out)?;
            } else {
                print!("{}", render_info(&out));
            }
            Ok(())
        }

        Commands::Bench {
            model,
            endpoint,
            prompt,
            runtime,
            use_case,
        } => {
            reject_overrides_for_measurement(cli)?;
            let rt = BenchRuntime::parse(runtime)?;
            let profile = detect_profile(cli);
            let found = catalog
                .find(model)
                .ok_or_else(|| format!("model not found: {model:?}"))?;
            let uc = profiles.get(*use_case);
            let fit = npulab::fit::fit_model(found, &profile, uc, cli.max_context);
            let url = endpoint.clone().unwrap_or_else(|| match rt {
                BenchRuntime::Ollama => cli.ollama_url.clone(),
                BenchRuntime::LlamaCpp => cli.llamacpp_url.clone(),
            });
            let prompt_text = prompt.as_deref().unwrap_or(DEFAULT_BENCH_PROMPT);
            let record = run_benchmark(
                &profile,
                found,
                fit.quantization,
                fit.context,
                rt,
                &url,
                prompt_text,
            )?;
            let path = BenchStore::default_path();
            let mut store = BenchStore::load(&path).unwrap_or_else(|_| BenchStore {
                path: path.clone(),
                records: Vec::new(),
            });
            record_benchmark(&mut store, record.clone())?;
            if cli.json {
                print_json(&record)?;
            } else {
                print!("{}", render_bench(&record, &path.display().to_string()));
            }
            Ok(())
        }

        Commands::Verify {
            model_path,
            machine_id,
            report,
            compute_unit,
            iterations,
            warmups,
        } => {
            if report.exists() || machine_id.trim().is_empty() {
                return Err("verify requires a new report path and a nonempty machine ID".into());
            }
            let result = npulab::verify::verify_model(
                model_path,
                ComputeUnit::parse(compute_unit)?,
                *iterations,
                *warmups,
                machine_id.trim().into(),
            )?;
            npulab::verify::save_report(report, &result)?;
            if cli.json {
                print_json(&result)?;
            } else {
                match &result.timing.planned_placement {
                    npulab::verify::PlannedPlacement::Available { operations } => {
                        let mut counts = std::collections::BTreeMap::new();
                        for op in operations {
                            *counts
                                .entry(op.preferred_device.as_deref().unwrap_or("unknown"))
                                .or_insert(0) += 1;
                        }
                        println!("Planned placement (operation counts): {counts:?}");
                    }
                    npulab::verify::PlannedPlacement::Unavailable { reason } => {
                        println!("Planned placement: unavailable ({reason})")
                    }
                }
                let median = npulab::verify::median_ms(&result.timing.samples_ms)
                    .ok_or("no valid timing samples")?;
                println!(
                    "Measured latency: {median:.3} ms median ({iterations} synthetic samples)"
                );
                println!("Observed placement: not observed (no runtime device trace)");
                println!("Saved to {}", report.display());
            }
            Ok(())
        }

        Commands::Compare {
            baseline,
            candidate,
        } => {
            let baseline = npulab::verify::read_report(baseline)?;
            let candidate = npulab::verify::read_report(candidate)?;
            let (before, after) = npulab::verify::compare(&baseline, &candidate)?;
            let result =
                serde_json::json!({"baseline_median_ms": before, "candidate_median_ms": after});
            if cli.json {
                print_json(&result)?;
            } else {
                println!("Median latency: {before:.3} ms baseline, {after:.3} ms candidate");
            }
            Ok(())
        }

        Commands::BenchNpu {
            model,
            model_path,
            auto_path,
            units,
            iterations,
            warmup,
        } => {
            let npu_catalog = NpuCatalog::embedded()?;
            let found = npu_catalog.find(model).ok_or_else(|| {
                format!(
                    "NPU model not found: {model:?} (try `npulab fit --npu` to list NPU models)"
                )
            })?;
            let resolved_path: PathBuf = if *auto_path {
                let idx = InstalledIndex::detect_live(&default_models_dir(), &cli.ollama_url);
                let repo_key = if found.hf_repo.is_empty() {
                    found.id.clone()
                } else {
                    found.hf_repo.clone()
                };
                idx.resolve_auto_path(&repo_key)
                    .or_else(|| idx.resolve_auto_path(&found.id))
                    .or_else(|| idx.resolve_auto_path(model))
                    .ok_or_else(|| {
                        format!(
                            "could not auto-detect downloaded model path for {}; run `npulab pull {}` first",
                            found.id, found.id
                        )
                    })?
            } else {
                PathBuf::from(
                    model_path
                        .clone()
                        .ok_or_else(|| "missing --model-path".to_string())?,
                )
            };
            let units_list: Vec<ComputeUnit> = units
                .split(',')
                .filter(|u| !u.trim().is_empty())
                .map(ComputeUnit::parse)
                .collect::<Result<Vec<_>, _>>()?;
            if units_list.is_empty() {
                return Err("no compute units requested".to_string());
            }
            reject_overrides_for_measurement(cli)?;
            let profile = detect_profile(cli);
            let records = benchmark_npu_model(
                &profile,
                &found.id,
                &resolved_path,
                &units_list,
                *iterations,
                *warmup,
                &LiveCoreMlRunner,
            )?;
            let path = NpuBenchStore::default_path();
            let mut store = NpuBenchStore::load(&path).unwrap_or_else(|_| NpuBenchStore {
                path: path.clone(),
                records: Vec::new(),
            });
            record_npu_benchmarks(&mut store, records.clone())?;
            if cli.json {
                print_json(&records)?;
            } else {
                print!(
                    "{}",
                    render_bench_npu(&records, &path.display().to_string())
                );
            }
            Ok(())
        }

        Commands::Doctor => {
            let profile = detect_profile(cli);
            let runtimes = probe_runtimes(&cli.ollama_url, &cli.llamacpp_url);
            let path = BenchStore::default_path();
            let store = BenchStore::load(&path).unwrap_or_else(|_| BenchStore {
                path: path.clone(),
                records: Vec::new(),
            });
            let npu_catalog = NpuCatalog::embedded()?;
            let npu_path = NpuBenchStore::default_path();
            let npu_store = NpuBenchStore::load(&npu_path).unwrap_or_else(|_| NpuBenchStore {
                path: npu_path.clone(),
                records: Vec::new(),
            });
            let out = DoctorOutput {
                version: npulab::VERSION.to_string(),
                fingerprint: profile.fingerprint(),
                hardware: profile,
                runtimes,
                catalog_models: catalog.len(),
                bench_file: path.display().to_string(),
                bench_records: store.len(),
                npu_catalog_models: npu_catalog.len(),
                npu_bench_file: npu_path.display().to_string(),
                npu_bench_records: npu_store.len(),
            };
            if cli.json {
                print_json(&out)?;
            } else {
                print!("{}", render_doctor(&out));
            }
            Ok(())
        }
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(&cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
