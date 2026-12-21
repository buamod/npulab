use std::cmp::Ordering;
use std::io::IsTerminal;
use std::path::Path;
use std::process::ExitCode;

use clap::Parser;

use npulab::bench::{
    BenchRuntime, BenchStore, DEFAULT_BENCH_PROMPT, record_benchmark, run_benchmark,
};
use npulab::catalog::{Capability, Catalog};
use npulab::cli::{Cli, Commands, MinFit, SortBy, Target};
use npulab::fit::FitLevel;
use npulab::hardware::{Overrides, SystemProfile};
use npulab::npu::bench::{NpuBenchStore, benchmark_npu_model, record_npu_benchmarks};
use npulab::npu::score::{
    NpuBenchLookup, NpuFitVerdict, RankedNpuModel, rank_npu_models, score_npu_model,
};
use npulab::npu::{ComputeUnit, NpuCatalog};
use npulab::output::{
    BestNpuOutput, BestOutput, DoctorOutput, InfoOutput, NpuInfoOutput, render_bench,
    render_bench_npu, render_best, render_best_npu, render_doctor, render_fit_csv, render_info,
    render_npu_csv, render_npu_info, render_npu_table, render_ranked_table, render_recommend,
    render_system,
};
use npulab::runtime::coreml::LiveCoreMlRunner;
use npulab::runtime::probe_runtimes;
use npulab::score::{RankedModel, rank_models, score_one};
use npulab::tui::TuiState;
use npulab::usecase::{UseCase, UseCases};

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

fn print_json<T: serde::Serialize>(value: &T) -> Result<(), String> {
    let text = serde_json::to_string_pretty(value)
        .map_err(|e| format!("failed to serialize JSON: {e}"))?;
    println!("{text}");
    Ok(())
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
    let mut state = TuiState::new(profile, runtimes, catalog, profiles, bench, cli.max_context);
    state.set_npu_bench(npu_bench);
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

    let catalog = Catalog::embedded()?;
    let profiles = UseCases::embedded()?;

    match command {
        Commands::System => {
            let profile = detect_profile(cli);
            let runtimes = probe_runtimes(&cli.ollama_url, &cli.llamacpp_url);
            if cli.json {
                print_json(&serde_json::json!({
                    "fingerprint": profile.fingerprint(),
                    "npu": profile.npu,
                    "npu_catalog_models": catalog.len(),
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
        } => {
            let profile = detect_profile(cli);
            let npu_mode = *npu
                || *ane_only
                || task.is_some()
                || matches!(use_case, Target::Npu(_) | Target::NpuOverall);
            if npu_mode {
                let npu_catalog = NpuCatalog::embedded()?;
                let store = NpuBenchStore::load_default().unwrap_or_default();
                let target = match use_case {
                    Target::Npu(uc) => Target::Npu(*uc),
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

            let Target::Llm(uc) = use_case else {
                return Err("invalid LLM use case".to_string());
            };
            let store = BenchStore::load_default().unwrap_or_default();
            let mut rows = rank_models(&catalog, &profile, &profiles, *uc, &store, cli.max_context);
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
            if let Some(found) = npu_catalog.find(model) {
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

        Commands::BenchNpu {
            model,
            model_path,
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
            let units_list: Vec<ComputeUnit> = units
                .split(',')
                .filter(|u| !u.trim().is_empty())
                .map(ComputeUnit::parse)
                .collect::<Result<Vec<_>, _>>()?;
            if units_list.is_empty() {
                return Err("no compute units requested".to_string());
            }
            let profile = detect_profile(cli);
            let records = benchmark_npu_model(
                &profile,
                &found.id,
                Path::new(model_path),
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
