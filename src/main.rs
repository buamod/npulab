use std::process::ExitCode;

use clap::{CommandFactory, Parser};

use npulab::bench::{
    BenchRuntime, BenchStore, DEFAULT_BENCH_PROMPT, record_benchmark, run_benchmark,
};
use npulab::catalog::{Capability, Catalog};
use npulab::cli::{Cli, Commands, MinFit, SortBy};
use npulab::fit::FitLevel;
use npulab::hardware::{Overrides, SystemProfile};
use npulab::output::{
    BestOutput, DoctorOutput, InfoOutput, render_bench, render_best, render_doctor, render_fit_csv,
    render_info, render_ranked_table, render_recommend, render_system,
};
use npulab::runtime::probe_runtimes;
use npulab::score::{RankedModel, rank_models, score_one};
use npulab::usecase::UseCases;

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

fn run(cli: &Cli) -> Result<(), String> {
    let Some(command) = &cli.command else {
        let mut cmd = Cli::command();
        cmd.print_help()
            .map_err(|e| format!("failed to print help: {e}"))?;
        println!();
        return Ok(());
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

        Commands::Best { use_case, limit } => {
            let profile = detect_profile(cli);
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
            .take((*limit).max(1))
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
            Ok(())
        }

        Commands::Recommend {
            use_case,
            min_fit,
            tool_use,
            limit,
        } => {
            let profile = detect_profile(cli);
            let store = BenchStore::load_default().unwrap_or_default();
            let rows: Vec<RankedModel> = rank_models(
                &catalog,
                &profile,
                &profiles,
                *use_case,
                &store,
                cli.max_context,
            )
            .into_iter()
            .filter(|r| r.fit.verdict.is_runnable())
            .filter(|r| match min_fit {
                MinFit::Perfect => r.fit.verdict == FitLevel::Perfect,
                MinFit::Good => {
                    r.fit.verdict == FitLevel::Perfect || r.fit.verdict == FitLevel::Good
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
                print!("{}", render_recommend(*use_case, &rows));
            }
            Ok(())
        }

        Commands::Fit {
            limit,
            perfect,
            sort,
            csv,
            use_case,
        } => {
            let profile = detect_profile(cli);
            let store = BenchStore::load_default().unwrap_or_default();
            let mut rows = rank_models(
                &catalog,
                &profile,
                &profiles,
                *use_case,
                &store,
                cli.max_context,
            );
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
                            .unwrap_or(std::cmp::Ordering::Equal)
                            .then_with(|| {
                                b.score
                                    .composite
                                    .partial_cmp(&a.score.composite)
                                    .unwrap_or(std::cmp::Ordering::Equal)
                            }),
                        SortBy::Mem => a
                            .fit
                            .required_gb
                            .partial_cmp(&b.fit.required_gb)
                            .unwrap_or(std::cmp::Ordering::Equal)
                            .then_with(|| {
                                b.score
                                    .composite
                                    .partial_cmp(&a.score.composite)
                                    .unwrap_or(std::cmp::Ordering::Equal)
                            }),
                        SortBy::Score => std::cmp::Ordering::Equal,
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
            let store = BenchStore::load_default().unwrap_or_default();
            let found = catalog.find(model).ok_or_else(|| {
                format!("model not found: {model:?} (try `npulab fit` to list models)")
            })?;
            let ranked = score_one(
                found,
                &profile,
                &profiles,
                *use_case,
                &store,
                cli.max_context,
            );
            let out = InfoOutput {
                use_case: *use_case,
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

        Commands::Doctor => {
            let profile = detect_profile(cli);
            let runtimes = probe_runtimes(&cli.ollama_url, &cli.llamacpp_url);
            let path = BenchStore::default_path();
            let store = BenchStore::load(&path).unwrap_or_else(|_| BenchStore {
                path: path.clone(),
                records: Vec::new(),
            });
            let npu_catalog = npulab::npu::NpuCatalog::embedded()?;
            let npu_path = npulab::npu::bench::NpuBenchStore::default_path();
            let npu_store =
                npulab::npu::bench::NpuBenchStore::load(&npu_path).unwrap_or_else(|_| {
                    npulab::npu::bench::NpuBenchStore {
                        path: npu_path.clone(),
                        records: Vec::new(),
                    }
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
