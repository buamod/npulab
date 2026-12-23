use std::path::PathBuf;

use npulab::bench::BenchStore;
use npulab::catalog::Catalog;
use npulab::hardware::SystemProfile;
use npulab::hardware::apple::build_apple_profile;
use npulab::npu::{AneSupport, NpuUseCase};
use npulab::runtime::RuntimeStatus;
use npulab::tui::keymap::{Action, map_key};
use npulab::tui::{TuiMode, TuiSort, TuiState};
use npulab::usecase::{UseCase, UseCases};
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

const M4_HW: &str = include_str!("fixtures/hardware/apple_m4_max_hardware.json");
const M4_DISP: &str = include_str!("fixtures/hardware/apple_m4_max_displays.json");
const M4_IOREG: &str = include_str!("fixtures/hardware/apple_m4_max_ioreg.txt");

fn m4_max() -> SystemProfile {
    build_apple_profile(M4_HW, M4_DISP, M4_IOREG, "aarch64").expect("profile")
}

fn runtimes() -> RuntimeStatus {
    RuntimeStatus {
        ollama_version: Some("0.40.16".to_string()),
        ollama_running: true,
        ollama_models: 3,
        llamacpp_running: false,
        ollama_url: "http://127.0.0.1:11434".to_string(),
        llamacpp_url: "http://127.0.0.1:8080".to_string(),
    }
}

fn args() -> (
    SystemProfile,
    RuntimeStatus,
    Catalog,
    UseCases,
    BenchStore,
    Option<u64>,
) {
    (
        m4_max(),
        runtimes(),
        Catalog::embedded().expect("catalog"),
        UseCases::embedded().expect("profiles"),
        BenchStore {
            path: PathBuf::from("unused.json"),
            records: Vec::new(),
        },
        None,
    )
}

/// LLM-mode state used by the original LLM TUI tests.
fn state() -> TuiState {
    let (p, r, c, u, b, m) = args();
    TuiState::new_llm(p, r, c, u, b, m)
}

/// Default NPU-first state.
fn npu_state() -> TuiState {
    let (p, r, c, u, b, m) = args();
    TuiState::new(p, r, c, u, b, m)
}

fn press(s: &mut TuiState, code: KeyCode) {
    s.handle_key(KeyEvent::new(code, KeyModifiers::NONE));
}

fn type_text(s: &mut TuiState, text: &str) {
    for ch in text.chars() {
        s.handle_key(KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE));
    }
}

#[test]
fn keymap_maps_core_keys_and_search_typing() {
    let k = |code| KeyEvent::new(code, KeyModifiers::NONE);
    assert_eq!(map_key(&k(KeyCode::Char('q')), false), Some(Action::Quit));
    assert_eq!(
        map_key(&k(KeyCode::Char('q')), true),
        Some(Action::AppendChar('q'))
    );
    assert_eq!(map_key(&k(KeyCode::Tab), false), Some(Action::NextTab));
    assert_eq!(map_key(&k(KeyCode::BackTab), false), Some(Action::PrevTab));
    assert_eq!(
        map_key(&k(KeyCode::Char('3')), false),
        Some(Action::SelectTab(2))
    );
    assert_eq!(
        map_key(&k(KeyCode::Char('m')), false),
        Some(Action::ToggleMode)
    );
    assert_eq!(
        map_key(&k(KeyCode::Char('a')), false),
        Some(Action::ToggleAne)
    );
    assert_eq!(
        map_key(&k(KeyCode::Enter), true),
        Some(Action::CommitSearch)
    );
    assert_eq!(map_key(&k(KeyCode::Esc), true), Some(Action::Cancel));
    assert_eq!(map_key(&k(KeyCode::F(1)), false), None);
}

#[test]
fn use_case_digit_keys_change_top_picks() {
    let mut s = state();
    assert_eq!(s.use_case, UseCase::General);
    assert!(!s.visible().is_empty());
    assert_eq!(s.selected, 0);

    press(&mut s, KeyCode::Char('1'));
    assert_eq!(s.use_case, UseCase::Chat);
    let chat = s.visible()[0].model_id.clone();

    press(&mut s, KeyCode::Char('2'));
    assert_eq!(s.use_case, UseCase::Coder);
    let coder = s.visible()[0].model_id.clone();

    press(&mut s, KeyCode::Char('3'));
    assert_eq!(s.use_case, UseCase::Cyber);
    let cyber = s.visible()[0].model_id.clone();

    assert_ne!(chat, coder);
    assert_eq!(coder, cyber);
    assert_ne!(chat, cyber);
    assert_eq!(s.selected, 0);
}

#[test]
fn all_seven_tabs_select_their_use_case() {
    let mut s = state();
    let expected = [
        ('1', UseCase::Chat),
        ('2', UseCase::Coder),
        ('3', UseCase::Cyber),
        ('4', UseCase::Reasoning),
        ('5', UseCase::General),
        ('6', UseCase::Multimodal),
        ('7', UseCase::Embedding),
    ];
    for (key, uc) in expected {
        press(&mut s, KeyCode::Char(key));
        assert_eq!(s.use_case, uc);
        assert!(!s.visible().is_empty(), "no models for {}", uc.id());
    }
}

#[test]
fn tab_and_backtab_cycle_through_use_cases() {
    let mut s = state();
    press(&mut s, KeyCode::Char('1')); // Chat
    press(&mut s, KeyCode::Tab);
    assert_eq!(s.use_case, UseCase::Coder);
    press(&mut s, KeyCode::Tab);
    assert_eq!(s.use_case, UseCase::Cyber);

    press(&mut s, KeyCode::Char('5')); // General
    press(&mut s, KeyCode::BackTab);
    assert_eq!(s.use_case, UseCase::Reasoning);

    for _ in 0..7 {
        press(&mut s, KeyCode::Tab);
    }
    assert_eq!(s.use_case, UseCase::Reasoning);
}

#[test]
fn navigation_clamps_between_bounds() {
    let mut s = state();
    press(&mut s, KeyCode::Char('k'));
    assert_eq!(s.selected, 0);

    press(&mut s, KeyCode::Char('j'));
    assert_eq!(s.selected, 1);
    press(&mut s, KeyCode::Down);
    assert_eq!(s.selected, 2);

    press(&mut s, KeyCode::Char('G'));
    assert_eq!(s.selected, s.visible_count() - 1);

    press(&mut s, KeyCode::Down);
    assert_eq!(s.selected, s.visible_count() - 1);

    press(&mut s, KeyCode::Char('g'));
    assert_eq!(s.selected, 0);

    press(&mut s, KeyCode::Up);
    assert_eq!(s.selected, 0);

    press(&mut s, KeyCode::End);
    assert_eq!(s.selected, s.visible_count() - 1);
    press(&mut s, KeyCode::Home);
    assert_eq!(s.selected, 0);
}

#[test]
fn search_filters_rows_and_typing_q_does_not_quit() {
    let mut s = state();
    press(&mut s, KeyCode::Char('/'));
    assert!(s.search_editing);
    type_text(&mut s, "cod");
    press(&mut s, KeyCode::Char('q'));
    assert_eq!(s.search, "codq");
    assert!(!s.should_quit);
    press(&mut s, KeyCode::Backspace);
    assert_eq!(s.search, "cod");
    press(&mut s, KeyCode::Enter);
    assert!(!s.search_editing);
    assert!(!s.visible().is_empty());
    for r in s.visible() {
        let hay = format!("{} {} {} {}", r.model_id, r.name, r.family, r.ollama_tag).to_lowercase();
        assert!(
            hay.contains("cod"),
            "row {} does not match search",
            r.model_id
        );
    }
    assert_eq!(s.selected, 0);

    press(&mut s, KeyCode::Char('/'));
    type_text(&mut s, "nomatchzzz");
    assert!(s.visible().is_empty());
    assert_eq!(s.selected_model(), None);
    press(&mut s, KeyCode::Esc);
    assert!(!s.search_editing);
    assert!(s.search.is_empty());
    assert!(!s.should_quit);
    assert!(!s.visible().is_empty());

    press(&mut s, KeyCode::Char('q'));
    assert!(s.should_quit);
}

#[test]
fn perfect_filter_reduces_rows_and_clamps_selection() {
    let mut s = state();
    press(&mut s, KeyCode::Char('3')); // Cyber
    press(&mut s, KeyCode::Char('G'));
    let all_count = s.visible_count();
    press(&mut s, KeyCode::Char('p'));
    assert!(s.perfect_only);
    assert!(s.visible_count() <= all_count);
    assert!(s.visible_count() > 0);
    assert!(s.selected < s.visible_count());
    for r in s.visible() {
        assert_eq!(r.fit.verdict.label(), "Perfect");
    }
    press(&mut s, KeyCode::Char('p'));
    assert!(!s.perfect_only);
    assert_eq!(s.visible_count(), all_count);
}

#[test]
fn sort_cycles_score_tps_memory_and_orders_rows() {
    let mut s = state();
    assert_eq!(s.sort, TuiSort::Score);
    press(&mut s, KeyCode::Char('s'));
    assert_eq!(s.sort, TuiSort::Tps);
    let tps: Vec<f64> = s
        .visible()
        .iter()
        .filter(|r| r.fit.verdict.is_runnable())
        .map(|r| r.score.tps)
        .collect();
    assert!(
        tps.windows(2).all(|w| w[0] >= w[1]),
        "tps not descending: {tps:?}"
    );

    press(&mut s, KeyCode::Char('s'));
    assert_eq!(s.sort, TuiSort::Mem);
    let mem: Vec<f64> = s
        .visible()
        .iter()
        .filter(|r| r.fit.verdict.is_runnable())
        .map(|r| r.fit.required_gb)
        .collect();
    assert!(
        mem.windows(2).all(|w| w[0] <= w[1]),
        "memory not ascending: {mem:?}"
    );

    press(&mut s, KeyCode::Char('s'));
    assert_eq!(s.sort, TuiSort::Score);
}

#[test]
fn help_and_detail_overlays_close_before_quit() {
    let mut s = state();
    press(&mut s, KeyCode::Char('?'));
    assert!(s.show_help);
    press(&mut s, KeyCode::Esc);
    assert!(!s.show_help);
    assert!(!s.should_quit);

    press(&mut s, KeyCode::Enter);
    assert!(s.show_detail);
    press(&mut s, KeyCode::Enter);
    assert!(!s.show_detail);
    press(&mut s, KeyCode::Enter);
    assert!(s.show_detail);
    press(&mut s, KeyCode::Esc);
    assert!(!s.show_detail);
    assert!(!s.should_quit);

    // Detail cannot open when no rows are visible.
    press(&mut s, KeyCode::Char('/'));
    type_text(&mut s, "zzzzzzzz");
    press(&mut s, KeyCode::Enter);
    assert!(s.visible().is_empty());
    press(&mut s, KeyCode::Enter);
    assert!(!s.show_detail);
}

#[test]
fn selected_model_returns_the_row_under_cursor() {
    let mut s = state();
    press(&mut s, KeyCode::Char('3')); // Cyber
    let first = s.selected_model().expect("first");
    press(&mut s, KeyCode::Char('j'));
    let second = s.selected_model().expect("second");
    assert_ne!(first.model_id, second.model_id);
    press(&mut s, KeyCode::Char('k'));
    assert_eq!(s.selected_model().unwrap().model_id, first.model_id);
}

#[test]
fn default_state_is_npu_first_with_npu_tabs() {
    let s = npu_state();
    assert_eq!(s.mode, TuiMode::Npu);
    assert_eq!(s.npu_use_case, NpuUseCase::NpuVision);
    let rows = s.visible_npu();
    assert!(!rows.is_empty());
    assert_eq!(rows[0].model_id, "yolo11n-coreml");
    assert_eq!(rows[0].execution_path, npulab::npu::ExecutionPath::Npu);
    assert_eq!(s.selected, 0);

    // The LLM use case is untouched while in NPU mode.
    assert_eq!(s.use_case, UseCase::General);
}

#[test]
fn npu_digit_keys_and_tabs_switch_npu_use_cases() {
    let mut s = npu_state();
    press(&mut s, KeyCode::Char('2'));
    assert_eq!(s.npu_use_case, NpuUseCase::NpuSpeech);
    assert_eq!(s.visible_npu()[0].model_id, "whisper-small-coreml");

    press(&mut s, KeyCode::Char('3'));
    assert_eq!(s.npu_use_case, NpuUseCase::NpuImage);
    assert_eq!(s.visible_npu()[0].model_id, "realesrgan-x4-coreml");

    press(&mut s, KeyCode::Char('4'));
    assert_eq!(s.npu_use_case, NpuUseCase::NpuEmbed);
    assert_eq!(s.visible_npu()[0].model_id, "bge-small-en-v1.5-coreml");

    // Keys 5-7 are ignored in NPU mode.
    press(&mut s, KeyCode::Char('5'));
    assert_eq!(s.npu_use_case, NpuUseCase::NpuEmbed);

    press(&mut s, KeyCode::Char('1'));
    assert_eq!(s.npu_use_case, NpuUseCase::NpuVision);

    press(&mut s, KeyCode::Tab);
    assert_eq!(s.npu_use_case, NpuUseCase::NpuSpeech);
    press(&mut s, KeyCode::BackTab);
    assert_eq!(s.npu_use_case, NpuUseCase::NpuVision);
    press(&mut s, KeyCode::BackTab);
    assert_eq!(s.npu_use_case, NpuUseCase::NpuEmbed);
}

#[test]
fn npu_ane_filter_only_shows_ane_supported_yes() {
    let mut s = npu_state();
    let all_count = s.visible_npu().len();
    press(&mut s, KeyCode::Char('a'));
    assert!(s.ane_only);
    let rows = s.visible_npu();
    assert!(!rows.is_empty());
    assert!(rows.len() < all_count);
    let row_count = rows.len();
    for r in rows {
        assert_eq!(r.ane_supported, AneSupport::Yes);
    }
    assert_eq!(s.visible_count(), row_count);
    press(&mut s, KeyCode::Char('a'));
    assert!(!s.ane_only);
    assert_eq!(s.visible_npu().len(), all_count);
}

#[test]
fn npu_mode_search_navigation_and_detail() {
    let mut s = npu_state();
    press(&mut s, KeyCode::Char('2')); // Speech/Audio tab
    press(&mut s, KeyCode::Char('/'));
    type_text(&mut s, "whisper");
    press(&mut s, KeyCode::Enter);
    let rows = s.visible_npu();
    assert!(!rows.is_empty());
    for r in rows {
        let hay = format!("{} {} {}", r.model_id, r.name, r.family).to_lowercase();
        assert!(hay.contains("whisper"), "row {} not matching", r.model_id);
    }
    assert_eq!(s.selected, 0);

    press(&mut s, KeyCode::Char('j'));
    assert_eq!(s.selected, 1);
    let second = s.selected_npu_model().expect("second");
    press(&mut s, KeyCode::Char('k'));
    assert_eq!(s.selected, 0);
    assert_ne!(s.selected_npu_model().unwrap().model_id, second.model_id);

    press(&mut s, KeyCode::Enter);
    assert!(s.show_detail);
    press(&mut s, KeyCode::Esc);
    assert!(!s.show_detail);
    assert!(!s.should_quit);
}

#[test]
fn npu_sort_cycle_orders_by_throughput_and_memory() {
    let mut s = npu_state();
    press(&mut s, KeyCode::Char('s'));
    assert_eq!(s.sort, TuiSort::Tps);
    let ips: Vec<f64> = s
        .visible_npu()
        .iter()
        .filter(|r| r.verdict.is_runnable())
        .map(|r| r.score.throughput_ips)
        .collect();
    assert!(
        ips.windows(2).all(|w| w[0] >= w[1]),
        "ips not descending: {ips:?}"
    );

    press(&mut s, KeyCode::Char('s'));
    assert_eq!(s.sort, TuiSort::Mem);
    let mem: Vec<f64> = s
        .visible_npu()
        .iter()
        .filter(|r| r.verdict.is_runnable())
        .map(|r| r.memory_mb)
        .collect();
    assert!(
        mem.windows(2).all(|w| w[0] <= w[1]),
        "memory not ascending: {mem:?}"
    );

    press(&mut s, KeyCode::Char('s'));
    assert_eq!(s.sort, TuiSort::Score);
}

#[test]
fn m_toggles_between_npu_and_llm_modes() {
    let mut s = npu_state();
    press(&mut s, KeyCode::Char('m'));
    assert_eq!(s.mode, TuiMode::Llm);
    assert_eq!(s.selected, 0);
    press(&mut s, KeyCode::Char('1'));
    assert_eq!(s.use_case, UseCase::Chat);
    assert_eq!(s.visible()[0].model_id, "qwen3-30b-a3b");

    press(&mut s, KeyCode::Char('m'));
    assert_eq!(s.mode, TuiMode::Npu);
    assert_eq!(s.npu_use_case, NpuUseCase::NpuVision);
    assert_eq!(s.use_case, UseCase::Chat);
    assert_eq!(s.visible_npu()[0].model_id, "yolo11n-coreml");
}

// ---------------- Unified dense browser state ----------------

const HF_SEARCH_FIXTURE: &str = r#"[
  {"id":"apple/coreml-TestVision","author":"apple","createdAt":"2025-01-02T00:00:00Z","downloads":500,"likes":10,"tags":["coreml","vision"]},
  {"id":"OpenVINO/whisper-small-int8-ov","author":"OpenVINO","createdAt":"2025-02-03T00:00:00Z","downloads":700,"likes":5,"tags":["openvino","whisper"]}
]"#;

struct MockRemote {
    body: String,
}

impl npulab::search_remote::RemoteSearchClient for MockRemote {
    fn search(&self, _query: &str, _limit: usize) -> Result<String, String> {
        Ok(self.body.clone())
    }
}

fn unified_state() -> TuiState {
    let (p, r, c, u, b, m) = args();
    TuiState::new_unified(p, r, c, u, b, m)
}

#[test]
fn unified_state_opens_with_all_possible_models_visible() {
    let s = unified_state();
    assert!(s.unified);
    assert_eq!(s.fit_filter, npulab::unified::FitFilter::AllPossible);
    assert!(s.unified_rows.len() >= 240, "rows={}", s.unified_rows.len());
    assert!(!s.unified_visible().is_empty());
    assert_eq!(s.selected, 0);
    assert!(s.unified_visible().iter().any(|r| !r.runnable_on_host));
    assert!(s.unified_visible().iter().any(|r| r.framework == "gguf"));
    assert!(s.unified_visible().iter().any(|r| r.framework == "coreml"));
}

#[test]
fn unified_fit_key_cycles_all_laptop_npu_perfect_monotonically() {
    let mut s = unified_state();
    let all_count = s.visible_count();
    press(&mut s, KeyCode::Char('f'));
    assert_eq!(s.fit_filter, npulab::unified::FitFilter::FitsLaptop);
    let laptop_count = s.visible_count();
    assert!(laptop_count > 0 && laptop_count < all_count);
    assert!(s.unified_visible().iter().all(|r| r.runnable_on_host));

    press(&mut s, KeyCode::Char('f'));
    assert_eq!(s.fit_filter, npulab::unified::FitFilter::MyNpuNative);
    let npu_count = s.visible_count();
    assert!(npu_count > 0 && npu_count <= laptop_count);
    assert!(s.unified_visible().iter().all(|r| r.native_on_host_npu));

    press(&mut s, KeyCode::Char('f'));
    assert_eq!(s.fit_filter, npulab::unified::FitFilter::PerfectOnly);
    assert!(s.unified_visible().iter().all(|r| r.fit_badge == "Perfect"));

    press(&mut s, KeyCode::Char('f'));
    assert_eq!(s.fit_filter, npulab::unified::FitFilter::AllPossible);
    assert_eq!(s.visible_count(), all_count);
}

#[test]
fn unified_accel_provider_and_use_case_filters_cycle() {
    let mut s = unified_state();
    press(&mut s, KeyCode::Char('m'));
    assert_eq!(s.accel_filter, npulab::unified::AccelFilter::Npu);
    assert!(!s.unified_visible().is_empty());
    assert!(s.unified_visible().iter().all(|r| r.is_npu_framework()));
    press(&mut s, KeyCode::Char('m'));
    assert_eq!(s.accel_filter, npulab::unified::AccelFilter::LlmGpu);
    assert!(!s.unified_visible().is_empty());
    assert!(s.unified_visible().iter().all(|r| !r.is_npu_framework()));
    press(&mut s, KeyCode::Char('m'));
    assert_eq!(s.accel_filter, npulab::unified::AccelFilter::All);

    press(&mut s, KeyCode::Char('p'));
    assert_eq!(s.provider_filter, npulab::unified::ProviderFilter::CoreMl);
    assert!(!s.unified_visible().is_empty());
    assert!(
        s.unified_visible()
            .iter()
            .all(|r| r.provider_group() == npulab::unified::ProviderFilter::CoreMl)
    );
    press(&mut s, KeyCode::Char('p'));
    assert_eq!(s.provider_filter, npulab::unified::ProviderFilter::Anemll);

    // Reset provider to All via full cycle (remaining 6 steps).
    for _ in 0..6 {
        press(&mut s, KeyCode::Char('p'));
    }
    assert_eq!(s.provider_filter, npulab::unified::ProviderFilter::All);

    press(&mut s, KeyCode::Char('u'));
    assert_eq!(s.use_case_filter.id(), "npu_vision");
    assert!(!s.unified_visible().is_empty());
    assert!(
        s.unified_visible()
            .iter()
            .all(|r| r.use_case == "npu_vision")
    );

    press(&mut s, KeyCode::Tab);
    assert_eq!(s.use_case_filter.id(), "npu_speech");
    assert!(
        s.unified_visible()
            .iter()
            .all(|r| r.use_case == "npu_speech")
    );

    // Digit 6 selects the 6th use-case filter (Chat).
    press(&mut s, KeyCode::Char('6'));
    assert_eq!(s.use_case_filter.id(), "chat");
}

#[test]
fn unified_theme_sort_and_installed_filters_work() {
    let mut s = unified_state();
    assert_eq!(s.theme, npulab::tui::theme::Theme::Default);
    press(&mut s, KeyCode::Char('t'));
    assert_eq!(s.theme, npulab::tui::theme::Theme::Dracula);
    press(&mut s, KeyCode::Char('t'));
    assert_eq!(s.theme, npulab::tui::theme::Theme::Nord);

    press(&mut s, KeyCode::Char('s'));
    assert_eq!(s.sort, TuiSort::Tps);
    let speeds: Vec<f64> = s.unified_visible().iter().map(|r| r.speed_score).collect();
    assert!(
        speeds.windows(2).all(|w| w[0] >= w[1]),
        "speed not descending"
    );
    press(&mut s, KeyCode::Char('s'));
    assert_eq!(s.sort, TuiSort::Mem);
    let mem: Vec<f64> = s.unified_visible().iter().map(|r| r.mem_pct).collect();
    assert!(mem.windows(2).all(|w| w[0] <= w[1]), "memory not ascending");
    press(&mut s, KeyCode::Char('s'));
    assert_eq!(s.sort, TuiSort::Score);

    s.unified_rows[0].installed = true;
    let installed_id = s.unified_rows[0].id.clone();
    press(&mut s, KeyCode::Char('a'));
    assert!(s.installed_only);
    let vis = s.unified_visible();
    assert_eq!(vis.len(), 1);
    assert_eq!(vis[0].id, installed_id);
    press(&mut s, KeyCode::Char('a'));
    assert!(!s.installed_only);
    assert!(s.visible_count() > 1);
}

#[test]
fn unified_remote_search_modal_merges_and_saves_results() {
    let mut s = unified_state();
    let before = s.unified_rows.len();
    press(&mut s, KeyCode::Char('S'));
    assert!(s.remote_search_open);
    for ch in "whisper".chars() {
        press(&mut s, KeyCode::Char(ch));
    }
    assert_eq!(s.remote_search_query, "whisper");
    press(&mut s, KeyCode::Backspace);
    assert_eq!(s.remote_search_query, "whispe");
    press(&mut s, KeyCode::Char('r'));
    press(&mut s, KeyCode::Enter);
    assert!(s.remote_search_pending);

    let client = MockRemote {
        body: HF_SEARCH_FIXTURE.to_string(),
    };
    let added = s.run_remote_search_with(&client).expect("remote search");
    assert_eq!(added, 2);
    assert!(!s.remote_search_pending);
    assert_eq!(s.remote_results.len(), 2);
    assert_eq!(s.unified_rows.len(), before + 2);
    assert!(
        s.unified_rows
            .iter()
            .any(|r| r.id == "apple-coreml-testvision")
    );
    let added_row = s
        .unified_rows
        .iter()
        .find(|r| r.id == "apple-coreml-testvision")
        .unwrap();
    assert_eq!(added_row.repo_id, "apple/coreml-TestVision");
    assert!(added_row.native_on_host_npu);

    let dir = tempfile::tempdir().expect("tempdir");
    let saved_path = dir.path().join("saved_models.json");
    s.save_remote_result_to(0, &saved_path)
        .expect("save result");
    let store = npulab::search_remote::SavedModelsStore::load(&saved_path).expect("load saved");
    assert_eq!(store.len(), 1);
    assert_eq!(store.models[0].repo_id, "apple/coreml-TestVision");

    press(&mut s, KeyCode::Esc);
    assert!(!s.remote_search_open);
    assert!(s.remote_search_query.is_empty());
    assert!(s.remote_results.is_empty());
    assert!(
        s.unified_rows.len() == before + 2,
        "merged rows stay after modal closes"
    );

    // Live modal local filter
    press(&mut s, KeyCode::Char('/'));
    type_text(&mut s, "whisper");
    press(&mut s, KeyCode::Enter);
    assert!(!s.search_editing && s.search == "whisper");
    assert!(s.visible_count() > 0);
}

#[test]
fn unified_guide_modal_opens_and_closes_without_quitting() {
    let mut s = unified_state();
    press(&mut s, KeyCode::Char('w'));
    assert!(s.show_guide);
    press(&mut s, KeyCode::Char('x'));
    assert!(s.show_guide);
    press(&mut s, KeyCode::Esc);
    assert!(!s.show_guide);
    assert!(!s.should_quit);
    press(&mut s, KeyCode::Char('w'));
    assert!(s.show_guide);
    press(&mut s, KeyCode::Char('q'));
    assert!(!s.show_guide);
    assert!(!s.should_quit);
    press(&mut s, KeyCode::Char('q'));
    assert!(s.should_quit);
}

#[test]
fn clear_filters_x_resets_conflicting_npu_coder_filters() {
    let mut s = unified_state();
    press(&mut s, KeyCode::Char('f')); // Fits Laptop
    press(&mut s, KeyCode::Char('f')); // My NPU Native
    assert_eq!(s.fit_filter, npulab::unified::FitFilter::MyNpuNative);
    press(&mut s, KeyCode::Char('7')); // Coder (GPU)
    assert_eq!(s.use_case_filter.id(), "coder");
    assert_eq!(s.visible_count(), 0);
    assert!(s.unified_selected().is_none());

    press(&mut s, KeyCode::Char('x'));
    assert_eq!(s.fit_filter, npulab::unified::FitFilter::AllPossible);
    assert_eq!(s.accel_filter, npulab::unified::AccelFilter::All);
    assert_eq!(s.provider_filter, npulab::unified::ProviderFilter::All);
    assert_eq!(s.use_case_filter.id(), "all");
    assert!(!s.installed_only);
    assert!(s.search.is_empty());
    assert_eq!(s.visible_count(), s.unified_rows.len());
    assert!(s.visible_count() >= 240);
}

#[test]
fn clear_filters_x_resets_accel_provider_installed_and_search() {
    let mut s = unified_state();
    press(&mut s, KeyCode::Char('m')); // accel NPU
    press(&mut s, KeyCode::Char('p')); // provider CoreMl
    press(&mut s, KeyCode::Char('a')); // installed only
    press(&mut s, KeyCode::Char('/'));
    type_text(&mut s, "whisper");
    press(&mut s, KeyCode::Enter);
    press(&mut s, KeyCode::Char('f')); // Fits Laptop
    assert!(s.accel_filter != npulab::unified::AccelFilter::All);
    assert!(s.provider_filter != npulab::unified::ProviderFilter::All);
    assert!(s.installed_only);
    assert_eq!(s.search, "whisper");

    press(&mut s, KeyCode::Char('x'));
    assert_eq!(s.fit_filter, npulab::unified::FitFilter::AllPossible);
    assert_eq!(s.accel_filter, npulab::unified::AccelFilter::All);
    assert_eq!(s.provider_filter, npulab::unified::ProviderFilter::All);
    assert_eq!(s.use_case_filter.id(), "all");
    assert!(!s.installed_only);
    assert!(s.search.is_empty());
    assert_eq!(s.visible_count(), s.unified_rows.len());
}

#[test]
fn remote_search_auto_relaxes_hidden_filters_and_sets_banner() {
    let mut s = unified_state();
    press(&mut s, KeyCode::Char('f'));
    press(&mut s, KeyCode::Char('f')); // My NPU Native
    press(&mut s, KeyCode::Char('7')); // Coder (GPU)
    assert_eq!(s.visible_count(), 0);

    press(&mut s, KeyCode::Char('S'));
    type_text(&mut s, "whisper");
    press(&mut s, KeyCode::Enter);
    let client = MockRemote {
        body: HF_SEARCH_FIXTURE.to_string(),
    };
    let added = s.run_remote_search_with(&client).expect("remote search");
    assert_eq!(added, 2);
    assert!(s.remote_search_open, "modal stays open showing results");
    let msg = s.status_message.clone().expect("status banner");
    assert!(
        msg.contains("Added 2 Hugging Face results"),
        "banner: {msg}"
    );
    assert!(msg.contains("whisper"));
    assert_eq!(s.fit_filter, npulab::unified::FitFilter::AllPossible);
    assert_eq!(s.accel_filter, npulab::unified::AccelFilter::All);
    assert_eq!(s.provider_filter, npulab::unified::ProviderFilter::All);
    assert_eq!(s.use_case_filter.id(), "all");
    assert!(!s.installed_only);
    assert_eq!(s.search, "whisper");
    assert!(!s.remote_search_pending);
    let vis = s.unified_visible();
    assert!(
        vis.iter().any(|r| r.id == "openvino-whisper-small-int8-ov"),
        "merged remote whisper row must be visible: {:?}",
        vis.iter().map(|r| r.id.clone()).collect::<Vec<_>>()
    );
    assert!(s.remote_results.len() == 2);
}

#[test]
fn remote_search_zero_results_keeps_modal_and_shows_message() {
    let mut s = unified_state();
    let before = s.unified_rows.len();
    press(&mut s, KeyCode::Char('S'));
    type_text(&mut s, "zzzzzz");
    press(&mut s, KeyCode::Enter);
    let client = MockRemote {
        body: "[]".to_string(),
    };
    let added = s
        .run_remote_search_with(&client)
        .expect("empty remote search");
    assert_eq!(added, 0);
    assert!(s.remote_search_open);
    assert!(s.remote_results.is_empty());
    assert_eq!(s.unified_rows.len(), before);
    let msg = s.status_message.clone().expect("message");
    assert!(msg.contains("No new Hugging Face results"), "msg: {msg}");
    assert!(msg.contains("zzzzzz"));
    assert!(!s.remote_search_pending);
}

#[test]
fn remote_search_error_keeps_modal_open_with_error_text() {
    let mut s = unified_state();
    press(&mut s, KeyCode::Char('S'));
    type_text(&mut s, "whisper");
    press(&mut s, KeyCode::Enter);
    let client = MockRemote {
        body: "not json".to_string(),
    };
    assert!(s.run_remote_search_with(&client).is_err());
    assert!(s.remote_search_open);
    assert!(
        s.remote_error
            .as_deref()
            .unwrap_or("")
            .contains("invalid HF search JSON")
    );
    assert!(!s.remote_search_pending);
}

#[test]
fn stack_modal_c_opens_plan_and_closes() {
    let mut s = unified_state();
    press(&mut s, KeyCode::Char('c'));
    assert!(s.show_stack);
    let plan = s.stack_plan.clone().expect("stack plan");
    assert!(!plan.slots.is_empty());
    assert!(
        plan.slots
            .iter()
            .any(|x| x.processor_kind == npulab::stack::SlotProcessor::Gpu)
    );
    assert!(
        plan.slots
            .iter()
            .any(|x| x.processor_kind == npulab::stack::SlotProcessor::Npu)
    );
    assert_eq!(plan.profile, npulab::stack::StackProfile::Cyber);

    press(&mut s, KeyCode::Char('c'));
    assert!(!s.show_stack);
    assert!(!s.should_quit);
    press(&mut s, KeyCode::Char('c'));
    assert!(s.show_stack);
    press(&mut s, KeyCode::Esc);
    assert!(!s.show_stack);
    assert!(!s.should_quit);
}

#[test]
fn ctrl_c_quits_even_with_a_modal_open() {
    use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    let mut s = unified_state();
    press(&mut s, KeyCode::Char('c')); // plain c opens the stack planner
    assert!(!s.should_quit);
    s.handle_key(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL));
    assert!(s.should_quit);
}
