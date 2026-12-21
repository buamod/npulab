use std::path::PathBuf;

use npulab::bench::BenchStore;
use npulab::catalog::Catalog;
use npulab::hardware::SystemProfile;
use npulab::hardware::apple::build_apple_profile;
use npulab::runtime::RuntimeStatus;
use npulab::tui::keymap::{Action, map_key};
use npulab::tui::{TuiSort, TuiState};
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

fn state() -> TuiState {
    TuiState::new(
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
        Some(Action::SelectUseCase(UseCase::Cyber))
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
    assert_ne!(coder, cyber);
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
