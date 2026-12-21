use std::path::PathBuf;

use npulab::bench::BenchStore;
use npulab::catalog::Catalog;
use npulab::hardware::SystemProfile;
use npulab::hardware::apple::build_apple_profile;
use npulab::runtime::RuntimeStatus;
use npulab::tui::state::TuiState;
use npulab::tui::ui;
use npulab::usecase::UseCases;
use ratatui::Terminal;
use ratatui::backend::TestBackend;
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

const M4_HW: &str = include_str!("fixtures/hardware/apple_m4_max_hardware.json");
const M4_DISP: &str = include_str!("fixtures/hardware/apple_m4_max_displays.json");
const M4_IOREG: &str = include_str!("fixtures/hardware/apple_m4_max_ioreg.txt");

fn m4_max() -> SystemProfile {
    build_apple_profile(M4_HW, M4_DISP, M4_IOREG, "aarch64").expect("profile")
}

fn state_args() -> (
    SystemProfile,
    RuntimeStatus,
    Catalog,
    UseCases,
    BenchStore,
    Option<u64>,
) {
    (
        m4_max(),
        RuntimeStatus {
            ollama_version: Some("0.40.16".to_string()),
            ollama_running: true,
            ollama_models: 3,
            llamacpp_running: false,
            ollama_url: "http://127.0.0.1:11434".to_string(),
            llamacpp_url: "http://127.0.0.1:8080".to_string(),
        },
        Catalog::embedded().expect("catalog"),
        UseCases::embedded().expect("profiles"),
        BenchStore {
            path: PathBuf::from("unused.json"),
            records: Vec::new(),
        },
        None,
    )
}

/// LLM-mode state used by the original render snapshot tests.
fn state() -> TuiState {
    let (p, r, c, u, b, m) = state_args();
    TuiState::new_llm(p, r, c, u, b, m)
}

/// Default NPU-first state.
fn npu_state() -> TuiState {
    let (p, r, c, u, b, m) = state_args();
    TuiState::new(p, r, c, u, b, m)
}

fn press(s: &mut TuiState, code: KeyCode) {
    s.handle_key(KeyEvent::new(code, KeyModifiers::NONE));
}

fn render_state(state: &TuiState, width: u16, height: u16) -> String {
    let mut terminal = Terminal::new(TestBackend::new(width, height)).expect("terminal");
    terminal
        .draw(|frame| ui::render(frame, state))
        .expect("draw");
    let buffer = terminal.backend().buffer().clone();
    let mut out = String::new();
    for y in 0..height {
        for x in 0..width {
            out.push_str(buffer[(x, y)].symbol());
        }
        out.push('\n');
    }
    out
}

#[test]
fn render_120x36_shows_header_tabs_best_pick_and_breakdown() {
    let mut s = state();
    press(&mut s, KeyCode::Char('3')); // Cyber
    let screen = render_state(&s, 120, 36);

    assert!(screen.contains("Apple M4 Max"), "header missing");
    assert!(screen.contains("ANE ✓"), "ANE status missing");
    assert!(screen.contains("Ollama 0.40.16"), "ollama status missing");
    assert!(screen.contains("410GB/s"), "bandwidth missing");
    assert!(screen.contains("1 Chat"), "chat tab missing");
    assert!(screen.contains("3 Cyber"), "cyber tab missing");
    assert!(screen.contains("BEST PICK"), "best pick title missing");
    assert!(screen.contains("Cyber models"), "list title missing");
    assert!(screen.contains("Composite:"), "composite line missing");
    assert!(screen.contains("Quality"), "quality row missing");
    assert!(screen.contains("Speed"), "speed row missing");
    assert!(screen.contains("Fit"), "fit row missing");
    assert!(screen.contains("Context"), "context row missing");
    assert!(screen.contains("Q8_0"), "quantization missing");
    assert!(
        screen.contains("Run: ollama run lily-cybersecurity:8b"),
        "run command missing"
    );
    assert!(screen.contains("[q] quit"), "footer hint missing");
    assert!(
        screen.contains("Lily Cybersecurity 8B"),
        "winner name missing"
    );
}

#[test]
fn render_80x24_does_not_panic_and_keeps_core_panels() {
    let mut s = state();
    press(&mut s, KeyCode::Char('3')); // Cyber
    let screen = render_state(&s, 80, 24);
    assert!(screen.contains("Apple M4 Max"));
    assert!(screen.contains("BEST PICK"));
    assert!(screen.contains("Composite:"));
    assert!(screen.contains("Run:"));
    assert!(screen.contains("lily-cybersecurity"));
    assert!(screen.contains("3 Cyber"));
    assert!(screen.lines().count() == 24);
}

#[test]
fn render_updates_when_switching_use_case_tabs() {
    let mut s = state();
    press(&mut s, KeyCode::Char('1'));
    let chat = render_state(&s, 120, 36);
    assert!(chat.contains("Chat models"));
    assert!(chat.contains("Qwen3 30B A3B"));

    press(&mut s, KeyCode::Char('2'));
    let coder = render_state(&s, 120, 36);
    assert!(coder.contains("Coder models"));
    assert!(coder.contains("Qwen2.5 Coder 7B"));
    assert!(coder.contains("ollama run qwen2.5-coder:7b"));
}

#[test]
fn render_search_mode_shows_edit_prompt_and_filtered_rows() {
    let mut s = state();
    press(&mut s, KeyCode::Char('/'));
    for ch in "coder".chars() {
        press(&mut s, KeyCode::Char(ch));
    }
    let screen = render_state(&s, 120, 36);
    assert!(screen.contains("Search: coder█"));
    assert!(screen.contains("Coder"), "matching row should appear");
    assert!(screen.contains("Enter apply"), "edit hint missing");

    press(&mut s, KeyCode::Enter);
    let filtered = render_state(&s, 120, 36);
    assert!(filtered.contains("Filter: \"coder\""));
    assert!(filtered.contains("General models"));
    assert!(filtered.contains("Qwen2.5 Coder"));
}

#[test]
fn render_help_overlay_lists_keybindings() {
    let mut s = state();
    press(&mut s, KeyCode::Char('?'));
    let screen = render_state(&s, 120, 36);
    assert!(screen.contains("Keybindings"));
    assert!(screen.contains("Switch use case"));
    assert!(screen.contains("Search (Enter apply, Esc cancel)"));
    assert!(screen.contains("Quit"));
}

#[test]
fn render_detail_overlay_shows_memory_math() {
    let mut s = state();
    press(&mut s, KeyCode::Char('3'));
    press(&mut s, KeyCode::Enter);
    let screen = render_state(&s, 120, 36);
    assert!(screen.contains("Model details"));
    assert!(screen.contains("Composite score:"));
    assert!(screen.contains("weights"));
    assert!(screen.contains("KV"));
    assert!(screen.contains("Pool:"));
}

#[test]
fn render_empty_filter_shows_empty_state_without_panic() {
    let mut s = state();
    press(&mut s, KeyCode::Char('/'));
    for ch in "zzzzzz".chars() {
        press(&mut s, KeyCode::Char(ch));
    }
    press(&mut s, KeyCode::Enter);
    let screen = render_state(&s, 120, 36);
    assert!(screen.contains("No models match"));
    assert!(screen.contains("Filter: \"zzzzzz\""));
}

#[test]
fn npu_default_render_120x36_shows_npu_tabs_and_breakdown() {
    let s = npu_state();
    let screen = render_state(&s, 120, 36);

    assert!(screen.contains("ANE ✓ 38 TOPS"), "NPU header badge missing");
    assert!(screen.contains("Core ML ✓"), "Core ML badge missing");
    assert!(screen.contains("Apple M4 Max"));
    assert!(screen.contains("1 Vision"));
    assert!(screen.contains("2 Speech/Audio"));
    assert!(screen.contains("3 Image/Gen"));
    assert!(screen.contains("4 Classify/Embed"));
    assert!(screen.contains("Vision models"));
    assert!(screen.contains("BEST PICK"));
    assert!(screen.contains("YOLO11n (Core ML)"));
    assert!(screen.contains("Composite:"));
    assert!(screen.contains("Quality"));
    assert!(screen.contains("Hw match"));
    assert!(screen.contains("Task: detection"));
    assert!(screen.contains("Unit: CPU_AND_NE"));
    assert!(screen.contains("Path: NPU"));
    assert!(screen.contains("Latency:"));
    assert!(screen.contains("Next: npulab bench-npu"));
    assert!(screen.contains("[a] ANE-only:off"));
    assert!(screen.contains("[m] mode:npu"));
    assert!(screen.contains("[q] quit"));
}

#[test]
fn npu_default_render_80x24_keeps_core_panels() {
    let s = npu_state();
    let screen = render_state(&s, 80, 24);
    assert!(screen.contains("Apple M4 Max"));
    assert!(screen.contains("BEST PICK"));
    assert!(screen.contains("YOLO11n"));
    assert!(screen.contains("Composite:"));
    assert!(screen.contains("1 Vision"));
    assert!(screen.contains("Task:"));
    assert_eq!(screen.lines().count(), 24);
}

#[test]
fn npu_tabs_switch_rendered_models() {
    let mut s = npu_state();
    press(&mut s, KeyCode::Char('2'));
    let speech = render_state(&s, 120, 36);
    assert!(speech.contains("Speech/Audio models"));
    assert!(speech.contains("Whisper Small"));
    assert!(speech.contains("Task: speech_to_text"));

    press(&mut s, KeyCode::Char('3'));
    let image = render_state(&s, 120, 36);
    assert!(image.contains("Image/Gen models"));
    assert!(image.contains("Real-ESRGAN"));

    press(&mut s, KeyCode::Char('4'));
    let embed = render_state(&s, 120, 36);
    assert!(embed.contains("Classify/Embed models"));
    assert!(embed.contains("BGE Small"));
}

#[test]
fn npu_ane_filter_updates_footer_and_title() {
    let mut s = npu_state();
    press(&mut s, KeyCode::Char('a'));
    let screen = render_state(&s, 120, 36);
    assert!(screen.contains("[a] ANE-only:on"));
    assert!(screen.contains("ANE only"));
}

#[test]
fn npu_search_mode_renders_prompt_and_filter() {
    let mut s = npu_state();
    press(&mut s, KeyCode::Char('2')); // Speech tab
    press(&mut s, KeyCode::Char('/'));
    for ch in "whisper".chars() {
        press(&mut s, KeyCode::Char(ch));
    }
    let editing = render_state(&s, 120, 36);
    assert!(editing.contains("Search: whisper█"));
    assert!(editing.contains("Enter apply"));
    press(&mut s, KeyCode::Enter);
    let filtered = render_state(&s, 120, 36);
    assert!(filtered.contains("Filter: \"whisper\""));
    assert!(filtered.contains("Whisper"));
}

#[test]
fn mode_toggle_renders_llm_tabs_and_footer() {
    let mut s = npu_state();
    press(&mut s, KeyCode::Char('m'));
    let screen = render_state(&s, 120, 36);
    assert!(screen.contains("1 Chat"));
    assert!(screen.contains("7 Embedding"));
    assert!(screen.contains("[m] mode:llm"));
    assert!(
        screen.contains("ANE ✓ 38 TOPS"),
        "NPU badge stays in LLM mode too"
    );
}

#[test]
fn npu_help_and_detail_overlays_render() {
    let mut s = npu_state();
    press(&mut s, KeyCode::Char('?'));
    let help = render_state(&s, 120, 36);
    assert!(help.contains("Switch NPU / LLM mode"));
    assert!(help.contains("ANE-only filter"));
    assert!(help.contains("NPU tabs"));

    press(&mut s, KeyCode::Char('?'));
    press(&mut s, KeyCode::Enter);
    let detail = render_state(&s, 120, 36);
    assert!(detail.contains("Model details"));
    assert!(detail.contains("Execution path: NPU"));
    assert!(detail.contains("Compute unit: CPU_AND_NE"));
    assert!(detail.contains("Latency:"));
}
