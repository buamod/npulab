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
        screen.contains("Run: ollama run qwen2.5-coder:7b"),
        "run command missing"
    );
    assert!(screen.contains("[q] quit"), "footer hint missing");
    assert!(screen.contains("Qwen2.5 Coder 7B"), "winner name missing");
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
    assert!(screen.contains("qwen2.5-coder"));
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

// ---------------- Unified dense renderer ----------------

fn unified_state() -> TuiState {
    let (p, r, c, u, b, m) = state_args();
    TuiState::new_unified(p, r, c, u, b, m)
}

#[test]
fn unified_render_140x40_shows_dense_layout_and_honest_header() {
    let s = unified_state();
    let screen = render_state(&s, 140, 40);
    assert!(screen.contains("NPU (Core ML / static graphs): Apple ANE"));
    assert!(screen.contains("GPU (LLM GGUF/MLX)"));
    assert!(screen.contains("LLM chat = GPU, not the Neural Engine"));
    assert!(screen.contains("Core ML: ✓"));
    assert!(screen.contains("Models ("));
    assert!(screen.contains("Fit [f]: All Possible"));
    assert!(screen.contains("Accel [m]: All"));
    assert!(screen.contains("Provider [p]: All"));
    assert!(screen.contains("Use Case [u]: All"));
    assert!(screen.contains("Sort [s]: score"));
    assert!(screen.contains("More Models [S]"));
    assert!(screen.contains("Theme [t]: Default"));
    assert!(screen.contains("Model"));
    assert!(screen.contains("Score"));
    assert!(screen.contains("Speed"));
    assert!(screen.contains("Fit"));
    assert!(screen.contains("Use Case"));
    assert!(screen.contains("Guide [w]"));
    let first = s.unified_visible()[0].name.clone();
    let short: String = first.chars().take(10).collect();
    assert!(
        screen.contains(&short),
        "first row {short:?} missing from screen"
    );
}

#[test]
fn unified_render_80x24_does_not_panic_and_keeps_core_panels() {
    let s = unified_state();
    let screen = render_state(&s, 80, 24);
    assert!(screen.contains("NPU (Core ML"));
    assert!(screen.contains("Models ("));
    assert!(screen.contains("Fit [f]"));
    assert!(screen.contains("Score"));
    assert_eq!(screen.lines().count(), 24);
}

#[test]
fn unified_fit_key_updates_count_on_screen() {
    let mut s = unified_state();
    let all = render_state(&s, 140, 40);
    let total = s.unified_rows.len();
    let all_count = s.visible_count();
    let all_marker = format!("Models ({all_count}/{total})");
    assert!(all.contains(&all_marker), "missing {all_marker}");

    press(&mut s, KeyCode::Char('f'));
    let laptop_count = s.visible_count();
    assert!(laptop_count < all_count);
    let laptop = render_state(&s, 140, 40);
    assert!(laptop.contains("Fit [f]: Fits Laptop"));
    assert!(laptop.contains(&format!("Models ({laptop_count}/{total})")));
    assert!(!laptop.contains(&all_marker));

    press(&mut s, KeyCode::Char('f'));
    let native = render_state(&s, 140, 40);
    assert!(native.contains("Fit [f]: My NPU Native"));
    press(&mut s, KeyCode::Char('f'));
    let perfect = render_state(&s, 140, 40);
    assert!(perfect.contains("Fit [f]: Perfect Only"));
}

#[test]
fn unified_theme_cycles_label_and_header_color() {
    use npulab::tui::theme::Theme;
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;

    let mut s = unified_state();
    press(&mut s, KeyCode::Char('t'));
    assert_eq!(s.theme, Theme::Dracula);
    let screen = render_state(&s, 140, 40);
    assert!(screen.contains("Theme [t]: Dracula"));
    assert!(screen.contains("Theme: Dracula"));

    let mut terminal = Terminal::new(TestBackend::new(140, 40)).expect("terminal");
    terminal.draw(|frame| ui::render(frame, &s)).expect("draw");
    let buffer = terminal.backend().buffer().clone();
    let fg = buffer[(0, 0)].style().fg;
    assert_eq!(fg, Some(Theme::Dracula.colors().accent));
}

#[test]
fn unified_modals_render_guide_remote_search_detail_and_help() {
    let mut s = unified_state();

    press(&mut s, KeyCode::Char('w'));
    let guide = render_state(&s, 140, 40);
    assert!(guide.contains("How to search, download & run"));
    assert!(guide.contains("NOT the Neural Engine"));
    assert!(guide.contains("Step 1 — Search"));
    assert!(guide.contains("Step 2 — Download"));
    assert!(guide.contains("Step 3 — Run / benchmark"));
    assert!(guide.contains("npulab pull"));
    assert!(guide.contains("npulab bench-npu"));
    press(&mut s, KeyCode::Esc);

    press(&mut s, KeyCode::Char('S'));
    for ch in "whisper".chars() {
        press(&mut s, KeyCode::Char(ch));
    }
    let remote = render_state(&s, 140, 40);
    assert!(remote.contains("Search Hugging Face for more models"));
    assert!(remote.contains("Query: whisper█"));
    press(&mut s, KeyCode::Esc);

    press(&mut s, KeyCode::Enter);
    let detail = render_state(&s, 140, 40);
    assert!(detail.contains("Model details / Action card"));
    assert!(detail.contains("Composite score:"));
    assert!(detail.contains("Run:"));
    press(&mut s, KeyCode::Esc);

    press(&mut s, KeyCode::Char('?'));
    let help = render_state(&s, 140, 40);
    assert!(help.contains("Keybindings"));
    assert!(help.contains("Accelerator filter"));
    assert!(help.contains("Installed models only"));
    assert!(!help.contains("Switch NPU / LLM mode"));
    assert!(help.contains("Search Hugging Face"));
}

#[test]
fn unified_search_prompt_and_empty_state_render() {
    let mut s = unified_state();
    press(&mut s, KeyCode::Char('/'));
    for ch in "whisper".chars() {
        press(&mut s, KeyCode::Char(ch));
    }
    let editing = render_state(&s, 140, 40);
    assert!(editing.contains("Search: whisper█"));
    assert!(editing.contains("Enter apply"));
    press(&mut s, KeyCode::Enter);
    let filtered = render_state(&s, 140, 40);
    assert!(filtered.contains("Filter: \"whisper\""));
    assert!(filtered.contains("Models ("));

    press(&mut s, KeyCode::Char('/'));
    for ch in "zzzzzz".chars() {
        press(&mut s, KeyCode::Char(ch));
    }
    press(&mut s, KeyCode::Enter);
    let empty = render_state(&s, 140, 40);
    assert!(empty.contains("No models match"));
    assert!(empty.contains("Filter: \"zzzzzz\""));
}

#[test]
fn unified_theme_variants_render_without_panic() {
    use npulab::tui::theme::Theme;
    let mut s = unified_state();
    for theme in [
        Theme::Nord,
        Theme::Solarized,
        Theme::Monokai,
        Theme::Gruvbox,
        Theme::TokyoNight,
        Theme::CatppuccinLatte,
        Theme::CatppuccinFrappe,
        Theme::CatppuccinMocha,
    ] {
        s.set_theme(theme);
        let screen = render_state(&s, 140, 40);
        assert!(screen.contains(&format!("Theme: {}", theme.label())));
    }
}

#[test]
fn unified_action_card_and_guide_show_real_run_and_pull_commands() {
    let mut s = unified_state();
    press(&mut s, KeyCode::Char('w'));
    let guide = render_state(&s, 140, 40);
    assert!(guide.contains("npulab run <model-id> --input ./your-image.jpg"));
    assert!(guide.contains("npulab run <llm-model-id> --prompt"));
    press(&mut s, KeyCode::Esc);

    press(&mut s, KeyCode::Enter);
    let detail = render_state(&s, 140, 40);
    assert!(detail.contains("npulab run"));
    assert!(detail.contains("Pull: npulab pull"));
    assert!(detail.contains("Action card"));
}

struct RenderMockRemote {
    body: String,
}

impl npulab::search_remote::RemoteSearchClient for RenderMockRemote {
    fn search(&self, _query: &str, _limit: usize) -> Result<String, String> {
        Ok(self.body.clone())
    }
}

#[test]
fn unified_empty_conflict_message_is_actionable_and_x_clears() {
    let mut s = unified_state();
    press(&mut s, KeyCode::Char('f'));
    press(&mut s, KeyCode::Char('f')); // My NPU Native (NPU-only)
    press(&mut s, KeyCode::Char('7')); // Coder (GPU)
    let screen = render_state(&s, 140, 40);
    assert!(screen.contains("Models (0/246)"), "screen should be empty");
    assert!(screen.contains("No NPU-native Coder (GPU) models"));
    assert!(screen.contains("NOT the Neural Engine"));
    assert!(screen.contains("Press x to clear all filters."));
    assert!(screen.contains("My NPU Native (NPU-only)"));
    assert!(screen.contains("Coder (GPU)"));

    press(&mut s, KeyCode::Char('x'));
    let after = render_state(&s, 140, 40);
    assert!(after.contains("Models (246/246)"));
    assert!(after.contains("Fit [f]: All Possible"));
    assert!(after.contains("Use Case [u]: All"));
    assert!(!after.contains("No NPU-native Coder (GPU) models"));
}

#[test]
fn unified_scope_labels_show_npu_and_gpu_on_use_cases() {
    let mut s = unified_state();
    press(&mut s, KeyCode::Char('7')); // Coder
    let screen = render_state(&s, 140, 40);
    assert!(screen.contains("Use Case [u]: Coder (GPU)"));
    press(&mut s, KeyCode::Char('2')); // Vision (NPU)
    let screen = render_state(&s, 140, 40);
    assert!(screen.contains("Use Case [u]: Vision (NPU)"));
}

#[test]
fn unified_remote_search_modal_shows_results_and_banner_after_merge() {
    let mut s = unified_state();
    press(&mut s, KeyCode::Char('f'));
    press(&mut s, KeyCode::Char('f')); // conflict with Coder
    press(&mut s, KeyCode::Char('7'));
    assert_eq!(s.visible_count(), 0);
    press(&mut s, KeyCode::Char('S'));
    for ch in "whisper".chars() {
        press(&mut s, KeyCode::Char(ch));
    }
    press(&mut s, KeyCode::Enter);
    let client = RenderMockRemote {
        body: r#"[{"id":"neworg/WhisperKit-Demo","author":"neworg","createdAt":"2025-01-01T00:00:00Z","downloads":900,"likes":20,"tags":["coreml","whisper"]}]"#.to_string(),
    };
    let added = s.run_remote_search_with(&client).expect("remote search");
    assert_eq!(added, 1);

    let with_modal = render_state(&s, 140, 40);
    assert!(with_modal.contains("Search Hugging Face for more models"));
    assert!(with_modal.contains("1 results merged into the catalog"));
    assert!(with_modal.contains("Added 1 Hugging Face results for \"whisper\""));

    press(&mut s, KeyCode::Esc);
    let after = render_state(&s, 140, 40);
    assert!(!after.contains("Search Hugging Face for more models"));
    assert!(after.contains("Fit [f]: All Possible"));
    assert!(after.contains("Use Case [u]: All"));
    assert!(after.contains("Filter: \"whisper\""));
    assert!(after.contains("Added 1 Hugging Face results for \"whisper\""));
    assert!(after.contains("WhisperKit"));
}

#[test]
fn unified_stack_modal_renders_simultaneous_plan() {
    let mut s = unified_state();
    press(&mut s, KeyCode::Char('c'));
    let screen = render_state(&s, 140, 40);
    assert!(screen.contains("NPU + GPU Stack"));
    assert!(screen.contains("NPU + GPU simultaneous stack — CYBER profile"));
    assert!(screen.contains("NPU slots (offloaded to the Neural Engine)"));
    assert!(screen.contains("GPU slot (primary LLM"));
    assert!(screen.contains("NOT the Neural Engine"));
    assert!(screen.contains("Memory budget:"));
    assert!(screen.contains("npulab stack --profile cyber"));
}
