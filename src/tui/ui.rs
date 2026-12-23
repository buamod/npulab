use ratatui::Frame;
use ratatui::layout::{Alignment, Constraint, Direction, Layout, Rect};
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Clear, Paragraph, Wrap};

use crate::hardware::NpuVendor;
use crate::npu::NpuUseCase;
use crate::npu::score::npu_memory_budget_mb;
use crate::score::Confidence;
use crate::tui::state::{TuiMode, TuiState};
use crate::tui::theme;
use crate::usecase::UseCase;

fn header_text(state: &TuiState) -> String {
    let p = &state.profile;
    let npu = &p.npu;
    let npu_badge = if npu.present {
        let vendor = match npu.vendor {
            NpuVendor::AppleAne => "ANE",
            NpuVendor::IntelNpu => "Intel NPU",
            NpuVendor::AmdXdna => "AMD XDNA",
            NpuVendor::QualcommHexagon => "Hexagon",
            NpuVendor::None => "NPU",
        };
        let tops = npu
            .tops
            .map(|t| format!(" {t:.0} TOPS"))
            .unwrap_or_default();
        let coreml = if npu.coreml_available {
            "Core ML ✓"
        } else {
            "Core ML off"
        };
        format!("{vendor} ✓{tops} · {coreml}")
    } else {
        "none".to_string()
    };
    let ollama = match &state.runtimes.ollama_version {
        Some(v) => format!("Ollama {v}"),
        None => "Ollama off".to_string(),
    };
    format!(
        "npulab · NPU {npu_badge} · {} · {:.0}GB · {:.0}GB/s · {}",
        p.chip_name, p.ram_total_gb, p.memory_bandwidth_gbps, ollama
    )
}

fn tabs_line(state: &TuiState) -> Line<'static> {
    let mut spans: Vec<Span<'static>> = Vec::new();
    match state.mode {
        TuiMode::Npu => {
            for (i, uc) in NpuUseCase::ALL.iter().enumerate() {
                let label = format!(" {} {} ", i + 1, uc.label());
                let style = if *uc == state.npu_use_case {
                    theme::active_tab_style()
                } else {
                    theme::inactive_tab_style()
                };
                spans.push(Span::styled(label, style));
                spans.push(Span::raw(" "));
            }
        }
        TuiMode::Llm => {
            for (i, uc) in UseCase::ALL.iter().enumerate() {
                let label = format!(" {} {} ", i + 1, uc.label());
                let style = if *uc == state.use_case {
                    theme::active_tab_style()
                } else {
                    theme::inactive_tab_style()
                };
                spans.push(Span::styled(label, style));
                spans.push(Span::raw(" "));
            }
        }
    }
    Line::from(spans)
}

fn confidence_label(c: Confidence) -> &'static str {
    match c {
        Confidence::MeasuredLocal => "measured",
        Confidence::Estimated => "estimated",
    }
}

fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

fn list_offset(selected: usize, capacity: usize) -> usize {
    if capacity == 0 || selected < capacity {
        0
    } else {
        selected + 1 - capacity
    }
}

fn draw_list(frame: &mut Frame, area: Rect, state: &TuiState) {
    match state.mode {
        TuiMode::Llm => draw_llm_list(frame, area, state),
        TuiMode::Npu => draw_npu_list(frame, area, state),
    }
}

fn draw_llm_list(frame: &mut Frame, area: Rect, state: &TuiState) {
    let block = Block::default().borders(Borders::ALL).title(format!(
        " {} models · sort: {} ",
        state.use_case.label(),
        state.sort.label()
    ));
    let inner = block.inner(area);
    frame.render_widget(block, area);

    let visible = state.visible();
    if visible.is_empty() {
        let msg = Paragraph::new("No models match the current filter.")
            .style(theme::muted_style())
            .wrap(Wrap { trim: true });
        frame.render_widget(msg, inner);
        return;
    }

    let header = Line::from(Span::styled(
        format!(
            "  {:<2} {:<22} {:<6} {:<8} {:>6} {:>5}",
            "#", "Model", "Quant", "Fit", "tok/s", "Score"
        ),
        theme::header_style(),
    ));
    let mut lines: Vec<Line> = vec![header];

    let capacity = inner.height.saturating_sub(1) as usize;
    let offset = list_offset(state.selected, capacity);
    for (idx, r) in visible
        .iter()
        .enumerate()
        .skip(offset)
        .take(capacity.max(1))
    {
        let marker = if idx == state.selected { ">" } else { " " };
        let verdict = r.fit.verdict.label();
        let style = if idx == state.selected {
            theme::selected_row_style()
        } else {
            Style::default()
        };
        let base = format!(
            "{marker} #{} {:<22} {:<6} {:<8} {:>6.1} {:>5.1}",
            idx + 1,
            truncate(&r.name, 22),
            r.fit.quantization.label(),
            verdict,
            r.score.tps,
            r.score.composite
        );
        lines.push(Line::from(Span::styled(base, style)));
    }
    frame.render_widget(Paragraph::new(lines), inner);
}

fn draw_npu_list(frame: &mut Frame, area: Rect, state: &TuiState) {
    let ane_note = if state.ane_only { " · ANE only" } else { "" };
    let block = Block::default().borders(Borders::ALL).title(format!(
        " {} models · sort: {}{} ",
        state.npu_use_case.label(),
        state.sort.label(),
        ane_note
    ));
    let inner = block.inner(area);
    frame.render_widget(block, area);

    let visible = state.visible_npu();
    if visible.is_empty() {
        let msg = Paragraph::new("No models match the current filter.")
            .style(theme::muted_style())
            .wrap(Wrap { trim: true });
        frame.render_widget(msg, inner);
        return;
    }

    let header = Line::from(Span::styled(
        format!(
            "  {:<2} {:<18} {:<11} {:<3} {:<10} {:>6} {:>5}",
            "#", "Model", "Task", "ANE", "Unit", "ms", "Score"
        ),
        theme::header_style(),
    ));
    let mut lines: Vec<Line> = vec![header];

    let capacity = inner.height.saturating_sub(1) as usize;
    let offset = list_offset(state.selected, capacity);
    for (idx, r) in visible
        .iter()
        .enumerate()
        .skip(offset)
        .take(capacity.max(1))
    {
        let marker = if idx == state.selected { ">" } else { " " };
        let style = if idx == state.selected {
            theme::selected_row_style()
        } else {
            Style::default()
        };
        let base = format!(
            "{marker} #{:<2} {:<18} {:<11} {:<3} {:<10} {:>6.1} {:>5.1}",
            idx + 1,
            truncate(&r.name, 18),
            truncate(r.task.id(), 11),
            r.ane_supported.label(),
            r.compute_unit.label(),
            r.score.latency_ms,
            r.score.composite
        );
        lines.push(Line::from(Span::styled(base, style)));
    }
    frame.render_widget(Paragraph::new(lines), inner);
}

fn draw_breakdown(frame: &mut Frame, area: Rect, state: &TuiState) {
    let block = Block::default().borders(Borders::ALL).title(" BEST PICK ");
    let inner = block.inner(area);
    frame.render_widget(block, area);

    match state.mode {
        TuiMode::Llm => draw_llm_breakdown(frame, inner, state),
        TuiMode::Npu => draw_npu_breakdown(frame, inner, state),
    }
}

fn draw_llm_breakdown(frame: &mut Frame, inner: Rect, state: &TuiState) {
    let Some(r) = state.selected_model() else {
        let msg = Paragraph::new("—")
            .style(theme::muted_style())
            .alignment(Alignment::Center);
        frame.render_widget(msg, inner);
        return;
    };
    let s = &r.score;
    let mut lines: Vec<Line> = Vec::new();
    lines.push(Line::from(Span::styled(
        r.name.clone(),
        theme::header_style(),
    )));
    lines.push(Line::from(Span::styled(
        format!("{} · {}", r.model_id, r.family),
        theme::muted_style(),
    )));
    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled(
        format!("Composite: {:.1}/100", s.composite),
        Style::default(),
    )));
    lines.push(Line::from(format!(
        "  Quality  {} {:>5.1}",
        theme::score_bar(s.quality),
        s.quality
    )));
    lines.push(Line::from(format!(
        "  Speed    {} {:>5.1}",
        theme::score_bar(s.speed),
        s.speed
    )));
    lines.push(Line::from(format!(
        "  Fit      {} {:>5.1}",
        theme::score_bar(s.fit),
        s.fit
    )));
    lines.push(Line::from(format!(
        "  Context  {} {:>5.1}",
        theme::score_bar(s.context),
        s.context
    )));
    lines.push(Line::from(""));
    lines.push(Line::from(format!(
        "Quant: {} · Ctx: {}",
        r.fit.quantization.label(),
        r.fit.context
    )));
    lines.push(Line::from(format!(
        "Mode: {} · Fit: {}",
        r.fit.run_mode.label(),
        r.fit.verdict.label()
    )));
    lines.push(Line::from(format!(
        "Memory: {:.2} / {:.1} GB ({:.0}%)",
        r.fit.required_gb,
        state.profile.vram_pool_gb,
        r.fit.utilization * 100.0
    )));
    lines.push(Line::from(format!(
        "Speed: {:.1} tok/s ({})",
        s.tps,
        confidence_label(s.confidence)
    )));
    lines.push(Line::from(Span::styled(
        format!("Run: {}", r.run_command),
        Style::default(),
    )));
    let para = Paragraph::new(lines).wrap(Wrap { trim: false });
    frame.render_widget(para, inner);
}

fn draw_npu_breakdown(frame: &mut Frame, inner: Rect, state: &TuiState) {
    let Some(r) = state.selected_npu_model() else {
        let msg = Paragraph::new("—")
            .style(theme::muted_style())
            .alignment(Alignment::Center);
        frame.render_widget(msg, inner);
        return;
    };
    let s = &r.score;
    let budget_mb = npu_memory_budget_mb(&state.profile);
    let mut lines: Vec<Line> = Vec::new();
    lines.push(Line::from(Span::styled(
        r.name.clone(),
        theme::header_style(),
    )));
    lines.push(Line::from(Span::styled(
        format!("{} · {}", r.model_id, r.family),
        theme::muted_style(),
    )));
    lines.push(Line::from(""));
    lines.push(Line::from(format!("Composite: {:.1}/100", s.composite)));
    lines.push(Line::from(format!(
        "  Quality  {} {:>5.1}",
        theme::score_bar(s.quality),
        s.quality
    )));
    lines.push(Line::from(format!(
        "  Speed    {} {:>5.1}",
        theme::score_bar(s.speed),
        s.speed
    )));
    lines.push(Line::from(format!(
        "  Fit      {} {:>5.1}",
        theme::score_bar(s.fit),
        s.fit
    )));
    lines.push(Line::from(format!(
        "  Hw match {} {:>5.1}",
        theme::score_bar(s.hardware_match),
        s.hardware_match
    )));
    lines.push(Line::from(""));
    lines.push(Line::from(format!(
        "Task: {} · Framework: {}",
        r.task.id(),
        r.framework.label()
    )));
    lines.push(Line::from(format!(
        "ANE: {} · Unit: {}",
        r.ane_supported.label(),
        r.compute_unit.label()
    )));
    lines.push(Line::from(format!(
        "Path: {} · Verdict: {}",
        r.execution_path.label(),
        r.verdict.label()
    )));
    lines.push(Line::from(format!(
        "Memory: {:.0} / {:.0} MB",
        r.memory_mb, budget_mb
    )));
    lines.push(Line::from(format!(
        "Latency: {:.2} ms ({}) · {:.1} inf/s",
        s.latency_ms,
        confidence_label(s.confidence),
        s.throughput_ips
    )));
    lines.push(Line::from(format!("Next: {}", r.example_command)));
    let para = Paragraph::new(lines).wrap(Wrap { trim: false });
    frame.render_widget(para, inner);
}

fn footer_line(state: &TuiState) -> Line<'static> {
    if state.search_editing {
        return Line::from(vec![
            Span::styled("Search: ", theme::header_style()),
            Span::raw(format!("{}█", state.search)),
            Span::styled("   (Enter apply · Esc cancel)", theme::muted_style()),
        ]);
    }
    let mut parts = match state.mode {
        TuiMode::Npu => vec![
            "[/] search".to_string(),
            format!("[a] ANE-only:{}", if state.ane_only { "on" } else { "off" }),
            format!("[s] sort:{}", state.sort.label()),
            "[m] mode:npu".to_string(),
            "[Enter] details".to_string(),
            "[?] help".to_string(),
            "[q] quit".to_string(),
        ],
        TuiMode::Llm => vec![
            "[/] search".to_string(),
            format!(
                "[p] perfect:{}",
                if state.perfect_only { "on" } else { "off" }
            ),
            format!("[s] sort:{}", state.sort.label()),
            "[m] mode:llm".to_string(),
            "[Enter] details".to_string(),
            "[?] help".to_string(),
            "[q] quit".to_string(),
        ],
    };
    if !state.search.is_empty() {
        parts.insert(0, format!("Filter: \"{}\"", state.search));
    }
    Line::from(Span::styled(parts.join("  "), theme::muted_style()))
}

fn centered_rect(percent_x: u16, percent_y: u16, area: Rect) -> Rect {
    let vertical = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Percentage((100 - percent_y) / 2),
            Constraint::Percentage(percent_y),
            Constraint::Percentage((100 - percent_y) / 2),
        ])
        .split(area);
    Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage((100 - percent_x) / 2),
            Constraint::Percentage(percent_x),
            Constraint::Percentage((100 - percent_x) / 2),
        ])
        .split(vertical[1])[1]
}

fn unified_help_lines() -> Vec<Line<'static>> {
    [
        "f                        Fit filter",
        "m                        Accelerator filter",
        "p                        Provider filter",
        "a                        Installed models only",
        "1-7 · Tab · Shift+Tab    Pick or cycle the use case (1 = All)",
        "u                        Next use case",
        "x                        Clear all filters",
        "j/k · ↑/↓ · g/G          Move selection",
        "Enter                    Toggle model details",
        "/                        Search (Enter apply, Esc cancel)",
        "s                        Cycle sort",
        "S                        Search Hugging Face (+ saves the first result)",
        "c · w · t                Stack planner · Guide · Theme",
        "?                        Toggle this help",
        "q · Ctrl-C               Quit",
        "Esc                      Close overlay or quit",
    ]
    .into_iter()
    .map(Line::from)
    .collect()
}

fn draw_help_overlay(frame: &mut Frame, area: Rect, unified: bool) {
    let popup = centered_rect(74, 74, area);
    frame.render_widget(Clear, popup);
    let lines = vec![
        Line::from(Span::styled("NPU LAB — Keybindings", theme::header_style())),
        Line::from(""),
        Line::from("m                        Switch NPU / LLM mode"),
        Line::from(
            "1-4                      NPU tabs: Vision, Speech/Audio, Image/Gen, Classify/Embed",
        ),
        Line::from(
            "1-7 (LLM mode)           LLM tabs: Chat, Coder, Cyber, Reasoning, General, Multimodal, Embedding",
        ),
        Line::from("Tab · Shift+Tab          Cycle tabs · Switch use case (LLM) / NPU tasks"),
        Line::from("a                        Toggle ANE-only filter (NPU mode)"),
        Line::from("p                        Toggle Perfect only (LLM mode)"),
        Line::from("j/k · ↑/↓ · g/G          Move selection"),
        Line::from("Enter                    Toggle model details"),
        Line::from("/                        Search (Enter apply, Esc cancel)"),
        Line::from("s                        Cycle sort: score → throughput → memory"),
        Line::from("?                        Toggle this help"),
        Line::from("q                        Quit"),
        Line::from("Esc                      Close overlay or quit"),
        Line::from(
            "f · t · S · w · x · c    Fit filter · Theme · Search Hugging Face · Guide · Clear all filters · Stack planner",
        ),
        Line::from(""),
        Line::from(Span::styled(
            "NPU / ANE is used by Core ML tasks; LLM chat runs on the GPU via Ollama/llama.cpp.",
            theme::muted_style(),
        )),
    ];
    let lines = if unified {
        let mut all = vec![lines[0].clone(), Line::from("")];
        all.extend(unified_help_lines());
        all.push(Line::from(""));
        all.push(lines[lines.len() - 1].clone());
        all
    } else {
        lines
    };
    let para = Paragraph::new(lines)
        .wrap(Wrap { trim: false })
        .block(Block::default().borders(Borders::ALL).title(" Help "));
    frame.render_widget(para, popup);
}

fn draw_detail_overlay(frame: &mut Frame, area: Rect, state: &TuiState) {
    let popup = centered_rect(74, 74, area);
    frame.render_widget(Clear, popup);
    let lines = match state.mode {
        TuiMode::Llm => match state.selected_model() {
            Some(r) => {
                let s = &r.score;
                vec![
                    Line::from(Span::styled(r.name.clone(), theme::header_style())),
                    Line::from(format!("id: {} · family: {}", r.model_id, r.family)),
                    Line::from(format!("ollama: {}", r.ollama_tag)),
                    Line::from(""),
                    Line::from(format!("Composite score: {:.1}/100", s.composite)),
                    Line::from(format!(
                        "Quality {:.1} · Speed {:.1} · Fit {:.1} · Context {:.1}",
                        s.quality, s.speed, s.fit, s.context
                    )),
                    Line::from(format!(
                        "tok/s {:.1} ({}) · estimated {:.1}",
                        s.tps,
                        confidence_label(s.confidence),
                        s.tps_estimated
                    )),
                    Line::from(""),
                    Line::from(format!(
                        "Quantization: {} · Context: {}",
                        r.fit.quantization.label(),
                        r.fit.context
                    )),
                    Line::from(format!(
                        "Run mode: {} · Verdict: {}",
                        r.fit.run_mode.label(),
                        r.fit.verdict.label()
                    )),
                    Line::from(format!(
                        "Memory: weights {:.2} GB + KV {:.2} GB = {:.2} GB required",
                        r.fit.weights_gb, r.fit.kv_cache_gb, r.fit.required_gb
                    )),
                    Line::from(format!(
                        "Pool: {:.1} GB · utilization {:.0}%",
                        state.profile.vram_pool_gb,
                        r.fit.utilization * 100.0
                    )),
                    Line::from(""),
                    Line::from(format!("Run: {}", r.run_command)),
                ]
            }
            None => vec![Line::from("No model selected.")],
        },
        TuiMode::Npu => match state.selected_npu_model() {
            Some(r) => {
                let s = &r.score;
                vec![
                    Line::from(Span::styled(r.name.clone(), theme::header_style())),
                    Line::from(format!("id: {} · family: {}", r.model_id, r.family)),
                    Line::from(format!("framework: {}", r.framework.label())),
                    Line::from(""),
                    Line::from(format!("Composite score: {:.1}/100", s.composite)),
                    Line::from(format!(
                        "Quality {:.1} · Speed {:.1} · Fit {:.1} · Hw match {:.1}",
                        s.quality, s.speed, s.fit, s.hardware_match
                    )),
                    Line::from(format!(
                        "Task: {} · ANE: {} · Compute unit: {}",
                        r.task.id(),
                        r.ane_supported.label(),
                        r.compute_unit.label()
                    )),
                    Line::from(format!(
                        "Execution path: {} · Verdict: {}",
                        r.execution_path.label(),
                        r.verdict.label()
                    )),
                    Line::from(format!(
                        "Latency: {:.2} ms ({}) · estimated {:.2} ms · {:.1} inf/s",
                        s.latency_ms,
                        confidence_label(s.confidence),
                        s.latency_estimated_ms,
                        s.throughput_ips
                    )),
                    Line::from(format!(
                        "Memory: {:.1} MB · iterations/ref latency scale 38 TOPS",
                        r.memory_mb
                    )),
                    Line::from(""),
                    Line::from(format!("Next: {}", r.example_command)),
                ]
            }
            None => vec![Line::from("No NPU model selected.")],
        },
    };
    let para = Paragraph::new(lines).wrap(Wrap { trim: false }).block(
        Block::default()
            .borders(Borders::ALL)
            .title(" Model details "),
    );
    frame.render_widget(para, popup);
}

/// Render the full TUI frame.
pub fn render(frame: &mut Frame, state: &TuiState) {
    if state.unified {
        render_unified(frame, state);
        return;
    }
    let area = frame.area();
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1), // header
            Constraint::Length(1), // tabs
            Constraint::Min(5),    // main
            Constraint::Length(1), // footer
        ])
        .split(area);

    frame.render_widget(
        Paragraph::new(Span::styled(header_text(state), theme::header_style())),
        chunks[0],
    );
    frame.render_widget(Paragraph::new(tabs_line(state)), chunks[1]);

    let main = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(55), Constraint::Percentage(45)])
        .split(chunks[2]);
    draw_list(frame, main[0], state);
    draw_breakdown(frame, main[1], state);

    frame.render_widget(Paragraph::new(footer_line(state)), chunks[3]);

    if state.show_help {
        draw_help_overlay(frame, area, state.unified);
    }
    if state.show_detail {
        draw_detail_overlay(frame, area, state);
    }
}

// ---------------- Unified dense browser ----------------

fn npu_short_label(vendor: NpuVendor) -> &'static str {
    match vendor {
        NpuVendor::AppleAne => "Apple ANE",
        NpuVendor::IntelNpu => "Intel NPU",
        NpuVendor::AmdXdna => "AMD XDNA",
        NpuVendor::QualcommHexagon => "Qualcomm Hexagon",
        NpuVendor::None => "none",
    }
}

fn unified_header_lines(
    state: &TuiState,
    palette: crate::tui::theme::ThemePalette,
) -> Vec<Line<'static>> {
    let p = &state.profile;
    let npu = &p.npu;
    let npu_text = if npu.present {
        format!(
            "{} {}{} · {}",
            npu_short_label(npu.vendor),
            npu.tops
                .map(|t| format!("{t:.0} TOPS · "))
                .unwrap_or_default(),
            npu.name,
            if npu.coreml_available {
                "Core ML ✓"
            } else {
                "Core ML off"
            }
        )
    } else {
        format!(
            "none · Core ML {}",
            if npu.coreml_available { "✓" } else { "off" }
        )
    };
    let ollama = match &state.runtimes.ollama_version {
        Some(v) => format!("{v} ({} installed ✓)", state.runtimes.ollama_models),
        None => "not running".to_string(),
    };
    let line1 = format!(
        " NPU (Core ML / static graphs): {npu_text}  |  GPU (LLM GGUF/MLX): {} · {} · {:.1} GB pool · {:.0} GB/s",
        p.gpu_name,
        p.backend.label(),
        p.vram_pool_gb,
        p.memory_bandwidth_gbps
    );
    let visible = state.visible_count();
    let total = state.unified_rows.len();
    let line2 = format!(
        " Core ML: {}  |  Ollama: {ollama}  |  llama.cpp: {}  |  LLM chat = GPU, not the Neural Engine  |  Showing {visible}/{total}",
        if npu.coreml_available { "✓" } else { "off" },
        if state.runtimes.llamacpp_running {
            "running ✓"
        } else {
            "off"
        }
    );
    let mut lines = vec![
        Line::from(Span::styled(line1, palette.header_style())),
        Line::from(Span::styled(line2, palette.muted_style())),
    ];
    match &state.status_message {
        Some(msg) => lines.push(Line::from(Span::styled(
            format!(" ★ {msg}"),
            Style::default()
                .fg(palette.good)
                .add_modifier(ratatui::style::Modifier::BOLD),
        ))),
        None => lines.push(Line::from("")),
    }
    lines
}

fn unified_filter_lines(state: &TuiState) -> Vec<Line<'static>> {
    let line1 = format!(
        " Fit [f]: {}  Accel [m]: {}  Provider [p]: {}  Use Case [u]: {}",
        state.fit_filter.display_label(),
        state.accel_filter.label(),
        state.provider_filter.label(),
        state.use_case_filter.label()
    );
    let line2 = format!(
        " Sort [s]: {}  Avail [a]: {}  Search [/]  More Models [S]  Theme [t]: {}  Guide [w]  Help [?]",
        state.sort.label(),
        if state.installed_only {
            "Installed ✓"
        } else {
            "All"
        },
        state.theme.label()
    );
    vec![Line::from(line1), Line::from(line2)]
}

fn unified_empty_lines(state: &TuiState) -> Vec<Line<'static>> {
    let npu_only = state.fit_filter == crate::unified::FitFilter::MyNpuNative;
    let gpu_case = matches!(
        state.use_case_filter,
        crate::tui::state::UseCaseFilter::Llm(_)
    );
    if npu_only && gpu_case {
        let case_label = state.use_case_filter.label();
        vec![
            Line::from(format!(
                "No NPU-native {case_label} models — coding/chat LLMs run on the GPU via Ollama/llama.cpp, NOT the Neural Engine."
            )),
            Line::from(format!(
                "Press f → Fits Laptop or All Possible to see GPU {case_label} models, or u → All / Vision / Speech for NPU-native tasks."
            )),
            Line::from("Press x to clear all filters."),
        ]
    } else {
        vec![
            Line::from("No models match the current filters."),
            Line::from("Press x to clear all filters, or f/u to widen Fit / Use Case."),
        ]
    }
}

fn unified_row_line(
    r: &crate::unified::CatalogRow,
    selected: bool,
    palette: crate::tui::theme::ThemePalette,
) -> Line<'static> {
    let marker = if selected { ">" } else { " " };
    let inst = if r.installed { "✓" } else { "·" };
    let base_style = if selected {
        palette.selected_row_style()
    } else {
        Style::default()
    };
    let fit_style = if selected {
        palette.selected_row_style()
    } else if r.fit_badge == "Too Tight"
        || r.fit_badge == "GPU fallback"
        || r.fit_badge == "CPU only"
    {
        Style::default().fg(palette.warn)
    } else {
        palette.verdict_style(&r.fit_badge)
    };
    let prefix = format!(
        "{marker}{inst} {:<24} {:<10} {:<12} {:<7} {:>5.1} {:<11} {:<9} {:>5.0}% ",
        truncate(&r.name, 24),
        truncate(&r.provider, 10),
        truncate(&r.accel, 12),
        truncate(&r.params_or_size, 7),
        r.score,
        truncate(&r.speed_display, 11),
        truncate(&r.quant_or_unit, 9),
        r.mem_pct
    );
    let suffix = format!(
        "{:<10} {:<10} {}",
        truncate(&r.fit_badge, 10),
        truncate(&r.date, 10),
        truncate(&r.use_case, 12)
    );
    Line::from(vec![
        Span::styled(prefix, base_style),
        Span::styled(suffix, fit_style),
    ])
}

fn draw_unified_table(frame: &mut Frame, area: Rect, state: &TuiState) {
    let palette = state.theme.colors();
    let visible = state.unified_visible();
    let title = format!(
        " Models ({}/{}) · Fit: {} · Theme: {} ",
        visible.len(),
        state.unified_rows.len(),
        state.fit_filter.display_label(),
        state.theme.label()
    );
    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(palette.accent))
        .title(Span::styled(title, palette.header_style()));
    let inner = block.inner(area);
    frame.render_widget(block, area);

    if visible.is_empty() {
        let msg = Paragraph::new(unified_empty_lines(state))
            .style(palette.muted_style())
            .wrap(Wrap { trim: true });
        frame.render_widget(msg, inner);
        return;
    }

    let header = Line::from(Span::styled(
        format!(
            "  {} {:<24} {:<10} {:<12} {:<7} {:>5} {:<11} {:<9} {:>6} {:<10} {:<10} {}",
            "In",
            "Model",
            "Provider",
            "Accel",
            "Size",
            "Score",
            "Speed",
            "Unit",
            "Mem%",
            "Fit",
            "Date",
            "Use Case"
        ),
        palette.header_style(),
    ));
    let mut lines: Vec<Line> = vec![header];
    let capacity = inner.height.saturating_sub(1) as usize;
    let offset = list_offset(state.selected, capacity);
    for (idx, r) in visible
        .iter()
        .enumerate()
        .skip(offset)
        .take(capacity.max(1))
    {
        lines.push(unified_row_line(r, idx == state.selected, palette));
    }
    frame.render_widget(Paragraph::new(lines), inner);
}

fn unified_footer(state: &TuiState, palette: crate::tui::theme::ThemePalette) -> Line<'static> {
    if state.search_editing {
        return Line::from(vec![
            Span::styled("Search: ", palette.header_style()),
            Span::raw(format!("{}█", state.search)),
            Span::styled("   (Enter apply · Esc cancel)", palette.muted_style()),
        ]);
    }
    let mut parts = vec![
        "[/] search".to_string(),
        "[S] Search Hugging Face".to_string(),
        "[w] guide".to_string(),
        "[c] stack".to_string(),
        "[Enter] action card".to_string(),
        "[?] help".to_string(),
        "[q] quit".to_string(),
    ];
    if !state.search.is_empty() {
        parts.insert(0, format!("Filter: \"{}\"", state.search));
    }
    Line::from(Span::styled(parts.join("  "), palette.muted_style()))
}

fn draw_unified_remote_modal(frame: &mut Frame, area: Rect, state: &TuiState) {
    let palette = state.theme.colors();
    let popup = centered_rect(76, 60, area);
    frame.render_widget(Clear, popup);
    let mut lines = vec![
        Line::from(Span::styled(
            "Search Hugging Face for more models",
            palette.header_style(),
        )),
        Line::from(""),
        Line::from(format!("Query: {}█", state.remote_search_query)),
        Line::from(Span::styled(
            "Enter = search live HF Hub · Esc = cancel · + = save first result to catalog",
            palette.muted_style(),
        )),
        Line::from(""),
    ];
    if let Some(err) = &state.remote_error {
        lines.push(Line::from(Span::styled(
            format!("Error: {err}"),
            Style::default().fg(palette.bad),
        )));
    }
    if state.remote_results.is_empty() {
        lines.push(Line::from(Span::styled(
            "No results yet. Example: whisper coreml · anemll · openvino vision · qwen gguf",
            palette.muted_style(),
        )));
    } else {
        lines.push(Line::from(Span::styled(
            format!(
                "{} results merged into the catalog:",
                state.remote_results.len()
            ),
            palette.header_style(),
        )));
        for d in state.remote_results.iter().take(10) {
            lines.push(Line::from(format!(
                "  {:<44} {:<14} {:<10} score {:.1}  {}",
                truncate(&d.row.name, 44),
                d.framework,
                d.row.fit_badge,
                d.row.score,
                d.row.use_case
            )));
        }
    }
    let para = Paragraph::new(lines).wrap(Wrap { trim: false }).block(
        Block::default()
            .borders(Borders::ALL)
            .border_style(Style::default().fg(palette.accent))
            .title(" Search More Models "),
    );
    frame.render_widget(para, popup);
}

fn draw_unified_guide_modal(frame: &mut Frame, area: Rect, state: &TuiState) {
    let palette = state.theme.colors();
    let popup = centered_rect(82, 72, area);
    frame.render_widget(Clear, popup);
    let mut lines = vec![
        Line::from(Span::styled(
            "How to search, download & run a model",
            palette.header_style(),
        )),
        Line::from(""),
        Line::from(Span::styled(
            "Scope (honest): Ollama/llama.cpp LLM chat runs on the GPU (Metal/CUDA/ROCm), NOT the Neural Engine. NPU tasks use Core ML / OpenVINO / QNN / Ryzen AI.",
            palette.muted_style(),
        )),
        Line::from(""),
        Line::from("Step 1 — Search:"),
        Line::from(
            "  TUI: / local search · f Fit filter (All Possible ⇄ Fits Laptop ⇄ My NPU Native ⇄ Perfect) · S Search Hugging Face",
        ),
        Line::from("  CLI: npulab search \"whisper\" --remote --fit laptop"),
        Line::from(""),
        Line::from("Step 2 — Download:"),
        Line::from("  CLI: npulab pull <model-id or org/repo>"),
        Line::from(
            "  NPU models download their .mlpackage/.mlmodelc bundle into ~/.cache/npulab/models/",
        ),
        Line::from("  LLM ids stream `ollama pull <tag>` into Ollama (GPU path)."),
        Line::from(""),
        Line::from("Step 3 — Run / benchmark:"),
        Line::from(
            "  NPU (direct image model): npulab run <model-id> --input ./your-image.jpg  (real inference on CPU_AND_NE)",
        ),
        Line::from(
            "  NPU benchmark: npulab bench-npu <model-id> --auto-path  (CPU_ONLY vs CPU_AND_GPU vs CPU_AND_NE + ANE speedup)",
        ),
        Line::from(
            "  Pipeline models (WhisperKit/SD/ANEMLL): use their official runtime; bench-npu measures latency",
        ),
        Line::from(
            "  LLM: npulab run <llm-model-id> --prompt \"...\"   or   ollama run <tag>   (GPU, not the Neural Engine)",
        ),
        Line::from(""),
        Line::from("Full CLI walkthrough: npulab guide   or   npulab guide <model-id>"),
    ];
    if let Some(r) = state.unified_selected() {
        lines.push(Line::from(""));
        lines.push(Line::from(Span::styled(
            format!("Selected model: {} ({})", r.name, r.id),
            palette.header_style(),
        )));
        lines.push(Line::from(format!(
            "  {} {} · {} · {} · score {:.1} · {}",
            r.accel, r.framework, r.fit_badge, r.speed_display, r.score, r.run_command
        )));
    }
    let para = Paragraph::new(lines).wrap(Wrap { trim: false }).block(
        Block::default()
            .borders(Borders::ALL)
            .border_style(Style::default().fg(palette.accent))
            .title(" How to Search, Download & Run "),
    );
    frame.render_widget(para, popup);
}

fn draw_unified_detail_modal(frame: &mut Frame, area: Rect, state: &TuiState) {
    let palette = state.theme.colors();
    let popup = centered_rect(76, 64, area);
    frame.render_widget(Clear, popup);
    let lines = match state.unified_selected() {
        Some(r) => vec![
            Line::from(Span::styled(r.name.clone(), palette.header_style())),
            Line::from(format!(
                "id: {} · repo: {} · provider: {}",
                r.id, r.repo_id, r.provider
            )),
            Line::from(format!(
                "accel: {} · framework: {} · fit: {}",
                r.accel, r.framework, r.fit_badge
            )),
            Line::from(""),
            Line::from(format!("Composite score: {:.1}/100", r.score)),
            Line::from(format!(
                "Quality {:.1} · Speed {:.1} · Fit {:.1} · Hw/Context {:.1}",
                r.quality, r.speed_score, r.fit_score, r.context_or_hw_score
            )),
            Line::from(format!(
                "Speed: {} ({}) · size {} · memory {}%",
                r.speed_display, r.confidence, r.disk_display, r.mem_pct
            )),
            Line::from(format!(
                "Use case: {} · task/ctx: {} · date: {} · installed: {}",
                r.use_case, r.ctx_or_input, r.date, r.installed
            )),
            Line::from(""),
            Line::from(format!("Run:  {}", r.run_command)),
            Line::from(format!(
                "Pull: npulab pull {}{}",
                if r.repo_id.contains('/') {
                    &r.repo_id
                } else {
                    &r.id
                },
                if r.installed {
                    "   (already installed ✓)"
                } else {
                    "   (pull first if not installed)"
                }
            )),
            Line::from(""),
            Line::from("Press Enter or Esc to close."),
        ],
        None => vec![Line::from("No model selected.")],
    };
    let para = Paragraph::new(lines).wrap(Wrap { trim: false }).block(
        Block::default()
            .borders(Borders::ALL)
            .border_style(Style::default().fg(palette.accent))
            .title(" Model details / Action card "),
    );
    frame.render_widget(para, popup);
}

fn draw_unified_stack_modal(frame: &mut Frame, area: Rect, state: &TuiState) {
    use crate::stack::SlotProcessor;
    let palette = state.theme.colors();
    let popup = centered_rect(86, 76, area);
    frame.render_widget(Clear, popup);
    let mut lines: Vec<Line> = Vec::new();
    match &state.stack_plan {
        Some(plan) => {
            lines.push(Line::from(Span::styled(
                format!(
                    "NPU + GPU simultaneous stack — {} profile",
                    plan.profile_label.to_uppercase()
                ),
                palette.header_style(),
            )));
            lines.push(Line::from(Span::styled(
                plan.description.clone(),
                palette.muted_style(),
            )));
            lines.push(Line::from(format!(
                "Hardware: {} · NPU: {} · GPU: {}",
                plan.hardware_chip, plan.npu_summary, plan.gpu_summary
            )));
            lines.push(Line::from(""));
            lines.push(Line::from(Span::styled(
                "NPU slots (offloaded to the Neural Engine):",
                palette.header_style(),
            )));
            for s in plan
                .slots
                .iter()
                .filter(|s| s.processor_kind != SlotProcessor::Gpu)
            {
                lines.push(Line::from(format!(
                    "  • [{}] {} ({}) · {} · {:.0} MB · {}",
                    s.role, s.model_name, s.model_id, s.processor, s.memory_mb, s.fit_badge
                )));
                lines.push(Line::from(Span::styled(
                    format!("      $ {}", s.command),
                    palette.muted_style(),
                )));
            }
            lines.push(Line::from(""));
            lines.push(Line::from(Span::styled(
                "GPU slot (primary LLM — runs on the GPU, NOT the Neural Engine):",
                palette.header_style(),
            )));
            for s in plan
                .slots
                .iter()
                .filter(|s| s.processor_kind == SlotProcessor::Gpu)
            {
                lines.push(Line::from(format!(
                    "  • [{}] {} ({}) · {} · {:.1} GB · {}",
                    s.role,
                    s.model_name,
                    s.model_id,
                    s.processor,
                    s.memory_mb / 1024.0,
                    s.fit_badge
                )));
                lines.push(Line::from(Span::styled(
                    format!("      $ {}", s.command),
                    palette.muted_style(),
                )));
            }
            lines.push(Line::from(""));
            lines.push(Line::from(format!(
                "Memory budget: NPU {:.2} GB + GPU {:.2} GB = {:.2} GB / {:.1} GB safe pool — {}",
                plan.total_npu_mb / 1024.0,
                plan.total_gpu_gb,
                plan.total_combined_gb,
                plan.gpu_pool_gb,
                if plan.memory_ok {
                    "✓ no swap expected"
                } else {
                    "✗ over budget"
                }
            )));
            lines.push(Line::from(Span::styled(
                plan.note.clone(),
                palette.muted_style(),
            )));
            lines.push(Line::from(
                "Scope (honest): NPU tasks run on Core ML; the primary LLM runs on the GPU — NOT the Neural Engine. Both run simultaneously.",
            ));
            lines.push(Line::from(Span::styled(
                format!(
                    "CLI: npulab stack --profile {}   ·   Esc/c to close",
                    plan.profile.id()
                ),
                palette.muted_style(),
            )));
        }
        None => lines.push(Line::from("No stack plan available.")),
    }
    let para = Paragraph::new(lines).wrap(Wrap { trim: false }).block(
        Block::default()
            .borders(Borders::ALL)
            .border_style(Style::default().fg(palette.accent))
            .title(" NPU + GPU Stack "),
    );
    frame.render_widget(para, popup);
}

fn render_unified(frame: &mut Frame, state: &TuiState) {
    let palette = state.theme.colors();
    let area = frame.area();
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3), // honest NPU + GPU header + optional status banner
            Constraint::Length(4), // boxed filter strip (2 lines)
            Constraint::Min(5),    // full-width dense table
            Constraint::Length(1), // footer
        ])
        .split(area);

    frame.render_widget(
        Paragraph::new(unified_header_lines(state, palette)),
        chunks[0],
    );
    let filter_block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(palette.accent))
        .title(Span::styled(" Filters ", palette.header_style()));
    let filter_inner = filter_block.inner(chunks[1]);
    frame.render_widget(filter_block, chunks[1]);
    frame.render_widget(Paragraph::new(unified_filter_lines(state)), filter_inner);

    draw_unified_table(frame, chunks[2], state);
    frame.render_widget(Paragraph::new(unified_footer(state, palette)), chunks[3]);

    if state.show_help {
        draw_help_overlay(frame, area, state.unified);
    }
    if state.show_detail {
        draw_unified_detail_modal(frame, area, state);
    }
    if state.remote_search_open {
        draw_unified_remote_modal(frame, area, state);
    }
    if state.show_guide {
        draw_unified_guide_modal(frame, area, state);
    }
    if state.show_stack {
        draw_unified_stack_modal(frame, area, state);
    }
}
