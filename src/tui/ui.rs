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

fn draw_help_overlay(frame: &mut Frame, area: Rect) {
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
        Line::from(""),
        Line::from(Span::styled(
            "NPU / ANE is used by Core ML tasks; LLM chat runs on the GPU via Ollama/llama.cpp.",
            theme::muted_style(),
        )),
    ];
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
        draw_help_overlay(frame, area);
    }
    if state.show_detail {
        draw_detail_overlay(frame, area, state);
    }
}
