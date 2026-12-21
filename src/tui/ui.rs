use ratatui::Frame;
use ratatui::layout::{Alignment, Constraint, Direction, Layout, Rect};
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Clear, Paragraph, Wrap};

use crate::score::Confidence;
use crate::tui::state::TuiState;
use crate::tui::theme;
use crate::usecase::UseCase;

fn header_text(state: &TuiState) -> String {
    let p = &state.profile;
    let ane = if p.ane_present { "ANE ✓" } else { "ANE —" };
    let ollama = match &state.runtimes.ollama_version {
        Some(v) => format!("Ollama {v} ✓"),
        None => "Ollama off".to_string(),
    };
    format!(
        "npulab · {} · {:.0}GB ({:.0}GB pool) · {} · {:.0}GB/s · {}",
        p.chip_name, p.ram_total_gb, p.vram_pool_gb, ane, p.memory_bandwidth_gbps, ollama
    )
}

fn tabs_line(state: &TuiState) -> Line<'static> {
    let mut spans: Vec<Span<'static>> = Vec::new();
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

fn draw_list(frame: &mut Frame, area: Rect, state: &TuiState) {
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

    // Reserve one line for header; scroll so selected row stays visible.
    let capacity = inner.height.saturating_sub(1) as usize;
    let offset = if capacity == 0 || state.selected < capacity {
        0
    } else {
        state.selected + 1 - capacity
    };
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

fn draw_breakdown(frame: &mut Frame, area: Rect, state: &TuiState) {
    let block = Block::default().borders(Borders::ALL).title(" BEST PICK ");
    let inner = block.inner(area);
    frame.render_widget(block, area);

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

fn footer_line(state: &TuiState) -> Line<'static> {
    if state.search_editing {
        return Line::from(vec![
            Span::styled("Search: ", theme::header_style()),
            Span::raw(format!("{}█", state.search)),
            Span::styled("   (Enter apply · Esc cancel)", theme::muted_style()),
        ]);
    }
    let mut parts = vec![
        "[/] search".to_string(),
        format!(
            "[p] perfect:{}",
            if state.perfect_only { "on" } else { "off" }
        ),
        format!("[s] sort:{}", state.sort.label()),
        "[Enter] details".to_string(),
        "[?] help".to_string(),
        "[q] quit".to_string(),
    ];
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
    let popup = centered_rect(70, 70, area);
    frame.render_widget(Clear, popup);
    let lines = vec![
        Line::from(Span::styled("NPU LAB — Keybindings", theme::header_style())),
        Line::from(""),
        Line::from(
            "1-7 · Tab · Shift+Tab   Switch use case (Chat/Coder/Cyber/Reasoning/General/Multimodal/Embedding)",
        ),
        Line::from("j/k · ↑/↓ · g/G         Move selection"),
        Line::from("Enter                    Toggle model details"),
        Line::from("/                        Search (Enter apply, Esc cancel)"),
        Line::from("p                        Toggle Perfect only"),
        Line::from("s                        Cycle sort: score → tok/s → memory"),
        Line::from("?                        Toggle this help"),
        Line::from("q                        Quit"),
        Line::from("Esc                      Close overlay or quit"),
        Line::from(""),
        Line::from(Span::styled(
            "NPU / ANE is detected for reporting only; Ollama/llama.cpp run on the GPU.",
            theme::muted_style(),
        )),
    ];
    let para = Paragraph::new(lines)
        .wrap(Wrap { trim: false })
        .block(Block::default().borders(Borders::ALL).title(" Help "));
    frame.render_widget(para, popup);
}

fn draw_detail_overlay(frame: &mut Frame, area: Rect, state: &TuiState) {
    let popup = centered_rect(70, 70, area);
    frame.render_widget(Clear, popup);
    let lines = match state.selected_model() {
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
