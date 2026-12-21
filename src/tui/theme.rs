use ratatui::style::{Color, Modifier, Style};

pub const ACCENT: Color = Color::Cyan;
pub const GOOD: Color = Color::Green;
pub const WARN: Color = Color::Yellow;
pub const BAD: Color = Color::Red;
pub const MUTED: Color = Color::DarkGray;
pub const SELECTED_BG: Color = Color::DarkGray;

pub fn header_style() -> Style {
    Style::default().fg(ACCENT).add_modifier(Modifier::BOLD)
}

pub fn active_tab_style() -> Style {
    Style::default()
        .fg(Color::Black)
        .bg(ACCENT)
        .add_modifier(Modifier::BOLD)
}

pub fn inactive_tab_style() -> Style {
    Style::default().fg(Color::Gray)
}

pub fn selected_row_style() -> Style {
    Style::default()
        .bg(SELECTED_BG)
        .fg(Color::White)
        .add_modifier(Modifier::BOLD)
}

pub fn verdict_style(label: &str) -> Style {
    match label {
        "Perfect" => Style::default().fg(GOOD).add_modifier(Modifier::BOLD),
        "Good" => Style::default().fg(Color::LightGreen),
        "Marginal" => Style::default().fg(WARN),
        _ => Style::default().fg(BAD),
    }
}

pub fn muted_style() -> Style {
    Style::default().fg(MUTED)
}

/// Simple textual score bar (10 cells) used in the breakdown pane.
pub fn score_bar(value: f64) -> String {
    let clamped = value.clamp(0.0, 100.0);
    let filled = ((clamped / 10.0).round() as usize).min(10);
    let mut bar = String::new();
    for _ in 0..filled {
        bar.push('█');
    }
    for _ in filled..10 {
        bar.push('░');
    }
    bar
}
