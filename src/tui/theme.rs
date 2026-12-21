use std::fs;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use ratatui::style::{Color, Modifier, Style};

pub const ACCENT: Color = Color::Cyan;
pub const GOOD: Color = Color::Green;
pub const WARN: Color = Color::Yellow;
pub const BAD: Color = Color::Red;
pub const MUTED: Color = Color::DarkGray;
pub const SELECTED_BG: Color = Color::DarkGray;

/// Available color themes (llmfit-style cycle persisted to disk).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Theme {
    Default,
    Dracula,
    Nord,
    Solarized,
    Monokai,
    Gruvbox,
    TokyoNight,
    CatppuccinLatte,
    CatppuccinFrappe,
    CatppuccinMocha,
}

impl Theme {
    pub const ALL: [Theme; 10] = [
        Theme::Default,
        Theme::Dracula,
        Theme::Nord,
        Theme::Solarized,
        Theme::Monokai,
        Theme::Gruvbox,
        Theme::TokyoNight,
        Theme::CatppuccinLatte,
        Theme::CatppuccinFrappe,
        Theme::CatppuccinMocha,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Theme::Default => "Default",
            Theme::Dracula => "Dracula",
            Theme::Nord => "Nord",
            Theme::Solarized => "Solarized",
            Theme::Monokai => "Monokai",
            Theme::Gruvbox => "Gruvbox",
            Theme::TokyoNight => "TokyoNight",
            Theme::CatppuccinLatte => "Catppuccin Latte",
            Theme::CatppuccinFrappe => "Catppuccin Frappé",
            Theme::CatppuccinMocha => "Catppuccin Mocha",
        }
    }

    pub fn id(self) -> &'static str {
        match self {
            Theme::Default => "default",
            Theme::Dracula => "dracula",
            Theme::Nord => "nord",
            Theme::Solarized => "solarized",
            Theme::Monokai => "monokai",
            Theme::Gruvbox => "gruvbox",
            Theme::TokyoNight => "tokyonight",
            Theme::CatppuccinLatte => "catppuccin-latte",
            Theme::CatppuccinFrappe => "catppuccin-frappe",
            Theme::CatppuccinMocha => "catppuccin-mocha",
        }
    }

    pub fn next(self) -> Self {
        let idx = Self::ALL.iter().position(|t| *t == self).unwrap_or(0);
        Self::ALL[(idx + 1) % Self::ALL.len()]
    }

    pub fn prev(self) -> Self {
        let idx = Self::ALL.iter().position(|t| *t == self).unwrap_or(0);
        Self::ALL[(idx + Self::ALL.len() - 1) % Self::ALL.len()]
    }

    pub fn colors(self) -> ThemePalette {
        match self {
            Theme::Default => palette(
                Color::Cyan,
                Color::Green,
                Color::Yellow,
                Color::Red,
                Color::DarkGray,
                Color::DarkGray,
                Color::White,
            ),
            Theme::Dracula => palette(
                Color::Rgb(189, 147, 249),
                Color::Rgb(80, 250, 123),
                Color::Rgb(241, 250, 140),
                Color::Rgb(255, 85, 85),
                Color::Rgb(98, 114, 164),
                Color::Rgb(68, 71, 90),
                Color::Rgb(248, 248, 242),
            ),
            Theme::Nord => palette(
                Color::Rgb(136, 192, 208),
                Color::Rgb(163, 190, 140),
                Color::Rgb(235, 203, 139),
                Color::Rgb(191, 97, 106),
                Color::Rgb(76, 86, 106),
                Color::Rgb(59, 66, 82),
                Color::Rgb(236, 239, 244),
            ),
            Theme::Solarized => palette(
                Color::Rgb(38, 139, 210),
                Color::Rgb(133, 153, 0),
                Color::Rgb(181, 137, 0),
                Color::Rgb(220, 50, 47),
                Color::Rgb(101, 123, 131),
                Color::Rgb(7, 54, 66),
                Color::Rgb(238, 232, 213),
            ),
            Theme::Monokai => palette(
                Color::Rgb(249, 38, 114),
                Color::Rgb(166, 226, 46),
                Color::Rgb(230, 219, 116),
                Color::Rgb(249, 38, 114),
                Color::Rgb(117, 113, 94),
                Color::Rgb(73, 72, 62),
                Color::Rgb(248, 248, 242),
            ),
            Theme::Gruvbox => palette(
                Color::Rgb(254, 128, 25),
                Color::Rgb(184, 187, 38),
                Color::Rgb(250, 189, 47),
                Color::Rgb(251, 73, 52),
                Color::Rgb(146, 131, 116),
                Color::Rgb(80, 73, 69),
                Color::Rgb(251, 241, 199),
            ),
            Theme::TokyoNight => palette(
                Color::Rgb(122, 162, 247),
                Color::Rgb(158, 206, 106),
                Color::Rgb(224, 175, 104),
                Color::Rgb(247, 118, 142),
                Color::Rgb(115, 122, 162),
                Color::Rgb(65, 72, 104),
                Color::Rgb(192, 202, 245),
            ),
            Theme::CatppuccinLatte => palette(
                Color::Rgb(136, 57, 239),
                Color::Rgb(64, 160, 43),
                Color::Rgb(223, 142, 29),
                Color::Rgb(210, 15, 57),
                Color::Rgb(156, 160, 176),
                Color::Rgb(188, 192, 204),
                Color::Rgb(76, 79, 105),
            ),
            Theme::CatppuccinFrappe => palette(
                Color::Rgb(202, 158, 230),
                Color::Rgb(166, 209, 137),
                Color::Rgb(229, 200, 144),
                Color::Rgb(231, 130, 132),
                Color::Rgb(131, 139, 167),
                Color::Rgb(81, 87, 109),
                Color::Rgb(198, 208, 245),
            ),
            Theme::CatppuccinMocha => palette(
                Color::Rgb(203, 166, 247),
                Color::Rgb(166, 227, 161),
                Color::Rgb(249, 226, 175),
                Color::Rgb(243, 139, 168),
                Color::Rgb(127, 132, 156),
                Color::Rgb(69, 71, 90),
                Color::Rgb(205, 214, 244),
            ),
        }
    }

    /// Path to the persisted theme: `$NPULAB_THEME_FILE` or `~/.config/npulab/theme`.
    pub fn config_path() -> Option<PathBuf> {
        if let Ok(custom) = std::env::var("NPULAB_THEME_FILE")
            && !custom.trim().is_empty()
        {
            return Some(PathBuf::from(custom));
        }
        std::env::var("HOME").ok().map(|h| {
            PathBuf::from(h)
                .join(".config")
                .join("npulab")
                .join("theme")
        })
    }

    pub fn load() -> Theme {
        Self::config_path()
            .map(|p| Self::load_from(&p))
            .unwrap_or(Theme::Default)
    }

    pub fn load_from(path: &Path) -> Theme {
        fs::read_to_string(path)
            .ok()
            .and_then(|raw| Theme::from_str(raw.trim()).ok())
            .unwrap_or(Theme::Default)
    }

    pub fn save(self) -> Result<(), String> {
        let path =
            Self::config_path().ok_or_else(|| "cannot resolve theme config path".to_string())?;
        self.save_to(&path)
    }

    pub fn save_to(self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
        }
        fs::write(path, self.id())
            .map_err(|e| format!("failed to write theme {}: {e}", path.display()))
    }
}

impl FromStr for Theme {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let q = raw.trim().to_lowercase().replace(['_', ' '], "-");
        if q == "tokyo-night" || q == "tokyo_night" {
            return Ok(Theme::TokyoNight);
        }
        for theme in Theme::ALL {
            let id = theme.id().to_lowercase();
            let label = theme.label().to_lowercase().replace(' ', "-");
            if q == id || q == label {
                return Ok(theme);
            }
        }
        Err(format!(
            "unknown theme {raw:?} (expected one of: default, dracula, nord, solarized, monokai, gruvbox, tokyonight, catppuccin-latte, catppuccin-frappe, catppuccin-mocha)"
        ))
    }
}

impl std::fmt::Display for Theme {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.label())
    }
}

/// Concrete palette of a theme.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThemePalette {
    pub accent: Color,
    pub good: Color,
    pub warn: Color,
    pub bad: Color,
    pub muted: Color,
    pub selected_bg: Color,
    pub selected_fg: Color,
}

#[allow(clippy::too_many_arguments)]
fn palette(
    accent: Color,
    good: Color,
    warn: Color,
    bad: Color,
    muted: Color,
    selected_bg: Color,
    selected_fg: Color,
) -> ThemePalette {
    ThemePalette {
        accent,
        good,
        warn,
        bad,
        muted,
        selected_bg,
        selected_fg,
    }
}

impl ThemePalette {
    pub fn accent_color(self) -> Color {
        self.accent
    }

    pub fn header_style(self) -> Style {
        Style::default()
            .fg(self.accent)
            .add_modifier(Modifier::BOLD)
    }

    pub fn active_tab_style(self) -> Style {
        Style::default()
            .fg(Color::Black)
            .bg(self.accent)
            .add_modifier(Modifier::BOLD)
    }

    pub fn inactive_tab_style(self) -> Style {
        Style::default().fg(self.muted)
    }

    pub fn selected_row_style(self) -> Style {
        Style::default()
            .bg(self.selected_bg)
            .fg(self.selected_fg)
            .add_modifier(Modifier::BOLD)
    }

    pub fn muted_style(self) -> Style {
        Style::default().fg(self.muted)
    }

    pub fn verdict_style(self, label: &str) -> Style {
        match label {
            "Perfect" => Style::default().fg(self.good).add_modifier(Modifier::BOLD),
            "Good" => Style::default().fg(self.good),
            "Marginal" => Style::default().fg(self.warn),
            _ => Style::default().fg(self.bad),
        }
    }
}

// Backwards-compatible default palette helpers used by existing renderers.
pub fn header_style() -> Style {
    Theme::Default.colors().header_style()
}

pub fn active_tab_style() -> Style {
    Theme::Default.colors().active_tab_style()
}

pub fn inactive_tab_style() -> Style {
    Theme::Default.colors().inactive_tab_style()
}

pub fn selected_row_style() -> Style {
    Theme::Default.colors().selected_row_style()
}

pub fn verdict_style(label: &str) -> Style {
    Theme::Default.colors().verdict_style(label)
}

pub fn muted_style() -> Style {
    Theme::Default.colors().muted_style()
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
