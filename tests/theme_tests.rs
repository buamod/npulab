use std::collections::BTreeSet;
use std::str::FromStr;

use npulab::tui::theme::{Theme, score_bar};
use tempfile::tempdir;

#[test]
fn there_are_ten_themes_with_distinct_labels_and_palettes() {
    assert_eq!(Theme::ALL.len(), 10);
    let labels: BTreeSet<&str> = Theme::ALL.iter().map(|t| t.label()).collect();
    assert_eq!(labels.len(), 10, "labels must be unique");
    let ids: BTreeSet<&str> = Theme::ALL.iter().map(|t| t.id()).collect();
    assert_eq!(ids.len(), 10, "ids must be unique");

    let accents: BTreeSet<String> = Theme::ALL
        .iter()
        .map(|t| format!("{:?}", t.colors().accent))
        .collect();
    assert!(
        accents.len() >= 9,
        "expected distinct accent colors, got {}",
        accents.len()
    );

    let p = Theme::Dracula.colors();
    assert_ne!(p.accent, p.good);
    assert_ne!(p.selected_bg, p.muted);
}

#[test]
fn next_and_prev_cycle_all_ten_themes() {
    let mut t = Theme::Default;
    let mut seen = vec![t];
    for _ in 0..10 {
        t = t.next();
        seen.push(t);
    }
    assert_eq!(t, Theme::Default);
    assert_eq!(seen.len(), 11);
    let unique: BTreeSet<String> = seen.iter().map(|x| x.id().to_string()).collect();
    assert_eq!(unique.len(), 10);

    let mut back = Theme::Default;
    for _ in 0..10 {
        back = back.prev();
    }
    assert_eq!(back, Theme::Default);
    assert_eq!(Theme::Default.prev(), Theme::CatppuccinMocha);
    assert_eq!(Theme::CatppuccinMocha.next(), Theme::Default);
}

#[test]
fn theme_names_parse_case_insensitively() {
    assert_eq!(Theme::from_str("default").unwrap(), Theme::Default);
    assert_eq!(Theme::from_str("DRACULA").unwrap(), Theme::Dracula);
    assert_eq!(Theme::from_str("Nord").unwrap(), Theme::Nord);
    assert_eq!(Theme::from_str("tokyo-night").unwrap(), Theme::TokyoNight);
    assert_eq!(Theme::from_str("tokyonight").unwrap(), Theme::TokyoNight);
    assert_eq!(
        Theme::from_str("catppuccin-latte").unwrap(),
        Theme::CatppuccinLatte
    );
    assert_eq!(
        Theme::from_str("Catppuccin Frappé").unwrap(),
        Theme::CatppuccinFrappe
    );
    assert_eq!(
        Theme::from_str("catppuccin-mocha").unwrap(),
        Theme::CatppuccinMocha
    );
    assert!(Theme::from_str("neon-bogus").is_err());
}

#[test]
fn theme_persists_to_disk_and_reloads_in_tempdir() {
    let dir = tempdir().expect("tempdir");
    for theme in Theme::ALL {
        let path = dir.path().join("nested").join("theme");
        theme.save_to(&path).expect("save");
        assert_eq!(Theme::load_from(&path), theme);
        let raw = std::fs::read_to_string(&path).unwrap();
        assert_eq!(raw, theme.id());
    }
    let missing = dir.path().join("does-not-exist");
    assert_eq!(Theme::load_from(&missing), Theme::Default);
    assert_eq!(
        Theme::Default.colors().accent_color(),
        Theme::Default.colors().accent
    );
    assert_eq!(score_bar(50.0).chars().count(), 10);
}
