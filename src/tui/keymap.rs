use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

/// Pure TUI action derived from a key press.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    Quit,
    ToggleHelp,
    ToggleDetail,
    Cancel,
    SelectTab(usize),
    NextTab,
    PrevTab,
    Down,
    Up,
    Home,
    End,
    StartSearch,
    TogglePerfect,
    ToggleAne,
    ToggleMode,
    CycleFit,
    CycleTheme,
    CycleUseCase,
    ToggleGuide,
    OpenRemoteSearch,
    ClearFilters,
    ToggleStack,
    CycleSort,
    Backspace,
    AppendChar(char),
    CommitSearch,
}

/// Map a key event to an action. While editing the search box, characters and
/// editing keys are consumed first so `q` types instead of quitting.
pub fn map_key(key: &KeyEvent, search_editing: bool) -> Option<Action> {
    if search_editing {
        return match key.code {
            KeyCode::Char(c)
                if key.modifiers == KeyModifiers::NONE || key.modifiers == KeyModifiers::SHIFT =>
            {
                Some(Action::AppendChar(c))
            }
            KeyCode::Backspace => Some(Action::Backspace),
            KeyCode::Enter => Some(Action::CommitSearch),
            KeyCode::Esc => Some(Action::Cancel),
            _ => None,
        };
    }
    match key.code {
        KeyCode::Char('q') => Some(Action::Quit),
        KeyCode::Esc => Some(Action::Cancel),
        KeyCode::Char('?') => Some(Action::ToggleHelp),
        KeyCode::Enter => Some(Action::ToggleDetail),
        KeyCode::Char('1') => Some(Action::SelectTab(0)),
        KeyCode::Char('2') => Some(Action::SelectTab(1)),
        KeyCode::Char('3') => Some(Action::SelectTab(2)),
        KeyCode::Char('4') => Some(Action::SelectTab(3)),
        KeyCode::Char('5') => Some(Action::SelectTab(4)),
        KeyCode::Char('6') => Some(Action::SelectTab(5)),
        KeyCode::Char('7') => Some(Action::SelectTab(6)),
        KeyCode::Tab => Some(Action::NextTab),
        KeyCode::BackTab => Some(Action::PrevTab),
        KeyCode::Down | KeyCode::Char('j') => Some(Action::Down),
        KeyCode::Up | KeyCode::Char('k') => Some(Action::Up),
        KeyCode::Home | KeyCode::Char('g') => Some(Action::Home),
        KeyCode::End | KeyCode::Char('G') => Some(Action::End),
        KeyCode::Char('/') => Some(Action::StartSearch),
        KeyCode::Char('p') => Some(Action::TogglePerfect),
        KeyCode::Char('a') => Some(Action::ToggleAne),
        KeyCode::Char('m') => Some(Action::ToggleMode),
        KeyCode::Char('s') => Some(Action::CycleSort),
        KeyCode::Char('f') => Some(Action::CycleFit),
        KeyCode::Char('t') => Some(Action::CycleTheme),
        KeyCode::Char('u') => Some(Action::CycleUseCase),
        KeyCode::Char('w') => Some(Action::ToggleGuide),
        KeyCode::Char('S') => Some(Action::OpenRemoteSearch),
        KeyCode::Char('x') => Some(Action::ClearFilters),
        KeyCode::Char('c') => Some(Action::ToggleStack),
        _ => None,
    }
}
