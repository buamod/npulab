use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

use crate::usecase::UseCase;

/// Pure TUI action derived from a key press.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    Quit,
    ToggleHelp,
    ToggleDetail,
    Cancel,
    SelectUseCase(UseCase),
    NextTab,
    PrevTab,
    Down,
    Up,
    Home,
    End,
    StartSearch,
    TogglePerfect,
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
        KeyCode::Char('1') => Some(Action::SelectUseCase(UseCase::Chat)),
        KeyCode::Char('2') => Some(Action::SelectUseCase(UseCase::Coder)),
        KeyCode::Char('3') => Some(Action::SelectUseCase(UseCase::Cyber)),
        KeyCode::Char('4') => Some(Action::SelectUseCase(UseCase::Reasoning)),
        KeyCode::Char('5') => Some(Action::SelectUseCase(UseCase::General)),
        KeyCode::Char('6') => Some(Action::SelectUseCase(UseCase::Multimodal)),
        KeyCode::Char('7') => Some(Action::SelectUseCase(UseCase::Embedding)),
        KeyCode::Tab => Some(Action::NextTab),
        KeyCode::BackTab => Some(Action::PrevTab),
        KeyCode::Down | KeyCode::Char('j') => Some(Action::Down),
        KeyCode::Up | KeyCode::Char('k') => Some(Action::Up),
        KeyCode::Home | KeyCode::Char('g') => Some(Action::Home),
        KeyCode::End | KeyCode::Char('G') => Some(Action::End),
        KeyCode::Char('/') => Some(Action::StartSearch),
        KeyCode::Char('p') => Some(Action::TogglePerfect),
        KeyCode::Char('s') => Some(Action::CycleSort),
        _ => None,
    }
}
