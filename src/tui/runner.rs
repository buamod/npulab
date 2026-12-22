use std::io;
use std::time::Duration;

use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use ratatui::crossterm::event::{self, Event, KeyEventKind};
use ratatui::crossterm::execute;
use ratatui::crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};

use crate::tui::state::TuiState;
use crate::tui::ui;

/// Run the interactive TUI event loop. Restores the terminal on exit and panic.
pub fn run_tui(mut state: TuiState) -> Result<(), String> {
    let previous_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let _ = disable_raw_mode();
        let _ = execute!(io::stdout(), LeaveAlternateScreen);
        previous_hook(info);
    }));

    enable_raw_mode().map_err(|e| format!("failed to enable raw mode: {e}"))?;
    let mut stdout = io::stdout();
    if let Err(e) = execute!(stdout, EnterAlternateScreen) {
        let _ = disable_raw_mode();
        return Err(format!("failed to enter alternate screen: {e}"));
    }

    let backend = CrosstermBackend::new(stdout);
    let mut terminal = match Terminal::new(backend) {
        Ok(t) => t,
        Err(e) => {
            let _ = disable_raw_mode();
            let _ = execute!(io::stdout(), LeaveAlternateScreen);
            return Err(format!("failed to create terminal: {e}"));
        }
    };

    let result = (|| -> Result<(), String> {
        loop {
            terminal
                .draw(|frame| ui::render(frame, &state))
                .map_err(|e| format!("failed to draw TUI: {e}"))?;
            if event::poll(Duration::from_millis(250))
                .map_err(|e| format!("failed to poll terminal events: {e}"))?
                && let Event::Key(key) =
                    event::read().map_err(|e| format!("failed to read terminal event: {e}"))?
                && key.kind == KeyEventKind::Press
            {
                state.handle_key(key);
            }
            if state.remote_search_pending {
                let outcome =
                    state.run_remote_search_with(&crate::search_remote::LiveHfSearchClient);
                state.remote_search_pending = false;
                if outcome.is_ok() {
                    state.remote_search_open = false;
                }
            }
            if state.should_quit {
                break;
            }
        }
        Ok(())
    })();

    let _ = state.theme.save();
    let _ = terminal.show_cursor();
    drop(terminal);
    let _ = disable_raw_mode();
    let _ = execute!(io::stdout(), LeaveAlternateScreen);
    result
}
