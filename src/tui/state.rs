use std::cmp::Ordering;

use ratatui::crossterm::event::KeyEvent;

use crate::bench::BenchStore;
use crate::catalog::Catalog;
use crate::fit::FitLevel;
use crate::hardware::SystemProfile;
use crate::npu::bench::NpuBenchStore;
use crate::npu::score::{RankedNpuModel, rank_npu_models};
use crate::npu::{NpuCatalog, NpuUseCase};
use crate::runtime::RuntimeStatus;
use crate::score::{RankedModel, rank_models};
use crate::tui::keymap::{Action, map_key};
use crate::usecase::{UseCase, UseCases};

/// Top-level TUI mode. NPU is the primary view.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TuiMode {
    Npu,
    Llm,
}

impl TuiMode {
    pub fn label(self) -> &'static str {
        match self {
            TuiMode::Npu => "NPU",
            TuiMode::Llm => "LLM",
        }
    }

    pub fn other(self) -> Self {
        match self {
            TuiMode::Npu => TuiMode::Llm,
            TuiMode::Llm => TuiMode::Npu,
        }
    }
}

/// Sort orders cycled with `s`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TuiSort {
    Score,
    Tps,
    Mem,
}

impl TuiSort {
    pub fn next(self) -> Self {
        match self {
            TuiSort::Score => TuiSort::Tps,
            TuiSort::Tps => TuiSort::Mem,
            TuiSort::Mem => TuiSort::Score,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            TuiSort::Score => "score",
            TuiSort::Tps => "tok/s",
            TuiSort::Mem => "memory",
        }
    }
}

const SORT_CYCLE: [TuiSort; 3] = [TuiSort::Score, TuiSort::Tps, TuiSort::Mem];

/// Pure, headless-testable TUI state.
#[derive(Debug, Clone)]
pub struct TuiState {
    pub profile: SystemProfile,
    pub runtimes: RuntimeStatus,
    pub catalog: Catalog,
    pub profiles: UseCases,
    pub bench: BenchStore,
    pub max_context: Option<u64>,

    // NPU catalog + benchmark store (primary path)
    pub npu_catalog: NpuCatalog,
    pub npu_bench: NpuBenchStore,

    // Active UI state
    pub mode: TuiMode,
    pub npu_use_case: NpuUseCase,
    pub use_case: UseCase,
    pub ane_only: bool,
    pub perfect_only: bool,

    // Rankings
    pub ranked: Vec<RankedModel>,
    pub ranked_npu: Vec<RankedNpuModel>,

    pub selected: usize,
    pub search: String,
    pub search_editing: bool,
    pub sort: TuiSort,
    pub show_detail: bool,
    pub show_help: bool,
    pub should_quit: bool,
}

impl TuiState {
    /// Create a TUI state that opens in NPU-first mode.
    pub fn new(
        profile: SystemProfile,
        runtimes: RuntimeStatus,
        catalog: Catalog,
        profiles: UseCases,
        bench: BenchStore,
        max_context: Option<u64>,
    ) -> Self {
        let npu_catalog = NpuCatalog::embedded().unwrap_or_else(|_| NpuCatalog::empty());
        let npu_bench = NpuBenchStore {
            path: NpuBenchStore::default_path(),
            records: Vec::new(),
        };
        let mut state = Self {
            profile,
            runtimes,
            catalog,
            profiles,
            bench,
            max_context,
            npu_catalog,
            npu_bench,
            mode: TuiMode::Npu,
            npu_use_case: NpuUseCase::NpuVision,
            use_case: UseCase::General,
            ane_only: false,
            perfect_only: false,
            ranked: Vec::new(),
            ranked_npu: Vec::new(),
            selected: 0,
            search: String::new(),
            search_editing: false,
            sort: TuiSort::Score,
            show_detail: false,
            show_help: false,
            should_quit: false,
        };
        state.recompute();
        state
    }

    /// Create a TUI state that opens in the LLM (GPU) mode (used by tests / scripts).
    pub fn new_llm(
        profile: SystemProfile,
        runtimes: RuntimeStatus,
        catalog: Catalog,
        profiles: UseCases,
        bench: BenchStore,
        max_context: Option<u64>,
    ) -> Self {
        let mut s = Self::new(profile, runtimes, catalog, profiles, bench, max_context);
        s.mode = TuiMode::Llm;
        s.selected = 0;
        s.clamp_selection();
        s
    }

    /// Replace the NPU benchmark store and re-rank.
    pub fn set_npu_bench(&mut self, store: NpuBenchStore) {
        self.npu_bench = store;
        self.recompute();
    }

    /// Replace the LLM benchmark store and re-rank.
    pub fn set_llm_bench(&mut self, store: BenchStore) {
        self.bench = store;
        self.recompute();
    }

    /// Re-rank both catalogs and reset selection bounds.
    pub fn recompute(&mut self) {
        self.ranked = rank_models(
            &self.catalog,
            &self.profile,
            &self.profiles,
            self.use_case,
            &self.bench,
            self.max_context,
        );
        self.ranked_npu = rank_npu_models(
            &self.npu_catalog,
            &self.profile,
            self.npu_use_case,
            &self.npu_bench,
            self.ane_only,
        );
        self.clamp_selection();
    }

    /// LLM models visible after search, perfect filter and sort order.
    pub fn visible(&self) -> Vec<&RankedModel> {
        let q = self.search.trim().to_lowercase();
        let mut rows: Vec<&RankedModel> = self
            .ranked
            .iter()
            .filter(|r| {
                if self.perfect_only {
                    r.fit.verdict == FitLevel::Perfect
                } else {
                    true
                }
            })
            .filter(|r| {
                if q.is_empty() {
                    true
                } else {
                    r.model_id.to_lowercase().contains(&q)
                        || r.name.to_lowercase().contains(&q)
                        || r.family.to_lowercase().contains(&q)
                        || r.ollama_tag.to_lowercase().contains(&q)
                }
            })
            .collect();

        match self.sort {
            TuiSort::Score => {}
            TuiSort::Tps => rows.sort_by(|a, b| {
                let a_run = a.fit.verdict.is_runnable();
                let b_run = b.fit.verdict.is_runnable();
                if a_run != b_run {
                    return b_run.cmp(&a_run);
                }
                b.score
                    .tps
                    .partial_cmp(&a.score.tps)
                    .unwrap_or(Ordering::Equal)
                    .then_with(|| a.model_id.cmp(&b.model_id))
            }),
            TuiSort::Mem => rows.sort_by(|a, b| {
                let a_run = a.fit.verdict.is_runnable();
                let b_run = b.fit.verdict.is_runnable();
                if a_run != b_run {
                    return b_run.cmp(&a_run);
                }
                a.fit
                    .required_gb
                    .partial_cmp(&b.fit.required_gb)
                    .unwrap_or(Ordering::Equal)
                    .then_with(|| a.model_id.cmp(&b.model_id))
            }),
        }
        rows
    }

    /// NPU models visible after search, ANE filter and sort order.
    pub fn visible_npu(&self) -> Vec<&RankedNpuModel> {
        let q = self.search.trim().to_lowercase();
        let mut rows: Vec<&RankedNpuModel> = self
            .ranked_npu
            .iter()
            .filter(|r| {
                if q.is_empty() {
                    true
                } else {
                    r.model_id.to_lowercase().contains(&q)
                        || r.name.to_lowercase().contains(&q)
                        || r.family.to_lowercase().contains(&q)
                        || r.task.id().to_lowercase().contains(&q)
                        || r.framework.label().to_lowercase().contains(&q)
                }
            })
            .collect();
        match self.sort {
            TuiSort::Score => {}
            TuiSort::Tps => rows.sort_by(|a, b| {
                let a_run = a.verdict.is_runnable();
                let b_run = b.verdict.is_runnable();
                if a_run != b_run {
                    return b_run.cmp(&a_run);
                }
                b.score
                    .throughput_ips
                    .partial_cmp(&a.score.throughput_ips)
                    .unwrap_or(Ordering::Equal)
                    .then_with(|| a.model_id.cmp(&b.model_id))
            }),
            TuiSort::Mem => rows.sort_by(|a, b| {
                let a_run = a.verdict.is_runnable();
                let b_run = b.verdict.is_runnable();
                if a_run != b_run {
                    return b_run.cmp(&a_run);
                }
                a.memory_mb
                    .partial_cmp(&b.memory_mb)
                    .unwrap_or(Ordering::Equal)
                    .then_with(|| a.model_id.cmp(&b.model_id))
            }),
        }
        rows
    }

    /// Number of rows visible in the active mode.
    pub fn visible_count(&self) -> usize {
        match self.mode {
            TuiMode::Npu => self.visible_npu().len(),
            TuiMode::Llm => self.visible().len(),
        }
    }

    pub fn selected_model(&self) -> Option<RankedModel> {
        self.visible().get(self.selected).map(|r| (*r).clone())
    }

    pub fn selected_npu_model(&self) -> Option<RankedNpuModel> {
        self.visible_npu().get(self.selected).map(|r| (*r).clone())
    }

    pub fn clamp_selection(&mut self) {
        let count = self.visible_count();
        if count == 0 {
            self.selected = 0;
        } else if self.selected >= count {
            self.selected = count - 1;
        }
    }

    pub fn set_use_case(&mut self, uc: UseCase) {
        self.use_case = uc;
        self.selected = 0;
        self.show_detail = false;
        self.recompute();
    }

    pub fn set_npu_use_case(&mut self, uc: NpuUseCase) {
        self.npu_use_case = uc;
        self.selected = 0;
        self.show_detail = false;
        self.recompute();
    }

    pub fn cycle_sort_to(&mut self, target: TuiSort) {
        self.sort = target;
        self.clamp_selection();
    }

    /// Apply one key event to the state machine.
    pub fn handle_key(&mut self, key: KeyEvent) {
        let Some(action) = map_key(&key, self.search_editing) else {
            return;
        };
        match action {
            Action::AppendChar(c) => {
                self.search.push(c);
                self.selected = 0;
                self.clamp_selection();
            }
            Action::Backspace => {
                self.search.pop();
                self.selected = 0;
                self.clamp_selection();
            }
            Action::CommitSearch => {
                self.search_editing = false;
                self.clamp_selection();
            }
            Action::Cancel => {
                if self.search_editing {
                    self.search_editing = false;
                    self.search.clear();
                    self.selected = 0;
                    self.clamp_selection();
                } else if self.show_help || self.show_detail {
                    self.show_help = false;
                    self.show_detail = false;
                } else {
                    self.should_quit = true;
                }
            }
            Action::Quit => self.should_quit = true,
            Action::ToggleHelp => self.show_help = !self.show_help,
            Action::ToggleDetail => {
                if self.visible_count() > 0 {
                    self.show_detail = !self.show_detail;
                }
            }
            Action::SelectTab(i) => match self.mode {
                TuiMode::Npu => {
                    if let Some(uc) = NpuUseCase::ALL.get(i) {
                        self.set_npu_use_case(*uc);
                    }
                }
                TuiMode::Llm => {
                    if let Some(uc) = UseCase::ALL.get(i) {
                        self.set_use_case(*uc);
                    }
                }
            },
            Action::NextTab => match self.mode {
                TuiMode::Npu => {
                    let idx = NpuUseCase::ALL
                        .iter()
                        .position(|u| *u == self.npu_use_case)
                        .unwrap_or(0);
                    let next = NpuUseCase::ALL[(idx + 1) % NpuUseCase::ALL.len()];
                    self.set_npu_use_case(next);
                }
                TuiMode::Llm => {
                    let idx = UseCase::ALL
                        .iter()
                        .position(|u| *u == self.use_case)
                        .unwrap_or(0);
                    let next = UseCase::ALL[(idx + 1) % UseCase::ALL.len()];
                    self.set_use_case(next);
                }
            },
            Action::PrevTab => match self.mode {
                TuiMode::Npu => {
                    let idx = NpuUseCase::ALL
                        .iter()
                        .position(|u| *u == self.npu_use_case)
                        .unwrap_or(0);
                    let prev =
                        NpuUseCase::ALL[(idx + NpuUseCase::ALL.len() - 1) % NpuUseCase::ALL.len()];
                    self.set_npu_use_case(prev);
                }
                TuiMode::Llm => {
                    let idx = UseCase::ALL
                        .iter()
                        .position(|u| *u == self.use_case)
                        .unwrap_or(0);
                    let prev = UseCase::ALL[(idx + UseCase::ALL.len() - 1) % UseCase::ALL.len()];
                    self.set_use_case(prev);
                }
            },
            Action::Down => {
                let count = self.visible_count();
                if count > 0 && self.selected + 1 < count {
                    self.selected += 1;
                }
            }
            Action::Up => {
                self.selected = self.selected.saturating_sub(1);
            }
            Action::Home => self.selected = 0,
            Action::End => {
                let count = self.visible_count();
                self.selected = count.saturating_sub(1);
            }
            Action::StartSearch => {
                self.search_editing = true;
                self.search.clear();
                self.selected = 0;
                self.clamp_selection();
            }
            Action::TogglePerfect => match self.mode {
                TuiMode::Npu => {
                    self.ane_only = !self.ane_only;
                    self.selected = 0;
                    self.recompute();
                }
                TuiMode::Llm => {
                    self.perfect_only = !self.perfect_only;
                    self.selected = 0;
                    self.clamp_selection();
                }
            },
            Action::ToggleAne => {
                if self.mode == TuiMode::Npu {
                    self.ane_only = !self.ane_only;
                    self.selected = 0;
                    self.recompute();
                }
            }
            Action::ToggleMode => {
                self.mode = self.mode.other();
                self.selected = 0;
                self.show_detail = false;
                self.clamp_selection();
            }
            Action::CycleSort => {
                let idx = SORT_CYCLE.iter().position(|s| *s == self.sort).unwrap_or(0);
                let next = SORT_CYCLE[(idx + 1) % SORT_CYCLE.len()];
                self.cycle_sort_to(next);
            }
        }
    }
}
