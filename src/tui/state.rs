use std::cmp::Ordering;
use std::collections::BTreeSet;
use std::path::Path;

use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

use crate::bench::BenchStore;
use crate::catalog::Catalog;
use crate::fit::FitLevel;
use crate::hardware::SystemProfile;
use crate::npu::bench::NpuBenchStore;
use crate::npu::score::{RankedNpuModel, rank_npu_models};
use crate::npu::{NpuCatalog, NpuUseCase};
use crate::runtime::RuntimeStatus;
use crate::score::{RankedModel, rank_models};
use crate::search_remote::{DiscoveredModel, RemoteSearchClient, SavedModelsStore, search_remote};
use crate::stack::{StackPlan, StackProfile, build_stack};
use crate::tui::keymap::{Action, map_key};
use crate::tui::theme::Theme;
use crate::unified::{
    AccelFilter, CatalogRow, FitFilter, ProviderFilter, build_unified_rows, filter_rows,
};
use crate::usecase::{UseCase, UseCases};

/// Unified use-case filter cycle for the dense browser.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UseCaseFilter {
    All,
    Npu(NpuUseCase),
    Llm(UseCase),
}

impl UseCaseFilter {
    pub const ALL: [UseCaseFilter; 12] = [
        UseCaseFilter::All,
        UseCaseFilter::Npu(NpuUseCase::NpuVision),
        UseCaseFilter::Npu(NpuUseCase::NpuSpeech),
        UseCaseFilter::Npu(NpuUseCase::NpuImage),
        UseCaseFilter::Npu(NpuUseCase::NpuEmbed),
        UseCaseFilter::Llm(UseCase::Chat),
        UseCaseFilter::Llm(UseCase::Coder),
        UseCaseFilter::Llm(UseCase::Cyber),
        UseCaseFilter::Llm(UseCase::Reasoning),
        UseCaseFilter::Llm(UseCase::General),
        UseCaseFilter::Llm(UseCase::Multimodal),
        UseCaseFilter::Llm(UseCase::Embedding),
    ];

    pub fn id(self) -> String {
        match self {
            UseCaseFilter::All => "all".to_string(),
            UseCaseFilter::Npu(uc) => uc.id().to_string(),
            UseCaseFilter::Llm(uc) => uc.id().to_string(),
        }
    }

    pub fn label(self) -> String {
        match self {
            UseCaseFilter::All => "All".to_string(),
            UseCaseFilter::Npu(uc) => format!("{} (NPU)", uc.label()),
            UseCaseFilter::Llm(uc) => format!("{} (GPU)", uc.label()),
        }
    }

    pub fn next(self) -> Self {
        let idx = Self::ALL.iter().position(|u| *u == self).unwrap_or(0);
        Self::ALL[(idx + 1) % Self::ALL.len()]
    }

    pub fn prev(self) -> Self {
        let idx = Self::ALL.iter().position(|u| *u == self).unwrap_or(0);
        Self::ALL[(idx + Self::ALL.len() - 1) % Self::ALL.len()]
    }

    pub fn matches(self, row: &CatalogRow) -> bool {
        match self {
            UseCaseFilter::All => true,
            UseCaseFilter::Npu(uc) => row.use_case == uc.id(),
            UseCaseFilter::Llm(uc) => row.use_case == uc.id(),
        }
    }
}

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

    // Unified dense browser state
    pub unified: bool,
    pub theme: Theme,
    pub unified_rows: Vec<CatalogRow>,
    pub fit_filter: FitFilter,
    pub accel_filter: AccelFilter,
    pub provider_filter: ProviderFilter,
    pub use_case_filter: UseCaseFilter,
    pub installed_only: bool,
    pub show_guide: bool,
    pub remote_search_open: bool,
    pub remote_search_query: String,
    pub remote_results: Vec<DiscoveredModel>,
    pub remote_search_pending: bool,
    pub remote_error: Option<String>,
    pub status_message: Option<String>,
    pub show_stack: bool,
    pub stack_profile: StackProfile,
    pub stack_plan: Option<StackPlan>,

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
            unified: false,
            theme: Theme::Default,
            unified_rows: Vec::new(),
            fit_filter: FitFilter::AllPossible,
            accel_filter: AccelFilter::All,
            provider_filter: ProviderFilter::All,
            use_case_filter: UseCaseFilter::All,
            installed_only: false,
            show_guide: false,
            remote_search_open: false,
            remote_search_query: String::new(),
            remote_results: Vec::new(),
            remote_search_pending: false,
            remote_error: None,
            status_message: None,
            show_stack: false,
            stack_profile: StackProfile::Cyber,
            stack_plan: None,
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

    /// Create the unified dense browser state (default app mode).
    pub fn new_unified(
        profile: SystemProfile,
        runtimes: RuntimeStatus,
        catalog: Catalog,
        profiles: UseCases,
        bench: BenchStore,
        max_context: Option<u64>,
    ) -> Self {
        let mut s = Self::new(profile, runtimes, catalog, profiles, bench, max_context);
        s.unified = true;
        s.mode = TuiMode::Npu;
        s.recompute_unified();
        s.selected = 0;
        s.clamp_selection();
        s
    }

    pub fn recompute_unified(&mut self) {
        self.unified_rows = build_unified_rows(
            &self.profile,
            &self.npu_catalog,
            &self.npu_bench,
            &self.catalog,
            &self.profiles,
            &self.bench,
            self.max_context,
            &[],
        );
        self.clamp_selection();
    }

    /// Replace unified rows (e.g. with live installed + saved rows from the CLI).
    pub fn set_unified_rows(&mut self, rows: Vec<CatalogRow>) {
        self.unified_rows = rows;
        self.selected = 0;
        self.clamp_selection();
    }

    pub fn set_theme(&mut self, theme: Theme) {
        self.theme = theme;
    }

    /// Apply Fit / Accel / Provider / UseCase / Installed filters, search, and sort.
    pub fn unified_visible(&self) -> Vec<&CatalogRow> {
        let mut rows = filter_rows(
            &self.unified_rows,
            self.fit_filter,
            self.accel_filter,
            self.provider_filter,
            &self.search,
        );
        rows.retain(|r| self.use_case_filter.matches(r));
        if self.installed_only {
            rows.retain(|r| r.installed);
        }
        match self.sort {
            TuiSort::Score => rows.sort_by(|a, b| {
                b.score
                    .partial_cmp(&a.score)
                    .unwrap_or(Ordering::Equal)
                    .then_with(|| a.id.cmp(&b.id))
            }),
            TuiSort::Tps => rows.sort_by(|a, b| {
                b.speed_score
                    .partial_cmp(&a.speed_score)
                    .unwrap_or(Ordering::Equal)
                    .then_with(|| b.score.partial_cmp(&a.score).unwrap_or(Ordering::Equal))
                    .then_with(|| a.id.cmp(&b.id))
            }),
            TuiSort::Mem => rows.sort_by(|a, b| {
                a.mem_pct
                    .partial_cmp(&b.mem_pct)
                    .unwrap_or(Ordering::Equal)
                    .then_with(|| b.score.partial_cmp(&a.score).unwrap_or(Ordering::Equal))
                    .then_with(|| a.id.cmp(&b.id))
            }),
        }
        rows
    }

    pub fn unified_selected(&self) -> Option<CatalogRow> {
        self.unified_visible()
            .get(self.selected)
            .map(|r| (*r).clone())
    }

    /// Run a live remote search using the injected client, merging hits into unified rows.
    pub fn run_remote_search_with(
        &mut self,
        client: &dyn RemoteSearchClient,
    ) -> Result<usize, String> {
        let q = self.remote_search_query.trim().to_string();
        if q.is_empty() {
            return Err("remote search query is empty".to_string());
        }
        let existing: BTreeSet<String> = self.unified_rows.iter().map(|r| r.id.clone()).collect();
        let discovered = match search_remote(&q, 25, client, &self.profile, &existing) {
            Ok(d) => d,
            Err(e) => {
                self.remote_error = Some(e.clone());
                self.remote_search_pending = false;
                return Err(e);
            }
        };
        for d in &discovered {
            self.unified_rows.push(d.row.clone());
        }
        let count = discovered.len();
        self.remote_results = discovered;
        self.remote_search_pending = false;
        self.remote_error = None;
        if count > 0 {
            self.status_message = Some(format!(
                "Added {count} Hugging Face results for \"{q}\" — press Esc to close and view"
            ));
            // Auto-relax filters that would hide the freshly merged remote rows.
            self.fit_filter = FitFilter::AllPossible;
            self.accel_filter = AccelFilter::All;
            self.provider_filter = ProviderFilter::All;
            self.use_case_filter = UseCaseFilter::All;
            self.installed_only = false;
            self.search = q.clone();
            self.search_editing = false;
            self.selected = 0;
            self.clamp_selection();
        } else {
            self.status_message = Some(format!(
                "No new Hugging Face results for \"{q}\" (already in catalog or no HF matches)"
            ));
        }
        Ok(count)
    }

    /// Clear every filter (Fit, Accel, Provider, Use Case, Installed, Search).
    pub fn clear_all_filters(&mut self) {
        self.fit_filter = FitFilter::AllPossible;
        self.accel_filter = AccelFilter::All;
        self.provider_filter = ProviderFilter::All;
        self.use_case_filter = UseCaseFilter::All;
        self.installed_only = false;
        self.search.clear();
        self.search_editing = false;
        self.status_message = None;
        self.selected = 0;
        self.clamp_selection();
    }

    /// Save the Nth discovered remote result into a SavedModelsStore file.
    pub fn save_remote_result_to(&mut self, index: usize, path: &Path) -> Result<(), String> {
        let model = self
            .remote_results
            .get(index)
            .cloned()
            .ok_or_else(|| format!("no remote search result at index {index}"))?;
        let mut store = SavedModelsStore::load(path).unwrap_or_else(|_| SavedModelsStore {
            path: path.to_path_buf(),
            models: Vec::new(),
        });
        store.add(model);
        store.save()
    }

    pub fn save_remote_result(&mut self, index: usize) -> Result<String, String> {
        let path = SavedModelsStore::default_path();
        self.save_remote_result_to(index, &path)?;
        Ok(path.display().to_string())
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
        if self.unified {
            return self.unified_visible().len();
        }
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

    fn apply_unified_action(&mut self, action: Action) {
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
            Action::SelectTab(i) => {
                self.use_case_filter = UseCaseFilter::ALL[i % UseCaseFilter::ALL.len()];
                self.selected = 0;
                self.clamp_selection();
            }
            Action::NextTab => {
                self.use_case_filter = self.use_case_filter.next();
                self.selected = 0;
                self.clamp_selection();
            }
            Action::PrevTab => {
                self.use_case_filter = self.use_case_filter.prev();
                self.selected = 0;
                self.clamp_selection();
            }
            Action::Down => {
                let count = self.visible_count();
                if count > 0 && self.selected + 1 < count {
                    self.selected += 1;
                }
            }
            Action::Up => self.selected = self.selected.saturating_sub(1),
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
            Action::TogglePerfect => {
                self.provider_filter = self.provider_filter.next();
                self.selected = 0;
                self.clamp_selection();
            }
            Action::ToggleAne => {
                self.installed_only = !self.installed_only;
                self.selected = 0;
                self.clamp_selection();
            }
            Action::ToggleMode => {
                self.accel_filter = self.accel_filter.next();
                self.selected = 0;
                self.clamp_selection();
            }
            Action::CycleFit => {
                self.fit_filter = self.fit_filter.next();
                self.selected = 0;
                self.clamp_selection();
            }
            Action::CycleUseCase => {
                self.use_case_filter = self.use_case_filter.next();
                self.selected = 0;
                self.clamp_selection();
            }
            Action::CycleSort => {
                let idx = SORT_CYCLE.iter().position(|s| *s == self.sort).unwrap_or(0);
                self.sort = SORT_CYCLE[(idx + 1) % SORT_CYCLE.len()];
                self.clamp_selection();
            }
            Action::CycleTheme => self.theme = self.theme.next(),
            Action::ToggleGuide => self.show_guide = !self.show_guide,
            Action::OpenRemoteSearch => {
                self.remote_search_open = true;
                self.remote_search_query.clear();
                self.remote_results.clear();
                self.remote_search_pending = false;
                self.remote_error = None;
                self.status_message = None;
            }
            Action::ClearFilters => self.clear_all_filters(),
            Action::ToggleStack => {
                self.show_stack = !self.show_stack;
                if self.show_stack {
                    self.stack_plan = Some(build_stack(
                        &self.profile,
                        self.stack_profile,
                        &self.npu_catalog,
                        &self.catalog,
                        &self.profiles,
                        &self.bench,
                        &self.npu_bench,
                        self.max_context,
                    ));
                }
            }
        }
    }

    fn handle_modal_keys(&mut self, key: &KeyEvent) -> bool {
        if self.remote_search_open {
            match key.code {
                KeyCode::Esc => {
                    self.remote_search_open = false;
                    self.remote_search_query.clear();
                    self.remote_results.clear();
                    self.remote_search_pending = false;
                }
                KeyCode::Enter => self.remote_search_pending = true,
                KeyCode::Backspace => {
                    self.remote_search_query.pop();
                }
                KeyCode::Char('+') => {
                    let _ = self.save_remote_result(0);
                }
                KeyCode::Char(c)
                    if key.modifiers == KeyModifiers::NONE
                        || key.modifiers == KeyModifiers::SHIFT =>
                {
                    self.remote_search_query.push(c);
                }
                _ => {}
            }
            return true;
        }
        if self.show_stack {
            if matches!(
                key.code,
                KeyCode::Esc | KeyCode::Char('q') | KeyCode::Char('c')
            ) {
                self.show_stack = false;
            }
            return true;
        }
        if self.show_guide {
            if matches!(
                key.code,
                KeyCode::Esc | KeyCode::Char('q') | KeyCode::Char('w')
            ) {
                self.show_guide = false;
            }
            return true;
        }
        false
    }

    /// Apply one key event to the state machine.
    pub fn handle_key(&mut self, key: KeyEvent) {
        if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('c') {
            self.should_quit = true;
            return;
        }
        if self.handle_modal_keys(&key) {
            return;
        }
        let Some(action) = map_key(&key, self.search_editing) else {
            return;
        };
        if self.unified {
            self.apply_unified_action(action);
            return;
        }
        match action {
            Action::CycleFit | Action::CycleUseCase | Action::ToggleStack => {}
            Action::CycleTheme => self.theme = self.theme.next(),
            Action::ToggleGuide => self.show_guide = !self.show_guide,
            Action::OpenRemoteSearch => {
                self.remote_search_open = true;
                self.remote_search_query.clear();
                self.remote_results.clear();
                self.remote_search_pending = false;
                self.remote_error = None;
                self.status_message = None;
            }
            Action::ClearFilters => {
                self.search.clear();
                self.search_editing = false;
                self.perfect_only = false;
                self.ane_only = false;
                self.status_message = None;
                self.selected = 0;
                self.recompute();
            }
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
