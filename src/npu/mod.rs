pub mod bench;
pub mod catalog;
pub mod score;

pub use catalog::{
    AneSupport, ComputeUnit, Framework, InputType, NpuCatalog, NpuModel, NpuUseCase, RunKind, Task,
    run_kind,
};
pub use score::{
    ExecutionPath, NoNpuBench, NpuBenchLookup, NpuFitVerdict, NpuScoreBreakdown, RankedNpuModel,
    best_npu_overall, best_npu_pick, rank_npu_models, score_npu_model,
};
