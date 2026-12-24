use npulab::catalog::Catalog;
use npulab::hardware::SystemProfile;
use npulab::hardware::apple::build_apple_profile;
use npulab::hardware::nvidia::{build_nvidia_profile, parse_nvidia_smi_csv};
use npulab::npu::NpuCatalog;
use npulab::stack::{SlotProcessor, StackProfile, build_stack_no_bench};
use npulab::usecase::UseCases;

const M4_HW: &str = include_str!("fixtures/hardware/apple_m4_max_hardware.json");
const M4_DISP: &str = include_str!("fixtures/hardware/apple_m4_max_displays.json");
const M4_IOREG: &str = include_str!("fixtures/hardware/apple_m4_max_ioreg.txt");
const NV_CSV: &str = include_str!("fixtures/hardware/nvidia_two_3090.csv");

fn m4_max() -> SystemProfile {
    build_apple_profile(M4_HW, M4_DISP, M4_IOREG, "aarch64").expect("profile")
}

fn nvidia_host() -> SystemProfile {
    let gpus = parse_nvidia_smi_csv(NV_CSV).expect("gpus");
    build_nvidia_profile(&gpus, 16, 64.0, "x86_64")
}

#[test]
fn cyber_profile_plans_gpu_llm_plus_npu_offload_within_budget() {
    let hw = m4_max();
    let npu = NpuCatalog::embedded().unwrap();
    let llm = Catalog::embedded().unwrap();
    let profiles = UseCases::embedded().unwrap();
    let plan = build_stack_no_bench(&hw, StackProfile::Cyber, &npu, &llm, &profiles);

    assert_eq!(plan.profile, StackProfile::Cyber);
    assert_eq!(plan.profile_label, "Cyber");
    assert!(plan.slots.len() >= 4, "expected 3 NPU + 1 GPU slot");

    let gpu = plan
        .slots
        .iter()
        .find(|s| s.processor_kind == SlotProcessor::Gpu)
        .expect("gpu slot");
    assert_eq!(gpu.model_id, "qwen2.5-coder-7b");
    assert!(gpu.processor.starts_with("GPU"));
    assert!(gpu.command.contains("npulab run qwen2.5-coder-7b --prompt"));
    assert!(gpu.note.contains("NOT the Neural Engine"));

    let npu_slots: Vec<_> = plan
        .slots
        .iter()
        .filter(|s| s.processor_kind != SlotProcessor::Gpu)
        .collect();
    assert_eq!(npu_slots.len(), 3);
    assert!(
        npu_slots
            .iter()
            .all(|s| s.processor_kind == SlotProcessor::Npu)
    );
    let ids: Vec<&str> = npu_slots.iter().map(|s| s.model_id.as_str()).collect();
    assert!(ids.contains(&"whisper-small-coreml"));
    assert!(ids.contains(&"bge-small-en-v1.5-coreml"));
    assert!(ids.contains(&"trocr-small-coreml"));
    assert!(npu_slots.iter().all(|s| !s.command.is_empty()));
    assert!(
        npu_slots
            .iter()
            .filter(|s| s.model_id != "bge-small-en-v1.5-coreml")
            .all(|s| s.command.starts_with("npulab info ")
                && s.note.contains("No catalog download source"))
    );
    assert!(npu_slots.iter().any(|s| {
        s.model_id == "bge-small-en-v1.5-coreml"
            && s.command
                .contains("bench-npu bge-small-en-v1.5-coreml --auto-path")
    }));

    assert!(plan.total_npu_mb > 0.0);
    assert!(plan.total_gpu_gb > 0.0);
    assert!(
        plan.memory_ok,
        "combined {:.2} GB must fit in {:.1} GB",
        plan.total_combined_gb, plan.gpu_pool_gb
    );
    assert!(
        (plan.total_combined_gb - (plan.total_npu_mb / 1024.0 + plan.total_gpu_gb)).abs() < 1e-9
    );
    assert!(plan.note.contains("Estimate only"));
}

#[test]
fn voice_agent_profile_includes_stt_tts_embeddings_on_npu() {
    let hw = m4_max();
    let plan = build_stack_no_bench(
        &hw,
        StackProfile::VoiceAgent,
        &NpuCatalog::embedded().unwrap(),
        &Catalog::embedded().unwrap(),
        &UseCases::embedded().unwrap(),
    );
    let ids: Vec<&str> = plan.slots.iter().map(|s| s.model_id.as_str()).collect();
    assert!(ids.contains(&"whisper-small-coreml"));
    assert!(ids.contains(&"kokoro-82m-tts-coreml"));
    assert!(ids.contains(&"bge-small-en-v1.5-coreml"));
    assert!(plan.slots.iter().any(|s| s.role == "Text-to-Speech"));
    let gpu = plan
        .slots
        .iter()
        .find(|s| s.processor_kind == SlotProcessor::Gpu)
        .expect("gpu slot");
    assert_eq!(
        gpu.model_id, "qwen3-30b-a3b",
        "VoiceAgent primary LLM = best chat model"
    );
    assert!(plan.memory_ok);
}

#[test]
fn coder_and_creator_profiles_pick_matching_npu_tasks_and_gpu_llm() {
    let hw = m4_max();
    let npu = NpuCatalog::embedded().unwrap();
    let llm = Catalog::embedded().unwrap();
    let profiles = UseCases::embedded().unwrap();

    let coder = build_stack_no_bench(&hw, StackProfile::Coder, &npu, &llm, &profiles);
    let gpu = coder
        .slots
        .iter()
        .find(|s| s.processor_kind == SlotProcessor::Gpu)
        .unwrap();
    assert_eq!(gpu.model_id, "qwen2.5-coder-7b");
    assert!(
        coder
            .slots
            .iter()
            .any(|s| s.model_id == "bge-small-en-v1.5-coreml")
    );

    let creator = build_stack_no_bench(&hw, StackProfile::Creator, &npu, &llm, &profiles);
    let ids: Vec<&str> = creator.slots.iter().map(|s| s.model_id.as_str()).collect();
    assert!(ids.contains(&"realesrgan-x4-coreml"));
    assert!(ids.contains(&"depthanything-v2-small-coreml"));
    assert!(ids.contains(&"whisper-small-coreml"));
    assert!(
        creator
            .slots
            .iter()
            .any(|s| s.processor_kind == SlotProcessor::Gpu)
    );
}

#[test]
fn host_without_npu_never_gets_npu_processor_slots() {
    let hw = nvidia_host();
    assert!(!hw.npu.present);
    let plan = build_stack_no_bench(
        &hw,
        StackProfile::Cyber,
        &NpuCatalog::embedded().unwrap(),
        &Catalog::embedded().unwrap(),
        &UseCases::embedded().unwrap(),
    );
    assert!(
        !plan
            .slots
            .iter()
            .any(|s| s.processor_kind == SlotProcessor::Npu),
        "no NPU on host => no NPU-claimed slots"
    );
    assert!(plan.npu_summary.contains("none detected"));
    assert!(
        plan.slots
            .iter()
            .any(|s| s.processor_kind == SlotProcessor::Gpu)
    );
}

#[test]
fn stack_profile_parse_and_json_shape() {
    assert_eq!(StackProfile::parse("cyber").unwrap(), StackProfile::Cyber);
    assert_eq!(StackProfile::parse("coder").unwrap(), StackProfile::Coder);
    assert_eq!(
        StackProfile::parse("voice_agent").unwrap(),
        StackProfile::VoiceAgent
    );
    assert_eq!(
        StackProfile::parse("voice").unwrap(),
        StackProfile::VoiceAgent
    );
    assert_eq!(
        StackProfile::parse("creator").unwrap(),
        StackProfile::Creator
    );
    assert!(StackProfile::parse("bogus").is_err());

    let plan = build_stack_no_bench(
        &m4_max(),
        StackProfile::Cyber,
        &NpuCatalog::embedded().unwrap(),
        &Catalog::embedded().unwrap(),
        &UseCases::embedded().unwrap(),
    );
    let v = serde_json::to_value(&plan).expect("json");
    assert_eq!(v["profile"], "cyber");
    assert_eq!(v["profile_label"], "Cyber");
    assert!(v["slots"].as_array().unwrap().len() >= 4);
    assert_eq!(v["memory_ok"], true);
    assert!(v["total_npu_mb"].as_f64().unwrap() > 0.0);
}
