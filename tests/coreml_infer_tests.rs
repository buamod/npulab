use std::path::{Path, PathBuf};

use npulab::npu::ComputeUnit;
use npulab::runtime::coreml::{
    CoreMlInferResult, CoreMlInferRunner, LiveCoreMlInferRunner, infer_coreml,
    parse_coreml_infer_json,
};

const INFER_FIXTURE: &str = r#"{
  "compute_unit": "CPU_AND_NE",
  "latency_ms": 0.41,
  "iterations": 5,
  "outputs": [
    {"name": "classLabel", "type": "string", "value": "golden retriever"},
    {"name": "classLabelProbs", "type": "dictionary", "top": [["golden retriever", 0.912], ["Labrador retriever", 0.061]]},
    {"name": "logits", "type": "multiArray", "shape": [1, 1000], "count": 1000, "min": -3.2, "max": 9.1}
  ]
}"#;

struct MockInfer {
    output: Result<String, String>,
}

impl CoreMlInferRunner for MockInfer {
    fn run_coreml_infer(
        &self,
        _model_path: &Path,
        _input_path: &Path,
        _compute_unit: ComputeUnit,
        _warmup: u32,
    ) -> Result<String, String> {
        self.output.clone()
    }
}

#[test]
fn parses_real_infer_json_with_labels_probs_and_multiarray() {
    let res: CoreMlInferResult = parse_coreml_infer_json(INFER_FIXTURE).expect("parse");
    assert_eq!(res.compute_unit, ComputeUnit::CpuAndNe);
    assert!((res.latency_ms - 0.41).abs() < 1e-9);
    assert_eq!(res.iterations, 5);
    assert_eq!(res.outputs.len(), 3);

    let label = &res.outputs[0];
    assert_eq!(label.name, "classLabel");
    assert_eq!(label.kind, "string");
    assert_eq!(label.value.as_deref(), Some("golden retriever"));

    let probs = &res.outputs[1];
    assert_eq!(probs.kind, "dictionary");
    let top = probs.top.as_ref().expect("top");
    assert_eq!(top[0].0, "golden retriever");
    assert!((top[0].1 - 0.912).abs() < 1e-9);
    assert_eq!(top[1].0, "Labrador retriever");

    let logits = &res.outputs[2];
    assert_eq!(logits.kind, "multiArray");
    assert_eq!(logits.shape, Some(vec![1, 1000]));
    assert_eq!(logits.count, Some(1000));
    assert_eq!(logits.min, Some(-3.2));
    assert_eq!(logits.max, Some(9.1));
}

#[test]
fn malformed_infer_json_is_rejected() {
    assert!(parse_coreml_infer_json("not json").is_err());
    assert!(
        parse_coreml_infer_json(
            r#"{"compute_unit":"CPU_AND_NE","latency_ms":0.4,"iterations":5,"outputs":[]}"#
        )
        .is_err()
    );
    assert!(
        parse_coreml_infer_json(
            r#"{"compute_unit":"CPU_AND_NE","latency_ms":0.0,"iterations":5,"outputs":[{"name":"x","type":"string","value":"y"}]}"#
        )
        .is_err()
    );
    assert!(
        parse_coreml_infer_json(
            r#"{"compute_unit":"BOGUS","latency_ms":0.4,"iterations":5,"outputs":[{"name":"x","type":"string","value":"y"}]}"#
        )
        .is_err()
    );
    assert!(
        parse_infer_missing_outputs_err(),
        "missing outputs must fail"
    );
}

fn parse_infer_missing_outputs_err() -> bool {
    parse_coreml_infer_json(r#"{"compute_unit":"CPU_ONLY","latency_ms":1.0,"iterations":5}"#)
        .is_err()
}

#[test]
fn infer_coreml_uses_runner_and_propagates_failures() {
    let ok = MockInfer {
        output: Ok(INFER_FIXTURE.to_string()),
    };
    let res = infer_coreml(
        Path::new("m.mlmodelc"),
        Path::new("dog.jpg"),
        ComputeUnit::CpuAndNe,
        2,
        &ok,
    )
    .expect("infer");
    assert_eq!(res.outputs[0].value.as_deref(), Some("golden retriever"));

    let failing = MockInfer {
        output: Err("coreml compiler failed".to_string()),
    };
    let err = infer_coreml(
        Path::new("m.mlmodelc"),
        Path::new("dog.jpg"),
        ComputeUnit::CpuAndNe,
        2,
        &failing,
    )
    .expect_err("must fail");
    assert!(err.contains("coreml compiler failed"));

    let bad_json = MockInfer {
        output: Ok("garbage".to_string()),
    };
    assert!(
        infer_coreml(
            Path::new("m.mlmodelc"),
            Path::new("dog.jpg"),
            ComputeUnit::CpuAndNe,
            2,
            &bad_json
        )
        .is_err()
    );
}

#[test]
fn live_infer_runner_fails_cleanly_for_missing_paths() {
    let live = LiveCoreMlInferRunner;
    let err = live
        .run_coreml_infer(
            &PathBuf::from("/nonexistent/npulab/missing.mlmodelc"),
            &PathBuf::from("/nonexistent/npulab/dog.jpg"),
            ComputeUnit::CpuAndNe,
            1,
        )
        .expect_err("missing paths must fail");
    assert!(
        err.contains("not found") || err.contains("requires macOS"),
        "unexpected err: {err}"
    );
}
