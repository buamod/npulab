use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::npu::ComputeUnit;

/// One measured compute-unit timing from the Core ML harness.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoreMlUnitResult {
    pub compute_unit: ComputeUnit,
    pub median_latency_ms: f64,
    pub iterations: u32,
}

/// Parse the JSON emitted by the Core ML Swift harness.
///
/// Expected shape:
/// `{"results":[{"compute_unit":"CPU_ONLY","median_latency_ms":8.4,"iterations":20}]}`
pub fn parse_coreml_bench_json(output: &str) -> Result<Vec<CoreMlUnitResult>, String> {
    #[derive(Deserialize)]
    struct RawResult {
        compute_unit: String,
        median_latency_ms: f64,
        iterations: u32,
    }
    #[derive(Deserialize)]
    struct RawRoot {
        results: Vec<RawResult>,
    }
    let root: RawRoot = serde_json::from_str(output.trim())
        .map_err(|e| format!("invalid Core ML bench JSON: {e}"))?;
    if root.results.is_empty() {
        return Err("Core ML bench JSON contained no results".to_string());
    }
    let mut out = Vec::with_capacity(root.results.len());
    for r in root.results {
        let unit = ComputeUnit::parse(&r.compute_unit)?;
        if !r.median_latency_ms.is_finite() || r.median_latency_ms <= 0.0 {
            return Err(format!(
                "invalid median_latency_ms for {}: {}",
                unit.label(),
                r.median_latency_ms
            ));
        }
        if r.iterations == 0 {
            return Err(format!("zero iterations for {}", unit.label()));
        }
        out.push(CoreMlUnitResult {
            compute_unit: unit,
            median_latency_ms: r.median_latency_ms,
            iterations: r.iterations,
        });
    }
    Ok(out)
}

/// Speedup of CPU_AND_NE over CPU_ONLY when both measurements are present.
pub fn ane_speedup_vs_cpu(results: &[CoreMlUnitResult]) -> Option<f64> {
    let cpu = results
        .iter()
        .find(|r| r.compute_unit == ComputeUnit::CpuOnly)?;
    let ne = results
        .iter()
        .find(|r| r.compute_unit == ComputeUnit::CpuAndNe)?;
    if cpu.median_latency_ms > 0.0 && ne.median_latency_ms > 0.0 {
        Some(cpu.median_latency_ms / ne.median_latency_ms)
    } else {
        None
    }
}

/// Runner abstraction so benchmark orchestration is testable without Core ML.
pub trait CoreMlRunner {
    fn run_coreml_bench(
        &self,
        model_path: &Path,
        units: &[ComputeUnit],
        iterations: u32,
        warmup: u32,
    ) -> Result<String, String>;
}

/// Real macOS Core ML runner (Swift harness + coremlcompiler for uncompiled models).
pub struct LiveCoreMlRunner;

const SWIFT_HARNESS: &str = r##"
import Foundation
import CoreML
import CoreVideo

func fail(_ msg: String) -> Never {
    fputs(msg + "\n", stderr)
    exit(1)
}

let args = CommandLine.arguments
if args.count < 5 {
    fail("usage: npulab_coreml_bench <compiled_model_path> <units_csv> <iterations> <warmup>")
}
let modelPath = args[1]
let units = args[2].split(separator: ",").map(String.init)
let includePlan = args.count > 5 && args[5] == "--plan"
guard let iterations = Int(args[3]), let warmup = Int(args[4]), iterations > 0, warmup >= 0 else {
    fail("invalid iterations/warmup")
}

func computeUnits(_ name: String) -> MLComputeUnits? {
    switch name {
    case "CPU_ONLY": return .cpuOnly
    case "CPU_AND_GPU": return .cpuAndGPU
    case "CPU_AND_NE": return .cpuAndNeuralEngine
    default: return nil
    }
}

func makeProvider(for model: MLModel) throws -> MLDictionaryFeatureProvider {
    var dict: [String: MLFeatureValue] = [:]
    for (name, desc) in model.modelDescription.inputDescriptionsByName {
        switch desc.type {
        case .image:
            guard let constraint = desc.imageConstraint else {
                throw NSError(domain: "npulab", code: 1, userInfo: [NSLocalizedDescriptionKey: "missing image constraint for \(name)"])
            }
            let w = constraint.pixelsWide
            let h = constraint.pixelsHigh
            var pb: CVPixelBuffer?
            let attrs: [CFString: Any] = [kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary]
            let status = CVPixelBufferCreate(kCFAllocatorDefault, w, h, constraint.pixelFormatType, attrs as CFDictionary, &pb)
            guard status == kCVReturnSuccess, let pixelBuffer = pb else {
                throw NSError(domain: "npulab", code: 2, userInfo: [NSLocalizedDescriptionKey: "failed to create CVPixelBuffer for \(name)"])
            }
            CVPixelBufferLockBaseAddress(pixelBuffer, [])
            if let base = CVPixelBufferGetBaseAddress(pixelBuffer) {
                memset(base, 0, CVPixelBufferGetDataSize(pixelBuffer))
            }
            CVPixelBufferUnlockBaseAddress(pixelBuffer, [])
            dict[name] = MLFeatureValue(pixelBuffer: pixelBuffer)
        case .multiArray:
            guard let constraint = desc.multiArrayConstraint else {
                throw NSError(domain: "npulab", code: 3, userInfo: [NSLocalizedDescriptionKey: "missing multiArray constraint for \(name)"])
            }
            let shape = constraint.shape
            let arr = try MLMultiArray(shape: shape, dataType: constraint.dataType)
            let elemSize: Int
            switch constraint.dataType {
            case .float16: elemSize = 2
            case .float32: elemSize = 4
            case .double: elemSize = 8
            case .int32: elemSize = 4
            default: elemSize = 4
            }
            memset(arr.dataPointer, 0, arr.count * elemSize)
            dict[name] = MLFeatureValue(multiArray: arr)
        default:
            throw NSError(domain: "npulab", code: 4, userInfo: [NSLocalizedDescriptionKey: "unsupported input type for \(name)"])
        }
    }
    return try MLDictionaryFeatureProvider(dictionary: dict)
}

@available(macOS 14.4, *)
func computePlan(url: URL, config: MLModelConfiguration) async -> [String: Any] {
    do {
        let plan = try await MLComputePlan.load(contentsOf: url, configuration: config)
        func label(_ device: MLComputeDevice) -> String {
            switch device {
            case .cpu: return "cpu"
            case .gpu: return "gpu"
            case .neuralEngine: return "neural_engine"
            @unknown default: return "unknown"
            }
        }
        func entry(_ path: String, _ kind: String, _ usage: MLComputePlan.DeviceUsage?) -> [String: Any] {
            ["path": path, "operation": kind,
             "preferred_device": usage.map { label($0.preferred) } as Any? ?? NSNull(),
             "supported_devices": usage?.supported.map(label).sorted() ?? []]
        }
        var entries: [[String: Any]] = []
        func visitBlock(_ block: MLModelStructure.Program.Block, _ path: String) {
            for (index, op) in block.operations.enumerated() {
                let opPath = "\(path)/\(index)"
                entries.append(entry(opPath, op.operatorName, plan.deviceUsage(for: op)))
                for (i, nested) in op.blocks.enumerated() {
                    visitBlock(nested, "\(opPath)/block-\(i)")
                }
            }
        }
        func visitModel(_ structure: MLModelStructure, _ path: String) {
            switch structure {
            case .program(let program):
                for name in program.functions.keys.sorted() {
                    if let function = program.functions[name] { visitBlock(function.block, "\(path)/\(name)") }
                }
            case .neuralNetwork(let network):
                for (index, layer) in network.layers.enumerated() {
                    entries.append(entry("\(path)/\(index):\(layer.name)", layer.type, plan.deviceUsage(for: layer)))
                }
            case .pipeline(let pipeline):
                for (index, child) in pipeline.subModels.enumerated() {
                    visitModel(child, "\(path)/stage-\(index)")
                }
            case .unsupported: break
            @unknown default: break
            }
        }
        visitModel(plan.modelStructure, "model")
        if !entries.isEmpty && entries.contains(where: { !($0["preferred_device"] is NSNull) }) {
            return ["status": "available", "operations": entries]
        }
        return ["status": "unavailable", "reason": "Core ML did not expose operation device usage"]
    } catch {
        return ["status": "unavailable", "reason": error.localizedDescription]
    }
}

var output: [[String: Any]] = []
let modelURL = URL(fileURLWithPath: modelPath)
for unitName in units {
    guard let unit = computeUnits(unitName) else {
        fail("unknown compute unit \(unitName)")
    }
    let config = MLModelConfiguration()
    config.computeUnits = unit
    var planned: [String: Any] = ["status": "unavailable", "reason": "MLComputePlan requires macOS 14.4 or newer"]
    if includePlan, #available(macOS 14.4, *) {
        planned = await computePlan(url: modelURL, config: config)
    }
    let model: MLModel
    do {
        model = try MLModel(contentsOf: modelURL, configuration: config)
    } catch {
        fail("failed to load Core ML model for \(unitName): \(error)")
    }
    let provider: MLDictionaryFeatureProvider
    do {
        provider = try makeProvider(for: model)
    } catch {
        fail("failed to build inputs for \(unitName): \(error)")
    }
    let options = MLPredictionOptions()
    for _ in 0..<warmup {
        do {
            _ = try model.prediction(from: provider, options: options)
        } catch {
            fail("warmup failed on \(unitName): \(error)")
        }
    }
    var samples: [Double] = []
    for _ in 0..<iterations {
        let start = DispatchTime.now().uptimeNanoseconds
        do {
            _ = try model.prediction(from: provider, options: options)
        } catch {
            fail("prediction failed on \(unitName): \(error)")
        }
        let end = DispatchTime.now().uptimeNanoseconds
        samples.append(Double(end - start) / 1_000_000.0)
    }
    let sorted = samples.sorted()
    let median: Double
    if samples.count % 2 == 1 {
        median = sorted[sorted.count / 2]
    } else {
        median = (sorted[sorted.count / 2 - 1] + sorted[sorted.count / 2]) / 2.0
    }
    var result: [String: Any] = [
        "compute_unit": unitName,
        "median_latency_ms": median,
        "iterations": iterations,
    ]
    if includePlan {
        result["samples_ms"] = samples
        result["planned_placement"] = planned
    }
    output.append(result)
}

let root: [String: Any] = ["results": output]
do {
    let data = try JSONSerialization.data(withJSONObject: root, options: [])
    if let text = String(data: data, encoding: .utf8) {
        print("\n" + text)
    }
} catch {
    fail("failed to serialize results: \(error)")
}
"##;

fn temp_workdir() -> PathBuf {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    std::env::temp_dir().join(format!("npulab-coreml-{}-{stamp}", std::process::id()))
}

fn compile_model(model_path: &Path, workdir: &Path) -> Result<PathBuf, String> {
    let output = Command::new("xcrun")
        .args(["coremlcompiler", "compile"])
        .arg(model_path)
        .arg(workdir)
        .output()
        .map_err(|e| format!("failed to run xcrun coremlcompiler: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "coremlcompiler compile failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    let stem = model_path
        .file_stem()
        .and_then(|s| s.to_str())
        .ok_or_else(|| format!("invalid model file name: {}", model_path.display()))?;
    let candidate = workdir.join(format!("{stem}.mlmodelc"));
    if candidate.exists() {
        return Ok(candidate);
    }
    if let Ok(entries) = fs::read_dir(workdir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) == Some("mlmodelc") {
                return Ok(p);
            }
        }
    }
    Err(format!(
        "coremlcompiler produced no .mlmodelc for {}",
        model_path.display()
    ))
}

impl CoreMlRunner for LiveCoreMlRunner {
    fn run_coreml_bench(
        &self,
        model_path: &Path,
        units: &[ComputeUnit],
        iterations: u32,
        warmup: u32,
    ) -> Result<String, String> {
        self.run_harness(model_path, units, iterations, warmup, false)
    }
}

impl LiveCoreMlRunner {
    pub(crate) fn run_harness(
        &self,
        model_path: &Path,
        units: &[ComputeUnit],
        iterations: u32,
        warmup: u32,
        include_plan: bool,
    ) -> Result<String, String> {
        if !cfg!(target_os = "macos") {
            return Err(
                "Core ML benchmarking requires macOS with Xcode/Swift and the Core ML framework; this host is not macOS"
                    .to_string(),
            );
        }
        if units.is_empty() {
            return Err("no compute units requested".to_string());
        }
        if iterations == 0 {
            return Err("iterations must be greater than zero".to_string());
        }
        if !model_path.exists() {
            return Err(format!("model path not found: {}", model_path.display()));
        }
        let ext = model_path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_lowercase();

        let workdir = temp_workdir();
        fs::create_dir_all(&workdir)
            .map_err(|e| format!("failed to create temp dir {}: {e}", workdir.display()))?;

        let compiled = match ext.as_str() {
            "mlmodelc" => Ok(model_path.to_path_buf()),
            "mlmodel" | "mlpackage" => compile_model(model_path, &workdir),
            other => Err(format!(
                "unsupported model extension {other:?}; expected .mlmodel, .mlpackage or .mlmodelc"
            )),
        };
        let compiled = match compiled {
            Ok(p) => p,
            Err(e) => {
                let _ = fs::remove_dir_all(&workdir);
                return Err(e);
            }
        };

        let script_path = workdir.join("npulab_coreml_bench.swift");
        if let Err(e) = fs::write(&script_path, SWIFT_HARNESS) {
            let _ = fs::remove_dir_all(&workdir);
            return Err(format!("failed to write Swift harness: {e}"));
        }
        let units_csv = units
            .iter()
            .map(|u| u.label().to_string())
            .collect::<Vec<_>>()
            .join(",");
        let mut command = Command::new("swift");
        command
            .arg(&script_path)
            .arg(&compiled)
            .arg(&units_csv)
            .arg(iterations.to_string())
            .arg(warmup.to_string());
        if include_plan {
            command.arg("--plan");
        }
        let output = command.output();
        let _ = fs::remove_dir_all(&workdir);
        let output = output.map_err(|e| format!("failed to run Swift Core ML harness: {e}"))?;
        if !output.status.success() {
            return Err(format!(
                "Core ML benchmark failed: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            ));
        }
        let stdout = String::from_utf8_lossy(&output.stdout);
        // Core ML may print diagnostics before or after the harness's single JSON line.
        let result = stdout
            .lines()
            .rev()
            .find(|line| line.starts_with("{\"results\":"))
            .ok_or_else(|| {
                format!(
                    "Core ML harness returned no result JSON: {}",
                    stdout.chars().take(400).collect::<String>()
                )
            })?;
        for line in stdout
            .lines()
            .filter(|line| !line.is_empty() && *line != result)
        {
            eprintln!("Core ML diagnostic: {line}");
        }
        Ok(result.to_owned())
    }
}

/// Run the Core ML benchmark path and parse results. Never fabricates numbers.
pub fn bench_coreml(
    model_path: &Path,
    units: &[ComputeUnit],
    iterations: u32,
    warmup: u32,
    runner: &dyn CoreMlRunner,
) -> Result<Vec<CoreMlUnitResult>, String> {
    let stdout = runner.run_coreml_bench(model_path, units, iterations, warmup)?;
    let results = parse_coreml_bench_json(&stdout)?;
    if results.is_empty() {
        return Err("Core ML benchmark produced no unit results".to_string());
    }
    Ok(results)
}

// ---------------- Real inference on user input ----------------

/// One output feature returned by the Core ML inference harness.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoreMlOutputValue {
    pub name: String,
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub value: Option<String>,
    #[serde(default)]
    pub top: Option<Vec<(String, f64)>>,
    #[serde(default)]
    pub shape: Option<Vec<u64>>,
    #[serde(default)]
    pub count: Option<u64>,
    #[serde(default)]
    pub min: Option<f64>,
    #[serde(default)]
    pub max: Option<f64>,
}

/// Parsed result of a real Core ML inference run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoreMlInferResult {
    pub compute_unit: ComputeUnit,
    pub latency_ms: f64,
    pub iterations: u32,
    pub outputs: Vec<CoreMlOutputValue>,
}

/// Runner abstraction for inference (mockable in tests).
pub trait CoreMlInferRunner {
    fn run_coreml_infer(
        &self,
        model_path: &Path,
        input_path: &Path,
        compute_unit: ComputeUnit,
        warmup: u32,
    ) -> Result<String, String>;
}

/// Parse JSON emitted by the Swift inference harness.
pub fn parse_coreml_infer_json(output: &str) -> Result<CoreMlInferResult, String> {
    #[derive(Deserialize)]
    struct RawOutput {
        compute_unit: String,
        latency_ms: f64,
        iterations: u32,
        outputs: Vec<CoreMlOutputValue>,
    }
    let raw: RawOutput = serde_json::from_str(output.trim())
        .map_err(|e| format!("invalid Core ML infer JSON: {e}"))?;
    let unit = ComputeUnit::parse(&raw.compute_unit)?;
    if !raw.latency_ms.is_finite() || raw.latency_ms <= 0.0 {
        return Err(format!("invalid inference latency_ms: {}", raw.latency_ms));
    }
    if raw.iterations == 0 {
        return Err("inference returned zero iterations".to_string());
    }
    if raw.outputs.is_empty() {
        return Err("Core ML model returned no outputs".to_string());
    }
    Ok(CoreMlInferResult {
        compute_unit: unit,
        latency_ms: raw.latency_ms,
        iterations: raw.iterations,
        outputs: raw.outputs,
    })
}

const SWIFT_INFER_HARNESS: &str = r###"
import Foundation
import CoreML
import CoreVideo
import CoreGraphics
import ImageIO

func fail(_ msg: String) -> Never {
    fputs(msg + "\n", stderr)
    exit(1)
}

let args = CommandLine.arguments
if args.count < 5 {
    fail("usage: npulab_coreml_infer <compiled_model_path> <input_image_path> <compute_unit> <warmup>")
}
let modelPath = args[1]
let inputPath = args[2]
let unitName = args[3]
guard let warmup = Int(args[4]), warmup >= 0 else {
    fail("invalid warmup")
}

func computeUnits(_ name: String) -> MLComputeUnits? {
    switch name {
    case "CPU_ONLY": return .cpuOnly
    case "CPU_AND_GPU": return .cpuAndGPU
    case "CPU_AND_NE": return .cpuAndNeuralEngine
    default: return nil
    }
}
guard let unit = computeUnits(unitName) else {
    fail("unknown compute unit \(unitName)")
}

guard let imageSource = CGImageSourceCreateWithURL(URL(fileURLWithPath: inputPath) as CFURL, nil),
      let cgImage = CGImageSourceCreateImageAtIndex(imageSource, 0, nil) else {
    fail("failed to load input image: \(inputPath)")
}

let config = MLModelConfiguration()
config.computeUnits = unit
let model: MLModel
do {
    model = try MLModel(contentsOf: URL(fileURLWithPath: modelPath), configuration: config)
} catch {
    fail("failed to load Core ML model: \(error)")
}

guard let imageEntry = model.modelDescription.inputDescriptionsByName.first(where: { $0.value.type == .image }),
      let imageConstraint = imageEntry.value.imageConstraint else {
    fail("model has no image input; direct inference v0 supports image-input Core ML models only")
}

let width = imageConstraint.pixelsWide
let height = imageConstraint.pixelsHigh
let pixelFormat = imageConstraint.pixelFormatType
let bitmapInfo: UInt32
switch pixelFormat {
case kCVPixelFormatType_32BGRA:
    bitmapInfo = CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue
case kCVPixelFormatType_32ARGB:
    bitmapInfo = CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
case kCVPixelFormatType_32RGBA:
    bitmapInfo = CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
default:
    fail("unsupported image pixel format \(pixelFormat) required by model input")
}

var pixelBufferOut: CVPixelBuffer?
let attrs: [CFString: Any] = [
    kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary,
    kCVPixelBufferMetalCompatibilityKey: true
]
let status = CVPixelBufferCreate(kCFAllocatorDefault, width, height, pixelFormat, attrs as CFDictionary, &pixelBufferOut)
guard status == kCVReturnSuccess, let pixelBuffer = pixelBufferOut else {
    fail("failed to create CVPixelBuffer \(width)x\(height)")
}

CVPixelBufferLockBaseAddress(pixelBuffer, [])
guard let base = CVPixelBufferGetBaseAddress(pixelBuffer),
      let colorSpace = CGColorSpace(name: CGColorSpace.sRGB),
      let context = CGContext(
        data: base,
        width: width,
        height: height,
        bitsPerComponent: 8,
        bytesPerRow: CVPixelBufferGetBytesPerRow(pixelBuffer),
        space: colorSpace,
        bitmapInfo: bitmapInfo
      ) else {
    CVPixelBufferUnlockBaseAddress(pixelBuffer, [])
    fail("failed to create drawing context for model image input")
}
context.interpolationQuality = .high
context.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))
CVPixelBufferUnlockBaseAddress(pixelBuffer, [])

let provider: MLDictionaryFeatureProvider
do {
    provider = try MLDictionaryFeatureProvider(dictionary: [imageEntry.key: MLFeatureValue(pixelBuffer: pixelBuffer)])
} catch {
    fail("failed to build provider: \(error)")
}

let options = MLPredictionOptions()
for _ in 0..<warmup {
    _ = try? model.prediction(from: provider, options: options)
}

var samples: [Double] = []
var prediction: MLFeatureProvider?
for _ in 0..<5 {
    let start = DispatchTime.now().uptimeNanoseconds
    do {
        prediction = try model.prediction(from: provider, options: options)
    } catch {
        fail("prediction failed: \(error)")
    }
    let end = DispatchTime.now().uptimeNanoseconds
    samples.append(Double(end - start) / 1_000_000.0)
}
samples.sort()
let median = samples[samples.count / 2]
guard let finalPrediction = prediction else {
    fail("no prediction produced")
}

var outputs: [[String: Any]] = []
for name in model.modelDescription.outputDescriptionsByName.keys.sorted() {
    guard let feature = finalPrediction.featureValue(for: name) else { continue }
    switch feature.type {
    case .string:
        if let s = feature.stringValue as String? {
            outputs.append(["name": name, "type": "string", "value": s])
        }
    case .dictionary:
        let dict = feature.dictionaryValue
        let entries = dict.compactMap { (key, value) -> (String, Double)? in
            guard let keyString = key as? String else { return nil }
            return (keyString, (value as? NSNumber)?.doubleValue ?? 0.0)
        }.sorted { $0.1 > $1.1 }
        let top: [[Any]] = entries.prefix(5).map { [$0.0, NSNumber(value: $0.1)] }
        outputs.append(["name": name, "type": "dictionary", "top": top])
    case .double:
        outputs.append(["name": name, "type": "double", "value": String(feature.doubleValue)])
    case .int64:
        outputs.append(["name": name, "type": "int64", "value": String(feature.int64Value)])
    case .multiArray:
        if let arr = feature.multiArrayValue {
            let values = (0..<arr.count).map { arr[$0].doubleValue }
            let minValue = values.min() ?? 0.0
            let maxValue = values.max() ?? 0.0
            let shape = arr.shape.map { $0.uint64Value }
            outputs.append([
                "name": name,
                "type": "multiArray",
                "shape": shape,
                "count": arr.count,
                "min": minValue,
                "max": maxValue
            ])
        }
    default:
        outputs.append(["name": name, "type": "other"])
    }
}
if outputs.isEmpty {
    fail("model produced no inspectable outputs")
}

let root: [String: Any] = [
    "compute_unit": unitName,
    "latency_ms": median,
    "iterations": 5,
    "outputs": outputs
]
do {
    let data = try JSONSerialization.data(withJSONObject: root, options: [])
    if let text = String(data: data, encoding: .utf8) {
        print(text)
    }
} catch {
    fail("failed to serialize inference outputs: \(error)")
}
"###;

/// Live Core ML inference runner (macOS + Core ML + Swift).
#[derive(Debug, Clone, Copy, Default)]
pub struct LiveCoreMlInferRunner;

impl CoreMlInferRunner for LiveCoreMlInferRunner {
    fn run_coreml_infer(
        &self,
        model_path: &Path,
        input_path: &Path,
        compute_unit: ComputeUnit,
        warmup: u32,
    ) -> Result<String, String> {
        if !cfg!(target_os = "macos") {
            return Err(
                "Core ML inference requires macOS with Xcode/Swift and the Core ML framework; this host is not macOS"
                    .to_string(),
            );
        }
        if !model_path.exists() {
            return Err(format!("model path not found: {}", model_path.display()));
        }
        if !input_path.exists() {
            return Err(format!("input file not found: {}", input_path.display()));
        }
        let ext = model_path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_lowercase();
        let workdir = temp_workdir();
        fs::create_dir_all(&workdir)
            .map_err(|e| format!("failed to create temp dir {}: {e}", workdir.display()))?;
        let compiled = match ext.as_str() {
            "mlmodelc" => Ok(model_path.to_path_buf()),
            "mlmodel" | "mlpackage" => compile_model(model_path, &workdir),
            other => Err(format!(
                "unsupported model extension {other:?}; expected .mlmodel, .mlpackage or .mlmodelc"
            )),
        };
        let compiled = match compiled {
            Ok(p) => p,
            Err(e) => {
                let _ = fs::remove_dir_all(&workdir);
                return Err(e);
            }
        };
        let script_path = workdir.join("npulab_coreml_infer.swift");
        if let Err(e) = fs::write(&script_path, SWIFT_INFER_HARNESS) {
            let _ = fs::remove_dir_all(&workdir);
            return Err(format!("failed to write Swift infer harness: {e}"));
        }
        let output = Command::new("swift")
            .arg(&script_path)
            .arg(&compiled)
            .arg(input_path)
            .arg(compute_unit.label())
            .arg(warmup.to_string())
            .output();
        let _ = fs::remove_dir_all(&workdir);
        let output =
            output.map_err(|e| format!("failed to run Swift Core ML infer harness: {e}"))?;
        if !output.status.success() {
            return Err(format!(
                "Core ML inference failed: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            ));
        }
        Ok(String::from_utf8_lossy(&output.stdout).to_string())
    }
}

/// Run real Core ML inference on a user input and parse the outputs.
pub fn infer_coreml(
    model_path: &Path,
    input_path: &Path,
    compute_unit: ComputeUnit,
    warmup: u32,
    runner: &dyn CoreMlInferRunner,
) -> Result<CoreMlInferResult, String> {
    let stdout = runner.run_coreml_infer(model_path, input_path, compute_unit, warmup)?;
    parse_coreml_infer_json(&stdout)
}
