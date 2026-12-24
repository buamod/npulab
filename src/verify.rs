use std::fs::{self, File};
use std::io::Read;
use std::path::Path;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use ring::digest::{Context, SHA256};
use serde::{Deserialize, Serialize};

use crate::npu::ComputeUnit;
use crate::runtime::coreml::LiveCoreMlRunner;

#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum PlannedPlacement {
    Available { operations: Vec<PlannedOperation> },
    Unavailable { reason: String },
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
pub struct PlannedOperation {
    pub path: String,
    pub operation: String,
    pub preferred_device: Option<String>,
    pub supported_devices: Vec<String>,
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
pub struct Timing {
    pub compute_unit: ComputeUnit,
    pub samples_ms: Vec<f64>,
    pub planned_placement: PlannedPlacement,
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
pub struct VerificationReport {
    pub schema_version: u32,
    pub npulab_version: String,
    pub npulab_commit: Option<String>,
    pub recorded_at_unix: u64,
    pub chip: String,
    pub machine_id: String,
    pub macos_version: String,
    pub artifact: String,
    pub artifact_sha256: String,
    pub download_source: Option<DownloadSource>,
    pub input_type: String,
    pub warmups: u32,
    pub timing: Timing,
    pub observed_placement: ObservedPlacement,
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
pub struct DownloadSource {
    pub repo: String,
    pub revision: String,
    pub artifact: std::path::PathBuf,
}

fn download_source(path: &Path) -> Option<DownloadSource> {
    let path = path.canonicalize().ok()?;
    path.ancestors().skip(1).find_map(|parent| {
        let file = File::open(parent.join(".npulab-source.json")).ok()?;
        let source: DownloadSource = serde_json::from_reader(file).ok()?;
        (path.strip_prefix(parent).ok()? == source.artifact).then_some(source)
    })
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum ObservedPlacement {
    NotObserved { reason: String },
}

pub fn parse_timing(raw: &str, unit: ComputeUnit, iterations: u32) -> Result<Timing, String> {
    #[derive(Deserialize)]
    struct Output {
        results: Vec<Timing>,
    }
    let mut output: Output =
        serde_json::from_str(raw).map_err(|e| format!("invalid verify output: {e}"))?;
    if output.results.len() != 1 {
        return Err("expected exactly one compute policy in verify output".into());
    }
    let timing = output.results.remove(0);
    if timing.compute_unit != unit
        || timing.samples_ms.len() != iterations as usize
        || !valid_samples(&timing.samples_ms)
    {
        return Err("verify output does not match the requested policy and sample count".into());
    }
    Ok(timing)
}

fn valid_samples(samples: &[f64]) -> bool {
    !samples.is_empty() && samples.iter().all(|s| s.is_finite() && *s > 0.0)
}

pub fn median_ms(samples: &[f64]) -> Option<f64> {
    if !valid_samples(samples) {
        return None;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let middle = sorted.len() / 2;
    Some(if sorted.len().is_multiple_of(2) {
        sorted[middle - 1] / 2.0 + sorted[middle] / 2.0
    } else {
        sorted[middle]
    })
}

pub fn verify_model(
    path: &Path,
    unit: ComputeUnit,
    iterations: u32,
    warmups: u32,
    machine_id: String,
) -> Result<VerificationReport, String> {
    if !cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        return Err("Skipped: live verification requires Apple Silicon and Core ML".into());
    }
    let macos_version = command_text("sw_vers", &["-productVersion"])?;
    let chip = command_text("sysctl", &["-n", "machdep.cpu.brand_string"])?;
    let artifact_sha256 = artifact_digest(path)?;
    let raw = LiveCoreMlRunner.run_harness(path, &[unit], iterations, warmups, true)?;
    let timing = parse_timing(&raw, unit, iterations)?;
    if artifact_digest(path)? != artifact_sha256 {
        return Err("model artifact changed during verification".into());
    }
    Ok(VerificationReport {
        schema_version: 1,
        npulab_version: crate::VERSION.into(),
        npulab_commit: option_env!("NPULAB_BUILD_COMMIT").map(str::to_owned),
        recorded_at_unix: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|e| e.to_string())?
            .as_secs(),
        chip,
        machine_id,
        macos_version,
        artifact: path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned(),
        artifact_sha256,
        download_source: download_source(path),
        input_type: "synthetic_zero".into(),
        warmups,
        timing,
        observed_placement: ObservedPlacement::NotObserved {
            reason:
                "No runtime device trace was collected; MLComputePlan describes planned placement."
                    .into(),
        },
    })
}

fn command_text(program: &str, args: &[&str]) -> Result<String, String> {
    let output = Command::new(program)
        .args(args)
        .output()
        .map_err(|e| format!("{program}: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "{program} failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).trim().into())
}

// Content identity works for local files and downloaded bundles without relying on a mutable URL.
fn artifact_digest(path: &Path) -> Result<String, String> {
    fn visit(path: &Path, root: &Path, hash: &mut Context) -> std::io::Result<()> {
        let info = fs::symlink_metadata(path)?;
        let relative = path
            .strip_prefix(root)
            .unwrap_or(path)
            .as_os_str()
            .as_encoded_bytes();
        if info.is_dir() {
            hash.update(b"d");
        } else if info.is_file() {
            hash.update(b"f");
        } else {
            return Err(std::io::Error::other(
                "artifact entries must be regular files or directories",
            ));
        }
        hash.update(&(relative.len() as u64).to_le_bytes());
        hash.update(relative);
        if info.is_dir() {
            let mut entries = fs::read_dir(path)?
                .map(|entry| entry.map(|e| e.path()))
                .collect::<Result<Vec<_>, _>>()?;
            entries.sort();
            for entry in entries {
                visit(&entry, root, hash)?;
            }
        } else {
            hash.update(&info.len().to_le_bytes());
            let mut file = File::open(path)?;
            let mut buffer = [0; 64 * 1024];
            loop {
                let n = file.read(&mut buffer)?;
                if n == 0 {
                    break;
                }
                hash.update(&buffer[..n]);
            }
        }
        Ok(())
    }
    let mut hash = Context::new(&SHA256);
    visit(path, path, &mut hash)
        .map_err(|e| format!("cannot identify artifact {}: {e}", path.display()))?;
    Ok(hash
        .finish()
        .as_ref()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

pub fn read_report(path: &Path) -> Result<VerificationReport, String> {
    let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let report: VerificationReport =
        serde_json::from_reader(file).map_err(|e| format!("{}: {e}", path.display()))?;
    if report.schema_version != 1 || !valid_samples(&report.timing.samples_ms) {
        return Err(format!(
            "{}: unsupported report schema or invalid samples",
            path.display()
        ));
    }
    Ok(report)
}

pub fn save_report(path: &Path, report: &VerificationReport) -> Result<(), String> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut file = tempfile::NamedTempFile::new_in(parent)
        .map_err(|e| format!("{}: {e}", parent.display()))?;
    serde_json::to_writer_pretty(file.as_file_mut(), report)
        .map_err(|e| format!("cannot serialize report: {e}"))?;
    file.persist_noclobber(path)
        .map_err(|e| format!("cannot save report {}: {e}", path.display()))?;
    Ok(())
}

pub fn compare(
    left: &VerificationReport,
    right: &VerificationReport,
) -> Result<(f64, f64), String> {
    if (
        &left.machine_id,
        &left.chip,
        &left.macos_version,
        &left.artifact_sha256,
        &left.input_type,
        left.warmups,
        left.timing.compute_unit,
        left.timing.samples_ms.len(),
    ) != (
        &right.machine_id,
        &right.chip,
        &right.macos_version,
        &right.artifact_sha256,
        &right.input_type,
        right.warmups,
        right.timing.compute_unit,
        right.timing.samples_ms.len(),
    ) {
        return Err("reports must match machine, macOS, artifact content, input, warmups, policy and sample count".into());
    }
    Ok((
        median_ms(&left.timing.samples_ms).ok_or("invalid baseline samples")?,
        median_ms(&right.timing.samples_ms).ok_or("invalid candidate samples")?,
    ))
}
