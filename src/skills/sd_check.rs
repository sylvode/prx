//! Sylvode SD Change Center preflight verification (`sd.prx-skill-check/1`).
//!
//! Consumes the authoritative SD Change Center store (`sd.change-center/1`),
//! optionally probes the live `sd` CLI (`sd --data-dir <dir> changes list --json`),
//! recomputes deterministic bundle digests using the exact SD algorithm, records
//! every catalog display, deliverable body/resource read, and tool invocation
//! check as a versioned `sd.prx-skill-check/1` envelope, and fails closed on any
//! unapproved, stale, revoked, expired, tampered, or unavailable authority state.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::fs::{File, OpenOptions};
use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::LazyLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context as _, Result, bail};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::config::SkillsSdCheckConfig;

/// Schema identifier of SD's authoritative Change Center store.
pub const CHANGE_CENTER_SCHEMA: &str = "sd.change-center/1";
/// Schema identifier of every PRX consumption verification envelope.
pub const PRX_SKILL_CHECK_SCHEMA: &str = "sd.prx-skill-check/1";
const CHANGE_CENTER_FILENAME: &str = "change-center.json";

/// PRX skill consumption phase matching `sd::change_center::PrxConsumePhase`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrxConsumePhase {
    Catalog,
    Read,
    Execute,
}

/// PRX execution transport matching `sd::change_center::PrxExecutionKind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrxExecutionKind {
    CatalogList,
    ReadBody,
    ReadResource,
    ManagedScript,
    ManagedShell,
    ManagedHttp,
    DirectScript,
    DirectShell,
    DirectHttp,
}

/// Decision returned by SD Change Center matching `sd::change_center::PrxConsumeVerdict`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrxConsumeVerdict {
    Eligible,
    StaleReview,
    Revoked,
    Expired,
    NotApproved,
    PausedAuthorityUnavailable,
    UnverifiedObserveOnly,
}

/// Versioned envelope recorded for every PRX catalog/read/execute check
/// (`sd.prx-skill-check/1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrxConsumptionEnvelope {
    pub schema: String,
    pub task_id: String,
    pub request_id: String,
    pub phase: PrxConsumePhase,
    pub execution_kind: PrxExecutionKind,
    pub scope_id: String,
    pub object_id: String,
    pub selected_revision: u64,
    pub selected_bundle_sha256: String,
    pub selected_declared_version: Option<String>,
    pub approval_id: Option<String>,
    pub approval_generation: Option<u64>,
    pub policy_generation: Option<u64>,
    pub verdict: PrxConsumeVerdict,
    pub allow_delivery: bool,
    pub reason: String,
    pub checked_at_unix: u64,
}

/// Authoritative approval entry inside `change-center.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SdChangeApproval {
    pub approval_id: String,
    pub approval_generation: u64,
    pub request_id: String,
    pub change_id: String,
    pub scope_id: String,
    pub object_id: String,
    pub bundle_sha256: String,
    pub declared_version: Option<String>,
    pub revision: u64,
    pub policy_generation: u64,
    pub approved_by: String,
    pub approved_at_unix: u64,
    pub expires_at_unix: Option<u64>,
    pub revoked_at_unix: Option<u64>,
    pub revoked_by: Option<String>,
    pub revoke_reason: Option<String>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, serde_json::Value>,
}

/// Per-channel delivery state inside `change-center.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SdChannelDelivery {
    pub change_id: String,
    pub channel: String,
    pub delivered: bool,
    pub attempts: u32,
    pub last_attempt_unix: u64,
    pub last_error: Option<String>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, serde_json::Value>,
}

/// On-disk representation of `sd.change-center/1` preserving all unknown fields
/// verbatim when appending `prx_consumptions`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SdChangeCenterStore {
    pub schema: String,
    pub next_observed_seq: u64,
    pub next_approval_generation: u64,
    #[serde(default)]
    pub changes: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    pub latest_observed: BTreeMap<String, String>,
    #[serde(default)]
    pub latest_approved: BTreeMap<String, String>,
    #[serde(default)]
    pub approvals: BTreeMap<String, SdChangeApproval>,
    #[serde(default)]
    pub approval_requests: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    pub deliveries: BTreeMap<String, SdChannelDelivery>,
    #[serde(default)]
    pub prx_consumptions: Vec<PrxConsumptionEnvelope>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, serde_json::Value>,
}

/// Context passed into `SkillExecuteTool::execute_resolved` for SD preflight
/// verification before dispatching any shell, script, or HTTP action.
#[derive(Debug, Clone)]
pub struct SdExecuteContext {
    pub skill_name: String,
    pub bundle_root: Option<PathBuf>,
    pub precomputed_bundle_sha256: Option<String>,
    pub declared_version: Option<String>,
    pub task_id: Option<String>,
    pub request_id: Option<String>,
    pub pinned_approval_id: Option<String>,
}

/// Enriched verification outcome combining the `sd.prx-skill-check/1` envelope
/// with observed Change Center metadata (`consumer_integrated`, delivery
/// cursors, writer attribution, coverage gaps).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SdCheckOutcome {
    pub envelope: PrxConsumptionEnvelope,
    pub consumer_integrated: Option<bool>,
    pub observed_state: Option<String>,
    pub writer_attribution: Option<String>,
    pub reminder_dismissed: Option<bool>,
    pub pending_delivery_channels: Vec<String>,
    pub coverage_gap: Option<serde_json::Value>,
}

/// Parameters for one PRX consumption verification.
#[derive(Debug, Clone)]
pub struct SdVerifyInput<'a> {
    pub workspace_dir: &'a Path,
    pub config: &'a SkillsSdCheckConfig,
    pub phase: PrxConsumePhase,
    pub execution_kind: PrxExecutionKind,
    pub object_id: &'a str,
    pub bundle_root: Option<&'a Path>,
    pub precomputed_bundle_sha256: Option<&'a str>,
    pub declared_version: Option<&'a str>,
    pub task_id: Option<&'a str>,
    pub request_id: Option<&'a str>,
    pub pinned_approval_id: Option<&'a str>,
    pub now_unix_override: Option<u64>,
}

/// Per-task approval pin captured when an in-flight task reads a verified skill
/// revision so subsequent steps stay bound to that revision while it remains valid.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TaskApprovalPin {
    pub approval_id: String,
    pub revision: u64,
    pub bundle_sha256: String,
    pub declared_version: Option<String>,
}

type TaskPinKey = (String, String, String);

static STORE_IO_LOCK: LazyLock<Mutex<()>> = LazyLock::new(|| Mutex::new(()));
static TASK_APPROVAL_PINS: LazyLock<Mutex<HashMap<TaskPinKey, TaskApprovalPin>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));
static REQUEST_COUNTER: AtomicU64 = AtomicU64::new(1);
static CLOCK_OVERRIDE_UNIX: AtomicU64 = AtomicU64::new(0);

/// Override the verification timestamp (seconds since UNIX epoch) for
/// deterministic expiry-boundary tests (`0` clears the override).
pub fn set_clock_override_unix(now_unix: Option<u64>) {
    CLOCK_OVERRIDE_UNIX.store(now_unix.unwrap_or(0), Ordering::SeqCst);
}

fn current_unix_secs(override_secs: Option<u64>) -> u64 {
    if let Some(ts) = override_secs {
        return ts;
    }
    let test_ts = CLOCK_OVERRIDE_UNIX.load(Ordering::SeqCst);
    if test_ts > 0 {
        return test_ts;
    }
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs())
}

fn next_request_id(phase: PrxConsumePhase) -> String {
    let seq = REQUEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    let prefix = match phase {
        PrxConsumePhase::Catalog => "prx-cat",
        PrxConsumePhase::Read => "prx-read",
        PrxConsumePhase::Execute => "prx-exec",
    };
    format!("{prefix}-{}-{seq}", std::process::id())
}

fn scope_object_key(scope_id: &str, object_id: &str) -> String {
    format!("{scope_id}::{object_id}")
}

/// Resolve the scope identifier used in SD Change Center lookups.
pub fn resolve_scope_id(workspace_dir: &Path, config: &SkillsSdCheckConfig) -> String {
    if let Some(explicit) = config
        .scope_id
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        return explicit.to_string();
    }
    let canonical = workspace_dir
        .canonicalize()
        .unwrap_or_else(|_| workspace_dir.to_path_buf());
    canonical.display().to_string()
}

/// Record a task-scoped approval pin after a verified read.
pub fn record_task_approval_pin(task_id: &str, scope_id: &str, object_id: &str, pin: TaskApprovalPin) {
    if task_id.trim().is_empty() {
        return;
    }
    TASK_APPROVAL_PINS
        .lock()
        .insert((task_id.to_string(), scope_id.to_string(), object_id.to_string()), pin);
}

/// Look up a task-scoped approval pin for `(task_id, scope_id, object_id)`.
pub fn lookup_task_approval_pin(task_id: &str, scope_id: &str, object_id: &str) -> Option<TaskApprovalPin> {
    if task_id.trim().is_empty() {
        return None;
    }
    TASK_APPROVAL_PINS
        .lock()
        .get(&(task_id.to_string(), scope_id.to_string(), object_id.to_string()))
        .cloned()
}

/// Release every task-scoped approval pin held by `task_id`.
pub fn release_task_approval_pins(task_id: &str) {
    if task_id.trim().is_empty() {
        return;
    }
    TASK_APPROVAL_PINS
        .lock()
        .retain(|(key_task, _, _), _| key_task != task_id);
}

fn hex_lower(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

fn normalize_relative_path(rel: &Path) -> String {
    rel.components()
        .map(|component| component.as_os_str().to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join("/")
}

fn hash_file_sha256(path: &Path) -> Result<(String, u64)> {
    let mut file = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut total = 0u64;
    loop {
        let read_len = file
            .read(&mut buf)
            .with_context(|| format!("failed to read {}", path.display()))?;
        if read_len == 0 {
            break;
        }
        if let Some(chunk) = buf.get(..read_len) {
            hasher.update(chunk);
            total = total.saturating_add(read_len as u64);
        }
    }
    Ok((hex_lower(&hasher.finalize()), total))
}

fn collect_bundle_files(root: &Path, current: &Path, files: &mut BTreeMap<String, (String, u64)>) -> Result<()> {
    let entries =
        std::fs::read_dir(current).with_context(|| format!("failed to read skill directory {}", current.display()))?;
    for entry in entries {
        let entry = entry.with_context(|| format!("failed to iterate skill directory {}", current.display()))?;
        let path = entry.path();
        let meta = std::fs::symlink_metadata(&path).with_context(|| format!("failed to inspect {}", path.display()))?;
        let file_type = meta.file_type();
        if file_type.is_symlink() {
            bail!("skill bundle contains symbolic link: {}", path.display());
        }
        if file_type.is_dir() {
            collect_bundle_files(root, &path, files)?;
        } else if file_type.is_file() {
            let rel = path
                .strip_prefix(root)
                .with_context(|| format!("failed to strip prefix from {}", path.display()))?;
            let rel_norm = normalize_relative_path(rel);
            let (sha256, size_bytes) = hash_file_sha256(&path)?;
            files.insert(rel_norm, (sha256, size_bytes));
        }
    }
    Ok(())
}

fn finish_bundle_digest(files: &BTreeMap<String, (String, u64)>) -> Result<String> {
    if files.is_empty() {
        bail!("skill bundle contains no regular files");
    }
    let mut hasher = Sha256::new();
    for (rel_path, (sha256, size_bytes)) in files {
        hasher.update(rel_path.as_bytes());
        hasher.update(b"\0");
        hasher.update(size_bytes.to_le_bytes());
        hasher.update(b"\0");
        hasher.update(sha256.as_bytes());
        hasher.update(b"\n");
    }
    Ok(hex_lower(&hasher.finalize()))
}

/// Compute the deterministic composite SHA-256 of a skill bundle directory,
/// matching `sd::skill_audit::SkillBundleSnapshot::capture_dir` bit-for-bit.
pub fn compute_skill_bundle_digest(dir: &Path) -> Result<String> {
    let meta =
        std::fs::symlink_metadata(dir).with_context(|| format!("failed to inspect skill root {}", dir.display()))?;
    if meta.file_type().is_symlink() {
        bail!("skill root is a symbolic link: {}", dir.display());
    }
    if !meta.file_type().is_dir() {
        bail!("skill root is not a directory: {}", dir.display());
    }
    let mut files = BTreeMap::new();
    collect_bundle_files(dir, dir, &mut files)?;
    finish_bundle_digest(&files)
}

/// Compute the identical composite SHA-256 directly from an in-memory file map
/// (used for managed HTTP skill executions with no staged run directory).
pub fn compute_skill_bundle_digest_from_files<'a, I>(entries: I) -> Result<String>
where
    I: IntoIterator<Item = (&'a str, &'a [u8])>,
{
    let mut files = BTreeMap::new();
    for (rel_path, bytes) in entries {
        let norm = normalize_relative_path(Path::new(rel_path));
        let digest = hex_lower(&Sha256::digest(bytes));
        files.insert(norm, (digest, bytes.len() as u64));
    }
    finish_bundle_digest(&files)
}

/// Extract the declared version from `SKILL.toml` (`[skill].version`) or
/// `SKILL.md` frontmatter (`version: ...`), if explicitly declared.
pub fn extract_declared_version_from_bytes(toml_bytes: Option<&[u8]>, md_bytes: Option<&[u8]>) -> Option<String> {
    if let Some(raw_bytes) = toml_bytes
        && let Ok(raw) = std::str::from_utf8(raw_bytes)
        && let Ok(parsed) = toml::from_str::<toml::Value>(raw)
        && let Some(ver) = parsed
            .get("skill")
            .and_then(|skill| skill.get("version"))
            .and_then(toml::Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
    {
        return Some(ver.to_string());
    }
    if let Some(raw_bytes) = md_bytes
        && let Ok(raw) = std::str::from_utf8(raw_bytes)
        && let Some(rest) = raw.strip_prefix("---\n")
        && let Some(end) = rest.find("\n---")
        && let Some(frontmatter) = rest.get(..end)
    {
        for line in frontmatter.lines() {
            if let Some(value) = line.strip_prefix("version:") {
                let trimmed = value.trim().trim_matches('"').trim_matches('\'').trim();
                if !trimmed.is_empty() {
                    return Some(trimmed.to_string());
                }
            }
        }
    }
    None
}

/// Extract the declared version from `SKILL.toml` (`[skill].version`) or
/// `SKILL.md` frontmatter (`version: ...`), if explicitly declared.
pub fn extract_declared_version_from_dir(skill_root: &Path) -> Option<String> {
    let toml_bytes = std::fs::read(skill_root.join("SKILL.toml")).ok();
    let md_bytes = std::fs::read(skill_root.join("SKILL.md")).ok();
    extract_declared_version_from_bytes(toml_bytes.as_deref(), md_bytes.as_deref())
}

/// Probe live SD authority via `sd --data-dir <dir> changes list --json`.
/// Fails closed on any spawn failure, non-zero exit code, or non-JSON output.
fn probe_sd_cli_changes(sd_binary: &str, data_dir: &Path) -> Result<Vec<serde_json::Value>> {
    let mut cmd = Command::new(sd_binary);
    cmd.env_clear();
    for key in ["PATH", "TMPDIR", "LANG", "LC_ALL"] {
        if let Some(val) = std::env::var_os(key) {
            cmd.env(key, val);
        }
    }
    let output = cmd
        .arg("--data-dir")
        .arg(data_dir)
        .args(["changes", "list", "--json"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .with_context(|| format!("failed to invoke sd binary '{sd_binary}'"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        bail!(
            "sd changes list exited with status {:?}: {}",
            output.status.code(),
            if stderr.is_empty() { "no stderr" } else { &stderr }
        );
    }
    let parsed: Vec<serde_json::Value> = serde_json::from_slice(&output.stdout)
        .with_context(|| format!("sd binary '{sd_binary}' returned invalid JSON for changes list"))?;
    Ok(parsed)
}

fn load_change_center_store(store_path: &Path) -> Result<SdChangeCenterStore> {
    let bytes = std::fs::read(store_path)
        .with_context(|| format!("failed to read change center store {}", store_path.display()))?;
    let store: SdChangeCenterStore = serde_json::from_slice(&bytes)
        .with_context(|| format!("failed to parse change center store {}", store_path.display()))?;
    if store.schema != CHANGE_CENTER_SCHEMA {
        bail!(
            "unsupported change center schema '{}'; expected '{CHANGE_CENTER_SCHEMA}'",
            store.schema
        );
    }
    Ok(store)
}

fn save_change_center_store_atomic(store: &SdChangeCenterStore, store_path: &Path) -> Result<()> {
    if let Some(parent) = store_path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create change center dir {}", parent.display()))?;
    }
    let payload = serde_json::to_vec_pretty(store).context("failed to serialize change center store")?;
    let file_name = store_path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or(CHANGE_CENTER_FILENAME);
    let seq = REQUEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_path = store_path.with_file_name(format!(".{file_name}.prx-tmp-{}-{seq}", std::process::id()));
    {
        let mut file =
            File::create(&tmp_path).with_context(|| format!("failed to create temp file {}", tmp_path.display()))?;
        file.write_all(&payload)?;
        file.sync_all()?;
    }
    std::fs::rename(&tmp_path, store_path)
        .with_context(|| format!("failed to atomically replace {}", store_path.display()))?;
    Ok(())
}

fn append_receipt_jsonl(path: &Path, envelope: &PrxConsumptionEnvelope) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create receipt log dir {}", parent.display()))?;
    }
    let mut line = serde_json::to_string(envelope).context("failed to serialize sd.prx-skill-check/1 envelope")?;
    line.push('\n');
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .with_context(|| format!("failed to open receipt log {}", path.display()))?;
    file.write_all(line.as_bytes())?;
    file.sync_all()?;
    Ok(())
}

struct ObservedMetadata<'a> {
    record: Option<&'a serde_json::Value>,
    consumer_integrated: Option<bool>,
    observed_state: Option<String>,
    writer_attribution: Option<String>,
    reminder_dismissed: Option<bool>,
    pending_delivery_channels: Vec<String>,
    coverage_gap: Option<serde_json::Value>,
}

fn extract_observed_metadata<'a>(
    store: &'a SdChangeCenterStore,
    scope_id: &str,
    object_id: &str,
) -> ObservedMetadata<'a> {
    let key = scope_object_key(scope_id, object_id);
    let Some(change_id) = store.latest_observed.get(&key) else {
        return ObservedMetadata {
            record: None,
            consumer_integrated: None,
            observed_state: None,
            writer_attribution: None,
            reminder_dismissed: None,
            pending_delivery_channels: Vec::new(),
            coverage_gap: None,
        };
    };
    let Some(record) = store.changes.get(change_id) else {
        return ObservedMetadata {
            record: None,
            consumer_integrated: None,
            observed_state: None,
            writer_attribution: None,
            reminder_dismissed: None,
            pending_delivery_channels: Vec::new(),
            coverage_gap: None,
        };
    };
    let consumer_integrated = record.get("consumer_integrated").and_then(serde_json::Value::as_bool);
    let observed_state = record
        .get("state")
        .and_then(serde_json::Value::as_str)
        .map(str::to_string);
    let writer_attribution = record
        .get("writer")
        .and_then(|writer| writer.get("process_name"))
        .and_then(serde_json::Value::as_str)
        .map(str::to_string)
        .or_else(|| Some("unknown".to_string()));
    let reminder_dismissed = record.get("reminder_dismissed").and_then(serde_json::Value::as_bool);
    let coverage_gap = record.get("coverage_gap").filter(|val| !val.is_null()).cloned();
    let mut pending_delivery_channels: Vec<String> = store
        .deliveries
        .values()
        .filter(|delivery| delivery.change_id == *change_id && !delivery.delivered)
        .map(|delivery| delivery.channel.clone())
        .collect();
    pending_delivery_channels.sort();
    ObservedMetadata {
        record: Some(record),
        consumer_integrated,
        observed_state,
        writer_attribution,
        reminder_dismissed,
        pending_delivery_channels,
        coverage_gap,
    }
}

struct UnavailableContext<'a> {
    scope_id: String,
    task_id: String,
    request_id: String,
    selected_bundle_sha256: String,
    selected_declared_version: Option<String>,
    pinned_approval_id: Option<String>,
    now_unix: u64,
    cause: &'a str,
}

fn authority_unavailable_outcome(input: &SdVerifyInput<'_>, ctx: UnavailableContext<'_>) -> SdCheckOutcome {
    let (verdict, allow_delivery, reason) = if input.config.strict_mode {
        (
            PrxConsumeVerdict::PausedAuthorityUnavailable,
            false,
            format!(
                "strict mode: approval authority unavailable ({}); execution paused",
                ctx.cause
            ),
        )
    } else {
        (
            PrxConsumeVerdict::UnverifiedObserveOnly,
            true,
            format!(
                "observe mode: approval authority unavailable ({}); marked unverified",
                ctx.cause
            ),
        )
    };
    let envelope = PrxConsumptionEnvelope {
        schema: PRX_SKILL_CHECK_SCHEMA.to_string(),
        task_id: ctx.task_id,
        request_id: ctx.request_id,
        phase: input.phase,
        execution_kind: input.execution_kind,
        scope_id: ctx.scope_id,
        object_id: input.object_id.to_string(),
        selected_revision: 0,
        selected_bundle_sha256: ctx.selected_bundle_sha256,
        selected_declared_version: ctx.selected_declared_version,
        approval_id: ctx.pinned_approval_id,
        approval_generation: None,
        policy_generation: None,
        verdict,
        allow_delivery,
        reason,
        checked_at_unix: ctx.now_unix,
    };
    if let Some(receipt_path) = input
        .config
        .receipt_log_path
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        && let Err(error) = append_receipt_jsonl(Path::new(receipt_path), &envelope)
    {
        tracing::warn!(%error, "failed to append sd.prx-skill-check/1 offline receipt");
    }
    SdCheckOutcome {
        envelope,
        consumer_integrated: None,
        observed_state: None,
        writer_attribution: None,
        reminder_dismissed: None,
        pending_delivery_channels: Vec::new(),
        coverage_gap: None,
    }
}

/// Execute one authoritative `sd.prx-skill-check/1` preflight verification and
/// persist the resulting consumption envelope into SD's Change Center store
/// (when online) and optional JSONL receipt log.
pub fn verify_and_record(input: &SdVerifyInput<'_>) -> Result<SdCheckOutcome> {
    let now_unix = current_unix_secs(input.now_unix_override);
    let scope_id = resolve_scope_id(input.workspace_dir, input.config);
    let task_id = input
        .task_id
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map_or_else(|| format!("prx-task-{}", std::process::id()), str::to_string);
    let request_id = input
        .request_id
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map_or_else(|| next_request_id(input.phase), str::to_string);

    let active_pin = input
        .pinned_approval_id
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(|id| {
            (
                id.to_string(),
                lookup_task_approval_pin(&task_id, &scope_id, input.object_id),
            )
        })
        .or_else(|| {
            lookup_task_approval_pin(&task_id, &scope_id, input.object_id)
                .map(|pin| (pin.approval_id.clone(), Some(pin)))
        });
    let pinned_approval_id = active_pin.as_ref().map(|(id, _)| id.clone());
    let task_pin_record = active_pin.and_then(|(_, pin)| pin);

    // Recompute live bundle SHA-256 directly from disk (or verified managed files)
    // before any delivery or execution so post-approval tampering is always caught.
    let selected_bundle_sha256 = if let Some(root) = input.bundle_root {
        compute_skill_bundle_digest(root).with_context(|| {
            format!(
                "sd.prx-skill-check/1 failed to hash skill bundle '{}' at {}",
                input.object_id,
                root.display()
            )
        })?
    } else if let Some(precomputed) = input
        .precomputed_bundle_sha256
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        precomputed.to_string()
    } else {
        bail!(
            "sd.prx-skill-check/1 requires a skill bundle root or verified digest for '{}'",
            input.object_id
        );
    };

    let manifest_declared_version = input
        .declared_version
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
        .or_else(|| input.bundle_root.and_then(extract_declared_version_from_dir));

    let Some(data_dir_str) = input
        .config
        .data_dir
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
    else {
        return Ok(authority_unavailable_outcome(
            input,
            UnavailableContext {
                scope_id,
                task_id,
                request_id,
                selected_bundle_sha256,
                selected_declared_version: manifest_declared_version,
                pinned_approval_id,
                now_unix,
                cause: "skills.sd_check.data_dir is not configured",
            },
        ));
    };
    let data_dir = Path::new(data_dir_str);
    if !data_dir.is_dir() {
        let cause = format!("data_dir does not exist: {}", data_dir.display());
        return Ok(authority_unavailable_outcome(
            input,
            UnavailableContext {
                scope_id,
                task_id,
                request_id,
                selected_bundle_sha256,
                selected_declared_version: manifest_declared_version,
                pinned_approval_id,
                now_unix,
                cause: &cause,
            },
        ));
    }

    let _io_guard = STORE_IO_LOCK.lock();

    // When an `sd` binary is configured, probe live CLI authority before trusting
    // the local Change Center file. Any spawn error, non-zero exit, or malformed
    // output marks the authority unavailable (fail-closed in strict mode).
    let cli_changes = if let Some(sd_binary) = input
        .config
        .sd_binary
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        match probe_sd_cli_changes(sd_binary, data_dir) {
            Ok(items) => Some(items),
            Err(error) => {
                let cause = error.to_string();
                return Ok(authority_unavailable_outcome(
                    input,
                    UnavailableContext {
                        scope_id,
                        task_id,
                        request_id,
                        selected_bundle_sha256,
                        selected_declared_version: manifest_declared_version,
                        pinned_approval_id,
                        now_unix,
                        cause: &cause,
                    },
                ));
            }
        }
    } else {
        None
    };

    let store_path = data_dir.join(CHANGE_CENTER_FILENAME);
    let (mut store, store_existed) = if store_path.is_file() {
        match load_change_center_store(&store_path) {
            Ok(loaded) => (loaded, true),
            Err(error) => {
                let cause = error.to_string();
                return Ok(authority_unavailable_outcome(
                    input,
                    UnavailableContext {
                        scope_id,
                        task_id,
                        request_id,
                        selected_bundle_sha256,
                        selected_declared_version: manifest_declared_version,
                        pinned_approval_id,
                        now_unix,
                        cause: &cause,
                    },
                ));
            }
        }
    } else if cli_changes.as_ref().is_some_and(Vec::is_empty) {
        // Fresh online SD data_dir with zero recorded changes yet -> online, NotApproved.
        (
            SdChangeCenterStore {
                schema: CHANGE_CENTER_SCHEMA.to_string(),
                next_observed_seq: 0,
                next_approval_generation: 0,
                changes: BTreeMap::new(),
                latest_observed: BTreeMap::new(),
                latest_approved: BTreeMap::new(),
                approvals: BTreeMap::new(),
                approval_requests: BTreeMap::new(),
                deliveries: BTreeMap::new(),
                prx_consumptions: Vec::new(),
                extra: BTreeMap::new(),
            },
            false,
        )
    } else {
        let cause = format!("change center store missing: {}", store_path.display());
        return Ok(authority_unavailable_outcome(
            input,
            UnavailableContext {
                scope_id,
                task_id,
                request_id,
                selected_bundle_sha256,
                selected_declared_version: manifest_declared_version,
                pinned_approval_id,
                now_unix,
                cause: &cause,
            },
        ));
    };

    // Cross-check live `sd changes list --json` count against store when CLI was probed.
    if let Some(ref cli_items) = cli_changes
        && cli_items.len() != store.changes.len()
    {
        let cause = format!(
            "sd CLI change count ({}) disagrees with change-center.json ({})",
            cli_items.len(),
            store.changes.len()
        );
        return Ok(authority_unavailable_outcome(
            input,
            UnavailableContext {
                scope_id,
                task_id,
                request_id,
                selected_bundle_sha256,
                selected_declared_version: manifest_declared_version,
                pinned_approval_id,
                now_unix,
                cause: &cause,
            },
        ));
    }

    let ObservedMetadata {
        record: latest_observed_record,
        consumer_integrated,
        observed_state,
        writer_attribution,
        reminder_dismissed,
        pending_delivery_channels,
        coverage_gap,
    } = extract_observed_metadata(&store, &scope_id, input.object_id);

    let key = scope_object_key(&scope_id, input.object_id);
    // Resolve pinned approval first (UX02-04 / K5-03 / K5-04), otherwise latest
    // approved record strictly within the SAME `(scope_id, object_id)` (UX02-08).
    let candidate = if let Some(ref pinned_id) = pinned_approval_id {
        store
            .approvals
            .get(pinned_id)
            .filter(|apr| apr.scope_id == scope_id && apr.object_id == input.object_id)
            .cloned()
    } else {
        store
            .latest_approved
            .get(&key)
            .and_then(|aid| store.approvals.get(aid))
            .cloned()
    };

    let observed_revision = latest_observed_record
        .and_then(|rec| rec.get("revision"))
        .and_then(serde_json::Value::as_u64);
    let observed_declared_version = latest_observed_record
        .and_then(|rec| rec.get("declared_version"))
        .and_then(serde_json::Value::as_str)
        .map(str::to_string);
    let observed_version_only = latest_observed_record
        .and_then(|rec| rec.get("version_only_change"))
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);

    // For pinned in-flight tasks, evaluate against the pinned revision; for
    // unpinned calls, evaluate against the latest observed revision (so newly
    // observed revision B or an external version-only bump K5-01 triggers
    // stale_review instead of silently reusing approval A).
    let selected_revision = if pinned_approval_id.is_some() {
        task_pin_record
            .as_ref()
            .map(|pin| pin.revision)
            .or_else(|| candidate.as_ref().map(|apr| apr.revision))
            .or(observed_revision)
            .unwrap_or(0)
    } else {
        observed_revision
            .or_else(|| candidate.as_ref().map(|apr| apr.revision))
            .unwrap_or(0)
    };

    let selected_declared_version = if pinned_approval_id.is_some() {
        manifest_declared_version.or_else(|| task_pin_record.as_ref().and_then(|pin| pin.declared_version.clone()))
    } else if observed_version_only && observed_declared_version.is_some() {
        // K5-01 / UX02-01: external declared version bumped with identical bundle bytes.
        observed_declared_version
    } else {
        manifest_declared_version.or(observed_declared_version)
    };

    let (verdict, allow_delivery, reason, approval_id, approval_generation, policy_generation) = match candidate {
        None => (
            PrxConsumeVerdict::NotApproved,
            false,
            "no approval exists in this scope for the selected skill".to_string(),
            None,
            None,
            None,
        ),
        Some(apr) => {
            if apr.bundle_sha256 != selected_bundle_sha256
                || apr.declared_version != selected_declared_version
                || apr.revision != selected_revision
            {
                (
                    PrxConsumeVerdict::StaleReview,
                    false,
                    "selected revision, digest, or declared version differs from approved snapshot".to_string(),
                    Some(apr.approval_id),
                    Some(apr.approval_generation),
                    Some(apr.policy_generation),
                )
            } else if apr.revoked_at_unix.is_some() {
                (
                    PrxConsumeVerdict::Revoked,
                    false,
                    "pinned approval has been revoked; subsequent consumption denied".to_string(),
                    Some(apr.approval_id),
                    Some(apr.approval_generation),
                    Some(apr.policy_generation),
                )
            } else if apr.expires_at_unix.is_some_and(|exp| now_unix >= exp) {
                // UX02-10 / K5-02: exact equality `now >= expires_at` is expired.
                (
                    PrxConsumeVerdict::Expired,
                    false,
                    "approval has expired at or before verification timestamp".to_string(),
                    Some(apr.approval_id),
                    Some(apr.approval_generation),
                    Some(apr.policy_generation),
                )
            } else {
                (
                    PrxConsumeVerdict::Eligible,
                    true,
                    "selected skill matches active non-expired approval".to_string(),
                    Some(apr.approval_id),
                    Some(apr.approval_generation),
                    Some(apr.policy_generation),
                )
            }
        }
    };

    let envelope = PrxConsumptionEnvelope {
        schema: PRX_SKILL_CHECK_SCHEMA.to_string(),
        task_id: task_id.clone(),
        request_id,
        phase: input.phase,
        execution_kind: input.execution_kind,
        scope_id: scope_id.clone(),
        object_id: input.object_id.to_string(),
        selected_revision,
        selected_bundle_sha256: selected_bundle_sha256.clone(),
        selected_declared_version: selected_declared_version.clone(),
        approval_id: approval_id.clone(),
        approval_generation,
        policy_generation,
        verdict,
        allow_delivery,
        reason,
        checked_at_unix: now_unix,
    };

    store.prx_consumptions.push(envelope.clone());
    if store_existed {
        save_change_center_store_atomic(&store, &store_path)?;
    }
    if let Some(receipt_path) = input
        .config
        .receipt_log_path
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        append_receipt_jsonl(Path::new(receipt_path), &envelope)?;
    }

    // Pin in-flight task after a verified read so subsequent execute steps
    // remain bound to that approved revision (UX02-04 / K5-03 / K5-04).
    if input.phase == PrxConsumePhase::Read
        && allow_delivery
        && let Some(ref approved_id) = approval_id
        && input.task_id.is_some_and(|id| !id.trim().is_empty())
    {
        record_task_approval_pin(
            &task_id,
            &scope_id,
            input.object_id,
            TaskApprovalPin {
                approval_id: approved_id.clone(),
                revision: selected_revision,
                bundle_sha256: selected_bundle_sha256,
                declared_version: selected_declared_version,
            },
        );
    }

    Ok(SdCheckOutcome {
        envelope,
        consumer_integrated,
        observed_state,
        writer_attribution,
        reminder_dismissed,
        pending_delivery_channels,
        coverage_gap,
    })
}

/// Map a skill tool kind and run mode into the exact `sd.prx-skill-check/1`
/// execution kind.
pub fn execution_kind_for(tool_kind: &str, managed: bool) -> Result<PrxExecutionKind> {
    if tool_kind.eq_ignore_ascii_case("script") {
        Ok(if managed {
            PrxExecutionKind::ManagedScript
        } else {
            PrxExecutionKind::DirectScript
        })
    } else if tool_kind.eq_ignore_ascii_case("shell") {
        Ok(if managed {
            PrxExecutionKind::ManagedShell
        } else {
            PrxExecutionKind::DirectShell
        })
    } else if tool_kind.eq_ignore_ascii_case("http") {
        Ok(if managed {
            PrxExecutionKind::ManagedHttp
        } else {
            PrxExecutionKind::DirectHttp
        })
    } else {
        bail!("Unsupported skill tool kind '{tool_kind}'; supported: shell, script, http")
    }
}
