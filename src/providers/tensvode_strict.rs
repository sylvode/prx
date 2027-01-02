//! Strict Tensvode evaluation manifest verification, per-request correlation,
//! monotonic latency clocks, and append-only `prx.jsonl` receipt persistence.
//!
//! Enforces fail-closed identity binding for formal evaluation runs (`--require-tv-manifest`,
//! `--receipt-out`, `--evaluation-case`):
//! - Reads expected digests/model/endpoint/arm exclusively from an external approved manifest file
//!   (never back-filling expected values from the server under test).
//! - Verifies live `/health`, `/v1/models`, and optional `/v1/tensvode/profile/status` before every
//!   provider request (initial turn, tool backfill round-trip, follow-up turn, or retry).
//! - Rejects endpoint conflicts between explicit `api_url`, environment variables, and manifest,
//!   forbids silent provider/model/protocol fallbacks, rejects replayed response IDs, and validates
//!   1-to-1 tool-call / tool-result ID matching without fabricating synthetic IDs.
//! - Records monotonic microsecond clocks and full turn/request/tool provenance into `prx.jsonl`
//!   with durable `sync_data()` flushing.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use chrono::{SecondsFormat, Utc};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use super::aliases::{
    TENSVODE_BASE_URL_ENV, TENSVODE_BASE_URL_FALLBACK_ENV, is_tensvode_alias, normalize_tensvode_base_url,
    resolve_tensvode_base_url_strict, resolve_tensvode_base_url_with_env,
};
use super::redact_endpoint_userinfo;
use super::tensvode::{
    is_demo_or_tier0_identity, tensvode_chat_completions_url, tensvode_health_url, tensvode_models_url,
};
use super::traits::{ChatMessage, ToolCall};
use crate::research::BASELINE_CONTEXT_TOKENS;
use crate::self_system::evolution::tv_contracts::verify_no_duplicate_json_keys;
use crate::tools::ToolSpec;

/// Schema version written on every line of `prx.jsonl` (aligned with `CONTRACT-ALIGN.md §4.4`).
pub const PRX_EVAL_RECEIPT_SCHEMA_V1: &str = "tv.p3.prx-receipt/v1";

/// Request & response correlation headers shared with Tensvode (`CONTRACT-ALIGN.md §3.1`).
pub const HEADER_TV_REQUEST_ID: &str = "x-tv-request-id";
pub const HEADER_TV_RUN_ID: &str = "x-tv-run-id";
pub const HEADER_TV_SESSION_ID: &str = "x-tv-session-id";
pub const HEADER_TV_TURN_ID: &str = "x-tv-turn-id";
pub const HEADER_TV_ATTEMPT_ID: &str = "x-tv-attempt-id";
pub const HEADER_TV_EVAL_CASE: &str = "x-tv-evaluation-case";
pub const HEADER_TV_EXPECTED_MODEL_GEN: &str = "x-tv-expected-model-generation";
pub const HEADER_TV_EXPECTED_PROFILE_GEN: &str = "x-tv-expected-profile-generation";
pub const HEADER_PRX_SESSION_ID: &str = "x-prx-session-id";
pub const HEADER_PRX_TURN_ID: &str = "x-prx-turn-id";
pub const HEADER_PRX_ATTEMPT_ID: &str = "x-prx-attempt-id";
pub const HEADER_PRX_EVAL_CASE: &str = "x-prx-evaluation-case";
pub const HEADER_TV_EXPECTED_MODEL: &str = "x-tv-expected-model";
pub const HEADER_TV_BENCH_ARM: &str = "x-tv-bench-arm";
pub const HEADER_TV_MANIFEST_SHA256: &str = "x-tv-manifest-sha256";

/// Extract the `x-tv-request-id` correlation header from an HTTP header map, if present and non-empty.
#[must_use]
pub fn header_tv_request_id_from_headers(headers: &reqwest::header::HeaderMap) -> Option<String> {
    headers
        .get(HEADER_TV_REQUEST_ID)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
}

/// Identity headers emitted by Tensvode on `/v1/chat/completions`, `/v1/decisions`, and `/v1/models`
/// (`CONTRACT-ALIGN.md §3.1`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObservedTvHeaders {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_role: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub graph_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub template_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gate_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_generation: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile_generation: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device: Option<String>,
}

impl ObservedTvHeaders {
    #[must_use]
    pub fn from_header_map(headers: &reqwest::header::HeaderMap) -> Self {
        let get_str = |name: &str| -> Option<String> {
            headers
                .get(name)
                .and_then(|v| v.to_str().ok())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned)
        };
        let profile_generation = get_str("x-tv-profile-generation").and_then(|s| s.parse::<u64>().ok());
        Self {
            request_id: get_str(HEADER_TV_REQUEST_ID),
            model_id: get_str("x-tv-model-id"),
            model_role: get_str("x-tv-model-role"),
            file_sha256: get_str("x-tv-file-sha256"),
            graph_sha256: get_str("x-tv-graph-sha256"),
            plan_sha256: get_str("x-tv-plan-sha256"),
            tokenizer_sha256: get_str("x-tv-tokenizer-sha256"),
            template_sha256: get_str("x-tv-template-sha256"),
            gate_sha256: get_str("x-tv-gate-sha256"),
            model_generation: get_str("x-tv-model-generation"),
            profile_generation,
            device: get_str("x-tv-device"),
        }
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.request_id.is_none()
            && self.model_id.is_none()
            && self.model_role.is_none()
            && self.file_sha256.is_none()
            && self.graph_sha256.is_none()
            && self.plan_sha256.is_none()
            && self.tokenizer_sha256.is_none()
            && self.template_sha256.is_none()
            && self.gate_sha256.is_none()
            && self.model_generation.is_none()
            && self.profile_generation.is_none()
            && self.device.is_none()
    }
}

const DEFAULT_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(15);

const fn default_true() -> bool {
    true
}

fn deserialize_opt_string_or_u64<'de, D>(deserializer: D) -> std::result::Result<Option<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let raw = Option::<Value>::deserialize(deserializer)?;
    match raw {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            Ok((!trimmed.is_empty()).then(|| trimmed.to_owned()))
        }
        Some(Value::Number(n)) => Ok(Some(n.to_string())),
        Some(_) => Err(serde::de::Error::custom("expected string or unsigned integer")),
    }
}

/// External approved Tensvode evaluation manifest loaded from `--require-tv-manifest`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TvEvaluationManifest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_baseline_tokens: Option<u64>,
    #[serde(
        default,
        alias = "expected_endpoint",
        alias = "base_url",
        skip_serializing_if = "Option::is_none"
    )]
    pub endpoint: Option<String>,
    #[serde(default, alias = "expected_provider", skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
    #[serde(alias = "expected_model_id", alias = "model")]
    pub model_id: String,
    #[serde(
        default,
        alias = "payload_sha256",
        alias = "base_sha256",
        alias = "expected_base_sha256",
        skip_serializing_if = "Option::is_none"
    )]
    pub file_sha256: Option<String>,
    #[serde(
        default,
        alias = "compose_graph_sha256",
        alias = "expected_compose_graph_sha256",
        skip_serializing_if = "Option::is_none"
    )]
    pub graph_sha256: Option<String>,
    #[serde(
        default,
        alias = "profile_plan_sha256",
        alias = "expected_plan_sha256",
        skip_serializing_if = "Option::is_none"
    )]
    pub plan_sha256: Option<String>,
    #[serde(
        default,
        alias = "expected_param_map_sha256",
        skip_serializing_if = "Option::is_none"
    )]
    pub param_map_sha256: Option<String>,
    #[serde(
        default,
        alias = "expected_tokenizer_sha256",
        skip_serializing_if = "Option::is_none"
    )]
    pub tokenizer_sha256: Option<String>,
    #[serde(default, alias = "expected_template_sha256", skip_serializing_if = "Option::is_none")]
    pub template_sha256: Option<String>,
    #[serde(default, alias = "expected_jev_head_sha256", skip_serializing_if = "Option::is_none")]
    pub jev_head_sha256: Option<String>,
    #[serde(
        default,
        alias = "ouro_gate_sha256",
        alias = "expected_gate_sha256",
        skip_serializing_if = "Option::is_none"
    )]
    pub gate_sha256: Option<String>,
    #[serde(
        default,
        alias = "expected_calibration_sha256",
        skip_serializing_if = "Option::is_none"
    )]
    pub calibration_sha256: Option<String>,
    #[serde(default, alias = "expected_adapter_sha256", skip_serializing_if = "Option::is_none")]
    pub adapter_sha256: Option<String>,
    #[serde(
        default,
        alias = "expected_abliteration_patch_sha256",
        skip_serializing_if = "Option::is_none"
    )]
    pub abliteration_patch_sha256: Option<String>,
    #[serde(default, alias = "expected_quant_codec", skip_serializing_if = "Option::is_none")]
    pub quant_codec: Option<String>,
    #[serde(
        default,
        alias = "fusion_profile",
        alias = "expected_role",
        skip_serializing_if = "Option::is_none"
    )]
    pub role: Option<String>,
    #[serde(
        default,
        alias = "backend",
        alias = "expected_device",
        alias = "expected_backend",
        skip_serializing_if = "Option::is_none"
    )]
    pub device: Option<String>,
    #[serde(
        default,
        alias = "bench_arm",
        alias = "expected_arm",
        skip_serializing_if = "Option::is_none"
    )]
    pub arm: Option<String>,
    #[serde(
        default,
        alias = "expected_model_generation",
        deserialize_with = "deserialize_opt_string_or_u64",
        skip_serializing_if = "Option::is_none"
    )]
    pub model_generation: Option<String>,
    #[serde(
        default,
        alias = "expected_profile_generation",
        skip_serializing_if = "Option::is_none"
    )]
    pub profile_generation: Option<u64>,
    #[serde(default, alias = "tv_git_commit", skip_serializing_if = "Option::is_none")]
    pub tv_git: Option<String>,
    #[serde(default, alias = "prx_git_commit", skip_serializing_if = "Option::is_none")]
    pub prx_git: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tv_binary_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prx_binary_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allowed_devices: Vec<String>,
    #[serde(default = "default_true")]
    pub strict_tool_protocol: bool,
    #[serde(default = "default_true")]
    pub forbid_provider_fallback: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub forbid_auto_retry: Option<bool>,
    #[serde(default = "default_true")]
    pub require_real_model: bool,
    #[serde(default)]
    pub allow_retries: bool,
    #[serde(default = "default_true")]
    pub require_response_request_id: bool,
    /// SHA-256 of the raw external manifest file bytes (computed locally on load, never trusted from JSON).
    #[serde(skip)]
    pub manifest_sha256: String,
}

impl TvEvaluationManifest {
    /// Load and strictly validate an external approved Tensvode manifest JSON file.
    pub fn from_path(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("failed reading Tensvode evaluation manifest {}", path.display()))?;
        Self::from_json_str(&raw).with_context(|| format!("invalid Tensvode evaluation manifest {}", path.display()))
    }

    /// Parse and validate manifest JSON with duplicate-key rejection.
    pub fn from_json_str(raw: &str) -> Result<Self> {
        verify_no_duplicate_json_keys(raw).map_err(|err| anyhow::anyhow!("manifest JSON error: {err}"))?;
        let mut manifest: Self = serde_json::from_str(raw).context("failed decoding manifest JSON")?;
        manifest.manifest_sha256 = sha256_hex(raw.as_bytes());
        manifest.validate()?;
        Ok(manifest)
    }

    /// Validate manifest invariants fail-closed.
    pub fn validate(&self) -> Result<()> {
        if self.model_id.trim().is_empty() {
            bail!("manifest model_id must not be empty");
        }
        if !self.require_real_model {
            bail!("manifest require_real_model must be true for formal evaluation");
        }
        if let Some(ctx_tokens) = self.context_baseline_tokens
            && ctx_tokens < BASELINE_CONTEXT_TOKENS
        {
            bail!(
                "manifest context_baseline_tokens ({ctx_tokens}) is below required 1M baseline ({BASELINE_CONTEXT_TOKENS})"
            );
        }
        if let Some(provider) = self.provider.as_deref().map(str::trim).filter(|s| !s.is_empty())
            && !is_tensvode_alias(&provider.to_ascii_lowercase())
        {
            bail!("manifest provider '{provider}' is not a Tensvode provider");
        }
        if let Some(endpoint) = self.endpoint.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            let _ = resolve_tensvode_base_url_strict(None, None, None, Some(endpoint))?;
        }
        Ok(())
    }
}

/// CLI/runtime options enabling strict Tensvode evaluation and/or receipt output.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ChatEvaluationOptions {
    pub require_tv_manifest: Option<PathBuf>,
    pub receipt_out: Option<PathBuf>,
    pub evaluation_case: Option<String>,
}

impl ChatEvaluationOptions {
    #[must_use]
    pub const fn is_active(&self) -> bool {
        self.require_tv_manifest.is_some() || self.receipt_out.is_some() || self.evaluation_case.is_some()
    }
}

/// Snapshot of live model and profile identity observed from Tensvode HTTP endpoints.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObservedTvIdentity {
    pub model_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub graph_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub param_map_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub template_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jev_head_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gate_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapter_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub abliteration_patch_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quant_codec: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_generation: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile_generation: Option<u64>,
    #[serde(default)]
    pub is_demo_model: bool,
}

/// Monotonic microsecond clocks recorded for one provider attempt or turn.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MonotonicClockRecord {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub process_start_mono_us: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub submit_mono_us: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_send_mono_us: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_sse_byte_mono_us: Option<u64>,
    /// Null on tool-only rounds where no visible text was produced (never zero-filled).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_visible_text_mono_us: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_tool_delta_mono_us: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_args_complete_mono_us: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_exec_start_mono_us: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_exec_end_mono_us: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_final_answer_mono_us: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_end_mono_us: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub terminal_visible_mono_us: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub process_exit_mono_us: Option<u64>,
    /// Streaming TTFT from request send to first visible text character (ms); null for tool-only or non-streaming.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttft_ms: Option<f64>,
    /// Non-streaming full HTTP response elapsed time (ms); null for streaming calls.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub non_stream_response_ms: Option<f64>,
    /// End-to-end turn duration from submit to terminal visible completion (ms).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn_total_ms: Option<f64>,
}

/// Summary of one proposed or executed tool call recorded in `prx.jsonl` (`CONTRACT-ALIGN.md §4.4`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReceiptToolCallSummary {
    pub call_id: String,
    pub name: String,
    #[serde(alias = "canonical_args_sha256")]
    pub args_sha256: String,
    #[serde(default)]
    pub executed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub follow_up_request_id: Option<String>,
}

/// Summary of one executed tool result recorded in `prx.jsonl`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReceiptToolResultSummary {
    pub call_id: String,
    pub name: String,
    pub canonical_args_sha256: String,
    pub executed: bool,
    pub succeeded: bool,
    pub result_sha256: String,
    pub elapsed_us: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backfill_request_id: Option<String>,
}

/// One JSONL record written to `--receipt-out <path>` (`prx.jsonl`, schema `tv.p3.prx-receipt/v1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PrxEvalReceiptLine {
    pub schema: String,
    pub record_kind: String,
    pub recorded_at_utc: String,
    pub run_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attempt_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub server_request_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub case_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arm: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manifest_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<String>,
    pub provider: String,
    pub model_id: String,
    pub requested_model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub messages_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub messages_count: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools_schema_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_count: Option<usize>,
    // Top-level monotonic nanosecond clocks aligned with `CONTRACT-ALIGN.md §4.4`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t_submit_ns: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t_request_send_ns: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t_first_visible_text_ns: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t_first_tool_delta_ns: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t_tool_args_done_ns: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t_tool_exec_done_ns: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t_final_visible_ns: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t_ready_ns: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub process_start_ns: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub process_exit_ns: Option<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ReceiptToolCallSummary>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_results: Vec<ReceiptToolResultSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed_headers: Option<ObservedTvHeaders>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub answer_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_answer_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub visible_chars: Option<usize>,
    pub retry_count: u32,
    pub fallback_count: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed_identity: Option<ObservedTvIdentity>,
    pub clocks: MonotonicClockRecord,
    pub terminal_state: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_class: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_detail: Option<String>,
}

/// Active attempt timing & identity tracker created right before each physical HTTP send.
#[derive(Debug, Clone)]
pub struct ActiveAttemptContext {
    pub attempt_id: String,
    pub request_id: String,
    pub stream: bool,
    pub endpoint: String,
    pub requested_model: String,
    pub messages_sha256: String,
    pub messages_count: usize,
    pub tools_schema_sha256: Option<String>,
    pub tool_count: usize,
    pub request_send_mono_us: u64,
    pub observed_identity: Option<ObservedTvIdentity>,
}

#[derive(Debug, Default)]
struct SessionMutableState {
    session_id: Option<String>,
    turn_id: Option<String>,
    submit_mono_us: Option<u64>,
    first_final_answer_mono_us: Option<u64>,
    terminal_visible_mono_us: Option<u64>,
    last_request_id: Option<String>,
    pinned_model_generation: Option<String>,
    pinned_profile_generation: Option<u64>,
    seen_response_ids: HashSet<String>,
    pending_tool_results: Vec<ReceiptToolResultSummary>,
    retry_count: u32,
    fallback_count: u32,
    turn_had_tools: bool,
}

/// Process-scoped evaluation & receipt coordinator for strict Tensvode chat runs.
pub struct StrictTvEvalSession {
    run_id: String,
    provider: String,
    requested_model: String,
    resolved_endpoint: Option<String>,
    case_id: Option<String>,
    manifest: Option<TvEvaluationManifest>,
    receipt_out: Option<PathBuf>,
    clock_origin: Instant,
    attempt_seq: AtomicU64,
    state: Mutex<SessionMutableState>,
    write_lock: Mutex<()>,
}

impl StrictTvEvalSession {
    /// Construct a strict evaluation session from CLI options, config, and resolved route.
    pub fn build(
        options: &ChatEvaluationOptions,
        provider: &str,
        model: &str,
        config_api_url: Option<&str>,
        reliability: &crate::config::ReliabilityConfig,
    ) -> Result<Option<Arc<Self>>> {
        if !options.is_active() {
            return Ok(None);
        }
        let manifest = match options.require_tv_manifest.as_deref() {
            Some(path) => Some(TvEvaluationManifest::from_path(path)?),
            None => None,
        };
        let resolved_endpoint = if let Some(ref m) = manifest {
            let endpoint = validate_strict_tensvode_route(
                provider,
                model,
                config_api_url,
                std::env::var(TENSVODE_BASE_URL_ENV).ok().as_deref(),
                std::env::var(TENSVODE_BASE_URL_FALLBACK_ENV).ok().as_deref(),
                m,
                reliability,
            )?;
            Some(endpoint)
        } else if is_tensvode_alias(&provider.trim().to_ascii_lowercase()) {
            Some(resolve_tensvode_base_url_with_env(
                config_api_url,
                std::env::var(TENSVODE_BASE_URL_ENV).ok().as_deref(),
                std::env::var(TENSVODE_BASE_URL_FALLBACK_ENV).ok().as_deref(),
            ))
        } else {
            config_api_url.map(|s| s.trim().to_owned()).filter(|s| !s.is_empty())
        };

        Ok(Some(Arc::new(Self {
            run_id: uuid::Uuid::new_v4().to_string(),
            provider: provider.to_owned(),
            requested_model: model.to_owned(),
            resolved_endpoint,
            case_id: options
                .evaluation_case
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned),
            manifest,
            receipt_out: options.receipt_out.clone(),
            clock_origin: Instant::now(),
            attempt_seq: AtomicU64::new(0),
            state: Mutex::new(SessionMutableState::default()),
            write_lock: Mutex::new(()),
        })))
    }

    #[must_use]
    pub fn elapsed_us(&self) -> u64 {
        u64::try_from(self.clock_origin.elapsed().as_micros()).unwrap_or(u64::MAX)
    }

    #[must_use]
    pub fn elapsed_ns(&self) -> u64 {
        u64::try_from(self.clock_origin.elapsed().as_nanos()).unwrap_or(u64::MAX)
    }

    #[must_use]
    pub const fn strict_manifest(&self) -> Option<&TvEvaluationManifest> {
        self.manifest.as_ref()
    }

    #[must_use]
    pub const fn is_strict(&self) -> bool {
        self.manifest.is_some()
    }

    #[must_use]
    pub fn allows_retries(&self) -> bool {
        self.manifest
            .as_ref()
            .is_none_or(|m| m.allow_retries && m.forbid_auto_retry != Some(true))
    }

    #[must_use]
    pub fn resolved_endpoint(&self) -> Option<&str> {
        self.resolved_endpoint.as_deref()
    }

    /// Record active session/turn metadata when a chat turn begins.
    pub fn begin_turn(&self, session_id: Option<&str>, turn_id: &str) {
        let now_us = self.elapsed_us();
        let mut st = self.state.lock();
        if let Some(sid) = session_id.filter(|s| !s.trim().is_empty()) {
            st.session_id = Some(sid.to_owned());
        }
        st.turn_id = Some(turn_id.to_owned());
        st.submit_mono_us = Some(now_us);
        st.first_final_answer_mono_us = None;
        st.terminal_visible_mono_us = None;
        st.pinned_model_generation = None;
        st.pinned_profile_generation = None;
        st.pending_tool_results.clear();
        st.turn_had_tools = false;
    }

    /// Record the first visible character rendered on the terminal / stdout presentation edge.
    pub fn note_terminal_visible_text(&self, text: &str) {
        if !has_visible_character(text) {
            return;
        }
        let now_us = self.elapsed_us();
        let mut st = self.state.lock();
        if st.terminal_visible_mono_us.is_none() {
            st.terminal_visible_mono_us = Some(now_us);
        }
        if st.first_final_answer_mono_us.is_none() {
            st.first_final_answer_mono_us = Some(now_us);
        }
    }

    /// Increment retry counter for this session (only possible when retries are permitted).
    pub fn note_retry(&self) {
        let mut st = self.state.lock();
        st.retry_count = st.retry_count.saturating_add(1);
    }

    /// Run strict pre-call handshake against Tensvode and mint a correlated request attempt.
    ///
    /// Fails closed before any inference HTTP call or tool execution if live server identity
    /// disagrees with the external approved manifest or drifts mid-turn.
    pub async fn prepare_request_attempt(
        &self,
        client: &reqwest::Client,
        target_chat_url: &str,
        requested_model: &str,
        messages: &[ChatMessage],
        tools: Option<&[ToolSpec]>,
        stream: bool,
    ) -> Result<ActiveAttemptContext> {
        let seq = self.attempt_seq.fetch_add(1, Ordering::AcqRel).saturating_add(1);
        let attempt_id = format!("attempt-{seq}");
        let request_id = uuid::Uuid::new_v4().to_string();

        let messages_sha256 = hash_chat_messages(messages);
        let (tools_schema_sha256, tool_count) = match tools {
            Some(list) if !list.is_empty() => (Some(hash_tool_specs(list)), list.len()),
            _ => (None, 0),
        };

        if let Some(manifest) = self.manifest.as_ref() {
            // 1. Verify final URL is the exact Tensvode /v1/chat/completions endpoint.
            let expected_base = self
                .resolved_endpoint
                .as_deref()
                .ok_or_else(|| anyhow::anyhow!("strict Tensvode evaluation requires resolved endpoint"))?;
            let expected_chat_url = tensvode_chat_completions_url(expected_base)
                .ok_or_else(|| anyhow::anyhow!("invalid Tensvode base URL for strict chat completions"))?;
            if target_chat_url.trim_end_matches('/') != expected_chat_url.trim_end_matches('/') {
                let detail = format!(
                    "strict Tensvode route mismatch: expected {}, got {}",
                    redact_endpoint_userinfo(&expected_chat_url),
                    redact_endpoint_userinfo(target_chat_url)
                );
                self.record_handshake_failure(&attempt_id, &request_id, stream, &detail);
                bail!("{detail}");
            }
            // 2. Verify model matches manifest.
            if requested_model.trim() != manifest.model_id.trim() {
                let detail = format!(
                    "strict Tensvode model mismatch: manifest requires '{}', request tried '{}'",
                    manifest.model_id, requested_model
                );
                self.record_handshake_failure(&attempt_id, &request_id, stream, &detail);
                bail!("{detail}");
            }
            // 3. Validate strict tool-call / tool-result history correlation before backfill.
            if let Err(err) = validate_strict_tool_history(messages) {
                let detail = format!("strict tool history correlation failed: {err}");
                self.record_handshake_failure(&attempt_id, &request_id, stream, &detail);
                bail!("{detail}");
            }
            // 4. Perform live identity handshake against /health, /v1/models, and profile status.
            let observed = match verify_live_manifest_identity(client, expected_base, manifest).await {
                Ok(obs) => obs,
                Err(err) => {
                    let detail = err.to_string();
                    self.record_handshake_failure(&attempt_id, &request_id, stream, &detail);
                    bail!("{detail}");
                }
            };
            // 5. Enforce mid-turn generation pinning (no silent model/profile switch across tool backfill).
            {
                let mut st = self.state.lock();
                if let Some(ref prev_gen) = st.pinned_model_generation
                    && observed.model_generation.as_deref() != Some(prev_gen.as_str())
                {
                    let detail = format!(
                        "strict Tensvode model_generation drifted mid-turn: pinned '{}', observed '{:?}'",
                        prev_gen, observed.model_generation
                    );
                    drop(st);
                    self.record_handshake_failure(&attempt_id, &request_id, stream, &detail);
                    bail!("{detail}");
                }
                if let Some(prev_prof) = st.pinned_profile_generation
                    && observed.profile_generation != Some(prev_prof)
                {
                    let detail = format!(
                        "strict Tensvode profile_generation drifted mid-turn: pinned {prev_prof}, observed {:?}",
                        observed.profile_generation
                    );
                    drop(st);
                    self.record_handshake_failure(&attempt_id, &request_id, stream, &detail);
                    bail!("{detail}");
                }
                if st.pinned_model_generation.is_none() {
                    st.pinned_model_generation.clone_from(&observed.model_generation);
                }
                if st.pinned_profile_generation.is_none() {
                    st.pinned_profile_generation = observed.profile_generation;
                }
                // Bind any pending tool executions from the previous round to this backfill request_id.
                for item in &mut st.pending_tool_results {
                    if item.backfill_request_id.is_none() {
                        item.backfill_request_id = Some(request_id.clone());
                    }
                }
                st.last_request_id = Some(request_id.clone());
            }

            let request_send_mono_us = self.elapsed_us();
            return Ok(ActiveAttemptContext {
                attempt_id,
                request_id,
                stream,
                endpoint: redact_endpoint_userinfo(target_chat_url).into_owned(),
                requested_model: requested_model.to_owned(),
                messages_sha256,
                messages_count: messages.len(),
                tools_schema_sha256,
                tool_count,
                request_send_mono_us,
                observed_identity: Some(observed),
            });
        }

        // Receipt-only mode (no manifest): still correlate tool backfills and track clocks.
        {
            let mut st = self.state.lock();
            for item in &mut st.pending_tool_results {
                if item.backfill_request_id.is_none() {
                    item.backfill_request_id = Some(request_id.clone());
                }
            }
            st.last_request_id = Some(request_id.clone());
        }
        let request_send_mono_us = self.elapsed_us();
        Ok(ActiveAttemptContext {
            attempt_id,
            request_id,
            stream,
            endpoint: redact_endpoint_userinfo(target_chat_url).into_owned(),
            requested_model: requested_model.to_owned(),
            messages_sha256,
            messages_count: messages.len(),
            tools_schema_sha256,
            tool_count,
            request_send_mono_us,
            observed_identity: None,
        })
    }

    /// Attach correlation, generation-pinning, and manifest headers to an outbound `reqwest::RequestBuilder`
    /// (`CONTRACT-ALIGN.md §3.1`).
    pub fn apply_request_headers(
        &self,
        mut builder: reqwest::RequestBuilder,
        attempt: &ActiveAttemptContext,
    ) -> reqwest::RequestBuilder {
        builder = builder
            .header(HEADER_TV_REQUEST_ID, &attempt.request_id)
            .header(HEADER_TV_RUN_ID, &self.run_id)
            .header(HEADER_TV_ATTEMPT_ID, &attempt.attempt_id)
            .header(HEADER_PRX_ATTEMPT_ID, &attempt.attempt_id);
        let (session_id, turn_id, pinned_model_gen, pinned_prof_gen) = {
            let st = self.state.lock();
            (
                st.session_id.clone(),
                st.turn_id.clone(),
                st.pinned_model_generation.clone(),
                st.pinned_profile_generation,
            )
        };
        if let Some(sid) = session_id {
            builder = builder
                .header(HEADER_TV_SESSION_ID, &sid)
                .header(HEADER_PRX_SESSION_ID, sid);
        }
        if let Some(tid) = turn_id {
            builder = builder.header(HEADER_TV_TURN_ID, &tid).header(HEADER_PRX_TURN_ID, tid);
        }
        if let Some(case_id) = self.case_id.as_deref() {
            builder = builder
                .header(HEADER_TV_EVAL_CASE, case_id)
                .header(HEADER_PRX_EVAL_CASE, case_id);
        }
        if let Some(manifest) = self.manifest.as_ref() {
            builder = builder
                .header(HEADER_TV_EXPECTED_MODEL, &manifest.model_id)
                .header(HEADER_TV_MANIFEST_SHA256, &manifest.manifest_sha256);
            if let Some(arm) = manifest.arm.as_deref() {
                builder = builder.header(HEADER_TV_BENCH_ARM, arm);
            }
            if let Some(model_gen) = manifest.model_generation.as_deref().or(pinned_model_gen.as_deref()) {
                builder = builder.header(HEADER_TV_EXPECTED_MODEL_GEN, model_gen);
            }
            if let Some(pgen) = manifest.profile_generation.or(pinned_prof_gen) {
                builder = builder.header(HEADER_TV_EXPECTED_PROFILE_GEN, pgen.to_string());
            }
        }
        builder
    }

    /// Verify response model, `x-tv-*` identity headers, request ID echo/uniqueness, and strict tool-call integrity.
    pub fn verify_response_integrity(
        &self,
        attempt: &ActiveAttemptContext,
        response_model: Option<&str>,
        header_tv_request_id: Option<&str>,
        response_id: Option<&str>,
        observed_headers: Option<&ObservedTvHeaders>,
        tool_calls: &[ToolCall],
    ) -> Result<()> {
        let Some(manifest) = self.manifest.as_ref() else {
            return Ok(());
        };
        if let Some(obs_model) = response_model.map(str::trim).filter(|s| !s.is_empty()) {
            if is_demo_or_tier0_identity(obs_model, None, None) {
                bail!("strict Tensvode response reported demo/tier0 model '{obs_model}'");
            }
            if obs_model != manifest.model_id.trim() {
                bail!(
                    "strict Tensvode response model mismatch: expected '{}', observed '{}'",
                    manifest.model_id,
                    obs_model
                );
            }
        }
        if let Some(hdrs) = observed_headers {
            let mut hdr_failures = Vec::new();
            if let Some(ref hm) = hdrs.model_id {
                if is_demo_or_tier0_identity(hm, None, None) {
                    hdr_failures.push(format!("x-tv-model-id reported demo/tier0 model '{hm}'"));
                } else if hm != manifest.model_id.trim() {
                    hdr_failures.push(format!(
                        "x-tv-model-id mismatch: expected '{}', observed '{hm}'",
                        manifest.model_id
                    ));
                }
            }
            if hdrs.model_role.is_some() {
                check_token(
                    "x-tv-model-role",
                    manifest.role.as_deref(),
                    hdrs.model_role.as_deref(),
                    &mut hdr_failures,
                );
            }
            if hdrs.file_sha256.is_some() {
                check_sha(
                    "x-tv-file-sha256",
                    manifest.file_sha256.as_deref(),
                    hdrs.file_sha256.as_deref(),
                    &mut hdr_failures,
                );
            }
            if hdrs.graph_sha256.is_some() {
                check_sha(
                    "x-tv-graph-sha256",
                    manifest.graph_sha256.as_deref(),
                    hdrs.graph_sha256.as_deref(),
                    &mut hdr_failures,
                );
            }
            if hdrs.plan_sha256.is_some() {
                check_sha(
                    "x-tv-plan-sha256",
                    manifest.plan_sha256.as_deref(),
                    hdrs.plan_sha256.as_deref(),
                    &mut hdr_failures,
                );
            }
            if hdrs.tokenizer_sha256.is_some() {
                check_sha(
                    "x-tv-tokenizer-sha256",
                    manifest.tokenizer_sha256.as_deref(),
                    hdrs.tokenizer_sha256.as_deref(),
                    &mut hdr_failures,
                );
            }
            if hdrs.template_sha256.is_some() {
                check_sha(
                    "x-tv-template-sha256",
                    manifest.template_sha256.as_deref(),
                    hdrs.template_sha256.as_deref(),
                    &mut hdr_failures,
                );
            }
            if hdrs.gate_sha256.is_some() {
                check_sha(
                    "x-tv-gate-sha256",
                    manifest.gate_sha256.as_deref(),
                    hdrs.gate_sha256.as_deref(),
                    &mut hdr_failures,
                );
            }
            if hdrs.device.is_some() {
                check_token(
                    "x-tv-device",
                    manifest.device.as_deref(),
                    hdrs.device.as_deref(),
                    &mut hdr_failures,
                );
                if !manifest.allowed_devices.is_empty()
                    && let Some(ref dev) = hdrs.device
                    && !manifest.allowed_devices.iter().any(|d| d.eq_ignore_ascii_case(dev))
                {
                    hdr_failures.push(format!(
                        "x-tv-device '{dev}' is not in manifest allowed_devices {:?}",
                        manifest.allowed_devices
                    ));
                }
            }
            if let Some(ref h_gen) = hdrs.model_generation {
                check_token(
                    "x-tv-model-generation",
                    manifest.model_generation.as_deref(),
                    Some(h_gen.as_str()),
                    &mut hdr_failures,
                );
                let pinned = self.state.lock().pinned_model_generation.clone();
                if let Some(ref p) = pinned
                    && p != h_gen
                {
                    hdr_failures.push(format!("x-tv-model-generation drifted from pinned '{p}' to '{h_gen}'"));
                }
            }
            if let Some(h_pgen) = hdrs.profile_generation {
                if let Some(exp_pgen) = manifest.profile_generation
                    && exp_pgen != h_pgen
                {
                    hdr_failures.push(format!(
                        "x-tv-profile-generation mismatch: expected {exp_pgen}, observed {h_pgen}"
                    ));
                }
                let pinned = self.state.lock().pinned_profile_generation;
                if let Some(p) = pinned
                    && p != h_pgen
                {
                    hdr_failures.push(format!("x-tv-profile-generation drifted from pinned {p} to {h_pgen}"));
                }
            }
            if !hdr_failures.is_empty() {
                bail!(
                    "strict Tensvode response header verification failed: {}",
                    hdr_failures.join("; ")
                );
            }
        }
        let echoed_req_id = header_tv_request_id
            .or_else(|| observed_headers.and_then(|h| h.request_id.as_deref()))
            .map(str::trim)
            .filter(|s| !s.is_empty());
        if let Some(echoed) = echoed_req_id
            && echoed != attempt.request_id
        {
            bail!(
                "strict Tensvode x-tv-request-id mismatch: sent '{}', server echoed '{echoed}'",
                attempt.request_id
            );
        }
        let body_or_header_id = response_id.map(str::trim).filter(|s| !s.is_empty());
        if manifest.require_response_request_id && echoed_req_id.is_none() && body_or_header_id.is_none() {
            bail!("strict Tensvode response missing request/response identifier");
        }
        // Track both server-generated response_id and echoed header ID independently so a replayed
        // JSON response `id` is caught even when the server faithfully echoes PRX's fresh `x-tv-request-id`.
        {
            let mut st = self.state.lock();
            if let Some(resp_id) = body_or_header_id {
                if !st.seen_response_ids.insert(resp_id.to_owned()) {
                    bail!("strict Tensvode detected replayed response identifier '{resp_id}'");
                }
            }
            if let Some(echoed) = echoed_req_id
                && body_or_header_id != Some(echoed)
                && !st.seen_response_ids.insert(echoed.to_owned())
            {
                bail!("strict Tensvode detected replayed x-tv-request-id '{echoed}'");
            }
        }
        if !tool_calls.is_empty() {
            validate_strict_tool_calls(tool_calls)?;
        }
        Ok(())
    }

    /// Record a completed or failed provider HTTP attempt to `prx.jsonl`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_request_attempt(
        &self,
        attempt: &ActiveAttemptContext,
        observed_model: Option<&str>,
        server_request_id: Option<&str>,
        observed_headers: Option<ObservedTvHeaders>,
        tool_calls: &[ToolCall],
        visible_text: &str,
        mut clocks: MonotonicClockRecord,
        terminal_state: &str,
        error_class: Option<&str>,
        error_detail: Option<&str>,
    ) {
        let now_us = self.elapsed_us();
        clocks.request_send_mono_us = Some(attempt.request_send_mono_us);
        if clocks.response_end_mono_us.is_none() {
            clocks.response_end_mono_us = Some(now_us);
        }
        if attempt.stream {
            if let Some(first_vis) = clocks.first_visible_text_mono_us {
                let delta_us = first_vis.saturating_sub(attempt.request_send_mono_us);
                #[allow(clippy::cast_precision_loss)]
                {
                    clocks.ttft_ms = Some((delta_us as f64) / 1000.0);
                }
            }
        } else if let Some(end_us) = clocks.response_end_mono_us {
            let delta_us = end_us.saturating_sub(attempt.request_send_mono_us);
            #[allow(clippy::cast_precision_loss)]
            {
                clocks.non_stream_response_ms = Some((delta_us as f64) / 1000.0);
            }
        }

        let (session_id, turn_id, submit_mono_us, retry_count, fallback_count) = {
            let mut st = self.state.lock();
            if !tool_calls.is_empty() {
                st.turn_had_tools = true;
            }
            if clocks.first_visible_text_mono_us.is_some()
                && tool_calls.is_empty()
                && st.first_final_answer_mono_us.is_none()
            {
                st.first_final_answer_mono_us = clocks.first_visible_text_mono_us;
            }
            (
                st.session_id.clone(),
                st.turn_id.clone(),
                st.submit_mono_us,
                st.retry_count,
                st.fallback_count,
            )
        };
        clocks.submit_mono_us = submit_mono_us;

        let call_summaries: Vec<ReceiptToolCallSummary> = tool_calls
            .iter()
            .map(|tc| ReceiptToolCallSummary {
                call_id: tc.id.clone(),
                name: tc.name.clone(),
                args_sha256: canonical_json_sha256(&tc.arguments),
                executed: false,
                result_sha256: None,
                follow_up_request_id: None,
            })
            .collect();

        let visible_chars = visible_text.chars().count();
        let ans_sha = (visible_chars > 0).then(|| sha256_hex(visible_text.as_bytes()));
        let us_to_ns = |v: Option<u64>| v.map(|u| u.saturating_mul(1_000));
        let line = PrxEvalReceiptLine {
            schema: PRX_EVAL_RECEIPT_SCHEMA_V1.to_owned(),
            record_kind: "request".to_owned(),
            recorded_at_utc: Utc::now().to_rfc3339_opts(SecondsFormat::Millis, true),
            run_id: self.run_id.clone(),
            session_id,
            turn_id,
            attempt_id: Some(attempt.attempt_id.clone()),
            request_id: Some(attempt.request_id.clone()),
            server_request_id: server_request_id.map(ToOwned::to_owned),
            case_id: self.case_id.clone(),
            arm: self.manifest.as_ref().and_then(|m| m.arm.clone()),
            manifest_sha256: self.manifest.as_ref().map(|m| m.manifest_sha256.clone()),
            endpoint: Some(attempt.endpoint.clone()),
            provider: self.provider.clone(),
            model_id: attempt.requested_model.clone(),
            requested_model: attempt.requested_model.clone(),
            observed_model: observed_model.map(ToOwned::to_owned),
            stream: Some(attempt.stream),
            messages_sha256: Some(attempt.messages_sha256.clone()),
            messages_count: Some(attempt.messages_count),
            tools_schema_sha256: attempt.tools_schema_sha256.clone(),
            tool_count: Some(attempt.tool_count),
            t_submit_ns: us_to_ns(submit_mono_us),
            t_request_send_ns: us_to_ns(clocks.request_send_mono_us),
            t_first_visible_text_ns: us_to_ns(clocks.first_visible_text_mono_us),
            t_first_tool_delta_ns: us_to_ns(clocks.first_tool_delta_mono_us),
            t_tool_args_done_ns: us_to_ns(clocks.tool_args_complete_mono_us),
            t_tool_exec_done_ns: us_to_ns(clocks.tool_exec_end_mono_us),
            t_final_visible_ns: us_to_ns(clocks.first_final_answer_mono_us),
            t_ready_ns: us_to_ns(clocks.response_end_mono_us),
            process_start_ns: Some(0),
            process_exit_ns: None,
            tool_calls: call_summaries,
            tool_results: Vec::new(),
            observed_headers: observed_headers.filter(|h| !h.is_empty()),
            answer_sha256: ans_sha.clone(),
            final_answer_sha256: ans_sha,
            visible_chars: Some(visible_chars),
            retry_count,
            fallback_count,
            observed_identity: attempt.observed_identity.clone(),
            clocks,
            terminal_state: terminal_state.to_owned(),
            exit_code: None,
            error_class: error_class.map(ToOwned::to_owned),
            error_detail: error_detail.map(ToOwned::to_owned),
        };
        self.write_receipt_line(&line);
    }

    /// Record executed tool calls for the current round and stage them for backfill request correlation.
    pub fn record_tool_round(&self, started_mono_us: u64, ended_mono_us: u64, results: Vec<ReceiptToolResultSummary>) {
        let (session_id, turn_id, request_id, submit_mono_us, retry_count, fallback_count) = {
            let mut st = self.state.lock();
            st.turn_had_tools = true;
            st.pending_tool_results.extend(results.iter().cloned());
            (
                st.session_id.clone(),
                st.turn_id.clone(),
                st.last_request_id.clone(),
                st.submit_mono_us,
                st.retry_count,
                st.fallback_count,
            )
        };
        let clocks = MonotonicClockRecord {
            submit_mono_us,
            tool_exec_start_mono_us: Some(started_mono_us),
            tool_exec_end_mono_us: Some(ended_mono_us),
            ..MonotonicClockRecord::default()
        };
        let us_to_ns = |v: Option<u64>| v.map(|u| u.saturating_mul(1_000));
        let tool_calls: Vec<ReceiptToolCallSummary> = results
            .iter()
            .map(|r| ReceiptToolCallSummary {
                call_id: r.call_id.clone(),
                name: r.name.clone(),
                args_sha256: r.canonical_args_sha256.clone(),
                executed: r.executed,
                result_sha256: Some(r.result_sha256.clone()),
                follow_up_request_id: r.backfill_request_id.clone(),
            })
            .collect();
        let line = PrxEvalReceiptLine {
            schema: PRX_EVAL_RECEIPT_SCHEMA_V1.to_owned(),
            record_kind: "tool_execution".to_owned(),
            recorded_at_utc: Utc::now().to_rfc3339_opts(SecondsFormat::Millis, true),
            run_id: self.run_id.clone(),
            session_id,
            turn_id,
            attempt_id: None,
            request_id,
            server_request_id: None,
            case_id: self.case_id.clone(),
            arm: self.manifest.as_ref().and_then(|m| m.arm.clone()),
            manifest_sha256: self.manifest.as_ref().map(|m| m.manifest_sha256.clone()),
            endpoint: self
                .resolved_endpoint
                .as_deref()
                .map(|u| redact_endpoint_userinfo(u).into_owned()),
            provider: self.provider.clone(),
            model_id: self.requested_model.clone(),
            requested_model: self.requested_model.clone(),
            observed_model: None,
            stream: None,
            messages_sha256: None,
            messages_count: None,
            tools_schema_sha256: None,
            tool_count: None,
            t_submit_ns: us_to_ns(submit_mono_us),
            t_request_send_ns: None,
            t_first_visible_text_ns: None,
            t_first_tool_delta_ns: None,
            t_tool_args_done_ns: None,
            t_tool_exec_done_ns: Some(ended_mono_us.saturating_mul(1_000)),
            t_final_visible_ns: None,
            t_ready_ns: None,
            process_start_ns: Some(0),
            process_exit_ns: None,
            tool_calls,
            tool_results: results,
            observed_headers: None,
            answer_sha256: None,
            final_answer_sha256: None,
            visible_chars: None,
            retry_count,
            fallback_count,
            observed_identity: None,
            clocks,
            terminal_state: "tool_executed".to_owned(),
            exit_code: None,
            error_class: None,
            error_detail: None,
        };
        self.write_receipt_line(&line);
    }

    /// Record the terminal turn summary (including stdout/PTY visible timestamp and process exit code).
    pub fn record_turn_summary(
        &self,
        final_answer: Option<&str>,
        terminal_state: &str,
        exit_code: Option<u8>,
        error_detail: Option<&str>,
    ) {
        let now_us = self.elapsed_us();
        let now_ns = self.elapsed_ns();
        let (
            session_id,
            turn_id,
            request_id,
            submit_mono_us,
            first_final_answer_mono_us,
            terminal_visible_mono_us,
            tool_results,
            retry_count,
            fallback_count,
        ) = {
            let mut st = self.state.lock();
            (
                st.session_id.clone(),
                st.turn_id.clone(),
                st.last_request_id.clone(),
                st.submit_mono_us,
                st.first_final_answer_mono_us,
                st.terminal_visible_mono_us,
                std::mem::take(&mut st.pending_tool_results),
                st.retry_count,
                st.fallback_count,
            )
        };
        let end_ref = terminal_visible_mono_us.unwrap_or(now_us);
        let turn_total_ms = submit_mono_us.map(|start| {
            #[allow(clippy::cast_precision_loss)]
            {
                (end_ref.saturating_sub(start) as f64) / 1000.0
            }
        });
        let clocks = MonotonicClockRecord {
            process_start_mono_us: Some(0),
            submit_mono_us,
            first_final_answer_mono_us,
            terminal_visible_mono_us,
            process_exit_mono_us: exit_code.map(|_| now_us),
            turn_total_ms,
            ..MonotonicClockRecord::default()
        };
        let visible_chars = final_answer.map(|s| s.chars().count());
        let final_answer_sha256 = final_answer.map(|s| sha256_hex(s.as_bytes()));
        let us_to_ns = |v: Option<u64>| v.map(|u| u.saturating_mul(1_000));
        let tool_calls: Vec<ReceiptToolCallSummary> = tool_results
            .iter()
            .map(|r| ReceiptToolCallSummary {
                call_id: r.call_id.clone(),
                name: r.name.clone(),
                args_sha256: r.canonical_args_sha256.clone(),
                executed: r.executed,
                result_sha256: Some(r.result_sha256.clone()),
                follow_up_request_id: r.backfill_request_id.clone(),
            })
            .collect();
        let line = PrxEvalReceiptLine {
            schema: PRX_EVAL_RECEIPT_SCHEMA_V1.to_owned(),
            record_kind: "turn_summary".to_owned(),
            recorded_at_utc: Utc::now().to_rfc3339_opts(SecondsFormat::Millis, true),
            run_id: self.run_id.clone(),
            session_id,
            turn_id,
            attempt_id: None,
            request_id,
            server_request_id: None,
            case_id: self.case_id.clone(),
            arm: self.manifest.as_ref().and_then(|m| m.arm.clone()),
            manifest_sha256: self.manifest.as_ref().map(|m| m.manifest_sha256.clone()),
            endpoint: self
                .resolved_endpoint
                .as_deref()
                .map(|u| redact_endpoint_userinfo(u).into_owned()),
            provider: self.provider.clone(),
            model_id: self.requested_model.clone(),
            requested_model: self.requested_model.clone(),
            observed_model: None,
            stream: None,
            messages_sha256: None,
            messages_count: None,
            tools_schema_sha256: None,
            tool_count: None,
            t_submit_ns: us_to_ns(submit_mono_us),
            t_request_send_ns: None,
            t_first_visible_text_ns: us_to_ns(first_final_answer_mono_us),
            t_first_tool_delta_ns: None,
            t_tool_args_done_ns: None,
            t_tool_exec_done_ns: None,
            t_final_visible_ns: us_to_ns(terminal_visible_mono_us),
            t_ready_ns: Some(now_ns),
            process_start_ns: Some(0),
            process_exit_ns: exit_code.map(|_| now_ns),
            tool_calls,
            tool_results,
            observed_headers: None,
            answer_sha256: final_answer_sha256.clone(),
            final_answer_sha256,
            visible_chars,
            retry_count,
            fallback_count,
            observed_identity: None,
            clocks,
            terminal_state: terminal_state.to_owned(),
            exit_code,
            error_class: error_detail.map(|_| "turn_error".to_owned()),
            error_detail: error_detail.map(ToOwned::to_owned),
        };
        self.write_receipt_line(&line);
    }

    fn record_handshake_failure(&self, attempt_id: &str, request_id: &str, stream: bool, detail: &str) {
        let now_us = self.elapsed_us();
        let now_ns = self.elapsed_ns();
        let (session_id, turn_id, submit_mono_us, retry_count, fallback_count) = {
            let st = self.state.lock();
            (
                st.session_id.clone(),
                st.turn_id.clone(),
                st.submit_mono_us,
                st.retry_count,
                st.fallback_count,
            )
        };
        let line = PrxEvalReceiptLine {
            schema: PRX_EVAL_RECEIPT_SCHEMA_V1.to_owned(),
            record_kind: "handshake_failure".to_owned(),
            recorded_at_utc: Utc::now().to_rfc3339_opts(SecondsFormat::Millis, true),
            run_id: self.run_id.clone(),
            session_id,
            turn_id,
            attempt_id: Some(attempt_id.to_owned()),
            request_id: Some(request_id.to_owned()),
            server_request_id: None,
            case_id: self.case_id.clone(),
            arm: self.manifest.as_ref().and_then(|m| m.arm.clone()),
            manifest_sha256: self.manifest.as_ref().map(|m| m.manifest_sha256.clone()),
            endpoint: self
                .resolved_endpoint
                .as_deref()
                .map(|u| redact_endpoint_userinfo(u).into_owned()),
            provider: self.provider.clone(),
            model_id: self.requested_model.clone(),
            requested_model: self.requested_model.clone(),
            observed_model: None,
            stream: Some(stream),
            messages_sha256: None,
            messages_count: None,
            tools_schema_sha256: None,
            tool_count: None,
            t_submit_ns: submit_mono_us.map(|u| u.saturating_mul(1_000)),
            t_request_send_ns: None,
            t_first_visible_text_ns: None,
            t_first_tool_delta_ns: None,
            t_tool_args_done_ns: None,
            t_tool_exec_done_ns: None,
            t_final_visible_ns: None,
            t_ready_ns: Some(now_ns),
            process_start_ns: Some(0),
            process_exit_ns: None,
            tool_calls: Vec::new(),
            tool_results: Vec::new(),
            observed_headers: None,
            answer_sha256: None,
            final_answer_sha256: None,
            visible_chars: None,
            retry_count,
            fallback_count,
            observed_identity: None,
            clocks: MonotonicClockRecord {
                submit_mono_us,
                response_end_mono_us: Some(now_us),
                ..MonotonicClockRecord::default()
            },
            terminal_state: "protocol_error".to_owned(),
            exit_code: None,
            error_class: Some("tv_manifest_verification_failed".to_owned()),
            error_detail: Some(detail.to_owned()),
        };
        self.write_receipt_line(&line);
    }

    fn write_receipt_line(&self, line: &PrxEvalReceiptLine) {
        let Some(path) = self.receipt_out.as_deref() else {
            return;
        };
        let _guard = self.write_lock.lock();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
            && let Err(err) = fs::create_dir_all(parent)
        {
            tracing::warn!(error = %err, "failed creating receipt parent directory");
            return;
        }
        let Ok(encoded) = serde_json::to_string(line) else {
            tracing::warn!("failed encoding prx.jsonl receipt line");
            return;
        };
        match OpenOptions::new().create(true).append(true).open(path) {
            Ok(mut file) => {
                if let Err(err) = writeln!(file, "{encoded}").and_then(|()| file.sync_data()) {
                    tracing::warn!(error = %err, "failed flushing prx.jsonl receipt line");
                }
            }
            Err(err) => {
                tracing::warn!(error = %err, "failed opening receipt output file");
            }
        }
    }
}

tokio::task_local! {
    static ACTIVE_TV_EVAL_SESSION: Arc<StrictTvEvalSession>;
}

/// Scope a [`StrictTvEvalSession`] across an async chat execution future.
pub async fn scope_tv_eval_session<F: std::future::Future>(
    session: Option<Arc<StrictTvEvalSession>>,
    fut: F,
) -> F::Output {
    if let Some(session) = session {
        ACTIVE_TV_EVAL_SESSION.scope(session, fut).await
    } else {
        fut.await
    }
}

/// Return the active task's [`StrictTvEvalSession`], if one is scoped.
#[must_use]
pub fn current_tv_eval_session() -> Option<Arc<StrictTvEvalSession>> {
    ACTIVE_TV_EVAL_SESSION.try_with(Arc::clone).ok()
}

/// Validate strict Tensvode routing constraints before opening a chat session.
pub fn validate_strict_tensvode_route(
    provider: &str,
    model: &str,
    config_api_url: Option<&str>,
    prx_env: Option<&str>,
    tv_env: Option<&str>,
    manifest: &TvEvaluationManifest,
    reliability: &crate::config::ReliabilityConfig,
) -> Result<String> {
    let provider_lc = provider.trim().to_ascii_lowercase();
    if !is_tensvode_alias(&provider_lc) {
        bail!(
            "strict --require-tv-manifest requires a Tensvode provider, got '{}'",
            redact_endpoint_userinfo(provider)
        );
    }
    if let Some(expected_provider) = manifest.provider.as_deref().map(str::trim).filter(|s| !s.is_empty())
        && !is_tensvode_alias(&expected_provider.to_ascii_lowercase())
    {
        bail!("manifest provider '{expected_provider}' is not a Tensvode alias");
    }
    if model.trim() != manifest.model_id.trim() {
        bail!(
            "strict Tensvode manifest model mismatch: expected '{}', requested '{}'",
            manifest.model_id,
            model
        );
    }
    if !reliability.fallback_providers.is_empty() {
        bail!(
            "strict --require-tv-manifest forbids fallback_providers ({:?}); remove fallback_providers from evaluation config",
            reliability.fallback_providers
        );
    }
    if reliability
        .model_fallbacks
        .get(model)
        .is_some_and(|list| !list.is_empty())
    {
        bail!("strict --require-tv-manifest forbids model_fallbacks for '{model}'");
    }

    let resolved = resolve_tensvode_base_url_strict(config_api_url, prx_env, tv_env, manifest.endpoint.as_deref())?;
    let Some(chat_url) = tensvode_chat_completions_url(&resolved) else {
        bail!("unable to construct /v1/chat/completions URL for Tensvode endpoint");
    };
    if !chat_url.trim_end_matches('/').ends_with("/v1/chat/completions") {
        bail!(
            "strict Tensvode final endpoint must target /v1/chat/completions, got {}",
            redact_endpoint_userinfo(&chat_url)
        );
    }
    Ok(resolved)
}

/// Derive `<base_root>/v1/tensvode/profile/status` URL from a Tensvode base URL.
#[must_use]
pub fn tensvode_profile_status_url(endpoint: &str) -> Option<String> {
    let base_v1 = normalize_tensvode_base_url(endpoint);
    let mut url = reqwest::Url::parse(&base_v1).ok()?;
    let path = url.path().trim_end_matches('/');
    let root = path.strip_suffix("/v1").unwrap_or(path);
    url.set_path(&format!("{root}/v1/tensvode/profile/status"));
    url.set_fragment(None);
    Some(url.to_string())
}

fn non_empty_str<'a>(value: &'a Value, keys: &[&str]) -> Option<&'a str> {
    keys.iter().find_map(|key| {
        value
            .get(*key)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|text| !text.is_empty())
    })
}

fn nested_str<'a>(value: &'a Value, keys: &[&str]) -> Option<&'a str> {
    non_empty_str(value, keys).or_else(|| {
        [
            "tensvode_identity",
            "identity",
            "metadata",
            "j1",
            "fusion",
            "model",
            "profile",
        ]
        .iter()
        .find_map(|container| value.get(*container).and_then(|sub| non_empty_str(sub, keys)))
    })
}

fn nested_u64(value: &Value, keys: &[&str]) -> Option<u64> {
    let direct = |obj: &Value| keys.iter().find_map(|key| obj.get(*key).and_then(Value::as_u64));
    direct(value).or_else(|| {
        [
            "tensvode_identity",
            "identity",
            "metadata",
            "j1",
            "fusion",
            "model",
            "profile",
        ]
        .iter()
        .find_map(|container| value.get(*container).and_then(direct))
    })
}

fn nested_string_or_u64(value: &Value, keys: &[&str]) -> Option<String> {
    nested_str(value, keys)
        .map(ToOwned::to_owned)
        .or_else(|| nested_u64(value, keys).map(|n| n.to_string()))
}

fn nested_bool(value: &Value, keys: &[&str]) -> Option<bool> {
    let direct = |obj: &Value| keys.iter().find_map(|key| obj.get(*key).and_then(Value::as_bool));
    direct(value).or_else(|| {
        ["tensvode_identity", "identity", "metadata", "j1", "fusion"]
            .iter()
            .find_map(|container| value.get(*container).and_then(direct))
    })
}

fn normalize_sha(raw: &str) -> String {
    let lc = raw.trim().to_ascii_lowercase();
    lc.strip_prefix("sha256:").unwrap_or(&lc).to_owned()
}

fn check_sha(field: &str, expected: Option<&str>, observed: Option<&str>, failures: &mut Vec<String>) {
    let Some(exp) = expected.map(str::trim).filter(|s| !s.is_empty()) else {
        return;
    };
    let exp_norm = normalize_sha(exp);
    match observed.map(str::trim).filter(|s| !s.is_empty()) {
        None => failures.push(format!("{field}_missing: expected {exp_norm}")),
        Some(obs) => {
            let obs_norm = normalize_sha(obs);
            if obs_norm != exp_norm {
                failures.push(format!("{field}_mismatch: expected {exp_norm}, observed {obs_norm}"));
            }
        }
    }
}

fn check_token(field: &str, expected: Option<&str>, observed: Option<&str>, failures: &mut Vec<String>) {
    let Some(exp) = expected.map(str::trim).filter(|s| !s.is_empty()) else {
        return;
    };
    match observed.map(str::trim).filter(|s| !s.is_empty()) {
        None => failures.push(format!("{field}_missing: expected {exp}")),
        Some(obs) if !obs.eq_ignore_ascii_case(exp) => {
            failures.push(format!("{field}_mismatch: expected {exp}, observed {obs}"));
        }
        Some(_) => {}
    }
}

/// Perform live strict manifest verification against Tensvode `/health`, `/v1/models`, and
/// (when required or available) `/v1/tensvode/profile/status`.
pub async fn verify_live_manifest_identity(
    client: &reqwest::Client,
    base_endpoint: &str,
    manifest: &TvEvaluationManifest,
) -> Result<ObservedTvIdentity> {
    let models_url =
        tensvode_models_url(base_endpoint).ok_or_else(|| anyhow::anyhow!("invalid Tensvode /v1/models URL"))?;
    let health_url = tensvode_health_url(base_endpoint);
    let profile_url = tensvode_profile_status_url(base_endpoint);

    let health_json: Option<Value> = if let Some(ref url) = health_url {
        match client.get(url).timeout(DEFAULT_HANDSHAKE_TIMEOUT).send().await {
            Ok(resp) if resp.status().is_success() => resp.json::<Value>().await.ok(),
            _ => None,
        }
    } else {
        None
    };

    let models_resp = client
        .get(&models_url)
        .timeout(DEFAULT_HANDSHAKE_TIMEOUT)
        .send()
        .await
        .map_err(|err| {
            anyhow::anyhow!(
                "strict Tensvode handshake failed: GET {} unreachable ({})",
                redact_endpoint_userinfo(&models_url),
                err.without_url()
            )
        })?;
    if !models_resp.status().is_success() {
        bail!(
            "strict Tensvode handshake failed: GET {} returned HTTP {}",
            redact_endpoint_userinfo(&models_url),
            models_resp.status().as_u16()
        );
    }
    let models_json: Value = models_resp
        .json()
        .await
        .context("strict Tensvode handshake failed: invalid /v1/models JSON")?;
    let models_data = models_json
        .get("data")
        .and_then(Value::as_array)
        .filter(|arr| !arr.is_empty())
        .ok_or_else(|| anyhow::anyhow!("strict Tensvode handshake failed: /v1/models returned empty data"))?;

    let expected_id = manifest.model_id.trim();
    let model_entry = models_data
        .iter()
        .find(|entry| non_empty_str(entry, &["id", "model_id", "model"]) == Some(expected_id))
        .ok_or_else(|| {
            let advertised: Vec<&str> = models_data
                .iter()
                .filter_map(|e| non_empty_str(e, &["id", "model_id", "model"]))
                .collect();
            anyhow::anyhow!(
                "strict Tensvode model_id_mismatch: expected '{expected_id}', server advertised {advertised:?}"
            )
        })?;

    let model_has_profile = nested_u64(model_entry, &["profile_generation"]).is_some()
        && nested_str(model_entry, &["plan_sha256", "profile_plan_sha256"]).is_some();
    let needs_profile = (manifest.profile_generation.is_some() || manifest.plan_sha256.is_some()) && !model_has_profile;
    let profile_json: Option<Value> = if let Some(ref url) = profile_url {
        match client.get(url).timeout(DEFAULT_HANDSHAKE_TIMEOUT).send().await {
            Ok(resp) if resp.status().is_success() => resp.json::<Value>().await.ok(),
            Ok(resp) if needs_profile => {
                bail!(
                    "strict Tensvode profile status required by manifest but {} returned HTTP {}",
                    redact_endpoint_userinfo(url),
                    resp.status().as_u16()
                );
            }
            Err(err) if needs_profile => {
                bail!(
                    "strict Tensvode profile status required by manifest but {} failed: {}",
                    redact_endpoint_userinfo(url),
                    err.without_url()
                );
            }
            _ => None,
        }
    } else {
        None
    };

    let pick_str = |keys: &[&str]| -> Option<String> {
        nested_str(model_entry, keys)
            .or_else(|| health_json.as_ref().and_then(|v| nested_str(v, keys)))
            .or_else(|| profile_json.as_ref().and_then(|v| nested_str(v, keys)))
            .map(ToOwned::to_owned)
    };
    let pick_u64 = |keys: &[&str]| -> Option<u64> {
        profile_json
            .as_ref()
            .and_then(|v| nested_u64(v, keys))
            .or_else(|| nested_u64(model_entry, keys))
            .or_else(|| health_json.as_ref().and_then(|v| nested_u64(v, keys)))
    };

    let backend = pick_str(&["executed_backend", "backend", "runtime_backend"]);
    let device = pick_str(&[
        "device",
        "executed_backend",
        "accelerator",
        "backend",
        "runtime_backend",
    ]);
    let reported_demo = nested_bool(model_entry, &["is_demo_model", "demo_model", "is_tier0"]).or_else(|| {
        health_json
            .as_ref()
            .and_then(|v| nested_bool(v, &["is_demo_model", "demo_model", "is_tier0"]))
    });
    let is_demo = is_demo_or_tier0_identity(expected_id, backend.as_deref(), reported_demo);

    let observed = ObservedTvIdentity {
        model_id: expected_id.to_owned(),
        backend,
        device,
        role: pick_str(&["role", "fusion_profile", "model_role"]),
        file_sha256: pick_str(&[
            "file_sha256",
            "payload_sha256",
            "base_sha256",
            "base_model_sha256",
            "weights_sha256",
        ]),
        graph_sha256: pick_str(&["graph_sha256", "compose_graph_sha256"]),
        plan_sha256: pick_str(&["plan_sha256", "profile_plan_sha256", "active_plan_sha256"]),
        param_map_sha256: pick_str(&["param_map_sha256"]),
        tokenizer_sha256: pick_str(&["tokenizer_sha256"]),
        template_sha256: pick_str(&["template_sha256", "chat_template_sha256"]),
        jev_head_sha256: pick_str(&["jev_head_sha256"]),
        gate_sha256: pick_str(&["gate_sha256", "ouro_gate_sha256"]),
        calibration_sha256: pick_str(&["calibration_sha256"]),
        adapter_sha256: pick_str(&["adapter_sha256", "lora_sha256"]),
        abliteration_patch_sha256: pick_str(&["abliteration_patch_sha256"]),
        quant_codec: pick_str(&["quant_codec", "quantization_codec"]),
        model_generation: nested_string_or_u64(model_entry, &["model_generation", "generation_id"])
            .or_else(|| {
                health_json
                    .as_ref()
                    .and_then(|v| nested_string_or_u64(v, &["model_generation", "generation_id"]))
            })
            .or_else(|| {
                profile_json
                    .as_ref()
                    .and_then(|v| nested_string_or_u64(v, &["model_generation", "generation_id"]))
            }),
        profile_generation: pick_u64(&["profile_generation", "active_generation", "generation"]),
        is_demo_model: is_demo,
    };

    let mut failures = Vec::new();
    if observed.is_demo_model {
        failures.push("demo_or_tier0_model_rejected".to_owned());
    }
    check_sha(
        "file_sha256",
        manifest.file_sha256.as_deref(),
        observed.file_sha256.as_deref(),
        &mut failures,
    );
    check_sha(
        "graph_sha256",
        manifest.graph_sha256.as_deref(),
        observed.graph_sha256.as_deref(),
        &mut failures,
    );
    check_sha(
        "plan_sha256",
        manifest.plan_sha256.as_deref(),
        observed.plan_sha256.as_deref(),
        &mut failures,
    );
    check_sha(
        "param_map_sha256",
        manifest.param_map_sha256.as_deref(),
        observed.param_map_sha256.as_deref(),
        &mut failures,
    );
    check_sha(
        "tokenizer_sha256",
        manifest.tokenizer_sha256.as_deref(),
        observed.tokenizer_sha256.as_deref(),
        &mut failures,
    );
    check_sha(
        "template_sha256",
        manifest.template_sha256.as_deref(),
        observed.template_sha256.as_deref(),
        &mut failures,
    );
    check_sha(
        "jev_head_sha256",
        manifest.jev_head_sha256.as_deref(),
        observed.jev_head_sha256.as_deref(),
        &mut failures,
    );
    check_sha(
        "gate_sha256",
        manifest.gate_sha256.as_deref(),
        observed.gate_sha256.as_deref(),
        &mut failures,
    );
    check_sha(
        "calibration_sha256",
        manifest.calibration_sha256.as_deref(),
        observed.calibration_sha256.as_deref(),
        &mut failures,
    );
    check_sha(
        "adapter_sha256",
        manifest.adapter_sha256.as_deref(),
        observed.adapter_sha256.as_deref(),
        &mut failures,
    );
    check_sha(
        "abliteration_patch_sha256",
        manifest.abliteration_patch_sha256.as_deref(),
        observed.abliteration_patch_sha256.as_deref(),
        &mut failures,
    );
    check_token(
        "quant_codec",
        manifest.quant_codec.as_deref(),
        observed.quant_codec.as_deref(),
        &mut failures,
    );
    check_token(
        "role",
        manifest.role.as_deref(),
        observed.role.as_deref(),
        &mut failures,
    );
    check_token(
        "device",
        manifest.device.as_deref(),
        observed.device.as_deref(),
        &mut failures,
    );
    if !manifest.allowed_devices.is_empty() {
        match observed.device.as_deref() {
            None => failures.push(format!("device_missing: must be one of {:?}", manifest.allowed_devices)),
            Some(dev) if !manifest.allowed_devices.iter().any(|d| d.eq_ignore_ascii_case(dev)) => {
                failures.push(format!(
                    "device_not_allowed: observed '{dev}', allowed {:?}",
                    manifest.allowed_devices
                ));
            }
            Some(_) => {}
        }
    }
    if let Some(obs_ctx) = pick_u64(&[
        "context_baseline_tokens",
        "context_length",
        "max_context_length",
        "n_ctx",
    ]) {
        let required_ctx = manifest.context_baseline_tokens.unwrap_or(BASELINE_CONTEXT_TOKENS);
        if obs_ctx < required_ctx {
            failures.push(format!(
                "context_baseline_violation: expected >= {required_ctx}, observed {obs_ctx}"
            ));
        }
    }
    check_token(
        "model_generation",
        manifest.model_generation.as_deref(),
        observed.model_generation.as_deref(),
        &mut failures,
    );
    if let Some(exp_gen) = manifest.profile_generation {
        match observed.profile_generation {
            Some(obs_gen) if obs_gen == exp_gen => {}
            Some(obs_gen) => failures.push(format!(
                "profile_generation_mismatch: expected {exp_gen}, observed {obs_gen}"
            )),
            None => failures.push(format!("profile_generation_missing: expected {exp_gen}")),
        }
    }

    if !failures.is_empty() {
        bail!("strict Tensvode manifest verification failed: {}", failures.join("; "));
    }
    Ok(observed)
}

/// Validate assistant-proposed tool calls in strict mode:
/// non-empty unique `id`, non-empty `name`, and complete valid JSON object `arguments`.
pub fn validate_strict_tool_calls(calls: &[ToolCall]) -> Result<()> {
    let mut seen_ids = BTreeSet::new();
    for (idx, call) in calls.iter().enumerate() {
        let id = call.id.trim();
        if id.is_empty() {
            bail!("strict tool protocol rejected tool_calls[{idx}]: missing tool_call_id");
        }
        if !seen_ids.insert(id.to_owned()) {
            bail!("strict tool protocol rejected duplicate tool_call_id '{id}'");
        }
        if call.name.trim().is_empty() {
            bail!("strict tool protocol rejected tool_calls[{idx}] (id='{id}'): empty function name");
        }
        let parsed: Value = serde_json::from_str(&call.arguments).map_err(|err| {
            anyhow::anyhow!(
                "strict tool protocol rejected malformed JSON arguments for tool_call_id '{id}' ({}): {err}",
                call.name
            )
        })?;
        if !parsed.is_object() {
            bail!(
                "strict tool protocol rejected non-object JSON arguments for tool_call_id '{id}' ({})",
                call.name
            );
        }
    }
    Ok(())
}

/// Validate 1-to-1 correlation between `assistant.tool_calls` and `role=tool` messages
/// before sending tool backfill back to Tensvode. Out-of-order multi-tool results are
/// accepted and matched by exact `tool_call_id`; missing, duplicate, or unknown IDs fail closed.
pub fn validate_strict_tool_history(messages: &[ChatMessage]) -> Result<()> {
    let mut open_call_ids: BTreeSet<String> = BTreeSet::new();
    let mut returned_call_ids: BTreeSet<String> = BTreeSet::new();

    for (idx, msg) in messages.iter().enumerate() {
        if msg.role == "assistant"
            && let Ok(doc) = serde_json::from_str::<Value>(&msg.content)
            && let Some(raw_calls) = doc.get("tool_calls").and_then(Value::as_array)
            && !raw_calls.is_empty()
        {
            for call in raw_calls {
                let id = call
                    .get("id")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        anyhow::anyhow!("strict tool history rejected messages[{idx}]: assistant tool_call missing id")
                    })?;
                if !open_call_ids.insert(id.to_owned()) {
                    bail!("strict tool history rejected duplicate assistant tool_call_id '{id}'");
                }
            }
        } else if msg.role == "tool" {
            let doc: Value = serde_json::from_str(&msg.content).map_err(|err| {
                anyhow::anyhow!("strict tool history rejected non-JSON role=tool payload at messages[{idx}]: {err}")
            })?;
            let id = doc
                .get("tool_call_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    anyhow::anyhow!("strict tool history rejected messages[{idx}]: role=tool missing tool_call_id")
                })?;
            if !open_call_ids.contains(id) {
                bail!("strict tool history rejected unmatched role=tool tool_call_id '{id}'");
            }
            if !returned_call_ids.insert(id.to_owned()) {
                bail!("strict tool history rejected duplicate role=tool backfill for tool_call_id '{id}'");
            }
        }
    }
    Ok(())
}

/// Returns `true` if `text` contains at least one visible non-whitespace character after
/// stripping ANSI CSI/OSC escape sequences (safe for multibyte UTF-8 including CJK, Georgian, emoji).
#[must_use]
pub fn has_visible_character(text: &str) -> bool {
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\x1b' {
            match chars.peek().copied() {
                Some('[') => {
                    let _ = chars.next();
                    for c in chars.by_ref() {
                        if ('@'..='~').contains(&c) {
                            break;
                        }
                    }
                }
                Some(']') => {
                    let _ = chars.next();
                    while let Some(c) = chars.next() {
                        if c == '\x07' {
                            break;
                        }
                        if c == '\x1b' && chars.peek() == Some(&'\\') {
                            let _ = chars.next();
                            break;
                        }
                    }
                }
                _ => {}
            }
            continue;
        }
        if !ch.is_control() && !ch.is_whitespace() {
            return true;
        }
    }
    false
}

/// Compute SHA-256 hex digest of a byte slice.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    hex::encode(digest)
}

/// Canonical JSON SHA-256 digest (sorts object keys recursively) for argument comparison.
#[must_use]
pub fn canonical_json_sha256(raw: &str) -> String {
    serde_json::from_str::<Value>(raw).map_or_else(
        |_| sha256_hex(raw.as_bytes()),
        |val| {
            let mut buf = String::new();
            write_canonical_json(&mut buf, &val);
            sha256_hex(buf.as_bytes())
        },
    )
}

fn write_canonical_json(out: &mut String, val: &Value) {
    match val {
        Value::Object(map) => {
            let sorted: BTreeMap<&str, &Value> = map.iter().map(|(k, v)| (k.as_str(), v)).collect();
            out.push('{');
            for (idx, (k, v)) in sorted.into_iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                if let Ok(encoded_key) = serde_json::to_string(k) {
                    out.push_str(&encoded_key);
                }
                out.push(':');
                write_canonical_json(out, v);
            }
            out.push('}');
        }
        Value::Array(items) => {
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_canonical_json(out, item);
            }
            out.push(']');
        }
        other => {
            if let Ok(encoded) = serde_json::to_string(other) {
                out.push_str(&encoded);
            }
        }
    }
}

fn hash_chat_messages(messages: &[ChatMessage]) -> String {
    let mut hasher = Sha256::new();
    for msg in messages {
        hasher.update(msg.role.as_bytes());
        hasher.update([0u8]);
        hasher.update(msg.content.as_bytes());
        hasher.update([0xffu8]);
    }
    hex::encode(hasher.finalize())
}

fn hash_tool_specs(tools: &[ToolSpec]) -> String {
    let mut hasher = Sha256::new();
    for spec in tools {
        hasher.update(spec.name.as_bytes());
        hasher.update([0u8]);
        hasher.update(spec.description.as_bytes());
        hasher.update([0u8]);
        let mut canon = String::new();
        write_canonical_json(&mut canon, &spec.parameters);
        hasher.update(canon.as_bytes());
        hasher.update([0xffu8]);
    }
    hex::encode(hasher.finalize())
}
