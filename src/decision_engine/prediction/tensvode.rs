//! Tensvode JEV System-1 decision endpoint adapter (`POST /v1/decisions`) with graceful
//! first-token `logprobs` fallback (`POST /v1/completions`) for generic OpenAI-compatible
//! deciders.
//!
//! Aligns with Tensvode Phase 1 Track T4 (`tv serve /v1/decisions`) and PRX's `decision_endpoint`
//! contract:
//! - Supports bounded System-1 decision queries (`for_me`, `done`, `interrupt`, `risky`, `stale`,
//!   `escalate_loops`, and candidate action selection) with calibrated probabilities, Shannon
//!   entropy, and `act_min_confidence` abstention routing.
//! - Maintains strict secret redaction and credential containment parity with `CompatibleHttpBackend`
//!   (no credentials in `Debug` or error strings, URL userinfo redacted, explicit bearer auth only).
//! - Complies with AG-03: never imports chat providers or routes through a chat-completions API.

use std::collections::BTreeMap;
use std::fmt;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::cost::decision_attempt::DecisionUsage;
use crate::cost::decision_attempt::error::{DecisionError, ValidationRule};
use crate::decision_engine::prediction::protocol::{
    ChoiceAnswer, DecisionAnswer, DecisionQuestion, DecisionRequest, DecisionResponse, NoulAnswer, Probability,
    QuestionId, ScoreAnswer,
};
use crate::decision_engine::prediction::wire::{ResponseEnvelope, SystemOneCodec};
use crate::providers::catalog::ResolvedCredential;
use crate::providers::redact_endpoint_userinfo;
use crate::security::redaction::redact_secrets;

/// The adapter's name on the wire envelope.
pub const NAME: &str = "tensvode";

/// Default base URL for a local `tv serve --port 18080` instance.
pub const DEFAULT_BASE: &str = "http://127.0.0.1:18080";

/// Native Tensvode System-1 decisions route under the base URL.
pub const ROUTE: &str = "/v1/decisions";

/// Fallback OpenAI-compatible non-chat route for first-token `logprobs` deciders.
pub const COMPLETIONS_FALLBACK_ROUTE: &str = "/v1/completions";

fn normalized_base_url(endpoint: &str) -> Option<String> {
    let trimmed = endpoint.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return None;
    }
    let parsed = reqwest::Url::parse(trimmed).ok()?;
    if !matches!(parsed.scheme(), "http" | "https") || !parsed.has_host() {
        return None;
    }
    Some(trimmed.to_owned())
}

fn build_versioned_route(endpoint: &str, route: &str) -> Option<String> {
    let base = normalized_base_url(endpoint)?;
    if base.ends_with(route) {
        return Some(base);
    }
    if let Some(stripped) = base.strip_suffix("/v1") {
        return Some(format!("{stripped}{route}"));
    }
    Some(format!("{base}{route}"))
}

fn decisions_endpoint_url(endpoint: &str) -> Option<String> {
    build_versioned_route(endpoint, ROUTE)
}

fn completions_fallback_url(endpoint: &str) -> Option<String> {
    build_versioned_route(endpoint, COMPLETIONS_FALLBACK_ROUTE)
}

/// Default minimum confidence threshold before routing to abstention.
pub const DEFAULT_ACT_MIN_CONFIDENCE: f64 = 0.65;

/// Bounded PRX System-1 decision query categories served by `POST /v1/decisions`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoundedDecisionQueryKind {
    /// Whether an incoming utterance or event is addressed to this agent.
    ForMe,
    /// Whether the current task/turn has sufficient evidence to finish.
    Done,
    /// Whether live execution should be interrupted / yielded immediately.
    Interrupt,
    /// Whether a proposed tool/action carries elevated semantic risk.
    Risky,
    /// Whether cached observations or screen state are stale.
    Stale,
    /// Whether `Inkling-2` / dual-system execution should escalate from Loop 1 to Loop 2..K.
    EscalateLoops,
    /// Multi-option candidate action selection (`score(h, a_i)`).
    CandidateAction,
}

impl BoundedDecisionQueryKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ForMe => "for_me",
            Self::Done => "done",
            Self::Interrupt => "interrupt",
            Self::Risky => "risky",
            Self::Stale => "stale",
            Self::EscalateLoops => "escalate_loops",
            Self::CandidateAction => "candidate_action",
        }
    }

    /// Default binary option labels when callers omit explicit options.
    #[must_use]
    pub fn default_options(self) -> Vec<String> {
        match self {
            Self::ForMe => vec!["for_me".to_owned(), "ignore".to_owned()],
            Self::Done => vec!["done".to_owned(), "continue".to_owned()],
            Self::Interrupt => vec!["interrupt".to_owned(), "keep_running".to_owned()],
            Self::Risky => vec!["risky".to_owned(), "safe".to_owned()],
            Self::Stale => vec!["stale".to_owned(), "fresh".to_owned()],
            Self::EscalateLoops => vec!["escalate".to_owned(), "reflex_stop".to_owned()],
            Self::CandidateAction => vec!["act".to_owned(), "abstain".to_owned()],
        }
    }
}

/// Bounded System-1 decision query sent to `POST /v1/decisions` (or `logprobs` fallback).
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct TensvodeDecisionQuery {
    pub model: String,
    pub query_kind: BoundedDecisionQueryKind,
    pub prompt: String,
    #[serde(default)]
    pub options: Vec<String>,
    #[serde(default = "default_act_min_confidence")]
    pub act_min_confidence: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state: Option<Value>,
}

const fn default_act_min_confidence() -> f64 {
    DEFAULT_ACT_MIN_CONFIDENCE
}

impl fmt::Debug for TensvodeDecisionQuery {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TensvodeDecisionQuery")
            .field("model", &self.model)
            .field("query_kind", &self.query_kind)
            .field("options_len", &self.options.len())
            .field("act_min_confidence", &self.act_min_confidence)
            .field("has_state", &self.state.is_some())
            .finish_non_exhaustive()
    }
}

/// Transport path that served a bounded Tensvode decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecisionServedVia {
    /// Served directly by Tensvode `POST /v1/decisions`.
    DecisionsEndpoint,
    /// Served via graceful fallback to `POST /v1/completions` first-token `logprobs`.
    LogprobsFallback,
}

/// Calibrated bounded decision output returned by [`evaluate_bounded_decision`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TensvodeDecisionResult {
    pub model: String,
    pub query_kind: BoundedDecisionQueryKind,
    pub probs: Vec<f64>,
    pub best_index: usize,
    pub best_option: String,
    pub confidence: f64,
    pub entropy_nats: f64,
    pub should_abstain: bool,
    #[serde(default)]
    pub escalate_loops: bool,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub domain_scores: BTreeMap<String, f64>,
    pub decision_ms: f64,
    pub served_via: DecisionServedVia,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
}

/// Redacted error returned by [`evaluate_bounded_decision`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum TensvodeDecisionError {
    #[error("invalid decision query: {0}")]
    InvalidQuery(String),
    #[error("invalid decision endpoint: {0}")]
    InvalidEndpoint(String),
    #[error("decision transport failed: {0}")]
    Transport(String),
    #[error("decision endpoint returned HTTP {status}")]
    HttpStatus { status: u16 },
    #[error("invalid decision response: {0}")]
    InvalidResponse(String),
}

fn effective_options(query: &TensvodeDecisionQuery) -> Vec<String> {
    if query.options.len() >= 2 {
        query.options.clone()
    } else {
        query.query_kind.default_options()
    }
}

fn shannon_entropy_nats(probs: &[f64]) -> f64 {
    let mut entropy = 0.0_f64;
    for &p in probs {
        if p > 0.0 && p.is_finite() {
            entropy = f64::mul_add(p, -p.ln(), entropy);
        }
    }
    entropy.max(0.0)
}

fn argmax_prob(probs: &[f64]) -> Option<(usize, f64)> {
    let mut best_idx = 0usize;
    let mut best_val = f64::NEG_INFINITY;
    for (idx, &p) in probs.iter().enumerate() {
        if p.is_finite() && p > best_val {
            best_val = p;
            best_idx = idx;
        }
    }
    (best_val.is_finite()).then_some((best_idx, best_val))
}

/// Parse and validate a calibrated `POST /v1/decisions` JSON response body.
pub fn parse_decisions_payload(
    payload: &Value,
    query: &TensvodeDecisionQuery,
    options: &[String],
    fallback_elapsed_ms: f64,
) -> Result<TensvodeDecisionResult, TensvodeDecisionError> {
    let probs_arr = payload
        .get("probs")
        .and_then(Value::as_array)
        .ok_or_else(|| TensvodeDecisionError::InvalidResponse("missing 'probs' array".to_owned()))?;
    if probs_arr.len() != options.len() {
        return Err(TensvodeDecisionError::InvalidResponse(format!(
            "probs length {} does not match options length {}",
            probs_arr.len(),
            options.len()
        )));
    }
    let mut probs = Vec::with_capacity(probs_arr.len());
    let mut sum = 0.0_f64;
    for item in probs_arr {
        let p = item
            .as_f64()
            .ok_or_else(|| TensvodeDecisionError::InvalidResponse("non-numeric entry in 'probs'".to_owned()))?;
        if !p.is_finite() || !(0.0..=1.0).contains(&p) {
            return Err(TensvodeDecisionError::InvalidResponse(format!(
                "probability out of [0, 1]: {p}"
            )));
        }
        probs.push(p);
        sum += p;
    }
    if (sum - 1.0).abs() > 1e-3 {
        return Err(TensvodeDecisionError::InvalidResponse(format!(
            "probabilities sum to {sum:.6}, outside 1.0 +/- 1e-3"
        )));
    }

    let (computed_best_idx, computed_conf) = argmax_prob(&probs)
        .ok_or_else(|| TensvodeDecisionError::InvalidResponse("empty probability vector".to_owned()))?;
    let best_index = payload
        .get("best_index")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .filter(|&idx| idx < options.len())
        .unwrap_or(computed_best_idx);
    let confidence = payload
        .get("confidence")
        .and_then(Value::as_f64)
        .filter(|c| c.is_finite() && (0.0..=1.0).contains(c))
        .unwrap_or(computed_conf);
    let entropy_nats = payload
        .get("entropy_nats")
        .and_then(Value::as_f64)
        .filter(|e| e.is_finite() && *e >= 0.0)
        .unwrap_or_else(|| shannon_entropy_nats(&probs));
    let server_abstain = payload.get("should_abstain").and_then(Value::as_bool).unwrap_or(false);
    let should_abstain = server_abstain || confidence < query.act_min_confidence;
    let escalate_loops = payload
        .get("escalate_loops")
        .and_then(Value::as_bool)
        .unwrap_or(should_abstain);
    let decision_ms = payload
        .get("decision_ms")
        .and_then(Value::as_f64)
        .filter(|ms| ms.is_finite() && *ms >= 0.0)
        .unwrap_or(fallback_elapsed_ms);

    let mut domain_scores = BTreeMap::new();
    if let Some(obj) = payload.get("domain_scores").and_then(Value::as_object) {
        for (k, v) in obj {
            if let Some(score) = v.as_f64()
                && score.is_finite()
            {
                domain_scores.insert(k.clone(), score);
            }
        }
    }

    let best_option = options.get(best_index).cloned().unwrap_or_default();
    let model = payload
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(&query.model)
        .to_owned();

    Ok(TensvodeDecisionResult {
        model,
        query_kind: query.query_kind,
        probs,
        best_index,
        best_option,
        confidence,
        entropy_nats,
        should_abstain,
        escalate_loops,
        domain_scores,
        decision_ms,
        served_via: DecisionServedVia::DecisionsEndpoint,
        request_id: payload
            .get("request_id")
            .or_else(|| payload.get("id"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned),
    })
}

fn option_label_for_index(idx: usize) -> String {
    if idx < 26 {
        char::from(b'A' + u8::try_from(idx).unwrap_or(0)).to_string()
    } else {
        idx.to_string()
    }
}

/// Convert OpenAI-compatible first-token `logprobs` completion response into a calibrated
/// [`TensvodeDecisionResult`] over `options`.
pub fn parse_logprobs_fallback_payload(
    payload: &Value,
    query: &TensvodeDecisionQuery,
    options: &[String],
    elapsed_ms: f64,
) -> Result<TensvodeDecisionResult, TensvodeDecisionError> {
    let choice = payload
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .ok_or_else(|| TensvodeDecisionError::InvalidResponse("fallback response missing choices[0]".to_owned()))?;

    fn accumulate_token_logprob(options: &[String], raw_scores: &mut [f64], token: &str, logprob: f64) -> bool {
        if !logprob.is_finite() {
            return false;
        }
        let norm = token.trim();
        let prob = logprob.exp();
        if !prob.is_finite() || prob < 0.0 {
            return false;
        }
        for (idx, opt) in options.iter().enumerate() {
            let label = option_label_for_index(idx);
            if norm.eq_ignore_ascii_case(&label) || norm.eq_ignore_ascii_case(opt.trim()) {
                if let Some(slot) = raw_scores.get_mut(idx) {
                    *slot += prob;
                    return true;
                }
                break;
            }
        }
        false
    }

    let mut raw_scores = vec![0.0_f64; options.len()];
    let mut matched_any = false;

    // Format A: standard OpenAI `/v1/completions` `choices[0].logprobs.top_logprobs[0]` map.
    if let Some(first_map) = choice
        .get("logprobs")
        .and_then(|lp| lp.get("top_logprobs"))
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .and_then(Value::as_object)
    {
        for (token, lp_val) in first_map {
            if let Some(logprob) = lp_val.as_f64()
                && accumulate_token_logprob(options, &mut raw_scores, token, logprob)
            {
                matched_any = true;
            }
        }
    }

    // Format B: array-of-entries `choices[0].logprobs.content[0].top_logprobs`.
    if !matched_any
        && let Some(top_logprobs) = choice
            .get("logprobs")
            .and_then(|lp| lp.get("content"))
            .and_then(Value::as_array)
            .and_then(|arr| arr.first())
            .and_then(|first| first.get("top_logprobs"))
            .and_then(Value::as_array)
    {
        for entry in top_logprobs {
            let Some(token) = entry.get("token").and_then(Value::as_str) else {
                continue;
            };
            let Some(logprob) = entry.get("logprob").and_then(Value::as_f64) else {
                continue;
            };
            if accumulate_token_logprob(options, &mut raw_scores, token, logprob) {
                matched_any = true;
            }
        }
    }

    if !matched_any {
        // If logprobs did not contain option labels, check direct completion text for a deterministic match.
        let content = choice
            .get("text")
            .and_then(Value::as_str)
            .or_else(|| {
                choice
                    .get("message")
                    .and_then(|m| m.get("content"))
                    .and_then(Value::as_str)
            })
            .map(str::trim)
            .unwrap_or_default();
        for (idx, opt) in options.iter().enumerate() {
            let label = option_label_for_index(idx);
            if content.eq_ignore_ascii_case(&label) || content.eq_ignore_ascii_case(opt.trim()) {
                if let Some(slot) = raw_scores.get_mut(idx) {
                    *slot = 1.0;
                    matched_any = true;
                }
                break;
            }
        }
    }

    if !matched_any {
        return Err(TensvodeDecisionError::InvalidResponse(
            "fallback response contained no recognizable option token in top_logprobs or message content".to_owned(),
        ));
    }

    let total: f64 = raw_scores.iter().sum();
    if !total.is_finite() || total <= 0.0 {
        return Err(TensvodeDecisionError::InvalidResponse(
            "fallback logprobs summed to zero".to_owned(),
        ));
    }
    let probs: Vec<f64> = raw_scores.into_iter().map(|v| v / total).collect();
    let (best_index, confidence) = argmax_prob(&probs)
        .ok_or_else(|| TensvodeDecisionError::InvalidResponse("empty fallback probabilities".to_owned()))?;
    let entropy_nats = shannon_entropy_nats(&probs);
    let should_abstain = confidence < query.act_min_confidence;
    let best_option = options.get(best_index).cloned().unwrap_or_default();
    let model = payload
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(&query.model)
        .to_owned();

    Ok(TensvodeDecisionResult {
        model,
        query_kind: query.query_kind,
        probs,
        best_index,
        best_option,
        confidence,
        entropy_nats,
        should_abstain,
        escalate_loops: should_abstain,
        domain_scores: BTreeMap::new(),
        decision_ms: elapsed_ms,
        served_via: DecisionServedVia::LogprobsFallback,
        request_id: payload
            .get("id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned),
    })
}

fn is_demo_or_tier0_model_id(model_id: &str) -> bool {
    let normalized = model_id.trim().to_ascii_lowercase();
    normalized.contains("tier0") || normalized.contains("demo") || normalized.contains("mock")
}

/// Evaluate a bounded System-1 decision query against a Tensvode `/v1/decisions` endpoint,
/// falling back to first-token `logprobs` on `/v1/completions` when the target endpoint does
/// not implement `/v1/decisions` (`404` / `405` / `501`). Formal evaluation callers must use
/// [`evaluate_bounded_decision_strict`] or pass `allow_completions_fallback = false`.
pub async fn evaluate_bounded_decision(
    client: &reqwest::Client,
    endpoint: &str,
    credential: Option<&ResolvedCredential>,
    query: &TensvodeDecisionQuery,
    timeout: Duration,
) -> Result<TensvodeDecisionResult, TensvodeDecisionError> {
    evaluate_bounded_decision_with_policy(client, endpoint, credential, query, timeout, true).await
}

/// Strictly evaluate a bounded System-1 decision query directly against `POST /v1/decisions`.
/// Never falls back to `/v1/completions` on `404` / `405` / `501`.
pub async fn evaluate_bounded_decision_strict(
    client: &reqwest::Client,
    endpoint: &str,
    credential: Option<&ResolvedCredential>,
    query: &TensvodeDecisionQuery,
    timeout: Duration,
) -> Result<TensvodeDecisionResult, TensvodeDecisionError> {
    evaluate_bounded_decision_with_policy(client, endpoint, credential, query, timeout, false).await
}

/// Evaluate a bounded System-1 decision query with an explicit `/v1/completions` fallback policy.
pub async fn evaluate_bounded_decision_with_policy(
    client: &reqwest::Client,
    endpoint: &str,
    credential: Option<&ResolvedCredential>,
    query: &TensvodeDecisionQuery,
    timeout: Duration,
    allow_completions_fallback: bool,
) -> Result<TensvodeDecisionResult, TensvodeDecisionError> {
    if query.model.trim().is_empty() {
        return Err(TensvodeDecisionError::InvalidQuery(
            "model must not be empty".to_owned(),
        ));
    }
    if query.prompt.trim().is_empty() {
        return Err(TensvodeDecisionError::InvalidQuery(
            "prompt must not be empty".to_owned(),
        ));
    }
    if !query.act_min_confidence.is_finite() || !(0.0..=1.0).contains(&query.act_min_confidence) {
        return Err(TensvodeDecisionError::InvalidQuery(
            "act_min_confidence must be finite within [0.0, 1.0]".to_owned(),
        ));
    }

    if !allow_completions_fallback && is_demo_or_tier0_model_id(&query.model) {
        return Err(TensvodeDecisionError::InvalidQuery(format!(
            "strict decision evaluation rejects demo/tier0 model '{}'",
            query.model
        )));
    }

    let options = effective_options(query);
    let redacted_base = redact_endpoint_userinfo(endpoint).into_owned();
    let decisions_url = decisions_endpoint_url(endpoint)
        .ok_or_else(|| TensvodeDecisionError::InvalidEndpoint(format!("invalid endpoint URL {redacted_base}")))?;

    let sent_request_id = uuid::Uuid::new_v4().to_string();
    let started = Instant::now();
    let mut body = json!({
        "model": query.model,
        "query_kind": query.query_kind.as_str(),
        "prompt": query.prompt,
        "options": options,
        "act_min_confidence": query.act_min_confidence,
    });
    if let Some(ref state) = query.state
        && let Some(obj) = body.as_object_mut()
    {
        obj.insert("state".to_owned(), state.clone());
    }

    let mut req = client
        .post(&decisions_url)
        .timeout(timeout)
        .header("x-tv-request-id", &sent_request_id)
        .json(&body);
    if let Some(api_key) = credential.and_then(ResolvedCredential::api_key) {
        req = req.bearer_auth(api_key);
    }

    let resp = req.send().await.map_err(|err| {
        TensvodeDecisionError::Transport(redact_secrets(&format!(
            "POST /v1/decisions failed: {}",
            err.without_url()
        )))
    })?;
    let status = resp.status().as_u16();
    let echoed_header_req_id = resp
        .headers()
        .get("x-tv-request-id")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    if resp.status().is_success() {
        let payload: Value = resp
            .json()
            .await
            .map_err(|err| TensvodeDecisionError::InvalidResponse(redact_secrets(&err.to_string())))?;
        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        let mut parsed = parse_decisions_payload(&payload, query, &options, elapsed_ms)?;
        let effective_req_id = echoed_header_req_id.or_else(|| parsed.request_id.clone());
        if !allow_completions_fallback {
            match effective_req_id.as_deref() {
                None => {
                    return Err(TensvodeDecisionError::InvalidResponse(
                        "strict /v1/decisions response missing x-tv-request-id echo".to_owned(),
                    ));
                }
                Some(echoed) if echoed != sent_request_id => {
                    return Err(TensvodeDecisionError::InvalidResponse(format!(
                        "strict /v1/decisions x-tv-request-id mismatch: sent '{sent_request_id}', echoed '{echoed}'"
                    )));
                }
                Some(_) => {}
            }
            if is_demo_or_tier0_model_id(&parsed.model) {
                return Err(TensvodeDecisionError::InvalidResponse(format!(
                    "strict /v1/decisions response reported forbidden demo/tier0 model '{}'",
                    parsed.model
                )));
            }
        }
        parsed.request_id = effective_req_id;
        return Ok(parsed);
    }

    // Graceful fallback to first-token logprobs only when explicitly allowed by policy.
    if !allow_completions_fallback || !matches!(status, 404 | 405 | 501) {
        return Err(TensvodeDecisionError::HttpStatus { status });
    }

    let fallback_url = completions_fallback_url(endpoint)
        .ok_or_else(|| TensvodeDecisionError::InvalidEndpoint(format!("invalid fallback URL {redacted_base}")))?;
    let option_lines: Vec<String> = options
        .iter()
        .enumerate()
        .map(|(idx, opt)| format!("{}: {opt}", option_label_for_index(idx)))
        .collect();
    let fallback_prompt = format!(
        "System-1 decision head. Reply with ONLY the single letter option label.\nquery_kind={}\n{}\nOptions:\n{}\nAnswer: ",
        query.query_kind.as_str(),
        query.prompt,
        option_lines.join("\n")
    );
    let fallback_body = json!({
        "model": query.model,
        "prompt": fallback_prompt,
        "temperature": 0.0,
        "max_tokens": 1,
        "logprobs": options.len().clamp(2, 20),
        "stream": false
    });

    let mut fb_req = client.post(&fallback_url).timeout(timeout).json(&fallback_body);
    if let Some(api_key) = credential.and_then(ResolvedCredential::api_key) {
        fb_req = fb_req.bearer_auth(api_key);
    }
    let fb_resp = fb_req.send().await.map_err(|err| {
        TensvodeDecisionError::Transport(redact_secrets(&format!(
            "POST /v1/completions fallback failed: {}",
            err.without_url()
        )))
    })?;
    let fb_status = fb_resp.status().as_u16();
    if !fb_resp.status().is_success() {
        return Err(TensvodeDecisionError::HttpStatus { status: fb_status });
    }
    let fb_payload: Value = fb_resp
        .json()
        .await
        .map_err(|err| TensvodeDecisionError::InvalidResponse(redact_secrets(&err.to_string())))?;
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    parse_logprobs_fallback_payload(&fb_payload, query, &options, elapsed_ms)
}

/// Decode a Tensvode `/v1/decisions` HTTP response for PRX's `CompatibleHttpBackend` /
/// `SystemOneCodec`.
///
/// Accepts either:
/// 1. Full System-One multi-question wire responses (`{"model": ..., "answers": {...}}`), or
/// 2. Single-question native JEV decision responses (`{"model": ..., "probs": [...]}`),
///    never projecting one flat `probs` vector across multiple questions.
pub fn decode_system_one_response(
    request: &DecisionRequest,
    codec: &SystemOneCodec<'_>,
    body: &[u8],
    envelope: ResponseEnvelope<'_>,
) -> Result<DecisionResponse, DecisionError> {
    decode_system_one_response_inner(request, codec, body, envelope, false)
}

/// Strictly decode a Tensvode `/v1/decisions` response, requiring an explicit non-demo model
/// identifier, non-empty `provider_request_id`, exact candidate cardinality matching, and an
/// explicit `"answers"` map for multi-question requests (forbidding projected/uniform fallbacks).
pub fn decode_system_one_response_strict(
    request: &DecisionRequest,
    codec: &SystemOneCodec<'_>,
    body: &[u8],
    envelope: ResponseEnvelope<'_>,
) -> Result<DecisionResponse, DecisionError> {
    decode_system_one_response_inner(request, codec, body, envelope, true)
}

fn decode_system_one_response_inner(
    request: &DecisionRequest,
    codec: &SystemOneCodec<'_>,
    body: &[u8],
    envelope: ResponseEnvelope<'_>,
    strict: bool,
) -> Result<DecisionResponse, DecisionError> {
    if strict && envelope.provider_request_id.is_none_or(|s| s.trim().is_empty()) {
        return Err(DecisionError::InvalidResponse(ValidationRule::Malformed));
    }
    let parsed: Value =
        serde_json::from_slice(body).map_err(|_| DecisionError::InvalidResponse(ValidationRule::Malformed))?;
    if parsed.get("answers").is_some() {
        let decoded = codec.decode_response(body, envelope)?;
        if strict && is_demo_or_tier0_model_id(&decoded.resolved_model) {
            return Err(DecisionError::InvalidResponse(ValidationRule::Malformed));
        }
        return Ok(decoded);
    }
    // Flat `probs` payloads only specify one question; never project across multi-question batches.
    if request.questions().len() != 1 {
        return Err(DecisionError::InvalidResponse(ValidationRule::Malformed));
    }
    let probs_arr = parsed
        .get("probs")
        .and_then(Value::as_array)
        .ok_or(DecisionError::InvalidResponse(ValidationRule::Malformed))?;
    if probs_arr.is_empty() {
        return Err(DecisionError::InvalidResponse(ValidationRule::Malformed));
    }
    let mut probs = Vec::with_capacity(probs_arr.len());
    let mut sum = 0.0_f64;
    for entry in probs_arr {
        let Some(p) = entry.as_f64() else {
            return Err(DecisionError::InvalidResponse(ValidationRule::Malformed));
        };
        if !p.is_finite() || !(0.0..=1.0).contains(&p) {
            return Err(DecisionError::InvalidResponse(ValidationRule::ProbabilityRange));
        }
        probs.push(p);
        sum += p;
    }
    if (sum - 1.0).abs() > 1e-3 {
        return Err(DecisionError::InvalidResponse(ValidationRule::ProbabilitySum));
    }
    let p_positive = probs.first().copied().unwrap_or(0.5).clamp(0.0, 1.0);
    let body_model = parsed
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let model = if strict {
        let explicit = body_model.ok_or(DecisionError::InvalidResponse(ValidationRule::Malformed))?;
        if is_demo_or_tier0_model_id(explicit) {
            return Err(DecisionError::InvalidResponse(ValidationRule::Malformed));
        }
        explicit.to_owned()
    } else {
        body_model.or_else(|| request.model()).unwrap_or("tensvode").to_owned()
    };

    let mut answers: BTreeMap<QuestionId, DecisionAnswer> = BTreeMap::new();
    for (qid, question) in request.questions() {
        let answer = project_probs_to_question(question, &probs, p_positive)?;
        answers.insert(qid.clone(), answer);
    }
    let response_sha256: [u8; 32] = {
        use sha2::{Digest as _, Sha256};
        Sha256::digest(body).into()
    };
    let raw_bytes = u32::try_from(body.len()).unwrap_or(u32::MAX);
    Ok(DecisionResponse {
        backend: envelope.backend.to_owned(),
        resolved_model: model,
        provider_request_id: envelope.provider_request_id.map(str::to_owned),
        answers,
        usage: DecisionUsage::default(),
        elapsed_ms: envelope.elapsed_ms,
        response_sha256,
        raw_bytes,
    })
}

fn project_probs_to_question(
    question: &DecisionQuestion,
    probs: &[f64],
    p_positive: f64,
) -> Result<DecisionAnswer, DecisionError> {
    match question {
        DecisionQuestion::Noul { .. } => {
            if probs.len() != 2 {
                return Err(DecisionError::InvalidResponse(ValidationRule::Malformed));
            }
            Ok(DecisionAnswer::Noul(NoulAnswer {
                probability_true: Probability::new(p_positive)?,
            }))
        }
        DecisionQuestion::Choice { criteria, .. } => {
            let mut map = BTreeMap::new();
            let count = criteria.len();
            if count == 0 || probs.len() != count {
                return Err(DecisionError::InvalidResponse(ValidationRule::Malformed));
            }
            let mut weights: Vec<f64> = probs.to_vec();
            let total: f64 = weights.iter().sum();
            if !total.is_finite() || total <= 0.0 {
                return Err(DecisionError::InvalidResponse(ValidationRule::ProbabilitySum));
            }
            for w in &mut weights {
                *w /= total;
            }
            let mut best_opt = None;
            let mut best_p = -1.0_f64;
            for (opt_id, &w) in criteria.keys().zip(weights.iter()) {
                let p = Probability::new(w)?;
                if w > best_p {
                    best_p = w;
                    best_opt = Some(opt_id.clone());
                }
                map.insert(opt_id.clone(), p);
            }
            let chosen = best_opt.ok_or(DecisionError::InvalidResponse(ValidationRule::Malformed))?;
            Ok(DecisionAnswer::Choice(ChoiceAnswer {
                chosen,
                confidence: Probability::new(best_p.clamp(0.0, 1.0))?,
                probabilities: map,
            }))
        }
        DecisionQuestion::Score { levels, .. } => {
            let count = levels.len();
            if count == 0 || probs.len() != count {
                return Err(DecisionError::InvalidResponse(ValidationRule::Malformed));
            }
            let mut weights = probs.to_vec();
            let total: f64 = weights.iter().sum();
            if !total.is_finite() || total <= 0.0 {
                return Err(DecisionError::InvalidResponse(ValidationRule::ProbabilitySum));
            }
            for w in &mut weights {
                *w /= total;
            }
            let mut distribution = Vec::with_capacity(count);
            let mut expected = 0.0_f64;
            let mut max_p = 0.0_f64;
            for (idx, &w) in weights.iter().enumerate() {
                let p = Probability::new(w)?;
                expected = (idx as f64).mul_add(w, expected);
                if w > max_p {
                    max_p = w;
                }
                distribution.push(p);
            }
            Ok(DecisionAnswer::Score(ScoreAnswer {
                distribution,
                expected,
                legend: levels.clone(),
                confidence: Probability::new(max_p.clamp(0.0, 1.0))?,
            }))
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::*;
    use crate::config::schema::decision_engine::{BackendKind, BackendLocality, BackendSelection};
    use crate::decision_engine::prediction::compatible_http::HttpDecisionTransports;
    use crate::decision_engine::prediction::factory::{DecisionBackendFactory, FactoryDeps};
    use crate::decision_engine::prediction::http::DecisionHttp;
    use crate::decision_engine::prediction::protocol::{GlobalQuestion, RequestLimits, RequestParts, StructuredValue};
    use crate::providers::catalog::CatalogView;
    use crate::security::runtime_key::DecisionKey;
    use axum::extract::State;
    use axum::http::StatusCode;
    use axum::routing::post;
    use axum::{Json, Router};
    use std::sync::Arc;
    use tokio::net::TcpListener;

    #[derive(Clone)]
    struct MockDecisionServer {
        decisions_status: StatusCode,
        decisions_payload: Value,
        completions_payload: Value,
        required_bearer: Option<String>,
        echo_request_id: bool,
        override_echo_request_id: Option<String>,
    }

    async fn spawn_server(state: MockDecisionServer) -> (u16, tokio::task::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let shared = Arc::new(state);
        let app = Router::new()
            .route(
                "/v1/decisions",
                post(
                    |State(st): State<Arc<MockDecisionServer>>,
                     headers: axum::http::HeaderMap,
                     Json(_req): Json<Value>| async move {
                        let mut resp_headers = axum::http::HeaderMap::new();
                        if st.echo_request_id {
                            let echoed = st.override_echo_request_id.clone().or_else(|| {
                                headers
                                    .get("x-tv-request-id")
                                    .and_then(|v| v.to_str().ok())
                                    .map(ToOwned::to_owned)
                            });
                            if let Some(val) = echoed
                                && let Ok(hv) = axum::http::HeaderValue::from_str(&val)
                            {
                                resp_headers.insert(axum::http::HeaderName::from_static("x-tv-request-id"), hv);
                            }
                        }
                        if let Some(ref expected) = st.required_bearer {
                            let ok = headers
                                .get(axum::http::header::AUTHORIZATION)
                                .and_then(|v| v.to_str().ok())
                                == Some(format!("Bearer {expected}").as_str());
                            if !ok {
                                return (
                                    StatusCode::UNAUTHORIZED,
                                    resp_headers,
                                    Json(json!({"error": "unauthorized"})),
                                );
                            }
                        }
                        (st.decisions_status, resp_headers, Json(st.decisions_payload.clone()))
                    },
                ),
            )
            .route(
                "/v1/completions",
                post(
                    |State(st): State<Arc<MockDecisionServer>>, Json(_req): Json<Value>| async move {
                        (StatusCode::OK, Json(st.completions_payload.clone()))
                    },
                ),
            )
            .with_state(shared);
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (port, handle)
    }

    fn loopback_decision_client() -> reqwest::Client {
        DecisionHttp::client(
            BackendLocality::Loopback,
            BackendKind::Tensvode,
            Duration::from_secs(5),
            None,
        )
        .unwrap()
    }

    #[tokio::test]
    async fn bounded_decisions_support_all_query_kinds_and_abstention() {
        let (port, handle) = spawn_server(MockDecisionServer {
            decisions_status: StatusCode::OK,
            decisions_payload: json!({
                "model": "inkling-2-mor-8b",
                "probs": [0.58, 0.42],
                "best_index": 0,
                "confidence": 0.58,
                "entropy_nats": 0.6803,
                "should_abstain": false,
                "escalate_loops": false,
                "domain_scores": {"voice_concise": 0.91, "truthfulness": 0.77},
                "decision_ms": 2.4
            }),
            completions_payload: json!({}),
            required_bearer: None,
            echo_request_id: true,
            override_echo_request_id: None,
        })
        .await;
        let client = loopback_decision_client();
        let endpoint = format!("http://127.0.0.1:{port}/v1");

        for kind in [
            BoundedDecisionQueryKind::ForMe,
            BoundedDecisionQueryKind::Done,
            BoundedDecisionQueryKind::Interrupt,
            BoundedDecisionQueryKind::Risky,
            BoundedDecisionQueryKind::Stale,
            BoundedDecisionQueryKind::CandidateAction,
        ] {
            let query = TensvodeDecisionQuery {
                model: "inkling-2-mor-8b".to_owned(),
                query_kind: kind,
                prompt: format!("evaluate {}", kind.as_str()),
                options: vec![],
                act_min_confidence: 0.70,
                state: Some(json!({"turn": 1})),
            };
            let result = evaluate_bounded_decision(&client, &endpoint, None, &query, Duration::from_secs(5))
                .await
                .expect("decision should succeed");
            assert_eq!(result.served_via, DecisionServedVia::DecisionsEndpoint);
            assert!(
                result.should_abstain,
                "confidence 0.58 < act_min_confidence 0.70 must trigger abstention"
            );
            assert_eq!(result.domain_scores.get("voice_concise"), Some(&0.91));
        }

        // Lower threshold below 0.58 allows action without abstention.
        let confident_query = TensvodeDecisionQuery {
            model: "inkling-2-mor-8b".to_owned(),
            query_kind: BoundedDecisionQueryKind::ForMe,
            prompt: "are you talking to me?".to_owned(),
            options: vec!["yes".to_owned(), "no".to_owned()],
            act_min_confidence: 0.50,
            state: None,
        };
        let res = evaluate_bounded_decision(&client, &endpoint, None, &confident_query, Duration::from_secs(5))
            .await
            .unwrap();
        assert!(!res.should_abstain);
        assert_eq!(res.best_option, "yes");
        handle.abort();
    }

    #[tokio::test]
    async fn graceful_fallback_to_first_token_logprobs_on_404() {
        let (port, handle) = spawn_server(MockDecisionServer {
            decisions_status: StatusCode::NOT_FOUND,
            decisions_payload: json!({"error": "not implemented"}),
            completions_payload: json!({
                "id": "cmpl-fb",
                "model": "generic-openai-compat",
                "choices": [{
                    "index": 0,
                    "text": "B",
                    "logprobs": {
                        "tokens": ["B"],
                        "token_logprobs": [-0.105_360_5],
                        "top_logprobs": [{
                            "B": -0.105_360_5,
                            "A": -std::f64::consts::LN_10
                        }]
                    }
                }]
            }),
            required_bearer: None,
            echo_request_id: true,
            override_echo_request_id: None,
        })
        .await;
        let client = loopback_decision_client();
        let endpoint = format!("http://127.0.0.1:{port}/v1");
        let query = TensvodeDecisionQuery {
            model: "generic-openai-compat".to_owned(),
            query_kind: BoundedDecisionQueryKind::CandidateAction,
            prompt: "pick safe action".to_owned(),
            options: vec!["shell_rm".to_owned(), "read_only_check".to_owned()],
            act_min_confidence: 0.70,
            state: None,
        };
        let result = evaluate_bounded_decision(&client, &endpoint, None, &query, Duration::from_secs(5))
            .await
            .expect("should gracefully fall back to first-token logprobs");
        assert_eq!(result.served_via, DecisionServedVia::LogprobsFallback);
        assert_eq!(result.best_index, 1);
        assert_eq!(result.best_option, "read_only_check");
        assert!(result.confidence > 0.85);
        assert!(!result.should_abstain);
        let sum: f64 = result.probs.iter().sum();
        assert!((sum - 1.0).abs() <= 1e-6);
        handle.abort();
    }

    #[tokio::test]
    async fn secret_redaction_and_credential_containment_parity() {
        let (port, handle) = spawn_server(MockDecisionServer {
            decisions_status: StatusCode::OK,
            decisions_payload: json!({
                "model": "inkling-2-mor-8b",
                "probs": [0.9, 0.1],
                "best_index": 0,
                "confidence": 0.9,
                "entropy_nats": 0.325,
                "should_abstain": false,
                "decision_ms": 1.1
            }),
            completions_payload: json!({}),
            required_bearer: Some("tv-secret-token-xyz".to_owned()),
            echo_request_id: true,
            override_echo_request_id: None,
        })
        .await;
        let client = loopback_decision_client();
        let endpoint = format!("http://127.0.0.1:{port}/v1");
        let query = TensvodeDecisionQuery {
            model: "inkling-2-mor-8b".to_owned(),
            query_kind: BoundedDecisionQueryKind::Risky,
            prompt: "check risk with secret sk-ant-api03-secretvalue1234567890".to_owned(),
            options: vec![],
            act_min_confidence: 0.5,
            state: None,
        };

        // Debug omits prompt text so secrets never leak to logs.
        let dbg = format!("{query:?}");
        assert!(
            !dbg.contains("sk-ant-api03-secretvalue1234567890"),
            "prompt leaked in Debug: {dbg}"
        );

        // Missing credential fails with HTTP 401 and leaks no secret.
        let err = evaluate_bounded_decision(&client, &endpoint, None, &query, Duration::from_secs(5))
            .await
            .expect_err("unauthorized without bearer");
        assert_eq!(err, TensvodeDecisionError::HttpStatus { status: 401 });

        // URL userinfo is redacted in invalid endpoint errors.
        let bad_err = evaluate_bounded_decision(
            &client,
            "http://user:super-secret-pass@:invalid-port/v1",
            None,
            &query,
            Duration::from_secs(5),
        )
        .await
        .expect_err("invalid url");
        let rendered = bad_err.to_string();
        assert!(!rendered.contains("super-secret-pass"), "secret leaked: {rendered}");

        // Remote tensvode endpoint is refused unless remote_enabled=true.
        let mut cfg = crate::config::Config::default();
        let b = cfg.decision_engine.backend.get_or_insert_with(Default::default);
        b.kind = BackendSelection::Fixed(BackendKind::Tensvode);
        b.endpoint = "https://cloud-tv.example.com/v1".to_owned();
        b.remote_enabled = false;
        assert!(
            cfg.decision_engine.validate().is_err(),
            "remote tensvode without remote_enabled must fail"
        );

        handle.abort();
    }

    #[tokio::test]
    async fn factory_wires_tensvode_decision_endpoint_and_decodes_response() {
        let (port, handle) = spawn_server(MockDecisionServer {
            decisions_status: StatusCode::OK,
            decisions_payload: json!({
                "model": "inkling-2-mor-8b",
                "probs": [0.82, 0.18],
                "best_index": 0,
                "confidence": 0.82,
                "entropy_nats": 0.47,
                "should_abstain": false,
                "decision_ms": 1.8
            }),
            completions_payload: json!({}),
            required_bearer: None,
            echo_request_id: true,
            override_echo_request_id: None,
        })
        .await;
        let workspace = tempfile::tempdir().unwrap();
        let endpoint = format!("http://127.0.0.1:{port}");
        let mut config = crate::config::Config::default();
        config.workspace_dir = workspace.path().to_path_buf();
        config.config_path = workspace.path().join("config.toml");
        config.decision_engine.enabled = true;
        config.decision_engine.latency_budget_ms = 5_000;
        let backend_cfg = config.decision_engine.backend.get_or_insert_with(Default::default);
        backend_cfg.kind = BackendSelection::Fixed(BackendKind::Tensvode);
        backend_cfg.endpoint = endpoint;
        backend_cfg.model = "inkling-2-mor-8b".to_owned();
        backend_cfg.timeout_ms = 1_000;
        config
            .decision_engine
            .validate()
            .expect("valid tensvode decision config");
        config.providers.models.push(
            serde_json::from_value(json!({
                "provider": "tensvode",
                "model": "inkling-2-mor-8b",
                "operations": ["decision_endpoint"]
            }))
            .unwrap(),
        );

        let catalog = CatalogView::from_config(&config);
        let key = DecisionKey::load_or_create(workspace.path()).unwrap();
        let factory = DecisionBackendFactory::from_config(
            &config,
            FactoryDeps {
                catalog: &catalog,
                key: Some(Arc::clone(&key)),
                transports: &HttpDecisionTransports,
                config_generation: 1,
                events: Arc::new(crate::observability::causal_event::testing::RecordingSink::default()),
            },
        )
        .expect("factory constructs tensvode decision backend");
        assert_eq!(factory.status().order.len(), 1);
        assert_eq!(factory.status().order[0].identity.kind, BackendKind::Tensvode);
        assert_eq!(factory.status().order[0].locality, BackendLocality::Loopback);

        // Verify decode_system_one_response directly against SystemOneCodec.
        let mut questions = BTreeMap::new();
        questions.insert(
            QuestionId::global(GlobalQuestion::EvidenceSufficient),
            DecisionQuestion::Noul {
                instructions: StructuredValue::try_from(json!("Enough evidence?")).unwrap(),
                criteria: None,
            },
        );
        let req = DecisionRequest::seal(
            RequestParts {
                state: StructuredValue::try_from(json!({"goal": "check"})).unwrap(),
                questions,
                model: Some("inkling-2-mor-8b".to_owned()),
                state_fingerprint: "s".to_owned(),
                candidate_set_hash: "c".to_owned(),
                policy_version: Arc::from("p"),
                catalog_generation: "g".to_owned(),
                omitted_questions: Vec::new(),
                approval_pending: false,
            },
            &key,
            Instant::now() + Duration::from_secs(30),
            &RequestLimits::default(),
        )
        .unwrap();
        let codec = SystemOneCodec::new(&req, &key).unwrap();
        let raw_body = serde_json::to_vec(&json!({
            "model": "inkling-2-mor-8b",
            "probs": [0.82, 0.18],
            "confidence": 0.82,
            "should_abstain": false
        }))
        .unwrap();
        let decoded = decode_system_one_response(
            &req,
            &codec,
            &raw_body,
            ResponseEnvelope {
                backend: NAME,
                provider_request_id: Some("tv-req-1"),
                elapsed_ms: 2,
            },
        )
        .expect("native tensvode payload decodes cleanly to DecisionResponse");
        assert_eq!(decoded.backend, NAME);
        assert_eq!(decoded.resolved_model, "inkling-2-mor-8b");
        assert!(
            decoded
                .answers
                .contains_key(&QuestionId::global(GlobalQuestion::EvidenceSufficient))
        );

        handle.abort();
    }

    #[tokio::test]
    async fn strict_decision_forbids_completions_fallback_and_uniform_fabrication() {
        // 1. Strict decision endpoint MUST fail with HTTP 404 instead of falling back to /v1/completions.
        let (port, handle) = spawn_server(MockDecisionServer {
            decisions_status: StatusCode::NOT_FOUND,
            decisions_payload: json!({"error": "not implemented"}),
            completions_payload: json!({
                "id": "cmpl-fb",
                "model": "generic-openai-compat",
                "choices": [{
                    "index": 0,
                    "text": "A",
                    "logprobs": { "top_logprobs": [{ "A": -0.05, "B": -3.0 }] }
                }]
            }),
            required_bearer: None,
            echo_request_id: true,
            override_echo_request_id: None,
        })
        .await;
        let client = loopback_decision_client();
        let endpoint = format!("http://127.0.0.1:{port}/v1");
        let query = TensvodeDecisionQuery {
            model: "ink-s23".to_owned(),
            query_kind: BoundedDecisionQueryKind::ForMe,
            prompt: "strict decision check".to_owned(),
            options: vec!["for_me".to_owned(), "ignore".to_owned()],
            act_min_confidence: 0.5,
            state: None,
        };
        let err = evaluate_bounded_decision_strict(&client, &endpoint, None, &query, Duration::from_secs(5))
            .await
            .expect_err("strict decision mode must reject 404 without /v1/completions fallback");
        assert_eq!(err, TensvodeDecisionError::HttpStatus { status: 404 });
        handle.abort();

        // 2. Choice question with mismatched probs length MUST fail closed (zero uniform 1/count fabrication!).
        let workspace = tempfile::tempdir().unwrap();
        let key = DecisionKey::load_or_create(workspace.path()).unwrap();
        let mut criteria = BTreeMap::new();
        criteria.insert(
            crate::decision_engine::prediction::protocol::OptionId::code("opt_a"),
            StructuredValue::try_from(json!("Option A")).unwrap(),
        );
        criteria.insert(
            crate::decision_engine::prediction::protocol::OptionId::code("opt_b"),
            StructuredValue::try_from(json!("Option B")).unwrap(),
        );
        criteria.insert(
            crate::decision_engine::prediction::protocol::OptionId::code("opt_c"),
            StructuredValue::try_from(json!("Option C")).unwrap(),
        );
        let mut questions = BTreeMap::new();
        questions.insert(
            QuestionId::global(GlobalQuestion::EvidenceSufficient),
            DecisionQuestion::Choice {
                instructions: StructuredValue::try_from(json!("Pick best option")).unwrap(),
                criteria,
            },
        );
        let req = DecisionRequest::seal(
            RequestParts {
                state: StructuredValue::try_from(json!({"goal": "choose"})).unwrap(),
                questions,
                model: Some("ink-s23".to_owned()),
                state_fingerprint: "s".to_owned(),
                candidate_set_hash: "c".to_owned(),
                policy_version: Arc::from("p"),
                catalog_generation: "g".to_owned(),
                omitted_questions: Vec::new(),
                approval_pending: false,
            },
            &key,
            Instant::now() + Duration::from_secs(30),
            &RequestLimits::default(),
        )
        .unwrap();
        let codec = SystemOneCodec::new(&req, &key).unwrap();
        // Server returns 2 probs for a 3-choice question -> MUST fail closed!
        let bad_len_body = serde_json::to_vec(&json!({
            "model": "ink-s23",
            "probs": [0.6, 0.4],
            "confidence": 0.6,
            "should_abstain": false
        }))
        .unwrap();
        assert!(
            decode_system_one_response(
                &req,
                &codec,
                &bad_len_body,
                ResponseEnvelope {
                    backend: NAME,
                    provider_request_id: Some("tv-req-2"),
                    elapsed_ms: 1,
                },
            )
            .is_err(),
            "mismatched probs length must never fabricate uniform 1/count probabilities"
        );

        // 3. decode_system_one_response_strict rejects missing provider_request_id and demo models.
        let valid_3_body = serde_json::to_vec(&json!({
            "model": "ink-s23",
            "probs": [0.7, 0.2, 0.1],
            "confidence": 0.7,
            "should_abstain": false
        }))
        .unwrap();
        assert!(
            decode_system_one_response_strict(
                &req,
                &codec,
                &valid_3_body,
                ResponseEnvelope {
                    backend: NAME,
                    provider_request_id: None,
                    elapsed_ms: 1,
                },
            )
            .is_err(),
            "strict decode must require provider_request_id"
        );
        for forbidden_model in ["tensvode-tier0", "tier0-demo", "local-mock-v1"] {
            let demo_body = serde_json::to_vec(&json!({
                "model": forbidden_model,
                "probs": [0.7, 0.2, 0.1],
                "confidence": 0.7,
                "should_abstain": false
            }))
            .unwrap();
            assert!(
                decode_system_one_response_strict(
                    &req,
                    &codec,
                    &demo_body,
                    ResponseEnvelope {
                        backend: NAME,
                        provider_request_id: Some("tv-req-3"),
                        elapsed_ms: 1,
                    },
                )
                .is_err(),
                "strict decode must reject demo/tier0/mock model `{forbidden_model}`"
            );
        }
        let ok = decode_system_one_response_strict(
            &req,
            &codec,
            &valid_3_body,
            ResponseEnvelope {
                backend: NAME,
                provider_request_id: Some("tv-req-4"),
                elapsed_ms: 1,
            },
        )
        .expect("exact 3-option probs with request_id and real model pass");
        assert_eq!(ok.resolved_model, "ink-s23");

        // 4. Multi-question request with flat `probs` (missing `"answers"`) MUST fail closed!
        let mut multi_questions = BTreeMap::new();
        multi_questions.insert(
            QuestionId::global(GlobalQuestion::EvidenceSufficient),
            DecisionQuestion::Noul {
                instructions: StructuredValue::try_from(json!("Q1")).unwrap(),
                criteria: None,
            },
        );
        multi_questions.insert(
            QuestionId::global(GlobalQuestion::NeedsFreshState),
            DecisionQuestion::Noul {
                instructions: StructuredValue::try_from(json!("Q2")).unwrap(),
                criteria: None,
            },
        );
        let multi_req = DecisionRequest::seal(
            RequestParts {
                state: StructuredValue::try_from(json!({"goal": "multi"})).unwrap(),
                questions: multi_questions,
                model: Some("ink-s23".to_owned()),
                state_fingerprint: "s".to_owned(),
                candidate_set_hash: "c".to_owned(),
                policy_version: Arc::from("p"),
                catalog_generation: "g".to_owned(),
                omitted_questions: Vec::new(),
                approval_pending: false,
            },
            &key,
            Instant::now() + Duration::from_secs(30),
            &RequestLimits::default(),
        )
        .unwrap();
        let multi_codec = SystemOneCodec::new(&multi_req, &key).unwrap();
        let flat_body = serde_json::to_vec(&json!({
            "model": "ink-s23",
            "probs": [0.8, 0.2]
        }))
        .unwrap();
        assert!(
            decode_system_one_response_strict(
                &multi_req,
                &multi_codec,
                &flat_body,
                ResponseEnvelope {
                    backend: NAME,
                    provider_request_id: Some("tv-req-multi"),
                    elapsed_ms: 1,
                },
            )
            .is_err(),
            "strict decode must never project one flat probs vector across multiple questions"
        );

        // 5. evaluate_bounded_decision_strict enforces x-tv-request-id echo and rejects demo models.
        let (no_echo_port, no_echo_h) = spawn_server(MockDecisionServer {
            decisions_status: StatusCode::OK,
            decisions_payload: json!({ "model": "ink-s23", "probs": [0.9, 0.1] }),
            completions_payload: json!({}),
            required_bearer: None,
            echo_request_id: false,
            override_echo_request_id: None,
        })
        .await;
        assert!(
            evaluate_bounded_decision_strict(
                &client,
                &format!("http://127.0.0.1:{no_echo_port}/v1"),
                None,
                &query,
                Duration::from_secs(5),
            )
            .await
            .is_err(),
            "strict /v1/decisions must fail closed when x-tv-request-id echo is omitted"
        );
        no_echo_h.abort();

        let (demo_port, demo_h) = spawn_server(MockDecisionServer {
            decisions_status: StatusCode::OK,
            decisions_payload: json!({ "model": "tensvode-tier0", "probs": [0.9, 0.1] }),
            completions_payload: json!({}),
            required_bearer: None,
            echo_request_id: true,
            override_echo_request_id: None,
        })
        .await;
        assert!(
            evaluate_bounded_decision_strict(
                &client,
                &format!("http://127.0.0.1:{demo_port}/v1"),
                None,
                &query,
                Duration::from_secs(5),
            )
            .await
            .is_err(),
            "strict /v1/decisions must reject tensvode-tier0 / demo model responses"
        );
        demo_h.abort();

        let (ok_port, ok_h) = spawn_server(MockDecisionServer {
            decisions_status: StatusCode::OK,
            decisions_payload: json!({ "model": "ink-s23", "probs": [0.9, 0.1] }),
            completions_payload: json!({}),
            required_bearer: None,
            echo_request_id: true,
            override_echo_request_id: None,
        })
        .await;
        let strict_res = evaluate_bounded_decision_strict(
            &client,
            &format!("http://127.0.0.1:{ok_port}/v1"),
            None,
            &query,
            Duration::from_secs(5),
        )
        .await
        .expect("strict /v1/decisions with echoed x-tv-request-id and real model succeeds");
        assert!(strict_res.request_id.as_deref().is_some_and(|s| !s.is_empty()));
        ok_h.abort();
    }
}
