#![allow(clippy::expect_used, clippy::unwrap_used, clippy::indexing_slicing)]

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use axum::extract::State;
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode};
use axum::response::IntoResponse;
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::StreamExt;
use parking_lot::Mutex;
use serde_json::{Value, json};
use tokio::net::TcpListener;

use super::compatible::{AuthStyle, OpenAiCompatibleProvider};
use super::tensvode_strict::*;
use super::traits::{ChatMessage, ChatRequest, Provider, StreamOptions};
use crate::config::ReliabilityConfig;
use crate::tools::ToolSpec;

fn valid_sha(ch: char) -> String {
    ch.to_string().repeat(64)
}

#[derive(Clone)]
struct StrictTestServerState {
    model_id: String,
    role: String,
    device: String,
    file_sha256: String,
    graph_sha256: String,
    plan_sha256: String,
    param_map_sha256: String,
    tokenizer_sha256: String,
    template_sha256: String,
    jev_head_sha256: String,
    gate_sha256: String,
    calibration_sha256: String,
    quant_codec: String,
    model_generation: u64,
    profile_generation: Arc<AtomicUsize>,
    chat_calls: Arc<AtomicUsize>,
    captured_headers: Arc<Mutex<Vec<BTreeMap<String, String>>>>,
    override_response_id: Option<String>,
    override_echo_req_id: Option<String>,
    override_response_model: Option<String>,
    override_header_file_sha: Option<String>,
    truncate_sse_without_done: bool,
    omit_tool_call_id: bool,
    duplicate_tool_call_ids: bool,
    malformed_tool_args: bool,
    drift_profile_gen_after_first_chat: bool,
}

impl StrictTestServerState {
    fn healthy() -> Self {
        Self {
            model_id: "ink-s23".to_owned(),
            role: "absorbed".to_owned(),
            device: "metal".to_owned(),
            file_sha256: valid_sha('1'),
            graph_sha256: valid_sha('2'),
            plan_sha256: valid_sha('3'),
            param_map_sha256: valid_sha('4'),
            tokenizer_sha256: valid_sha('5'),
            template_sha256: valid_sha('6'),
            jev_head_sha256: valid_sha('7'),
            gate_sha256: valid_sha('8'),
            calibration_sha256: valid_sha('9'),
            quant_codec: "tvq.inkling2.mixed_q4g32_ste_v1".to_owned(),
            model_generation: 0,
            profile_generation: Arc::new(AtomicUsize::new(0)),
            chat_calls: Arc::new(AtomicUsize::new(0)),
            captured_headers: Arc::new(Mutex::new(Vec::new())),
            override_response_id: None,
            override_echo_req_id: None,
            override_response_model: None,
            override_header_file_sha: None,
            truncate_sse_without_done: false,
            omit_tool_call_id: false,
            duplicate_tool_call_ids: false,
            malformed_tool_args: false,
            drift_profile_gen_after_first_chat: false,
        }
    }

    fn approved_manifest_json(&self, port: u16) -> Value {
        json!({
            "schema": "tv.p3.approved-manifest/v1",
            "context_baseline_tokens": 1_048_576,
            "tv_git_commit": "c8c7ece7d1f9b29e9d554ec9543566686f296b8c",
            "prx_git_commit": "091d1da5eed202461dbc8a6879fc095017717d4a",
            "expected_endpoint": format!("http://127.0.0.1:{port}/v1/chat/completions"),
            "expected_provider": "tensvode",
            "expected_model_id": self.model_id,
            "expected_role": self.role,
            "expected_device": self.device,
            "expected_arm": "ND",
            "file_sha256": self.file_sha256,
            "graph_sha256": self.graph_sha256,
            "param_map_sha256": self.param_map_sha256,
            "plan_sha256": self.plan_sha256,
            "quant_codec": self.quant_codec,
            "tokenizer_sha256": self.tokenizer_sha256,
            "template_sha256": self.template_sha256,
            "jev_head_sha256": self.jev_head_sha256,
            "gate_sha256": self.gate_sha256,
            "calibration_sha256": self.calibration_sha256,
            "expected_model_generation": self.model_generation,
            "expected_profile_generation": self.profile_generation.load(Ordering::SeqCst),
            "allowed_devices": ["metal", "cuda", "cpu"],
            "strict_tool_protocol": true,
            "forbid_provider_fallback": true,
            "forbid_auto_retry": true
        })
    }
}

async fn spawn_strict_tv_server(state: StrictTestServerState) -> (u16, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind loopback");
    let port = listener.local_addr().expect("local_addr").port();
    let shared = Arc::new(state);

    let app = Router::new()
        .route(
            "/health",
            get(|State(st): State<Arc<StrictTestServerState>>| async move {
                Json(json!({
                    "status": "ok",
                    "model_id": st.model_id,
                    "executed_backend": st.device,
                    "is_demo_model": false
                }))
            }),
        )
        .route(
            "/v1/models",
            get(|State(st): State<Arc<StrictTestServerState>>| async move {
                let pgen = st.profile_generation.load(Ordering::SeqCst);
                Json(json!({
                    "object": "list",
                    "data": [{
                        "id": st.model_id,
                        "tensvode_identity": {
                            "model_id": st.model_id,
                            "role": st.role,
                            "file_sha256": st.file_sha256,
                            "graph_sha256": st.graph_sha256,
                            "param_map_sha256": st.param_map_sha256,
                            "plan_sha256": st.plan_sha256,
                            "quant_codec": st.quant_codec,
                            "tokenizer_sha256": st.tokenizer_sha256,
                            "template_sha256": st.template_sha256,
                            "jev_head_sha256": st.jev_head_sha256,
                            "gate_sha256": st.gate_sha256,
                            "calibration_sha256": st.calibration_sha256,
                            "model_generation": st.model_generation,
                            "profile_generation": pgen,
                            "context_baseline_tokens": 1_048_576,
                            "executed_backend": st.device,
                            "evaluation_only": false
                        }
                    }]
                }))
            }),
        )
        .route(
            "/v1/tensvode/profile/status",
            get(|State(st): State<Arc<StrictTestServerState>>| async move {
                let pgen = st.profile_generation.load(Ordering::SeqCst);
                Json(json!({
                    "schema": "tv.serve.profile_status.v2",
                    "model_generation": st.model_generation,
                    "profile_generation": pgen,
                    "plan_sha256": st.plan_sha256,
                    "evaluation_only": false
                }))
            }),
        )
        .route(
            "/v1/chat/completions",
            post(
                |State(st): State<Arc<StrictTestServerState>>, headers: HeaderMap, Json(body): Json<Value>| async move {
                    let call_idx = st.chat_calls.fetch_add(1, Ordering::SeqCst) + 1;
                    let mut rec_headers = BTreeMap::new();
                    for (k, v) in &headers {
                        if let Ok(s) = v.to_str() {
                            rec_headers.insert(k.as_str().to_ascii_lowercase(), s.to_owned());
                        }
                    }
                    let req_id = rec_headers
                        .get("x-tv-request-id")
                        .cloned()
                        .unwrap_or_else(|| format!("srv-req-{call_idx}"));
                    st.captured_headers.lock().push(rec_headers);

                    let echoed_req = st.override_echo_req_id.clone().unwrap_or(req_id);
                    let resp_id = st
                        .override_response_id
                        .clone()
                        .unwrap_or_else(|| format!("chatcmpl-{call_idx}"));
                    let resp_model = st.override_response_model.clone().unwrap_or_else(|| st.model_id.clone());
                    let pgen = st.profile_generation.load(Ordering::SeqCst);
                    if st.drift_profile_gen_after_first_chat && call_idx == 1 {
                        st.profile_generation.store(pgen + 1, Ordering::SeqCst);
                    }

                    let mut resp_headers = HeaderMap::new();
                    let pairs = [
                        ("x-tv-request-id", echoed_req),
                        ("x-tv-model-id", resp_model.clone()),
                        ("x-tv-model-role", st.role.clone()),
                        (
                            "x-tv-file-sha256",
                            st.override_header_file_sha
                                .clone()
                                .unwrap_or_else(|| st.file_sha256.clone()),
                        ),
                        ("x-tv-graph-sha256", st.graph_sha256.clone()),
                        ("x-tv-plan-sha256", st.plan_sha256.clone()),
                        ("x-tv-tokenizer-sha256", st.tokenizer_sha256.clone()),
                        ("x-tv-template-sha256", st.template_sha256.clone()),
                        ("x-tv-gate-sha256", st.gate_sha256.clone()),
                        ("x-tv-model-generation", st.model_generation.to_string()),
                        ("x-tv-profile-generation", pgen.to_string()),
                        ("x-tv-device", st.device.clone()),
                    ];
                    for (k, v) in pairs {
                        if let (Ok(hn), Ok(hv)) = (HeaderName::from_bytes(k.as_bytes()), HeaderValue::from_str(&v)) {
                            resp_headers.insert(hn, hv);
                        }
                    }

                    let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
                    let messages = body
                        .get("messages")
                        .and_then(Value::as_array)
                        .cloned()
                        .unwrap_or_default();
                    let has_tool_result = messages
                        .iter()
                        .any(|m| m.get("role").and_then(Value::as_str) == Some("tool"));

                    if !stream {
                        let tool_calls = if st.omit_tool_call_id {
                            Some(json!([{
                                "type": "function",
                                "function": { "name": "read_file", "arguments": "{\"path\":\"a.rs\"}" }
                            }]))
                        } else if st.duplicate_tool_call_ids {
                            Some(json!([
                                { "id": "dup_1", "type": "function", "function": { "name": "read_file", "arguments": "{\"path\":\"a.rs\"}" } },
                                { "id": "dup_1", "type": "function", "function": { "name": "read_file", "arguments": "{\"path\":\"b.rs\"}" } }
                            ]))
                        } else if st.malformed_tool_args {
                            Some(json!([{
                                "id": "call_bad", "type": "function", "function": { "name": "read_file", "arguments": "{\"path\":" }
                            }]))
                        } else {
                            None
                        };
                        let payload = json!({
                            "id": resp_id,
                            "model": resp_model,
                            "choices": [{
                                "message": {
                                    "role": "assistant",
                                    "content": if tool_calls.is_some() { Value::Null } else { json!("non-stream ok") },
                                    "tool_calls": tool_calls
                                }
                            }]
                        });
                        return (StatusCode::OK, resp_headers, Json(payload)).into_response();
                    }

                    let sse_body = if st.truncate_sse_without_done {
                        format!(
                            "data: {{\"id\":\"{resp_id}\",\"model\":\"{resp_model}\",\"choices\":[{{\"delta\":{{\"content\":\"partial\"}}}}]}}\n\n"
                        )
                    } else if body.get("tools").is_some() && !has_tool_result {
                        let id_field = if st.omit_tool_call_id {
                            String::new()
                        } else {
                            "\"id\":\"call_alpha\",".to_owned()
                        };
                        let arg2 = if st.malformed_tool_args {
                            "\"README.md\""
                        } else {
                            "\\\"README.md\\\"}"
                        };
                        format!(
                            "data: {{\"id\":\"{resp_id}\",\"model\":\"{resp_model}\",\"choices\":[{{\"delta\":{{\"role\":\"assistant\"}}}}]}}\n\n\
                             data: {{\"id\":\"{resp_id}\",\"model\":\"{resp_model}\",\"choices\":[{{\"delta\":{{\"tool_calls\":[{{\"index\":0,{id_field}\"type\":\"function\",\"function\":{{\"name\":\"read_file\",\"arguments\":\"{{\\\"path\\\":\"}}}}]}}}}]}}\n\n\
                             data: {{\"id\":\"{resp_id}\",\"model\":\"{resp_model}\",\"choices\":[{{\"delta\":{{\"tool_calls\":[{{\"index\":0,\"function\":{{\"arguments\":\"{arg2}\"}}}}]}}}}]}}\n\n\
                             data: {{\"id\":\"{resp_id}\",\"model\":\"{resp_model}\",\"choices\":[{{\"delta\":{{}},\"finish_reason\":\"tool_calls\"}}]}}\n\n\
                             data: [DONE]\n\n"
                        )
                    } else {
                        // Round 2: emit hidden <think>, ANSI escape, whitespace, then real Georgian + Cyrillic + emoji text.
                        format!(
                            "data: {{\"id\":\"{resp_id}\",\"model\":\"{resp_model}\",\"choices\":[{{\"delta\":{{\"content\":\"<think>secret chain\"}}}}]}}\n\n\
                             data: {{\"id\":\"{resp_id}\",\"model\":\"{resp_model}\",\"choices\":[{{\"delta\":{{\"content\":\"</think>   \\u001b[32m\"}}}}]}}\n\n\
                             data: {{\"id\":\"{resp_id}\",\"model\":\"{resp_model}\",\"choices\":[{{\"delta\":{{\"content\":\"\\u10d2\\u10d0\\u10db\\u10d0\\u10e0\\u10ef\\u10dd\\u10d1\\u10d0 \\u041f\\u0440\\u0438\\u0432\\u0435\\u0442 \\uD83E\\uDD80\"}}}}]}}\n\n\
                             data: {{\"id\":\"{resp_id}\",\"model\":\"{resp_model}\",\"choices\":[{{\"delta\":{{}},\"finish_reason\":\"stop\"}}]}}\n\n\
                             data: [DONE]\n\n"
                        )
                    };
                    (StatusCode::OK, resp_headers, sse_body).into_response()
                },
            ),
        )
        .with_state(shared);

    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (port, handle)
}

#[test]
fn approved_manifest_v1_parsing_and_negative_controls() {
    let st = StrictTestServerState::healthy();
    let raw = serde_json::to_string(&st.approved_manifest_json(18896)).expect("serialize manifest");
    let parsed = TvEvaluationManifest::from_json_str(&raw).expect("valid tv.p3.approved-manifest/v1");
    assert_eq!(parsed.model_id, "ink-s23");
    assert_eq!(parsed.context_baseline_tokens, Some(1_048_576));
    assert_eq!(parsed.model_generation.as_deref(), Some("0"));
    assert_eq!(parsed.profile_generation, Some(0));
    assert_eq!(parsed.allowed_devices, vec!["metal", "cuda", "cpu"]);
    assert_eq!(parsed.forbid_auto_retry, Some(true));
    assert_eq!(parsed.manifest_sha256.len(), 64);

    // Duplicate JSON keys rejected.
    let dup = r#"{"expected_model_id":"ink-s23","expected_model_id":"ink-s23"}"#;
    assert!(TvEvaluationManifest::from_json_str(dup).is_err());

    // Below-1M context baseline rejected.
    let mut low_ctx = st.approved_manifest_json(18896);
    low_ctx["context_baseline_tokens"] = json!(32_768);
    assert!(TvEvaluationManifest::from_json_str(&low_ctx.to_string()).is_err());

    // Unsupported endpoint path (/v1/responses) rejected.
    let mut bad_ep = st.approved_manifest_json(18896);
    bad_ep["expected_endpoint"] = json!("http://127.0.0.1:18896/v1/responses");
    assert!(TvEvaluationManifest::from_json_str(&bad_ep.to_string()).is_err());

    // Non-tensvode provider rejected.
    let mut bad_prov = st.approved_manifest_json(18896);
    bad_prov["expected_provider"] = json!("openai");
    assert!(TvEvaluationManifest::from_json_str(&bad_prov.to_string()).is_err());
}

#[test]
fn strict_route_validation_rejects_endpoint_conflicts_and_fallbacks() {
    let st = StrictTestServerState::healthy();
    let manifest =
        TvEvaluationManifest::from_json_str(&st.approved_manifest_json(18896).to_string()).expect("manifest");
    let clean_rel = ReliabilityConfig::default();

    // Matching base /v1 and manifest /v1/chat/completions succeeds.
    let resolved = validate_strict_tensvode_route(
        "tensvode",
        "ink-s23",
        Some("http://127.0.0.1:18896/v1"),
        Some("http://127.0.0.1:18896/v1/chat/completions"),
        None,
        &manifest,
        &clean_rel,
    )
    .expect("matching route passes");
    assert_eq!(resolved, "http://127.0.0.1:18896/v1");

    // Conflict between config.api_url and PRX_TENSVODE_BASE_URL fails closed.
    assert!(
        validate_strict_tensvode_route(
            "tensvode",
            "ink-s23",
            Some("http://127.0.0.1:18896/v1"),
            Some("http://127.0.0.1:19999/v1"),
            None,
            &manifest,
            &clean_rel,
        )
        .is_err()
    );

    // Conflict with manifest.endpoint fails closed.
    assert!(
        validate_strict_tensvode_route(
            "tensvode",
            "ink-s23",
            Some("http://127.0.0.1:18080/v1"),
            None,
            None,
            &manifest,
            &clean_rel,
        )
        .is_err()
    );

    // Non-empty fallback_providers fails closed.
    let mut with_fallback = ReliabilityConfig::default();
    with_fallback.fallback_providers = vec!["openai".to_owned()];
    assert!(
        validate_strict_tensvode_route(
            "tensvode",
            "ink-s23",
            Some("http://127.0.0.1:18896/v1"),
            None,
            None,
            &manifest,
            &with_fallback,
        )
        .is_err()
    );

    // Non-empty model_fallbacks fails closed.
    let mut with_model_fb = ReliabilityConfig::default();
    with_model_fb
        .model_fallbacks
        .insert("ink-s23".to_owned(), vec!["gpt-4o".to_owned()]);
    assert!(
        validate_strict_tensvode_route(
            "tensvode",
            "ink-s23",
            Some("http://127.0.0.1:18896/v1"),
            None,
            None,
            &manifest,
            &with_model_fb,
        )
        .is_err()
    );

    // Non-tensvode provider fails closed.
    assert!(
        validate_strict_tensvode_route(
            "openai",
            "ink-s23",
            Some("http://127.0.0.1:18896/v1"),
            None,
            None,
            &manifest,
            &clean_rel,
        )
        .is_err()
    );
}

#[test]
fn strict_tool_history_correlation_and_visible_character_filter() {
    // Out-of-order multi-tool results matched by exact tool_call_id MUST pass.
    let assistant_envelope = serde_json::json!({
        "content": null,
        "tool_calls": [
            { "id": "call_a", "name": "read_file", "arguments": "{\"path\":\"a.rs\"}" },
            { "id": "call_b", "name": "read_file", "arguments": "{\"path\":\"b.rs\"}" }
        ]
    })
    .to_string();
    let ok_history = vec![
        ChatMessage::user("read both files"),
        ChatMessage::assistant(assistant_envelope.clone()),
        ChatMessage::tool(json!({"tool_call_id": "call_b", "content": "B"}).to_string()),
        ChatMessage::tool(json!({"tool_call_id": "call_a", "content": "A"}).to_string()),
    ];
    validate_strict_tool_history(&ok_history).expect("out-of-order exact ID match passes");

    // Duplicate tool_call_id fails closed.
    let dup_history = vec![
        ChatMessage::user("read both"),
        ChatMessage::assistant(assistant_envelope.clone()),
        ChatMessage::tool(json!({"tool_call_id": "call_a", "content": "A1"}).to_string()),
        ChatMessage::tool(json!({"tool_call_id": "call_a", "content": "A2"}).to_string()),
    ];
    assert!(validate_strict_tool_history(&dup_history).is_err());

    // Unmatched tool_call_id fails closed.
    let wrong_id = vec![
        ChatMessage::user("read both"),
        ChatMessage::assistant(assistant_envelope.clone()),
        ChatMessage::tool(json!({"tool_call_id": "call_unknown", "content": "X"}).to_string()),
    ];
    assert!(validate_strict_tool_history(&wrong_id).is_err());

    // Missing tool_call_id fails closed.
    let missing_id = vec![
        ChatMessage::user("read both"),
        ChatMessage::assistant(assistant_envelope),
        ChatMessage::tool("raw text without tool_call_id"),
    ];
    assert!(validate_strict_tool_history(&missing_id).is_err());

    // Visibility filter ignores ANSI, whitespace, and control chars; detects multibyte UTF-8.
    assert!(!has_visible_character(""));
    assert!(!has_visible_character("   \n\t\r "));
    assert!(!has_visible_character("\x1b[32m  \x1b[0m"));
    let multibyte_ideograph: String = [0x4F60_u32, 0x597D].into_iter().filter_map(char::from_u32).collect();
    assert!(has_visible_character(
        "\x1b[32m\u{10d2}\u{10d0}\u{10db}\u{10d0}\u{10e0}\u{10ef}\u{10dd}\u{10d1}\u{10d0}\x1b[0m"
    ));
    assert!(has_visible_character(&multibyte_ideograph));
    assert!(has_visible_character("\u{1f980}"));
}

#[tokio::test]
async fn live_strict_streaming_tool_backfill_and_prx_jsonl_receipts() {
    let state = StrictTestServerState::healthy();
    let captured = Arc::clone(&state.captured_headers);
    let (port, handle) = spawn_strict_tv_server(state.clone()).await;

    let tmp = tempfile::tempdir().expect("tempdir");
    let manifest_path = tmp.path().join("approved.json");
    let receipt_path = tmp.path().join("prx.jsonl");
    std::fs::write(
        &manifest_path,
        serde_json::to_string_pretty(&state.approved_manifest_json(port)).expect("json"),
    )
    .expect("write manifest");

    let eval = StrictTvEvalSession::build(
        &ChatEvaluationOptions {
            require_tv_manifest: Some(manifest_path),
            receipt_out: Some(receipt_path.clone()),
            evaluation_case: Some("case-strict-001".to_owned()),
        },
        "tensvode",
        "ink-s23",
        Some(&format!("http://127.0.0.1:{port}/v1")),
        &ReliabilityConfig::default(),
    )
    .expect("build eval session")
    .expect("active session");
    eval.begin_turn(Some("sess-01"), "turn-01");

    let provider = OpenAiCompatibleProvider::new(
        "tensvode",
        &format!("http://127.0.0.1:{port}/v1"),
        Some("tv-local"),
        AuthStyle::Bearer,
    );
    let tool_spec = ToolSpec {
        name: "read_file".to_owned(),
        description: "Read a file".to_owned(),
        parameters: json!({"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}),
    };

    // Round 1 (streaming tool call only -> first_visible_text MUST stay None!).
    let r1_messages = vec![ChatMessage::user("Read README.md")];
    let r1_chunks: Vec<_> = scope_tv_eval_session(Some(Arc::clone(&eval)), async {
        provider
            .stream_chat_with_history(
                &r1_messages,
                "ink-s23",
                0.0,
                StreamOptions::new(true).with_tools(vec![tool_spec.clone()]),
            )
            .collect()
            .await
    })
    .await;
    assert!(
        r1_chunks.iter().all(Result::is_ok),
        "round 1 stream must succeed: {r1_chunks:?}"
    );

    // Record simulated tool execution round.
    let t_start = eval.elapsed_us();
    eval.record_tool_round(
        t_start,
        eval.elapsed_us().saturating_add(50),
        vec![ReceiptToolResultSummary {
            call_id: "call_alpha".to_owned(),
            name: "read_file".to_owned(),
            canonical_args_sha256: canonical_json_sha256(r#"{"path":"README.md"}"#),
            executed: true,
            succeeded: true,
            result_sha256: sha256_hex(b"readme-content"),
            elapsed_us: 50,
            backfill_request_id: None,
        }],
    );

    // Round 2 (streaming backfill with <think> + ANSI + Georgian/CJK/emoji -> visible TTFT recorded).
    let assistant_msg = json!({
        "content": null,
        "tool_calls": [{ "id": "call_alpha", "name": "read_file", "arguments": "{\"path\":\"README.md\"}" }]
    })
    .to_string();
    let r2_messages = vec![
        ChatMessage::user("Read README.md"),
        ChatMessage::assistant(assistant_msg),
        ChatMessage::tool(json!({"tool_call_id": "call_alpha", "content": "readme-content"}).to_string()),
    ];
    let r2_chunks: Vec<_> = scope_tv_eval_session(Some(Arc::clone(&eval)), async {
        provider
            .stream_chat_with_history(
                &r2_messages,
                "ink-s23",
                0.0,
                StreamOptions::new(true).with_tools(vec![tool_spec]),
            )
            .collect()
            .await
    })
    .await;
    assert!(
        r2_chunks.iter().all(Result::is_ok),
        "round 2 stream must succeed: {r2_chunks:?}"
    );

    // Round 3 (non-streaming chat -> stream=false, non_stream_response_ms present, ttft_ms=None).
    let non_stream_resp = scope_tv_eval_session(Some(Arc::clone(&eval)), async {
        provider
            .chat(
                ChatRequest {
                    messages: &[ChatMessage::user("ping")],
                    tools: None,
                },
                "ink-s23",
                0.0,
            )
            .await
    })
    .await
    .expect("non-streaming chat succeeds");
    assert_eq!(non_stream_resp.text.as_deref(), Some("non-stream ok"));

    let visible_reply = "\u{10d2}\u{10d0}\u{10db}\u{10d0}\u{10e0}\u{10ef}\u{10dd}\u{10d1}\u{10d0} \u{041f}\u{0440}\u{0438}\u{0432}\u{0435}\u{0442} \u{1f980}";
    eval.note_terminal_visible_text(visible_reply);
    eval.record_turn_summary(Some(visible_reply), "completed", Some(0), None);
    handle.abort();

    // Verify outbound correlation headers sent on every physical request.
    let hdrs = captured.lock().clone();
    assert_eq!(hdrs.len(), 3);
    for h in &hdrs {
        assert!(h.get("x-tv-request-id").is_some_and(|v| !v.is_empty()));
        assert_eq!(
            h.get("x-tv-evaluation-case").map(String::as_str),
            Some("case-strict-001")
        );
        assert_eq!(h.get("x-tv-expected-model").map(String::as_str), Some("ink-s23"));
        assert_eq!(h.get("x-tv-expected-model-generation").map(String::as_str), Some("0"));
        assert_eq!(h.get("x-tv-expected-profile-generation").map(String::as_str), Some("0"));
    }
    assert_ne!(hdrs[0].get("x-tv-request-id"), hdrs[1].get("x-tv-request-id"));

    // Parse every prx.jsonl line and assert schema + monotonic clocks + tool-only null TTFT.
    let raw_lines = std::fs::read_to_string(&receipt_path).expect("read prx.jsonl");
    let lines: Vec<PrxEvalReceiptLine> = raw_lines
        .lines()
        .map(|l| serde_json::from_str(l).expect("parse prx.jsonl line"))
        .collect();
    assert_eq!(
        lines.len(),
        5,
        "expected 3 requests + 1 tool_execution + 1 turn_summary"
    );
    for line in &lines {
        assert_eq!(line.schema, PRX_EVAL_RECEIPT_SCHEMA_V1);
        assert_eq!(line.case_id.as_deref(), Some("case-strict-001"));
    }
    // Request 1: tool-only streaming -> t_first_visible_text_ns MUST be None, clocks.ttft_ms MUST be None.
    assert_eq!(lines[0].record_kind, "request");
    assert_eq!(lines[0].stream, Some(true));
    assert_eq!(lines[0].t_first_visible_text_ns, None);
    assert_eq!(lines[0].clocks.ttft_ms, None);
    assert!(lines[0].t_first_tool_delta_ns.is_some());
    assert!(lines[0].t_tool_args_done_ns.is_some());
    assert_eq!(lines[0].tool_calls.len(), 1);
    assert_eq!(lines[0].tool_calls[0].call_id, "call_alpha");
    assert!(lines[0].observed_headers.is_some());
    // Request 2: visible text streaming -> t_first_visible_text_ns & ttft_ms MUST be Some.
    assert_eq!(lines[2].record_kind, "request");
    assert_eq!(lines[2].stream, Some(true));
    assert!(lines[2].t_first_visible_text_ns.is_some());
    assert!(lines[2].clocks.ttft_ms.is_some());
    assert_eq!(lines[2].clocks.non_stream_response_ms, None);
    // Request 3: non-streaming -> stream=false, non_stream_response_ms Some, ttft_ms None.
    assert_eq!(lines[3].record_kind, "request");
    assert_eq!(lines[3].stream, Some(false));
    assert_eq!(lines[3].clocks.ttft_ms, None);
    assert!(lines[3].clocks.non_stream_response_ms.is_some());
    // Turn summary carries exit_code=0 and backfilled follow_up_request_id.
    assert_eq!(lines[4].record_kind, "turn_summary");
    assert_eq!(lines[4].exit_code, Some(0));
    assert!(lines[4].process_exit_ns.is_some());
    assert_eq!(lines[4].tool_calls.len(), 1);
    assert_eq!(lines[4].tool_calls[0].follow_up_request_id, lines[2].request_id);
}

#[tokio::test]
async fn live_strict_negative_controls_fail_closed_before_tools() {
    // 1. Tampered file_sha256 fails closed BEFORE /v1/chat/completions is ever invoked.
    {
        let mut st = StrictTestServerState::healthy();
        let chat_calls = Arc::clone(&st.chat_calls);
        let manifest_val = st.approved_manifest_json(0);
        st.file_sha256 = valid_sha('f'); // server has different weight hash!
        let (port, handle) = spawn_strict_tv_server(st).await;

        let mut m = manifest_val;
        m["expected_endpoint"] = json!(format!("http://127.0.0.1:{port}/v1/chat/completions"));
        let tmp = tempfile::tempdir().expect("tempdir");
        let mp = tmp.path().join("approved.json");
        std::fs::write(&mp, m.to_string()).expect("write");
        let eval = StrictTvEvalSession::build(
            &ChatEvaluationOptions {
                require_tv_manifest: Some(mp),
                receipt_out: None,
                evaluation_case: None,
            },
            "tensvode",
            "ink-s23",
            Some(&format!("http://127.0.0.1:{port}/v1")),
            &ReliabilityConfig::default(),
        )
        .expect("build")
        .expect("active");
        let provider = OpenAiCompatibleProvider::new(
            "tensvode",
            &format!("http://127.0.0.1:{port}/v1"),
            Some("tv-local"),
            AuthStyle::Bearer,
        );
        let err = scope_tv_eval_session(Some(eval), async {
            provider
                .chat(
                    ChatRequest {
                        messages: &[ChatMessage::user("hi")],
                        tools: None,
                    },
                    "ink-s23",
                    0.0,
                )
                .await
        })
        .await
        .expect_err("tampered file_sha256 must fail closed");
        assert!(err.to_string().contains("file_sha256_mismatch"), "err={err}");
        assert_eq!(
            chat_calls.load(Ordering::SeqCst),
            0,
            "inference endpoint must never be called after handshake failure"
        );
        handle.abort();
    }

    // 2. Mid-turn profile_generation drift fails round 2 before inference.
    {
        let mut st = StrictTestServerState::healthy();
        st.drift_profile_gen_after_first_chat = true;
        let chat_calls = Arc::clone(&st.chat_calls);
        let (port, handle) = spawn_strict_tv_server(st.clone()).await;
        let tmp = tempfile::tempdir().expect("tempdir");
        let mp = tmp.path().join("approved.json");
        let mut m = st.approved_manifest_json(port);
        // Clear expected_profile_generation in manifest so mid-turn pinning alone catches the drift!
        m.as_object_mut().expect("obj").remove("expected_profile_generation");
        std::fs::write(&mp, m.to_string()).expect("write");
        let eval = StrictTvEvalSession::build(
            &ChatEvaluationOptions {
                require_tv_manifest: Some(mp),
                receipt_out: None,
                evaluation_case: None,
            },
            "tensvode",
            "ink-s23",
            Some(&format!("http://127.0.0.1:{port}/v1")),
            &ReliabilityConfig::default(),
        )
        .expect("build")
        .expect("active");
        eval.begin_turn(Some("s"), "t");
        let provider = OpenAiCompatibleProvider::new(
            "tensvode",
            &format!("http://127.0.0.1:{port}/v1"),
            Some("tv-local"),
            AuthStyle::Bearer,
        );
        let _r1 = scope_tv_eval_session(Some(Arc::clone(&eval)), async {
            provider
                .chat(
                    ChatRequest {
                        messages: &[ChatMessage::user("r1")],
                        tools: None,
                    },
                    "ink-s23",
                    0.0,
                )
                .await
        })
        .await
        .expect("round 1 passes");
        let r2_err = scope_tv_eval_session(Some(eval), async {
            provider
                .chat(
                    ChatRequest {
                        messages: &[ChatMessage::user("r2")],
                        tools: None,
                    },
                    "ink-s23",
                    0.0,
                )
                .await
        })
        .await
        .expect_err("mid-turn profile_generation drift must fail round 2");
        assert!(
            r2_err.to_string().contains("profile_generation drifted"),
            "err={r2_err}"
        );
        assert_eq!(chat_calls.load(Ordering::SeqCst), 1);
        handle.abort();
    }

    // 3. Response header tamper (`x-tv-file-sha256` mismatch), replayed response ID, missing tool_call.id, truncated SSE.
    for (label, mutate) in [
        (
            "header_file_sha_tamper",
            Box::new(|st: &mut StrictTestServerState| st.override_header_file_sha = Some(valid_sha('e')))
                as Box<dyn Fn(&mut StrictTestServerState)>,
        ),
        (
            "echo_req_id_mismatch",
            Box::new(|st: &mut StrictTestServerState| st.override_echo_req_id = Some("wrong-req-id".to_owned())),
        ),
        (
            "response_model_mismatch",
            Box::new(|st: &mut StrictTestServerState| st.override_response_model = Some("other-model".to_owned())),
        ),
        (
            "omit_tool_call_id",
            Box::new(|st: &mut StrictTestServerState| st.omit_tool_call_id = true),
        ),
        (
            "duplicate_tool_call_ids",
            Box::new(|st: &mut StrictTestServerState| st.duplicate_tool_call_ids = true),
        ),
        (
            "malformed_tool_args",
            Box::new(|st: &mut StrictTestServerState| st.malformed_tool_args = true),
        ),
    ] {
        let mut st = StrictTestServerState::healthy();
        mutate(&mut st);
        let (port, handle) = spawn_strict_tv_server(st.clone()).await;
        let tmp = tempfile::tempdir().expect("tempdir");
        let mp = tmp.path().join("approved.json");
        std::fs::write(&mp, st.approved_manifest_json(port).to_string()).expect("write");
        let eval = StrictTvEvalSession::build(
            &ChatEvaluationOptions {
                require_tv_manifest: Some(mp),
                receipt_out: None,
                evaluation_case: None,
            },
            "tensvode",
            "ink-s23",
            Some(&format!("http://127.0.0.1:{port}/v1")),
            &ReliabilityConfig::default(),
        )
        .expect("build")
        .expect("active");
        let provider = OpenAiCompatibleProvider::new(
            "tensvode",
            &format!("http://127.0.0.1:{port}/v1"),
            Some("tv-local"),
            AuthStyle::Bearer,
        );
        let res = scope_tv_eval_session(Some(eval), async {
            provider
                .chat(
                    ChatRequest {
                        messages: &[ChatMessage::user("test")],
                        tools: None,
                    },
                    "ink-s23",
                    0.0,
                )
                .await
        })
        .await;
        assert!(res.is_err(), "negative control `{label}` must fail closed");
        handle.abort();
    }

    // 4. Replayed response `id` across two attempts fails closed even when `x-tv-request-id` echoes uniquely.
    {
        let mut st = StrictTestServerState::healthy();
        st.override_response_id = Some("chatcmpl-static-replay".to_owned());
        let (port, handle) = spawn_strict_tv_server(st.clone()).await;
        let tmp = tempfile::tempdir().expect("tempdir");
        let mp = tmp.path().join("approved.json");
        std::fs::write(&mp, st.approved_manifest_json(port).to_string()).expect("write");
        let eval = StrictTvEvalSession::build(
            &ChatEvaluationOptions {
                require_tv_manifest: Some(mp),
                receipt_out: None,
                evaluation_case: None,
            },
            "tensvode",
            "ink-s23",
            Some(&format!("http://127.0.0.1:{port}/v1")),
            &ReliabilityConfig::default(),
        )
        .expect("build")
        .expect("active");
        let provider = OpenAiCompatibleProvider::new(
            "tensvode",
            &format!("http://127.0.0.1:{port}/v1"),
            Some("tv-local"),
            AuthStyle::Bearer,
        );
        scope_tv_eval_session(Some(Arc::clone(&eval)), async {
            provider
                .chat(
                    ChatRequest {
                        messages: &[ChatMessage::user("first")],
                        tools: None,
                    },
                    "ink-s23",
                    0.0,
                )
                .await
        })
        .await
        .expect("first attempt passes");
        let replay_err = scope_tv_eval_session(Some(eval), async {
            provider
                .chat(
                    ChatRequest {
                        messages: &[ChatMessage::user("second")],
                        tools: None,
                    },
                    "ink-s23",
                    0.0,
                )
                .await
        })
        .await
        .expect_err("replayed response id must fail closed");
        assert!(
            replay_err.to_string().contains("replayed response identifier"),
            "err={replay_err}"
        );
        handle.abort();
    }

    // 5. Truncated SSE stream without [DONE] or finish_reason fails closed.
    {
        let mut st = StrictTestServerState::healthy();
        st.truncate_sse_without_done = true;
        let (port, handle) = spawn_strict_tv_server(st.clone()).await;
        let tmp = tempfile::tempdir().expect("tempdir");
        let mp = tmp.path().join("approved.json");
        std::fs::write(&mp, st.approved_manifest_json(port).to_string()).expect("write");
        let eval = StrictTvEvalSession::build(
            &ChatEvaluationOptions {
                require_tv_manifest: Some(mp),
                receipt_out: None,
                evaluation_case: None,
            },
            "tensvode",
            "ink-s23",
            Some(&format!("http://127.0.0.1:{port}/v1")),
            &ReliabilityConfig::default(),
        )
        .expect("build")
        .expect("active");
        let provider = OpenAiCompatibleProvider::new(
            "tensvode",
            &format!("http://127.0.0.1:{port}/v1"),
            Some("tv-local"),
            AuthStyle::Bearer,
        );
        let chunks: Vec<_> = scope_tv_eval_session(Some(eval), async {
            provider
                .stream_chat_with_history(&[ChatMessage::user("hi")], "ink-s23", 0.0, StreamOptions::new(true))
                .collect()
                .await
        })
        .await;
        assert!(
            chunks.iter().any(Result::is_err),
            "truncated SSE without [DONE] or finish_reason must fail closed"
        );
        handle.abort();
    }
}
