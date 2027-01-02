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
    empty_tool_args_sse: bool,
    strip_all_tv_headers: bool,
    omit_echo_req_id: bool,
    omit_file_sha_header: bool,
    hold_sse_open_after_first_chunk: bool,
    drift_profile_gen_after_first_chat: bool,
    omit_tensvode_identity: bool,
    force_http_status: Option<u16>,
    return_malformed_json: bool,
    return_empty_choices: bool,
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
            empty_tool_args_sse: false,
            strip_all_tv_headers: false,
            omit_echo_req_id: false,
            omit_file_sha_header: false,
            hold_sse_open_after_first_chunk: false,
            drift_profile_gen_after_first_chat: false,
            omit_tensvode_identity: false,
            force_http_status: None,
            return_malformed_json: false,
            return_empty_choices: false,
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
                let legacy_resident = format!("{}-resident", st.device);
                let mut entry = json!({
                    "id": st.model_id,
                    // Mirror real Tensvode legacy top-level fields that must NOT shadow `tensvode_identity`.
                    "backend": legacy_resident,
                    "executed_backend": legacy_resident,
                    "generation_id": "legacy-shadow-gen",
                    "base_sha256": valid_sha('0'),
                    "compose_graph_sha256": valid_sha('0'),
                });
                if !st.omit_tensvode_identity
                    && let Some(obj) = entry.as_object_mut()
                {
                    obj.insert(
                        "tensvode_identity".to_owned(),
                        json!({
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
                        }),
                    );
                }
                Json(json!({
                    "object": "list",
                    "data": [entry]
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
                    if !st.strip_all_tv_headers {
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
                            if st.omit_echo_req_id && k == "x-tv-request-id" {
                                continue;
                            }
                            if st.omit_file_sha_header && k == "x-tv-file-sha256" {
                                continue;
                            }
                            if let (Ok(hn), Ok(hv)) = (HeaderName::from_bytes(k.as_bytes()), HeaderValue::from_str(&v))
                            {
                                resp_headers.insert(hn, hv);
                            }
                        }
                    }

                    if let Some(status_code) = st.force_http_status {
                        let status = StatusCode::from_u16(status_code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
                        return (
                            status,
                            resp_headers,
                            Json(json!({ "error": { "message": "forced upstream failure" } })),
                        )
                            .into_response();
                    }

                    if st.return_malformed_json {
                        return (StatusCode::OK, resp_headers, "not-valid-json{").into_response();
                    }

                    if st.return_empty_choices {
                        return (
                            StatusCode::OK,
                            resp_headers,
                            Json(json!({
                                "id": resp_id,
                                "model": resp_model,
                                "choices": []
                            })),
                        )
                            .into_response();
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

                    if st.hold_sse_open_after_first_chunk {
                        let first_chunk = format!(
                            "data: {{\"id\":\"{resp_id}\",\"model\":\"{resp_model}\",\"choices\":[{{\"delta\":{{\"content\":\"partial \"}}}}]}}\n\n"
                        );
                        let body_stream = futures_util::stream::once(async move {
                            Ok::<_, std::io::Error>(first_chunk)
                        })
                        .chain(futures_util::stream::once(async move {
                            tokio::time::sleep(std::time::Duration::from_secs(30)).await;
                            Ok::<_, std::io::Error>("data: [DONE]\n\n".to_owned())
                        }));
                        return (StatusCode::OK, resp_headers, axum::body::Body::from_stream(body_stream))
                            .into_response();
                    }

                    let sse_body = if st.truncate_sse_without_done {
                        format!(
                            "data: {{\"id\":\"{resp_id}\",\"model\":\"{resp_model}\",\"choices\":[{{\"delta\":{{\"content\":\"partial\"}}}}]}}\n\n"
                        )
                    } else if st.empty_tool_args_sse {
                        format!(
                            "data: {{\"id\":\"{resp_id}\",\"model\":\"{resp_model}\",\"choices\":[{{\"delta\":{{\"tool_calls\":[{{\"index\":0,\"id\":\"call_empty\",\"type\":\"function\",\"function\":{{\"name\":\"read_file\",\"arguments\":\"\"}}}}]}}}}]}}\n\n\
                             data: {{\"id\":\"{resp_id}\",\"model\":\"{resp_model}\",\"choices\":[{{\"delta\":{{}},\"finish_reason\":\"tool_calls\"}}]}}\n\n\
                             data: [DONE]\n\n"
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
        &[],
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
            &[],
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
            &[],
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
            &[],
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
            &[],
        )
        .is_err()
    );

    // Non-empty config.model_routes fails closed (prevents RouterProvider escape).
    let escape_route = vec![crate::config::ModelRouteConfig {
        settings: crate::config::model_settings::ModelSettings::default(),
        hint: "fast".to_owned(),
        provider: "openai".to_owned(),
        model: "gpt-4o".to_owned(),
        api_key: None,
        credential_ref: None,
    }];
    assert!(
        validate_strict_tensvode_route(
            "tensvode",
            "ink-s23",
            Some("http://127.0.0.1:18896/v1"),
            None,
            None,
            &manifest,
            &clean_rel,
            &escape_route,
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
            &[],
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

    // Partial multi-tool backfill (missing call_b result) MUST fail closed.
    let partial_backfill = vec![
        ChatMessage::user("read both"),
        ChatMessage::assistant(assistant_envelope.clone()),
        ChatMessage::tool(json!({"tool_call_id": "call_a", "content": "A"}).to_string()),
    ];
    assert!(validate_strict_tool_history(&partial_backfill).is_err());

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
        &[],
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

    // Verify `<think>` filtering and non-latching `t_final_visible_ns` on streamed Turn 1 (req 1 tool-only + req 2 answer).
    eval.note_stream_visible_delta("<think>hidden thoughts</think>");
    eval.note_stream_visible_delta("first ");
    tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    let visible_reply = "\u{10d2}\u{10d0}\u{10db}\u{10d0}\u{10e0}\u{10ef}\u{10dd}\u{10d1}\u{10d0} \u{041f}\u{0440}\u{0438}\u{0432}\u{0435}\u{0442} \u{1f980}";
    let raw_reply_with_think = format!("<think>internal chain</think>{visible_reply}");
    eval.note_terminal_visible_text(&raw_reply_with_think);
    eval.record_turn_summary(Some(&raw_reply_with_think), "completed", Some(0), None)
        .expect("flush turn-01 prx.jsonl receipts");

    // Turn 2: Round 3 (non-streaming chat -> stream=false, non_stream_response_ms present, ttft_ms=None).
    eval.begin_turn(Some("sess-01"), "turn-02");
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
    eval.note_terminal_visible_text("non-stream ok");
    eval.record_turn_summary(Some("non-stream ok"), "completed", Some(0), None)
        .expect("flush turn-02 prx.jsonl receipt");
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

    // Mirror TV's exact `PrxTurnReceiptV1` struct (non-Optional required fields + u64 model_generation)
    // to prove 100% cross-repo deserialization & verifier compatibility.
    #[derive(serde::Deserialize)]
    struct TvCompatObservedHeaders {
        model_generation: Option<u64>,
        profile_generation: Option<u64>,
        file_sha256: Option<String>,
        graph_sha256: Option<String>,
        plan_sha256: Option<String>,
        device: Option<String>,
    }
    #[derive(serde::Deserialize)]
    struct TvCompatToolCall {
        call_id: String,
        #[allow(dead_code)]
        name: String,
        #[allow(dead_code)]
        args_sha256: String,
        executed: bool,
        result_sha256: String,
        follow_up_request_id: Option<String>,
    }
    #[derive(serde::Deserialize)]
    struct TvCompatPrxTurnReceiptV1 {
        schema: String,
        #[allow(dead_code)]
        run_id: String,
        session_id: String,
        turn_id: String,
        attempt_id: String,
        request_id: String,
        case_id: String,
        arm: String,
        provider: String,
        model_id: String,
        endpoint: String,
        stream: bool,
        messages_sha256: String,
        tools_schema_sha256: String,
        t_submit_ns: u64,
        t_request_send_ns: u64,
        t_first_visible_text_ns: Option<u64>,
        t_first_tool_delta_ns: Option<u64>,
        t_tool_args_done_ns: Option<u64>,
        t_tool_exec_done_ns: Option<u64>,
        t_final_visible_ns: Option<u64>,
        #[allow(dead_code)]
        t_ready_ns: Option<u64>,
        #[allow(dead_code)]
        process_start_ns: Option<u64>,
        process_exit_ns: Option<u64>,
        tool_calls: Vec<TvCompatToolCall>,
        observed_headers: TvCompatObservedHeaders,
        answer_sha256: String,
        terminal_state: String,
        exit_code: i32,
        retry_count: u64,
        fallback_count: u64,
    }

    let raw_lines = std::fs::read_to_string(&receipt_path).expect("read prx.jsonl");
    let lines: Vec<PrxEvalReceiptLine> = raw_lines
        .lines()
        .map(|l| serde_json::from_str(l).expect("parse prx.jsonl line"))
        .collect();
    let tv_lines: Vec<TvCompatPrxTurnReceiptV1> = raw_lines
        .lines()
        .map(|l| serde_json::from_str(l).expect("must deserialize into TV PrxTurnReceiptV1"))
        .collect();
    assert_eq!(
        lines.len(),
        3,
        "expected exactly 1 row per physical HTTP request_id (3 total, zero duplicates)"
    );
    let expected_endpoint = format!("http://127.0.0.1:{port}/v1/chat/completions");
    let mut seen_req_ids = std::collections::BTreeSet::new();
    for row in &tv_lines {
        assert_eq!(row.schema, PRX_EVAL_RECEIPT_SCHEMA_V1);
        assert_eq!(row.case_id, "case-strict-001");
        assert_eq!(row.arm, "ND");
        assert_eq!(row.provider, "tensvode");
        assert_eq!(row.model_id, "ink-s23");
        assert_eq!(row.endpoint, expected_endpoint);
        assert_ne!(row.session_id, "");
        assert_ne!(row.turn_id, "");
        assert_ne!(row.attempt_id, "");
        assert_ne!(row.messages_sha256, "");
        assert_ne!(row.tools_schema_sha256, "");
        assert_ne!(row.answer_sha256, "");
        assert_eq!(row.terminal_state, "completed");
        assert_eq!(row.exit_code, 0);
        assert_eq!(row.retry_count, 0);
        assert_eq!(row.fallback_count, 0);
        assert!(row.t_request_send_ns >= row.t_submit_ns);
        if let Some(fin) = row.t_final_visible_ns {
            assert!(fin >= row.t_submit_ns);
        }
        assert!(row.process_exit_ns.is_some());
        assert_eq!(row.observed_headers.model_generation, Some(0));
        assert_eq!(row.observed_headers.profile_generation, Some(0));
        assert_eq!(
            row.observed_headers.file_sha256.as_deref(),
            Some(state.file_sha256.as_str())
        );
        assert_eq!(
            row.observed_headers.graph_sha256.as_deref(),
            Some(state.graph_sha256.as_str())
        );
        assert_eq!(
            row.observed_headers.plan_sha256.as_deref(),
            Some(state.plan_sha256.as_str())
        );
        assert_eq!(row.observed_headers.device.as_deref(), Some("metal"));
        assert!(
            seen_req_ids.insert(row.request_id.clone()),
            "duplicate request_id `{}` in prx.jsonl",
            row.request_id
        );
    }
    // Request 1: tool-only streaming -> t_first_visible_text_ns AND t_final_visible_ns MUST both stay None
    // (CONTRACT-ALIGN.md §4.4 / p3_verifier is_intermediate_tool_round), clocks.ttft_ms MUST be None,
    // and tool call MUST be executed with real result_sha256 and non-self-referencing follow_up_request_id == req_2.
    assert!(tv_lines[0].stream);
    assert_eq!(tv_lines[0].t_first_visible_text_ns, None);
    assert_eq!(
        tv_lines[0].t_final_visible_ns, None,
        "intermediate tool-only round must preserve t_final_visible_ns = None"
    );
    assert_eq!(lines[0].clocks.ttft_ms, None);
    assert!(tv_lines[0].t_first_tool_delta_ns.is_some());
    assert!(tv_lines[0].t_tool_args_done_ns.is_some());
    assert!(
        tv_lines[0]
            .t_tool_exec_done_ns
            .is_some_and(|done| done >= tv_lines[0].t_submit_ns)
    );
    assert_eq!(tv_lines[0].tool_calls.len(), 1);
    assert_eq!(tv_lines[0].tool_calls[0].call_id, "call_alpha");
    assert!(tv_lines[0].tool_calls[0].executed);
    assert_eq!(tv_lines[0].tool_calls[0].result_sha256, sha256_hex(b"readme-content"));
    assert_eq!(
        tv_lines[0].tool_calls[0].follow_up_request_id.as_deref(),
        Some(tv_lines[1].request_id.as_str())
    );
    assert_ne!(
        tv_lines[0].tool_calls[0].follow_up_request_id.as_deref(),
        Some(tv_lines[0].request_id.as_str())
    );
    // Request 2: visible text streaming -> t_first_visible_text_ns & ttft_ms MUST be Some,
    // t_final_visible_ns MUST strictly advance past t_first_visible_text_ns (not latched at TTFT!),
    // and answer_sha256 MUST hash `<think>`-stripped visible text only.
    assert!(tv_lines[1].stream);
    let r2_first = tv_lines[1].t_first_visible_text_ns.expect("r2 ttft");
    let r2_final = tv_lines[1].t_final_visible_ns.expect("r2 final visible");
    assert!(
        r2_final > r2_first,
        "t_final_visible_ns ({r2_final}) must exceed TTFT ({r2_first})"
    );
    assert_eq!(tv_lines[1].answer_sha256, sha256_hex(visible_reply.as_bytes()));
    assert!(lines[1].clocks.ttft_ms.is_some());
    assert_eq!(lines[1].clocks.non_stream_response_ms, None);
    // Request 3: non-streaming -> stream=false, t_final_visible_ns Some, non_stream_response_ms Some, ttft_ms None.
    assert!(!tv_lines[2].stream);
    assert!(
        tv_lines[2]
            .t_final_visible_ns
            .is_some_and(|fin| fin >= tv_lines[2].t_submit_ns)
    );
    assert_eq!(lines[2].clocks.ttft_ms, None);
    assert!(lines[2].clocks.non_stream_response_ms.is_some());
    assert_eq!(tv_lines[2].answer_sha256, sha256_hex(b"non-stream ok"));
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
            &[],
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
            &[],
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
            "strip_all_tv_headers",
            Box::new(|st: &mut StrictTestServerState| st.strip_all_tv_headers = true),
        ),
        (
            "omit_echo_req_id",
            Box::new(|st: &mut StrictTestServerState| st.omit_echo_req_id = true),
        ),
        (
            "omit_file_sha_header",
            Box::new(|st: &mut StrictTestServerState| st.omit_file_sha_header = true),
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
            &[],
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
            &[],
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
            &[],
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

    // 6. SSE missing x-tv-* headers MUST fail closed BEFORE emitting any text delta chunk!
    {
        let mut st = StrictTestServerState::healthy();
        st.strip_all_tv_headers = true;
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
            &[],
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
        assert_eq!(chunks.len(), 1, "must fail on first item before streaming deltas");
        assert!(chunks[0].is_err(), "missing x-tv-* SSE headers must fail immediately");
        handle.abort();
    }

    // 7. Strict SSE empty tool arguments (`""`) MUST fail closed instead of rewriting to `"{}"`.
    {
        let mut st = StrictTestServerState::healthy();
        st.empty_tool_args_sse = true;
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
            &[],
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
            "empty strict SSE tool arguments must fail closed"
        );
        handle.abort();
    }

    // 8. Dropping an active mid-flight SSE stream early (C09 cancel) MUST persist a `"cancelled"` prx.jsonl receipt.
    {
        let mut st = StrictTestServerState::healthy();
        st.hold_sse_open_after_first_chunk = true;
        let (port, handle) = spawn_strict_tv_server(st.clone()).await;
        let tmp = tempfile::tempdir().expect("tempdir");
        let mp = tmp.path().join("approved.json");
        let rp = tmp.path().join("cancel.prx.jsonl");
        std::fs::write(&mp, st.approved_manifest_json(port).to_string()).expect("write");
        let eval = StrictTvEvalSession::build(
            &ChatEvaluationOptions {
                require_tv_manifest: Some(mp),
                receipt_out: Some(rp.clone()),
                evaluation_case: Some("C09".to_owned()),
            },
            "tensvode",
            "ink-s23",
            Some(&format!("http://127.0.0.1:{port}/v1")),
            &ReliabilityConfig::default(),
            &[],
        )
        .expect("build")
        .expect("active");
        eval.begin_turn(Some("s-cancel"), "t-cancel");
        let provider = OpenAiCompatibleProvider::new(
            "tensvode",
            &format!("http://127.0.0.1:{port}/v1"),
            Some("tv-local"),
            AuthStyle::Bearer,
        );
        scope_tv_eval_session(Some(Arc::clone(&eval)), async {
            let mut stream = provider.stream_chat_with_history(
                &[ChatMessage::user("cancel me")],
                "ink-s23",
                0.0,
                StreamOptions::new(true),
            );
            // Read only one chunk and drop the stream to simulate cancellation.
            let _ = stream.next().await;
            drop(stream);
        })
        .await;
        tokio::time::sleep(std::time::Duration::from_millis(60)).await;
        let raw = std::fs::read_to_string(&rp).expect("cancelled receipt must exist");
        let rows: Vec<PrxEvalReceiptLine> = raw
            .lines()
            .map(|l| serde_json::from_str(l).expect("valid receipt"))
            .collect();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].terminal_state, "cancelled");
        assert_eq!(rows[0].exit_code, 1);
        handle.abort();
    }

    // 9. Auxiliary chat_with_tools in strict mode rejects missing tool_call.id (no UUID fabrication)
    //    and unwritable --receipt-out fails closed on record_turn_summary.
    {
        let mut st = StrictTestServerState::healthy();
        st.omit_tool_call_id = true;
        let (port, handle) = spawn_strict_tv_server(st.clone()).await;
        let tmp = tempfile::tempdir().expect("tempdir");
        let mp = tmp.path().join("approved.json");
        std::fs::write(&mp, st.approved_manifest_json(port).to_string()).expect("write");
        let eval = StrictTvEvalSession::build(
            &ChatEvaluationOptions {
                require_tv_manifest: Some(mp),
                receipt_out: Some(tmp.path().to_path_buf()), // directory path -> write must fail closed!
                evaluation_case: Some("case-io".to_owned()),
            },
            "tensvode",
            "ink-s23",
            Some(&format!("http://127.0.0.1:{port}/v1")),
            &ReliabilityConfig::default(),
            &[],
        )
        .expect("build")
        .expect("active");
        let provider = OpenAiCompatibleProvider::new(
            "tensvode",
            &format!("http://127.0.0.1:{port}/v1"),
            Some("tv-local"),
            AuthStyle::Bearer,
        );
        let err = scope_tv_eval_session(Some(Arc::clone(&eval)), async {
            provider
                .chat_with_tools(&[ChatMessage::user("hi")], &[], "ink-s23", 0.0)
                .await
        })
        .await
        .expect_err("strict chat_with_tools must reject missing tool_call.id");
        assert!(err.to_string().contains("missing server-assigned id"), "err={err}");
        assert!(
            eval.record_turn_summary(Some("done"), "completed", Some(0), None)
                .is_err(),
            "unwritable --receipt-out path must fail closed"
        );
        handle.abort();
    }

    // 10. Non-completed turn summary keeps t_final_visible_ns = None and normalizes terminal_state to 6-value taxonomy,
    //     while chat_with_tools hashes raw JSON tool schemas into tools_schema_sha256 and tool_count.
    {
        let st = StrictTestServerState::healthy();
        let (port, handle) = spawn_strict_tv_server(st.clone()).await;
        let tmp = tempfile::tempdir().expect("tempdir");
        let mp = tmp.path().join("approved.json");
        let rp = tmp.path().join("aborted.prx.jsonl");
        std::fs::write(&mp, st.approved_manifest_json(port).to_string()).expect("write");
        let eval = StrictTvEvalSession::build(
            &ChatEvaluationOptions {
                require_tv_manifest: Some(mp),
                receipt_out: Some(rp.clone()),
                evaluation_case: Some("case-abort".to_owned()),
            },
            "tensvode",
            "ink-s23",
            Some(&format!("http://127.0.0.1:{port}/v1")),
            &ReliabilityConfig::default(),
            &[],
        )
        .expect("build")
        .expect("active");
        eval.begin_turn(Some("sess-abort"), "turn-abort");
        let provider = OpenAiCompatibleProvider::new(
            "tensvode",
            &format!("http://127.0.0.1:{port}/v1"),
            Some("tv-local"),
            AuthStyle::Bearer,
        );
        let raw_tools = vec![json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "parameters": { "type": "object" }
            }
        })];
        let _ = scope_tv_eval_session(Some(Arc::clone(&eval)), async {
            provider
                .chat_with_tools(&[ChatMessage::user("ping")], &raw_tools, "ink-s23", 0.0)
                .await
        })
        .await
        .expect("chat_with_tools succeeds");
        eval.record_turn_summary(None, "failed", Some(1), Some("aborted after response"))
            .expect("flush aborted turn");
        let raw = std::fs::read_to_string(&rp).expect("read aborted prx.jsonl");
        let rows: Vec<PrxEvalReceiptLine> = raw
            .lines()
            .map(|l| serde_json::from_str(l).expect("valid receipt"))
            .collect();
        assert_eq!(rows.len(), 1);
        assert_eq!(
            rows[0].t_final_visible_ns, None,
            "non-completed turn must not stamp t_final_visible_ns"
        );
        assert_eq!(rows[0].terminal_state, "aborted");
        assert_eq!(rows[0].exit_code, 1);
        assert_eq!(rows[0].tool_count, 1);
        assert_ne!(rows[0].tools_schema_sha256, sha256_hex(b"[]"));
        handle.abort();
    }
}

#[tokio::test]
async fn models_identity_prioritizes_tensvode_identity_over_legacy_top_level_backend() {
    // Real `tv serve` emits legacy top-level `"backend": "metal-resident"`, `"executed_backend": "metal-resident"`,
    // `"generation_id"`, and `"base_sha256"` alongside canonical `data[0]["tensvode_identity"]`.
    let st = StrictTestServerState::healthy();
    let (port, handle) = spawn_strict_tv_server(st.clone()).await;
    let tmp = tempfile::tempdir().expect("tempdir");
    let mp = tmp.path().join("approved.json");
    let mut manifest_val = st.approved_manifest_json(port);
    manifest_val["allowed_devices"] = json!(["metal"]);
    std::fs::write(&mp, manifest_val.to_string()).expect("write manifest");
    let manifest = TvEvaluationManifest::from_path(&mp).expect("parse manifest");

    let client = reqwest::Client::new();
    let observed = verify_live_manifest_identity(&client, &format!("http://127.0.0.1:{port}/v1"), &manifest)
        .await
        .expect("tensvode_identity must win over top-level metal-resident legacy fields");
    assert_eq!(observed.device.as_deref(), Some("metal"));
    assert_eq!(observed.backend.as_deref(), Some("metal"));
    assert_eq!(observed.model_generation.as_deref(), Some("0"));
    assert_eq!(observed.file_sha256.as_deref(), Some(st.file_sha256.as_str()));
    assert_eq!(observed.graph_sha256.as_deref(), Some(st.graph_sha256.as_str()));
    handle.abort();

    // Negative control: when `tensvode_identity` is absent, legacy top-level `"backend": "metal-resident"`
    // is read as fallback and rejected by canonical `expected_device: "metal"` / `allowed_devices: ["metal"]`.
    let mut legacy_only = StrictTestServerState::healthy();
    legacy_only.omit_tensvode_identity = true;
    let (legacy_port, legacy_handle) = spawn_strict_tv_server(legacy_only.clone()).await;
    let legacy_mp = tmp.path().join("approved-legacy.json");
    let mut legacy_manifest_val = legacy_only.approved_manifest_json(legacy_port);
    legacy_manifest_val["allowed_devices"] = json!(["metal"]);
    std::fs::write(&legacy_mp, legacy_manifest_val.to_string()).expect("write legacy manifest");
    let legacy_manifest = TvEvaluationManifest::from_path(&legacy_mp).expect("parse legacy manifest");

    let err = verify_live_manifest_identity(&client, &format!("http://127.0.0.1:{legacy_port}/v1"), &legacy_manifest)
        .await
        .expect_err("legacy top-level metal-resident without tensvode_identity must fail strict device check");
    assert!(err.to_string().contains("metal-resident"), "err={err}");
    legacy_handle.abort();
}

#[tokio::test]
async fn post_send_errors_record_protocol_error_without_orphan_request_id() {
    // Every post-send error in `chat_with_tools`, `chat_with_system`, and `chat_with_history`
    // (non-2xx, malformed JSON, empty choices, strict missing tool_call.id) MUST immediately flush
    // a `protocol_error` receipt carrying the exact outbound `x-tv-request-id` (zero orphan tv.jsonl rows).
    let scenarios = [
        ("chat_with_tools_missing_id", true, None, false, false),
        ("chat_with_tools_malformed_json", false, None, true, false),
        ("chat_with_tools_empty_choices", false, None, false, true),
        ("chat_with_tools_http_500", false, Some(500), false, false),
        ("chat_with_system_http_500", false, Some(500), false, false),
        ("chat_with_system_empty_choices", false, None, false, true),
        ("chat_with_history_http_500", false, Some(500), false, false),
        ("chat_with_history_empty_choices", false, None, false, true),
    ];

    for (label, omit_id, http_status, malformed_json, empty_choices) in scenarios {
        let mut st = StrictTestServerState::healthy();
        st.omit_tool_call_id = omit_id;
        st.force_http_status = http_status;
        st.return_malformed_json = malformed_json;
        st.return_empty_choices = empty_choices;
        let captured = Arc::clone(&st.captured_headers);
        let (port, handle) = spawn_strict_tv_server(st.clone()).await;

        let tmp = tempfile::tempdir().expect("tempdir");
        let mp = tmp.path().join("approved.json");
        let rp = tmp.path().join("receipts.prx.jsonl");
        std::fs::write(&mp, st.approved_manifest_json(port).to_string()).expect("write manifest");
        let eval = StrictTvEvalSession::build(
            &ChatEvaluationOptions {
                require_tv_manifest: Some(mp),
                receipt_out: Some(rp.clone()),
                evaluation_case: Some(label.to_owned()),
            },
            "tensvode",
            "ink-s23",
            Some(&format!("http://127.0.0.1:{port}/v1")),
            &ReliabilityConfig::default(),
            &[],
        )
        .expect("build eval")
        .expect("active eval");
        eval.begin_turn(Some("sess-err"), label);

        let provider = OpenAiCompatibleProvider::new(
            "tensvode",
            &format!("http://127.0.0.1:{port}/v1"),
            Some("tv-local"),
            AuthStyle::Bearer,
        );
        let call_result = scope_tv_eval_session(Some(Arc::clone(&eval)), async {
            if label.starts_with("chat_with_tools") {
                provider
                    .chat_with_tools(&[ChatMessage::user("hi")], &[], "ink-s23", 0.0)
                    .await
                    .map(|_| ())
            } else if label.starts_with("chat_with_system") {
                provider
                    .chat_with_system(Some("sys"), "hi", "ink-s23", 0.0)
                    .await
                    .map(|_| ())
            } else {
                provider
                    .chat_with_history(&[ChatMessage::user("hi")], "ink-s23", 0.0)
                    .await
                    .map(|_| ())
            }
        })
        .await;
        assert!(call_result.is_err(), "{label}: expected call to fail closed");

        let sent = captured.lock().clone();
        assert_eq!(sent.len(), 1, "{label}: expected 1 outbound HTTP attempt");
        let outbound_req_id = sent[0]
            .get("x-tv-request-id")
            .cloned()
            .expect("outbound x-tv-request-id header");

        let raw = std::fs::read_to_string(&rp).expect("expected immediate protocol_error prx.jsonl flush");
        let rows: Vec<PrxEvalReceiptLine> = raw
            .lines()
            .map(|l| serde_json::from_str(l).expect("valid prx.jsonl line"))
            .collect();
        assert_eq!(rows.len(), 1, "{label}: expected exactly 1 flushed receipt row");
        assert_eq!(
            rows[0].request_id, outbound_req_id,
            "{label}: flushed prx.jsonl request_id must match outbound x-tv-request-id (no orphan tv.jsonl row)"
        );
        assert_eq!(rows[0].terminal_state, "protocol_error", "{label}");
        assert_eq!(rows[0].exit_code, 1, "{label}");
        assert_eq!(rows[0].t_final_visible_ns, None, "{label}");
        handle.abort();
    }
}
