//! Shared OpenAI-compatible `/chat/completions` and `/responses` adapter implementation.

mod sse;
mod usage;
mod wire;

use usage::OpenAiCompatibleUsage;

#[cfg(test)]
use sse::{ToolCallBuffer, apply_tool_call_deltas, flush_tool_call_buffer, parse_sse_line};
use sse::{
    build_responses_prompt, extract_responses_text, parse_chat_response_body, parse_responses_response_body,
    sse_bytes_to_chunks_with_eval,
};
pub(crate) use sse::{forward_stream_until_closed, spawn_until_closed, sse_bytes_to_chunks};
use wire::{
    ApiChatRequest, ApiChatResponse, Function, Message, NativeChatRequest, NativeContentPart, NativeImageUrl,
    NativeMessage, NativeMessageContent, ResponseMessage, ResponsesRequest, StreamUsageOptions, ToolCall,
};
#[cfg(test)]
use wire::{ResponsesResponse, extract_think_tags, strip_think_tags};

use crate::llm::route_decision::{
    AttemptStatus, ProviderAttempt, ProviderUsageAccumulator, TokenUsage, sanitize_provider_response_id,
};
use crate::multimodal;
use crate::providers::traits::ChatMessage;
use crate::providers::traits::ChatRequest as ProviderChatRequest;
use crate::providers::traits::ChatResponse as ProviderChatResponse;
use crate::providers::traits::ChatTrace;
use crate::providers::traits::Provider;
use crate::providers::traits::ProviderCapabilities;
use crate::providers::traits::StreamChunk;
use crate::providers::traits::StreamError;
use crate::providers::traits::StreamOptions;
use crate::providers::traits::StreamResult;
use crate::providers::traits::ToolCall as ProviderToolCall;
#[cfg(test)]
use crate::providers::traits::{ToolCallChunk, ToolCallChunkStatus};
#[cfg(test)]
use crate::providers::utf8_stream::SseTextDecoder;
use crate::tools::{ToolSchemaDialect, ToolSpec};
use async_trait::async_trait as prx_async_trait;
use futures_util::stream::{self, BoxStream, StreamExt};
use reqwest::Client as HttpClient;
use reqwest::StatusCode;
use reqwest::header::{HeaderMap, HeaderValue, USER_AGENT};
use serde_json::Value as JsonValue;
use std::collections::HashSet;
use std::time::Duration;

/// Label attached to streaming UTF-8 byte decoder errors.
const STREAM_DECODER_LABEL: &str = "OpenAI-compatible";

/// Upper bound on streamed `tool_calls[].index` slots accepted from an SSE peer.
const MAX_STREAMED_TOOL_CALL_INDEX: usize = 128;

const CONNECT_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);
const STREAM_BRIDGE_CAPACITY: usize = 100;
const TOOL_CALL_LOG_PREVIEW_CHARS: usize = 200;

type TurnSlice<'a> = &'a [ChatMessage];
type OptStr<'a> = Option<&'a str>;
type SpecSlice<'a> = &'a [ToolSpec];
type JsonSlice<'a> = &'a [JsonValue];
type ReplyOut = anyhow::Result<ProviderChatResponse>;
type TextReply = anyhow::Result<String>;
type HttpReply = anyhow::Result<reqwest::Response>;
type HistoryVec = Vec<ChatMessage>;
type StructuredReply = ProviderChatResponse;
type ChunkStream = BoxStream<'static, StreamResult<StreamChunk>>;

const NON_STREAMING: Option<bool> = Some(false);
const NO_REASONING: Option<String> = None;
const NO_CALL_ID: Option<String> = None;
const NO_WIRE_CALLS: Option<Vec<ToolCall>> = None;
const NO_JSON_TOOLS: Option<Vec<JsonValue>> = None;
const NO_TOOL_CHOICE: Option<String> = None;

mod adapter_types {
    use reqwest::header::HeaderMap;

    type Text = String;
    type Flag = core::primitive::bool;

    /// Outbound HTTP authentication header strategy for an OpenAI-compatible endpoint.
    #[derive(Clone, Debug)]
    pub enum CredentialHeaderStyle {
        /// Standard `Authorization: Bearer <token>` header.
        Bearer,
        /// Vendor `x-api-key: <token>` header.
        XApiKey,
        /// Caller-specified HTTP header name carrying `<token>`.
        Custom(Text),
    }

    /// Adapter targeting endpoints implementing the OpenAI Chat Completions (and optional Responses) wire contract.
    pub struct CompatibleEndpointAdapter {
        pub(crate) name: Text,
        pub(crate) base_url: Text,
        pub(crate) credential: core::option::Option<Text>,
        pub(crate) auth_header: CredentialHeaderStyle,
        pub(super) allow_responses_fallback: Flag,
        pub(super) custom_user_agent: core::option::Option<Text>,
        pub(super) static_headers: HeaderMap,
        pub(super) fold_system_into_user: Flag,
        pub(super) allows_anonymous: Flag,
        pub(super) tool_schema_dialects: Vec<(Option<Text>, crate::tools::ToolSchemaDialect)>,
        pub(super) tool_call_dialects: Vec<(Option<Text>, super::super::ToolCallDialect)>,
        pub(super) declaration_provider: core::option::Option<Text>,
        pub(super) configured_label: core::option::Option<Text>,
    }
}

pub use self::adapter_types::{
    CompatibleEndpointAdapter as OpenAiCompatibleProvider, CredentialHeaderStyle as AuthStyle,
};

/// Typed error pairing an upstream 400/422 root-combinator rejection with an operator config hint.
#[derive(Debug, Clone, thiserror::Error)]
#[error("{upstream}{hint}")]
pub struct RootCombinatorRejection {
    /// Sanitized upstream error prefix.
    pub upstream: String,
    /// Operator configuration guidance suffix (begins with a leading space).
    pub hint: String,
}

fn legacy_choice_output(msg: ResponseMessage) -> String {
    let carries_calls = msg.tool_calls.as_ref().is_some_and(|list| !list.is_empty());
    if carries_calls {
        serde_json::to_string(&msg).unwrap_or_else(|_| msg.fallback_text_for_legacy_api())
    } else {
        msg.fallback_text_for_legacy_api()
    }
}

fn fresh_tool_call_id() -> String {
    uuid::Uuid::new_v4().hyphenated().to_string()
}

const fn plain_text_chat_response(prose: String) -> StructuredReply {
    StructuredReply {
        text: Some(prose),
        tool_calls: Vec::new(),
        reasoning_content: NO_REASONING,
    }
}

fn take_primary_choice_message(provider_label: &str, decoded: ApiChatResponse) -> anyhow::Result<ResponseMessage> {
    let mut iter = decoded.choices.into_iter();
    match iter.next() {
        Some(primary) => Ok(primary.message),
        None => Err(anyhow::anyhow!("No response from {provider_label}")),
    }
}

fn json_str_field<'a>(doc: &'a JsonValue, field_key: &str) -> Option<&'a str> {
    doc.get(field_key).and_then(JsonValue::as_str)
}

fn build_wire_tool_call(call_id: Option<String>, kind: Option<String>, fn_name: String, fn_args: String) -> ToolCall {
    let fn_payload = Function {
        name: Some(fn_name),
        arguments: Some(fn_args),
    };
    ToolCall {
        id: call_id,
        kind: kind.or_else(|| Some("function".to_owned())),
        function: Some(fn_payload),
    }
}

fn build_plain_wire_messages(turns: &[ChatMessage]) -> Vec<Message> {
    let mut wire = Vec::with_capacity(turns.len());
    for turn in turns {
        wire.push(Message {
            role: turn.role.clone(),
            content: turn.content.clone(),
        });
    }
    wire
}

fn build_configured_adapter(
    label: &str,
    endpoint_url: &str,
    token: Option<&str>,
    style: AuthStyle,
    allow_responses_fallback: bool,
    ua: Option<&str>,
    fold_system_into_user: bool,
) -> adapter_types::CompatibleEndpointAdapter {
    adapter_types::CompatibleEndpointAdapter {
        name: label.to_owned(),
        base_url: endpoint_url.trim_end_matches('/').to_owned(),
        credential: token.map(ToOwned::to_owned),
        auth_header: style,
        allow_responses_fallback,
        custom_user_agent: ua.map(ToOwned::to_owned),
        static_headers: HeaderMap::new(),
        fold_system_into_user,
        allows_anonymous: false,
        tool_schema_dialects: Vec::new(),
        tool_call_dialects: Vec::new(),
        declaration_provider: None,
        configured_label: None,
    }
}

impl adapter_types::CompatibleEndpointAdapter {
    pub(self) fn requires_http1_only(&self) -> bool {
        let lower = self.base_url.to_ascii_lowercase();
        lower.contains("dashscope") || lower.contains("coding-intl") || lower.contains("maas.aliyuncs.com")
    }

    pub(self) fn should_skip_warmup(&self) -> bool {
        self.requires_http1_only()
    }

    fn base_http_client_builder(&self) -> reqwest::ClientBuilder {
        let initial = HttpClient::builder()
            .connect_timeout(CONNECT_HANDSHAKE_TIMEOUT)
            .user_agent(crate::PRX_USER_AGENT);
        let configured = if self.requires_http1_only() {
            initial.http1_only()
        } else {
            initial
        };
        crate::config::apply_runtime_proxy_to_builder(configured, "provider.compatible")
    }

    fn http_client_builder(&self) -> reqwest::ClientBuilder {
        self.base_http_client_builder()
    }

    fn streaming_http_client_builder(&self) -> reqwest::ClientBuilder {
        self.base_http_client_builder()
    }

    /// Construct a named OpenAI-compatible adapter requiring an API credential and allowing 404 Responses fallback.
    pub fn new(label: &str, endpoint_url: &str, token: Option<&str>, style: AuthStyle) -> Self {
        build_configured_adapter(label, endpoint_url, token, style, true, None, false)
    }

    /// Construct a bring-your-own OpenAI-compatible adapter permitting unauthenticated requests when `credential` is `None`.
    pub fn new_optional_credential(label: &str, endpoint_url: &str, token: Option<&str>, style: AuthStyle) -> Self {
        let mut instance = build_configured_adapter(label, endpoint_url, token, style, true, None, false);
        instance.allows_anonymous = true;
        instance
    }

    /// Construct a named adapter that disables `/responses` fallback on HTTP 404.
    pub fn new_no_responses_fallback(label: &str, endpoint_url: &str, token: Option<&str>, style: AuthStyle) -> Self {
        build_configured_adapter(label, endpoint_url, token, style, false, None, false)
    }

    /// Construct a named adapter overriding the outbound `User-Agent` header.
    pub fn new_with_user_agent(n: &str, u: &str, k: Option<&str>, s: AuthStyle, ua: &str) -> Self {
        build_configured_adapter(n, u, k, s, true, Some(ua), false)
    }

    /// Construct a named adapter that folds `system` turns into the leading `user` turn and disables `/responses` fallback.
    pub fn new_merge_system_into_user(label: &str, endpoint_url: &str, token: Option<&str>, style: AuthStyle) -> Self {
        build_configured_adapter(label, endpoint_url, token, style, false, None, true)
    }

    /// Merge static HTTP headers sent on every request; newer entries overwrite matching names.
    #[must_use]
    pub(crate) fn with_static_headers(mut self, headers: HeaderMap) -> Self {
        for (header_name, header_val) in &headers {
            self.static_headers.insert(header_name.clone(), header_val.clone());
        }
        self
    }

    /// Record the redacted factory provider label used for parameter-wire lookups and diagnostics.
    #[must_use]
    pub(crate) fn with_parameter_provider(mut self, provider: &str) -> Self {
        self.configured_label = Some(super::redact_endpoint_userinfo(provider.trim()).into_owned());
        self
    }

    /// Bind operator `[[providers.tool_dialects]]` entries matching `provider`.
    #[must_use]
    pub(crate) fn with_declared_tool_dialects(self, provider: &str, options: &super::ProviderRuntimeOptions) -> Self {
        let label = super::redact_endpoint_userinfo(provider.trim()).into_owned();
        let schema = options.declared_tool_schema_dialects(provider);
        let call = options.declared_tool_call_dialects(provider);
        if schema.is_empty() && call.is_empty() {
            return Self {
                configured_label: Some(label),
                ..self
            };
        }
        Self {
            declaration_provider: Some(label.clone()),
            configured_label: Some(label),
            ..self.with_tool_schema_dialects(schema).with_tool_call_dialects(call)
        }
    }

    /// Configure explicit `(optional_model, ToolSchemaDialect)` lowering rules.
    #[must_use]
    pub fn with_tool_schema_dialects(mut self, declarations: Vec<(Option<String>, ToolSchemaDialect)>) -> Self {
        self.tool_schema_dialects = declarations;
        self
    }

    /// Configure explicit `(optional_model, ToolCallDialect)` response parsing rules.
    #[must_use]
    pub fn with_tool_call_dialects(mut self, declarations: Vec<(Option<String>, super::ToolCallDialect)>) -> Self {
        self.tool_call_dialects = declarations;
        self
    }

    fn tool_call_dialect(&self) -> super::ToolCallDialect {
        if self
            .tool_call_dialects
            .iter()
            .any(|(_, dialect)| *dialect == super::ToolCallDialect::XmlFunctionTags)
        {
            super::ToolCallDialect::XmlFunctionTags
        } else {
            super::ToolCallDialect::Native
        }
    }

    fn tool_schema_declaration_for_model(&self, model: &str) -> Option<&(Option<String>, ToolSchemaDialect)> {
        self.tool_schema_dialects
            .iter()
            .find(|(declared, _)| declared.as_deref().is_some_and(|name| name.eq_ignore_ascii_case(model)))
            .or_else(|| {
                self.tool_schema_dialects
                    .iter()
                    .find(|(declared, _)| declared.is_none())
            })
    }

    fn tool_schema_dialect_for_model(&self, model: &str) -> ToolSchemaDialect {
        self.tool_schema_declaration_for_model(model)
            .map_or(ToolSchemaDialect::Raw, |(_, dialect)| *dialect)
    }

    fn tool_schema_dialect_source(&self, model: &str) -> String {
        let Some(provider) = self.declaration_provider.as_deref() else {
            return format!(
                "the tool-schema dialect declared for provider '{}' model '{model}'",
                self.name
            );
        };
        let scope = match self.tool_schema_declaration_for_model(model) {
            Some((Some(declared), _)) => format!("model '{declared}'"),
            _ => "every model".to_string(),
        };
        format!("`[[providers.tool_dialects]]` (provider '{provider}', {scope})")
    }

    fn diagnostic_label(&self) -> &str {
        self.declaration_provider
            .as_deref()
            .or(self.configured_label.as_deref())
            .unwrap_or(&self.name)
    }

    fn names_a_root_combinator_rejection(status: StatusCode, body: &str) -> bool {
        if !matches!(status, StatusCode::BAD_REQUEST | StatusCode::UNPROCESSABLE_ENTITY) {
            return false;
        }
        let lower = body.to_ascii_lowercase();
        ["allof", "anyof", "oneof"].iter().any(|kw| lower.contains(kw))
            && (lower.contains("tool") || lower.contains("schema"))
    }

    fn root_combinator_declaration_hint(&self, model: &str) -> Option<String> {
        (self.tool_schema_dialect_for_model(model) == ToolSchemaDialect::Raw).then(|| {
            let (provider, credentialed) = super::pasteable_provider_label(self.diagnostic_label());
            format!(
                " If this endpoint rejects a root `allOf`, `anyOf` or `oneOf` in tool schemas, declare \
                 `[[providers.tool_dialects]]` provider = \"{provider}\" model = \"{model}\" \
                 tool_schema = \"no_root_combinators\" ({}).",
                if credentialed {
                    "write the provider exactly as in your configuration, replacing <user>:<password> with the \
                     credentials it carries"
                } else {
                    "spell the provider as in your configuration"
                }
            )
        })
    }

    pub(self) fn convert_tool_specs(
        &self,
        model: &str,
        tools: Option<SpecSlice<'_>>,
    ) -> anyhow::Result<Option<Vec<JsonValue>>> {
        let Some(items) = tools else {
            return Ok(None);
        };
        let dialect = self.tool_schema_dialect_for_model(model);
        let lowered = dialect
            .lower_all(items.iter().map(|spec| (spec.name.as_str(), &spec.parameters)))
            .map_err(|refused| {
                let source = self.tool_schema_dialect_source(model);
                super::ToolSchemaRefusalError {
                    provider: self.name.clone(),
                    refusals: crate::tools::ToolSchemaRefusals {
                        dialect,
                        refusals: refused
                            .into_iter()
                            .map(|refusal| refusal.with_descriptor_source(source.clone()))
                            .collect(),
                        provider: self.diagnostic_label().to_string(),
                        model: model.to_string(),
                        descriptor_source: source,
                    },
                }
            })?;
        let mut wire_specs = Vec::with_capacity(items.len());
        for (spec, schema) in items.iter().zip(lowered) {
            let fn_block =
                serde_json::json!({"name": spec.name, "description": spec.description, "parameters": schema});
            wire_specs.push(serde_json::json!({"type": "function", "function": fn_block}));
        }
        Ok(Some(wire_specs))
    }

    /// Merge all `system`-role turns into the leading `user` turn (creating one if absent).
    pub(self) fn flatten_system_messages(history: TurnSlice<'_>) -> Vec<ChatMessage> {
        let mut sys_parts: Vec<&str> = Vec::new();
        for turn in history {
            if turn.role == "system" {
                sys_parts.push(turn.content.as_str());
            }
        }
        if sys_parts.is_empty() {
            return history.to_vec();
        }
        let merged_sys = sys_parts.join("\n\n");
        let mut rewritten: Vec<ChatMessage> = history.iter().filter(|t| t.role != "system").cloned().collect();
        if let Some(lead_user) = rewritten.iter_mut().find(|t| t.role == "user") {
            let prior = std::mem::take(&mut lead_user.content);
            lead_user.content = format!("{merged_sys}\n\n{prior}");
        } else {
            rewritten.insert(0, ChatMessage::user(merged_sys));
        }
        rewritten
    }

    fn make_client(&self) -> HttpClient {
        self.finalize_client(self.http_client_builder())
    }

    fn make_streaming_client(&self) -> HttpClient {
        self.finalize_client(self.streaming_http_client_builder())
    }

    fn finalize_client(&self, builder: reqwest::ClientBuilder) -> HttpClient {
        let mut default_hdrs = HeaderMap::new();
        if let Some(ua_str) = self.custom_user_agent.as_deref()
            && let Ok(parsed_ua) = HeaderValue::from_str(ua_str)
        {
            default_hdrs.insert(USER_AGENT, parsed_ua);
        }
        for (hdr_name, hdr_val) in &self.static_headers {
            default_hdrs.insert(hdr_name.clone(), hdr_val.clone());
        }
        let prepared = if default_hdrs.is_empty() {
            builder
        } else {
            builder.default_headers(default_hdrs)
        };
        match prepared.build() {
            Ok(built) => built,
            Err(build_err) => {
                tracing::error!(error = %build_err, "compatible HTTP client build failed; falling back to shared client");
                crate::prx_http_client()
            }
        }
    }

    /// Resolve the `/chat/completions` URL, preserving full paths when already present on `base_url`.
    pub(self) fn chat_completions_url(&self) -> String {
        let configured_url = self.base_url.as_str();
        if self.url_path_matches("/chat/completions") {
            configured_url.to_owned()
        } else {
            let stem = configured_url.trim_end_matches('/');
            format!("{stem}/chat/completions")
        }
    }

    fn url_path_matches(&self, tail: &str) -> bool {
        reqwest::Url::parse(&self.base_url).map_or_else(
            |_| self.base_url.trim_end_matches('/').ends_with(tail),
            |parsed| parsed.path().trim_end_matches('/').ends_with(tail),
        )
    }

    fn carries_non_root_path(&self) -> bool {
        reqwest::Url::parse(&self.base_url).is_ok_and(|parsed| {
            let clean_path = parsed.path().trim_end_matches('/');
            !clean_path.is_empty() && clean_path != "/"
        })
    }

    /// Resolve the sibling `/responses` URL from `base_url`.
    pub(self) fn responses_url(&self) -> String {
        let configured_url = self.base_url.as_str();
        if self.url_path_matches("/responses") {
            return configured_url.to_owned();
        }
        let stem = configured_url.trim_end_matches('/');
        if let Some(root_prefix) = stem.strip_suffix("/chat/completions") {
            return format!("{root_prefix}/responses");
        }
        if self.carries_non_root_path() {
            format!("{stem}/responses")
        } else {
            format!("{stem}/v1/responses")
        }
    }

    #[cfg(all(test, not(doctest)))]
    pub(self) fn tool_specs_to_openai_format(specs: SpecSlice<'_>) -> Vec<JsonValue> {
        let mut out = Vec::with_capacity(specs.len());
        for spec in specs {
            let fn_obj =
                serde_json::json!({"name": spec.name, "description": spec.description, "parameters": spec.parameters});
            out.push(serde_json::json!({"type": "function", "function": fn_obj}));
        }
        out
    }

    fn outbound_credential(&self) -> anyhow::Result<Option<&str>> {
        match self.credential.as_deref() {
            Some(token) => Ok(Some(token)),
            None if self.allows_anonymous => Ok(None),
            None => anyhow::bail!(
                "{} API key not set. Set `api_key` in config.toml or run `prx auth paste-token --provider <provider>`.",
                self.name
            ),
        }
    }

    fn outbound_credential_for_stream(&self) -> Result<Option<String>, String> {
        match self.credential.as_deref() {
            Some(token) => Ok(Some(token.to_owned())),
            None if self.allows_anonymous => Ok(None),
            None => Err(format!("{} API key not set", self.name)),
        }
    }

    fn attach_auth(&self, builder: reqwest::RequestBuilder, token: Option<&str>) -> reqwest::RequestBuilder {
        Self::attach_auth_with_style(builder, &self.auth_header, token)
    }

    fn attach_auth_with_style(
        builder: reqwest::RequestBuilder,
        style: &AuthStyle,
        token: Option<&str>,
    ) -> reqwest::RequestBuilder {
        let Some(secret) = token else {
            return builder;
        };
        match style {
            AuthStyle::Bearer => builder.header("Authorization", format!("Bearer {secret}")),
            AuthStyle::XApiKey => builder.header("x-api-key", secret),
            AuthStyle::Custom(hdr_name) => builder.header(hdr_name.as_str(), secret),
        }
    }

    async fn dispatch_authed(
        &'_ self,
        req: reqwest::RequestBuilder,
        tok: Option<&str>,
    ) -> Result<reqwest::Response, reqwest::Error> {
        self.attach_auth(req, tok).send().await
    }

    async fn dispatch_authed_clean(&'_ self, req: reqwest::RequestBuilder, tok: Option<&str>) -> HttpReply {
        self.dispatch_authed(req, tok)
            .await
            .map_err(|err| anyhow::Error::from(err.without_url()))
    }

    pub(self) async fn chat_via_responses(&'_ self, tok: Option<&str>, h: TurnSlice<'_>, m: &str) -> TextReply {
        let (sys_instructions, items) = build_responses_prompt(h);
        let label = self.name.as_str();
        if items.is_empty() {
            anyhow::bail!("{label} Responses API fallback requires at least one non-system message");
        }

        let payload = ResponsesRequest {
            model: m.to_owned(),
            input: items,
            instructions: sys_instructions,
            stream: NON_STREAMING,
        };
        let target_url = self.responses_url();
        let wire_doc = super::parameter_wire::request(
            self.configured_label.as_deref().unwrap_or(label),
            super::parameter_wire::Format::Responses,
            &payload.model,
            &payload,
        );

        let authed_post = self.attach_auth(self.make_client().post(&target_url), tok);
        let kind = super::attempt_accounting::PhysicalKind::Chat;
        let reply = super::attempt_accounting::send_json(authed_post, m, &target_url, tok, &wire_doc, kind).await?;

        if !reply.status().is_success() {
            let hint_ms = reply.retry_after_ms();
            let raw_err = reply.error_body().await;
            let clean_err = super::sanitize_api_error(&raw_err);
            return Err(super::with_retry_after(
                format!("{label} Responses API error: {clean_err}"),
                hint_ms,
            ));
        }

        let raw_text = reply.text().await?;
        let parsed = parse_responses_response_body(label, &raw_text)?;
        extract_responses_text(parsed).ok_or_else(|| anyhow::anyhow!("No response from {label} Responses API"))
    }

    fn decode_stored_assistant_calls(envelope: &JsonValue) -> Option<Vec<ToolCall>> {
        let raw_list = envelope.get("tool_calls")?;

        if let Ok(wire_calls) = serde_json::from_value::<Vec<ToolCall>>(raw_list.clone()) {
            let mut valid = Vec::with_capacity(wire_calls.len());
            for entry in wire_calls {
                let Some(fn_spec) = entry.function else { continue };
                let Some(fn_name) = fn_spec.name else { continue };
                let fn_args = fn_spec.arguments.unwrap_or_else(|| "{}".to_owned());
                valid.push(build_wire_tool_call(entry.id, entry.kind, fn_name, fn_args));
            }
            if !valid.is_empty() {
                return Some(valid);
            }
        }

        let flat_calls = serde_json::from_value::<Vec<ProviderToolCall>>(raw_list.clone()).ok()?;
        if flat_calls.is_empty() {
            return None;
        }
        let mut mapped = Vec::with_capacity(flat_calls.len());
        for item in flat_calls {
            mapped.push(build_wire_tool_call(Some(item.id), None, item.name, item.arguments));
        }
        Some(mapped)
    }

    pub(self) fn convert_messages_for_native(history: TurnSlice<'_>) -> Vec<NativeMessage> {
        let mut encoded = Vec::with_capacity(history.len());
        for entry in history {
            if entry.role == "assistant"
                && let Ok(doc) = serde_json::from_str::<JsonValue>(&entry.content)
                && let Some(calls) = Self::decode_stored_assistant_calls(&doc)
            {
                let text_body = json_str_field(&doc, "content").map(|s| NativeMessageContent::Text(s.to_owned()));
                let reasoning = json_str_field(&doc, "reasoning_content").map(ToOwned::to_owned);
                encoded.push(NativeMessage {
                    role: "assistant".to_owned(),
                    content: text_body,
                    reasoning_content: reasoning,
                    tool_call_id: NO_CALL_ID,
                    tool_calls: Some(calls),
                });
                continue;
            }

            if entry.role == "tool"
                && let Ok(doc) = serde_json::from_str::<JsonValue>(&entry.content)
            {
                let call_id = json_str_field(&doc, "tool_call_id").map(ToOwned::to_owned);
                let result_body = json_str_field(&doc, "content")
                    .map(|s| NativeMessageContent::Text(s.to_owned()))
                    .or_else(|| Some(NativeMessageContent::Text(entry.content.clone())));
                encoded.push(NativeMessage {
                    role: "tool".to_owned(),
                    content: result_body,
                    reasoning_content: NO_REASONING,
                    tool_call_id: call_id,
                    tool_calls: NO_WIRE_CALLS,
                });
                continue;
            }

            if entry.role == "user" {
                encoded.push(NativeMessage {
                    role: "user".to_owned(),
                    content: Some(Self::encode_user_multimodal(&entry.content)),
                    reasoning_content: NO_REASONING,
                    tool_call_id: NO_CALL_ID,
                    tool_calls: NO_WIRE_CALLS,
                });
                continue;
            }

            encoded.push(NativeMessage {
                role: entry.role.clone(),
                content: Some(NativeMessageContent::Text(entry.content.clone())),
                reasoning_content: NO_REASONING,
                tool_call_id: NO_CALL_ID,
                tool_calls: NO_WIRE_CALLS,
            });
        }
        encoded
    }

    fn encode_user_multimodal(raw_content: &str) -> NativeMessageContent {
        let (stripped, media_urls) = multimodal::parse_image_markers(raw_content);
        if media_urls.is_empty() {
            return NativeMessageContent::Text(raw_content.to_owned());
        }

        let mut segments = Vec::with_capacity(media_urls.len() + 1);
        let trimmed = stripped.trim();
        if !trimmed.is_empty() {
            segments.push(NativeContentPart::Text {
                text: trimmed.to_owned(),
            });
        }
        for url in media_urls {
            segments.push(NativeContentPart::ImageUrl {
                image_url: NativeImageUrl { url },
            });
        }

        if segments.is_empty() {
            NativeMessageContent::Text(raw_content.to_owned())
        } else {
            NativeMessageContent::Parts(segments)
        }
    }

    pub(self) fn with_prompt_guided_tool_instructions(h: TurnSlice<'_>, s: Option<SpecSlice<'_>>) -> HistoryVec {
        let Some(non_empty) = s.filter(|list| !list.is_empty()) else {
            return h.to_vec();
        };
        let rendered_guide = crate::providers::traits::build_tool_instructions_text(non_empty);
        let mut copy = h.to_vec();
        if let Some(sys_turn) = copy.iter_mut().find(|t| t.role == "system") {
            if !sys_turn.content.is_empty() {
                sys_turn.content.push_str("\n\n");
            }
            sys_turn.content.push_str(&rendered_guide);
        } else {
            copy.insert(0, ChatMessage::system(rendered_guide));
        }
        copy
    }

    #[cfg(test)]
    pub(self) fn parse_native_response(
        &self,
        reply_msg: ResponseMessage,
        registered_tools: Option<SpecSlice<'_>>,
    ) -> ProviderChatResponse {
        self.parse_native_response_with_mode(reply_msg, registered_tools, false)
            .unwrap_or_else(|_| StructuredReply {
                text: None,
                tool_calls: Vec::new(),
                reasoning_content: None,
            })
    }

    pub(self) fn parse_native_response_with_mode(
        &self,
        reply_msg: ResponseMessage,
        registered_tools: Option<SpecSlice<'_>>,
        strict: bool,
    ) -> anyhow::Result<ProviderChatResponse> {
        let mut extracted_calls = Vec::new();
        for wire_tc in reply_msg.tool_calls.unwrap_or_default() {
            let Some(fn_part) = wire_tc.function else {
                if strict {
                    anyhow::bail!("strict Tensvode response contains tool_call without function object");
                }
                continue;
            };
            let Some(fn_name) = fn_part.name else {
                if strict {
                    anyhow::bail!("strict Tensvode response contains tool_call without function.name");
                }
                continue;
            };
            let fn_args = fn_part.arguments.unwrap_or_else(|| "{}".to_owned());
            let call_id = match wire_tc.id.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                Some(id) => id.to_owned(),
                None if strict => {
                    anyhow::bail!("strict Tensvode response tool_call '{fn_name}' is missing server-assigned id");
                }
                None => uuid::Uuid::new_v4().to_string(),
            };
            extracted_calls.push(ProviderToolCall {
                id: call_id,
                name: fn_name,
                arguments: fn_args,
            });
        }

        if strict && !extracted_calls.is_empty() {
            super::tensvode_strict::validate_strict_tool_calls(&extracted_calls)?;
        }

        if !strict
            && extracted_calls.is_empty()
            && self.tool_call_dialect() == super::ToolCallDialect::XmlFunctionTags
            && let Some(prose) = reply_msg.content.as_deref()
        {
            let permitted_names: HashSet<&str> = registered_tools
                .unwrap_or(&[])
                .iter()
                .map(|tool| tool.name.as_str())
                .collect();
            let mut cursor = prose;
            while let Some(open_idx) = cursor.find("<function=") {
                let after_open = &cursor[open_idx + "<function=".len()..];
                let Some(gt_idx) = after_open.find('>') else { break };
                let candidate_name = &after_open[..gt_idx];
                let after_gt = &after_open[gt_idx + 1..];
                let Some(close_idx) = after_gt.find("</function>") else {
                    break;
                };
                let raw_json_args = &after_gt[..close_idx];

                let shown_provider = crate::security::redaction::redact_provider_text(&self.name);
                if !permitted_names.contains(candidate_name) {
                    tracing::warn!(
                        provider = %shown_provider,
                        tool = %sanitize_tool_call_log_preview(candidate_name),
                        reason = "tool name is not registered for this request",
                        "declared textual tool-call block rejected"
                    );
                } else if serde_json::from_str::<JsonValue>(raw_json_args).is_ok() {
                    extracted_calls.push(ProviderToolCall {
                        id: fresh_tool_call_id(),
                        name: candidate_name.to_owned(),
                        arguments: raw_json_args.to_owned(),
                    });
                } else {
                    tracing::warn!(
                        provider = %shown_provider,
                        tool = %sanitize_tool_call_log_preview(candidate_name),
                        reason = "body is not JSON",
                        body = %sanitize_tool_call_log_preview(raw_json_args),
                        "declared textual tool-call block rejected"
                    );
                }
                cursor = &after_gt[close_idx + "</function>".len()..];
            }
        }

        Ok(StructuredReply {
            text: reply_msg.content,
            tool_calls: extracted_calls,
            reasoning_content: reply_msg.reasoning_content,
        })
    }

    pub(self) fn build_streaming_history_request(
        &self,
        turns: TurnSlice<'_>,
        model_id: &str,
        temp: f64,
        opts: StreamOptions,
    ) -> anyhow::Result<NativeChatRequest> {
        let prepared_turns = if self.fold_system_into_user {
            Self::flatten_system_messages(turns)
        } else {
            turns.to_vec()
        };
        let lowered_tools = self.convert_tool_specs(model_id, opts.tools.as_deref())?;
        let choice_mode = lowered_tools.as_ref().map(|_| "auto".to_owned());
        let usage_opts = opts.enabled.then_some(StreamUsageOptions { include_usage: true });
        Ok(NativeChatRequest {
            model: model_id.to_owned(),
            messages: Self::convert_messages_for_native(&prepared_turns),
            temperature: temp,
            stream: Some(opts.enabled),
            tools: lowered_tools,
            tool_choice: choice_mode,
            stream_options: usage_opts,
        })
    }

    async fn execute_metered_chat(
        &self,
        req: ProviderChatRequest<'_>,
        model_id: &str,
        temp: f64,
    ) -> anyhow::Result<(ProviderChatResponse, TokenUsage, Option<String>)> {
        let token = self.outbound_credential()?;
        let lowered_tools = self.convert_tool_specs(model_id, req.tools)?;
        let prepared_turns = if self.fold_system_into_user {
            Self::flatten_system_messages(req.messages)
        } else {
            req.messages.to_vec()
        };

        let payload = NativeChatRequest {
            model: model_id.to_owned(),
            messages: Self::convert_messages_for_native(&prepared_turns),
            temperature: temp,
            stream: NON_STREAMING,
            tool_choice: lowered_tools.as_ref().map(|_| "auto".to_owned()),
            tools: lowered_tools,
            stream_options: None,
        };

        let target_url = self.chat_completions_url();
        let eval_session = super::tensvode_strict::current_tv_eval_session();
        let strict_mode = eval_session.as_ref().is_some_and(|s| s.is_strict());
        let http_client = self.make_client();
        let eval_attempt = if let Some(ref eval) = eval_session {
            Some(
                eval.prepare_request_attempt(&http_client, &target_url, model_id, &prepared_turns, req.tools, false)
                    .await?,
            )
        } else {
            None
        };

        let wire_doc = super::parameter_wire::request(
            self.configured_label.as_deref().unwrap_or(&self.name),
            super::parameter_wire::Format::Compatible,
            &payload.model,
            &payload,
        );

        let mut authed_post = self.attach_auth(http_client.post(&target_url), token);
        if let (Some(eval), Some(attempt)) = (eval_session.as_ref(), eval_attempt.as_ref()) {
            authed_post = eval.apply_request_headers(authed_post, attempt);
        }
        let kind = super::attempt_accounting::PhysicalKind::Chat;
        let http_reply = match super::attempt_accounting::send_json(
            authed_post,
            model_id,
            &target_url,
            token,
            &wire_doc,
            kind,
        )
        .await
        {
            Ok(reply) => reply,
            Err(err) => {
                if let (Some(eval), Some(attempt)) = (eval_session.as_ref(), eval_attempt.as_ref()) {
                    eval.record_request_attempt(
                        attempt,
                        None,
                        None,
                        None,
                        &[],
                        "",
                        super::tensvode_strict::MonotonicClockRecord::default(),
                        "protocol_error",
                        Some("transport_error"),
                        Some(&err.to_string()),
                    );
                }
                return Err(err);
            }
        };

        let observed_tv_headers = http_reply.observed_tv_headers();
        let header_tv_req_id = http_reply.header_tv_request_id();
        let header_id = http_reply.header_response_id();

        if !http_reply.status().is_success() {
            let code = http_reply.status();
            let hint_ms = http_reply.retry_after_ms();
            let raw_err = http_reply.error_body().await;
            let clean_err = super::sanitize_api_error(&raw_err);
            let err_excerpt: String = clean_err.chars().take(300).collect();
            let shown_provider = crate::security::redaction::redact_provider_text(&self.name);
            let label = self.name.as_str();

            tracing::warn!(
                provider = %shown_provider,
                http_status = %code,
                error_preview = %err_excerpt,
                "compatible chat endpoint returned non-success status"
            );

            if !strict_mode && Self::is_native_tool_schema_unsupported(code, &clean_err) {
                tracing::warn!("endpoint rejected native tools field; retrying with prompt-guided XML instructions");
                let guided_turns = Self::with_prompt_guided_tool_instructions(req.messages, req.tools);
                let reply_prose = self.chat_with_history(&guided_turns, model_id, temp).await?;
                let mut meter = ProviderUsageAccumulator::new();
                meter.record_estimated_completion_chars(reply_prose.chars().count());
                return Ok((plain_text_chat_response(reply_prose), meter.finish(), None));
            }

            if !strict_mode && code == StatusCode::NOT_FOUND && self.allow_responses_fallback {
                return match self.chat_via_responses(token, &prepared_turns, model_id).await {
                    Ok(reply_prose) => {
                        let mut meter = ProviderUsageAccumulator::new();
                        meter.record_estimated_completion_chars(reply_prose.chars().count());
                        Ok((plain_text_chat_response(reply_prose), meter.finish(), None))
                    }
                    Err(resp_err) if super::attempt_accounting::is_local_refusal(&resp_err) => Err(resp_err),
                    Err(resp_err) => Err(anyhow::anyhow!(
                        "{label} API error ({code}): {clean_err} (chat completions unavailable; responses fallback failed: {resp_err})"
                    )),
                };
            }

            let formatted_err = format!("{label} API error ({code}): {clean_err}");
            if let (Some(eval), Some(attempt)) = (eval_session.as_ref(), eval_attempt.as_ref()) {
                eval.record_request_attempt(
                    attempt,
                    None,
                    header_tv_req_id.as_deref().or(header_id.as_deref()),
                    Some(observed_tv_headers),
                    &[],
                    "",
                    super::tensvode_strict::MonotonicClockRecord::default(),
                    "protocol_error",
                    Some("http_non_success"),
                    Some(&formatted_err),
                );
            }
            if Self::names_a_root_combinator_rejection(code, &clean_err)
                && let Some(hint) = self.root_combinator_declaration_hint(model_id)
            {
                return Err(RootCombinatorRejection {
                    upstream: formatted_err,
                    hint,
                }
                .into());
            }
            return Err(super::with_retry_after(formatted_err, hint_ms));
        }

        let decoded: ApiChatResponse = match http_reply.parse_native().await {
            Ok(d) => d,
            Err(err) => {
                if let (Some(eval), Some(attempt)) = (eval_session.as_ref(), eval_attempt.as_ref()) {
                    eval.record_request_attempt(
                        attempt,
                        None,
                        header_tv_req_id.as_deref().or(header_id.as_deref()),
                        Some(observed_tv_headers),
                        &[],
                        "",
                        super::tensvode_strict::MonotonicClockRecord::default(),
                        "protocol_error",
                        Some("decode_error"),
                        Some(&err.to_string()),
                    );
                }
                return Err(err);
            }
        };
        let observed_model = decoded.model.clone();
        let response_id = decoded
            .id
            .as_deref()
            .and_then(sanitize_provider_response_id)
            .or(header_id);
        let reported_usage = decoded.usage.and_then(OpenAiCompatibleUsage::into_reported);
        let first_msg = match take_primary_choice_message(&self.name, decoded) {
            Ok(msg) => msg,
            Err(err) => {
                if let (Some(eval), Some(attempt)) = (eval_session.as_ref(), eval_attempt.as_ref()) {
                    eval.record_request_attempt(
                        attempt,
                        observed_model.as_deref(),
                        response_id.as_deref().or(header_tv_req_id.as_deref()),
                        Some(observed_tv_headers),
                        &[],
                        "",
                        super::tensvode_strict::MonotonicClockRecord::default(),
                        "protocol_error",
                        Some("empty_choices"),
                        Some(&err.to_string()),
                    );
                }
                return Err(err);
            }
        };

        let structured = match self.parse_native_response_with_mode(first_msg, req.tools, strict_mode) {
            Ok(parsed) => parsed,
            Err(err) => {
                if let (Some(eval), Some(attempt)) = (eval_session.as_ref(), eval_attempt.as_ref()) {
                    eval.record_request_attempt(
                        attempt,
                        observed_model.as_deref(),
                        response_id.as_deref().or(header_tv_req_id.as_deref()),
                        Some(observed_tv_headers),
                        &[],
                        "",
                        super::tensvode_strict::MonotonicClockRecord::default(),
                        "protocol_error",
                        Some("strict_tool_call_error"),
                        Some(&err.to_string()),
                    );
                }
                return Err(err);
            }
        };
        if let (Some(eval), Some(attempt)) = (eval_session.as_ref(), eval_attempt.as_ref()) {
            let visible_text = structured
                .text
                .as_deref()
                .map(wire::strip_think_tags)
                .unwrap_or_default();
            if let Err(err) = eval.verify_response_integrity(
                attempt,
                observed_model.as_deref(),
                header_tv_req_id.as_deref(),
                response_id.as_deref(),
                Some(&observed_tv_headers),
                &structured.tool_calls,
            ) {
                let detail = err.to_string();
                eval.record_request_attempt(
                    attempt,
                    observed_model.as_deref(),
                    response_id.as_deref().or(header_tv_req_id.as_deref()),
                    Some(observed_tv_headers),
                    &structured.tool_calls,
                    &visible_text,
                    super::tensvode_strict::MonotonicClockRecord::default(),
                    "protocol_error",
                    Some("response_integrity_failed"),
                    Some(&detail),
                );
                return Err(err);
            }
            eval.record_request_attempt(
                attempt,
                observed_model.as_deref(),
                response_id.as_deref().or(header_tv_req_id.as_deref()),
                Some(observed_tv_headers),
                &structured.tool_calls,
                &visible_text,
                super::tensvode_strict::MonotonicClockRecord::default(),
                "completed",
                None,
                None,
            );
        }
        let final_usage = reported_usage.unwrap_or_else(|| {
            let char_total = structured.text.as_deref().map_or(0, |s| s.chars().count())
                + structured.reasoning_content.as_deref().map_or(0, |s| s.chars().count());
            ProviderUsageAccumulator::new().finish_or_estimate_completion_chars(char_total)
        });
        Ok((structured, final_usage, response_id))
    }

    pub(self) fn is_native_tool_schema_unsupported(code: StatusCode, err_text: &str) -> bool {
        matches!(code, StatusCode::BAD_REQUEST | StatusCode::UNPROCESSABLE_ENTITY) && {
            let normalized = err_text.to_ascii_lowercase();
            let has_field_rejection = normalized.contains("unknown parameter: tools")
                || normalized.contains("unsupported parameter: tools")
                || normalized.contains("unrecognized field `tools`");
            let has_capability_rejection = normalized.contains("does not support tools")
                || normalized.contains("function calling is not supported")
                || normalized.contains("tool_choice");
            has_field_rejection || has_capability_rejection
        }
    }

    pub(self) const fn stream_options_retry_status(status: StatusCode) -> bool {
        matches!(
            status,
            StatusCode::BAD_REQUEST | StatusCode::NOT_FOUND | StatusCode::UNPROCESSABLE_ENTITY
        )
    }
}

fn sanitize_tool_call_log_preview(input: &str) -> String {
    let scrubbed = crate::security::redaction::redact_secrets(input);
    if scrubbed.chars().count() <= TOOL_CALL_LOG_PREVIEW_CHARS {
        return scrubbed;
    }
    scrubbed.chars().take(TOOL_CALL_LOG_PREVIEW_CHARS).collect()
}

#[prx_async_trait]
impl Provider for adapter_types::CompatibleEndpointAdapter {
    fn accounting_targets(&self, model: &str) -> Option<super::AccountingTargets> {
        let mut urls = vec![self.chat_completions_url()];
        if self.allow_responses_fallback {
            urls.push(self.responses_url());
        }
        Some(super::AccountingTargets::chat(
            model,
            urls,
            self.outbound_credential().ok()?,
        ))
    }

    fn supports_attempt_accounting(&self) -> bool {
        true
    }

    fn tool_schema_dialect(&self) -> ToolSchemaDialect {
        let undeclared_models = self
            .tool_schema_dialects
            .iter()
            .find(|(model, _)| model.is_none())
            .map_or(ToolSchemaDialect::Raw, |(_, dialect)| *dialect);
        super::traits::unanimous_dialect(
            std::iter::once(undeclared_models).chain(self.tool_schema_dialects.iter().map(|(_, dialect)| *dialect)),
        )
    }

    fn tool_schema_dialect_for(&self, model: &str) -> ToolSchemaDialect {
        self.tool_schema_dialect_for_model(model)
    }

    fn capabilities(&'_ self) -> ProviderCapabilities {
        let mut caps = ProviderCapabilities::default();
        caps.native_tool_calling = true;
        caps.vision = true;
        caps
    }

    async fn chat_with_system(&self, sys: Option<&str>, prompt: &str, m: &str, temp: f64) -> anyhow::Result<String> {
        let token = self.outbound_credential()?;
        let mut wire_turns = Vec::with_capacity(2);
        if self.fold_system_into_user {
            let combined = sys.map_or_else(|| prompt.to_owned(), |sys_text| format!("{sys_text}\n\n{prompt}"));
            wire_turns.push(Message {
                role: "user".to_owned(),
                content: combined,
            });
        } else {
            if let Some(s) = sys {
                wire_turns.push(Message {
                    role: "system".to_owned(),
                    content: s.to_owned(),
                });
            }
            wire_turns.push(Message {
                role: "user".to_owned(),
                content: prompt.to_owned(),
            });
        }

        let payload = ApiChatRequest {
            model: m.to_owned(),
            messages: wire_turns,
            temperature: temp,
            stream: NON_STREAMING,
            tools: NO_JSON_TOOLS,
            tool_choice: NO_TOOL_CHOICE,
            stream_options: None,
        };

        let target_url = self.chat_completions_url();
        let label = self.name.as_str();
        let mut fallback_turns = Vec::with_capacity(2);
        if let Some(s) = sys {
            fallback_turns.push(ChatMessage::system(s));
        }
        fallback_turns.push(ChatMessage::user(prompt));
        if self.fold_system_into_user {
            fallback_turns = Self::flatten_system_messages(&fallback_turns);
        }

        let eval_session = super::tensvode_strict::current_tv_eval_session();
        let strict_mode = eval_session.as_ref().is_some_and(|s| s.is_strict());
        let client = self.make_client();
        let eval_attempt = if let Some(ref eval) = eval_session {
            Some(
                eval.prepare_request_attempt(&client, &target_url, &payload.model, &fallback_turns, None, false)
                    .await?,
            )
        } else {
            None
        };

        let wire_doc = super::parameter_wire::request(
            self.configured_label.as_deref().unwrap_or(label),
            super::parameter_wire::Format::Compatible,
            &payload.model,
            &payload,
        );
        let mut req_builder = client.post(&target_url).json(&wire_doc);
        if let (Some(eval), Some(attempt)) = (eval_session.as_ref(), eval_attempt.as_ref()) {
            req_builder = eval.apply_request_headers(req_builder, attempt);
        }
        let http_reply = match self.dispatch_authed_clean(req_builder, token).await {
            Ok(resp) => resp,
            Err(err) => {
                if let (Some(eval), Some(attempt)) = (eval_session.as_ref(), eval_attempt.as_ref()) {
                    eval.record_request_attempt(
                        attempt,
                        None,
                        None,
                        None,
                        &[],
                        "",
                        super::tensvode_strict::MonotonicClockRecord::default(),
                        "protocol_error",
                        Some("http_transport_error"),
                        Some(&err.to_string()),
                    );
                }
                return Err(err);
            }
        };

        let observed_tv_headers = super::tensvode_strict::ObservedTvHeaders::from_header_map(http_reply.headers());
        let header_tv_req_id = super::tensvode_strict::header_tv_request_id_from_headers(http_reply.headers());
        let header_resp_id = super::traits::response_id_from_headers(http_reply.headers());

        if !http_reply.status().is_success() {
            let code = http_reply.status();
            let hint_ms = super::traits::retry_after_ms_from_headers(http_reply.headers());
            let raw_err = super::read_error_body(http_reply).await;
            let clean_err = super::sanitize_api_error(&raw_err);

            if !strict_mode && code == StatusCode::NOT_FOUND && self.allow_responses_fallback {
                return match self.chat_via_responses(token, &fallback_turns, m).await {
                    Ok(prose) => Ok(prose),
                    Err(resp_err) => Err(anyhow::anyhow!(
                        "{label} API error ({code}): {clean_err} (chat completions unavailable; responses fallback failed: {resp_err})"
                    )),
                };
            }
            if let (Some(eval), Some(attempt)) = (eval_session.as_ref(), eval_attempt.as_ref()) {
                eval.record_request_attempt(
                    attempt,
                    None,
                    header_tv_req_id.as_deref().or(header_resp_id.as_deref()),
                    Some(observed_tv_headers),
                    &[],
                    "",
                    super::tensvode_strict::MonotonicClockRecord::default(),
                    "protocol_error",
                    Some("http_error"),
                    Some(&format!("{code}: {clean_err}")),
                );
            }
            return Err(super::with_retry_after(
                format!("{label} API error ({code}): {clean_err}"),
                hint_ms,
            ));
        }

        let raw_body = match http_reply.text().await.map_err(reqwest::Error::without_url) {
            Ok(body) => body,
            Err(err) => {
                if let (Some(eval), Some(attempt)) = (eval_session.as_ref(), eval_attempt.as_ref()) {
                    eval.record_request_attempt(
                        attempt,
                        None,
                        header_tv_req_id.as_deref().or(header_resp_id.as_deref()),
                        Some(observed_tv_headers),
                        &[],
                        "",
                        super::tensvode_strict::MonotonicClockRecord::default(),
                        "protocol_error",
                        Some("response_body_read_error"),
                        Some(&err.to_string()),
                    );
                }
                return Err(err.into());
            }
        };
        let decoded = match parse_chat_response_body(label, &raw_body) {
            Ok(parsed_doc) => parsed_doc,
            Err(err) => {
                if let (Some(eval), Some(attempt)) = (eval_session.as_ref(), eval_attempt.as_ref()) {
                    eval.record_request_attempt(
                        attempt,
                        None,
                        header_tv_req_id.as_deref().or(header_resp_id.as_deref()),
                        Some(observed_tv_headers),
                        &[],
                        "",
                        super::tensvode_strict::MonotonicClockRecord::default(),
                        "protocol_error",
                        Some("response_parse_error"),
                        Some(&err.to_string()),
                    );
                }
                return Err(err);
            }
        };
        let resp_model = decoded.model.clone();
        let resp_id = decoded
            .id
            .as_deref()
            .and_then(sanitize_provider_response_id)
            .or(header_resp_id);
        let output = match take_primary_choice_message(label, decoded).map(legacy_choice_output) {
            Ok(out) => out,
            Err(err) => {
                if let (Some(eval), Some(attempt)) = (eval_session.as_ref(), eval_attempt.as_ref()) {
                    eval.record_request_attempt(
                        attempt,
                        resp_model.as_deref(),
                        resp_id.as_deref().or(header_tv_req_id.as_deref()),
                        Some(observed_tv_headers),
                        &[],
                        "",
                        super::tensvode_strict::MonotonicClockRecord::default(),
                        "protocol_error",
                        Some("empty_choices"),
                        Some(&err.to_string()),
                    );
                }
                return Err(err);
            }
        };
        if let (Some(eval), Some(attempt)) = (eval_session.as_ref(), eval_attempt.as_ref()) {
            let mut clocks = super::tensvode_strict::MonotonicClockRecord::default();
            clocks.response_end_mono_us = Some(eval.elapsed_us());
            if let Err(err) = eval.verify_response_integrity(
                attempt,
                resp_model.as_deref(),
                header_tv_req_id.as_deref(),
                resp_id.as_deref(),
                Some(&observed_tv_headers),
                &[],
            ) {
                let detail = err.to_string();
                eval.record_request_attempt(
                    attempt,
                    resp_model.as_deref(),
                    resp_id.as_deref().or(header_tv_req_id.as_deref()),
                    Some(observed_tv_headers),
                    &[],
                    &output,
                    clocks,
                    "protocol_error",
                    Some("response_integrity_failed"),
                    Some(&detail),
                );
                return Err(err);
            }
            eval.record_request_attempt(
                attempt,
                resp_model.as_deref(),
                resp_id.as_deref().or(header_tv_req_id.as_deref()),
                Some(observed_tv_headers),
                &[],
                &output,
                clocks,
                "completed",
                None,
                None,
            );
        }
        Ok(output)
    }

    async fn chat_with_history(&'_ self, turns: TurnSlice<'_>, m: &str, temp: f64) -> anyhow::Result<String> {
        let token = self.outbound_credential()?;
        let prepared = if self.fold_system_into_user {
            Self::flatten_system_messages(turns)
        } else {
            turns.to_vec()
        };

        let payload = ApiChatRequest {
            model: m.to_owned(),
            messages: build_plain_wire_messages(&prepared),
            temperature: temp,
            stream: NON_STREAMING,
            tools: NO_JSON_TOOLS,
            tool_choice: NO_TOOL_CHOICE,
            stream_options: None,
        };

        let target_url = self.chat_completions_url();
        let label = self.name.as_str();
        let eval_session = super::tensvode_strict::current_tv_eval_session();
        let strict_mode = eval_session.as_ref().is_some_and(|s| s.is_strict());
        let client = self.make_client();
        let eval_attempt = if let Some(ref eval) = eval_session {
            Some(
                eval.prepare_request_attempt(&client, &target_url, &payload.model, &prepared, None, false)
                    .await?,
            )
        } else {
            None
        };

        let wire_doc = super::parameter_wire::request(
            self.configured_label.as_deref().unwrap_or(label),
            super::parameter_wire::Format::Compatible,
            &payload.model,
            &payload,
        );
        let mut authed_post = self.attach_auth(client.post(&target_url), token);
        if let (Some(eval), Some(attempt)) = (eval_session.as_ref(), eval_attempt.as_ref()) {
            authed_post = eval.apply_request_headers(authed_post, attempt);
        }
        let kind = super::attempt_accounting::PhysicalKind::Chat;
        let http_reply =
            match super::attempt_accounting::send_json(authed_post, m, &target_url, token, &wire_doc, kind).await {
                Ok(resp) => resp,
                Err(err) => {
                    if let (Some(eval), Some(attempt)) = (eval_session.as_ref(), eval_attempt.as_ref()) {
                        eval.record_request_attempt(
                            attempt,
                            None,
                            None,
                            None,
                            &[],
                            "",
                            super::tensvode_strict::MonotonicClockRecord::default(),
                            "protocol_error",
                            Some("http_transport_error"),
                            Some(&err.to_string()),
                        );
                    }
                    return Err(err);
                }
            };

        let observed_tv_headers = http_reply.observed_tv_headers();
        let header_tv_req_id = http_reply.header_tv_request_id();
        let header_resp_id = http_reply.header_response_id();

        if !http_reply.status().is_success() {
            if !strict_mode && http_reply.status() == StatusCode::NOT_FOUND && self.allow_responses_fallback {
                return match self.chat_via_responses(token, &prepared, m).await {
                    Ok(prose) => Ok(prose),
                    Err(resp_err) if super::attempt_accounting::is_local_refusal(&resp_err) => Err(resp_err),
                    Err(resp_err) => Err(anyhow::anyhow!(
                        "{label} API error (chat completions unavailable; responses fallback failed: {resp_err})"
                    )),
                };
            }
            let api_err = http_reply.api_error(label).await;
            if let (Some(eval), Some(attempt)) = (eval_session.as_ref(), eval_attempt.as_ref()) {
                eval.record_request_attempt(
                    attempt,
                    None,
                    header_tv_req_id.as_deref().or(header_resp_id.as_deref()),
                    Some(observed_tv_headers),
                    &[],
                    "",
                    super::tensvode_strict::MonotonicClockRecord::default(),
                    "protocol_error",
                    Some("http_error"),
                    Some(&api_err.to_string()),
                );
            }
            return Err(api_err);
        }

        let raw_body = match http_reply.text().await {
            Ok(body) => body,
            Err(err) => {
                if let (Some(eval), Some(attempt)) = (eval_session.as_ref(), eval_attempt.as_ref()) {
                    eval.record_request_attempt(
                        attempt,
                        None,
                        header_tv_req_id.as_deref().or(header_resp_id.as_deref()),
                        Some(observed_tv_headers),
                        &[],
                        "",
                        super::tensvode_strict::MonotonicClockRecord::default(),
                        "protocol_error",
                        Some("response_body_read_error"),
                        Some(&err.to_string()),
                    );
                }
                return Err(err);
            }
        };
        let decoded = match parse_chat_response_body(label, &raw_body) {
            Ok(parsed_doc) => parsed_doc,
            Err(err) => {
                if let (Some(eval), Some(attempt)) = (eval_session.as_ref(), eval_attempt.as_ref()) {
                    eval.record_request_attempt(
                        attempt,
                        None,
                        header_tv_req_id.as_deref().or(header_resp_id.as_deref()),
                        Some(observed_tv_headers),
                        &[],
                        "",
                        super::tensvode_strict::MonotonicClockRecord::default(),
                        "protocol_error",
                        Some("response_parse_error"),
                        Some(&err.to_string()),
                    );
                }
                return Err(err);
            }
        };
        let resp_model = decoded.model.clone();
        let resp_id = decoded
            .id
            .as_deref()
            .and_then(sanitize_provider_response_id)
            .or(header_resp_id);
        let output = match take_primary_choice_message(label, decoded).map(legacy_choice_output) {
            Ok(out) => out,
            Err(err) => {
                if let (Some(eval), Some(attempt)) = (eval_session.as_ref(), eval_attempt.as_ref()) {
                    eval.record_request_attempt(
                        attempt,
                        resp_model.as_deref(),
                        resp_id.as_deref().or(header_tv_req_id.as_deref()),
                        Some(observed_tv_headers),
                        &[],
                        "",
                        super::tensvode_strict::MonotonicClockRecord::default(),
                        "protocol_error",
                        Some("empty_choices"),
                        Some(&err.to_string()),
                    );
                }
                return Err(err);
            }
        };
        if let (Some(eval), Some(attempt)) = (eval_session.as_ref(), eval_attempt.as_ref()) {
            let mut clocks = super::tensvode_strict::MonotonicClockRecord::default();
            clocks.response_end_mono_us = Some(eval.elapsed_us());
            if let Err(err) = eval.verify_response_integrity(
                attempt,
                resp_model.as_deref(),
                header_tv_req_id.as_deref(),
                resp_id.as_deref(),
                Some(&observed_tv_headers),
                &[],
            ) {
                let detail = err.to_string();
                eval.record_request_attempt(
                    attempt,
                    resp_model.as_deref(),
                    resp_id.as_deref().or(header_tv_req_id.as_deref()),
                    Some(observed_tv_headers),
                    &[],
                    &output,
                    clocks,
                    "protocol_error",
                    Some("response_integrity_failed"),
                    Some(&detail),
                );
                return Err(err);
            }
            eval.record_request_attempt(
                attempt,
                resp_model.as_deref(),
                resp_id.as_deref().or(header_tv_req_id.as_deref()),
                Some(observed_tv_headers),
                &[],
                &output,
                clocks,
                "completed",
                None,
                None,
            );
        }
        Ok(output)
    }

    async fn chat_with_tools(&self, h: TurnSlice<'_>, f: JsonSlice<'_>, m: &str, t: f64) -> ReplyOut {
        let token = self.outbound_credential()?;
        let prepared = if self.fold_system_into_user {
            Self::flatten_system_messages(h)
        } else {
            h.to_vec()
        };
        let has_tools = !f.is_empty();
        let payload = ApiChatRequest {
            model: m.to_owned(),
            messages: build_plain_wire_messages(&prepared),
            temperature: t,
            stream: NON_STREAMING,
            tools: has_tools.then(|| f.to_vec()),
            tool_choice: has_tools.then(|| "auto".to_owned()),
            stream_options: None,
        };

        let target_url = self.chat_completions_url();
        let label = self.name.as_str();
        let eval_session = super::tensvode_strict::current_tv_eval_session();
        let strict_mode = eval_session.as_ref().is_some_and(|s| s.is_strict());
        let client = self.make_client();
        let eval_attempt = if let Some(ref eval) = eval_session {
            Some(
                eval.prepare_request_attempt_raw_tools(&client, &target_url, &payload.model, &prepared, f, false)
                    .await?,
            )
        } else {
            None
        };

        let wire_doc = super::parameter_wire::request(
            self.configured_label.as_deref().unwrap_or(label),
            super::parameter_wire::Format::Compatible,
            &payload.model,
            &payload,
        );
        let mut req_builder = client.post(&target_url).json(&wire_doc);
        if let (Some(eval), Some(attempt)) = (eval_session.as_ref(), eval_attempt.as_ref()) {
            req_builder = eval.apply_request_headers(req_builder, attempt);
        }
        let send_outcome = self.dispatch_authed(req_builder, token).await;

        let http_reply = match send_outcome {
            Ok(resp) => resp,
            Err(transport_err) => {
                let clean_err = transport_err.without_url();
                if let (Some(eval), Some(attempt)) = (eval_session.as_ref(), eval_attempt.as_ref()) {
                    eval.record_request_attempt(
                        attempt,
                        None,
                        None,
                        None,
                        &[],
                        "",
                        super::tensvode_strict::MonotonicClockRecord::default(),
                        "protocol_error",
                        Some("http_transport_error"),
                        Some(&clean_err.to_string()),
                    );
                }
                if strict_mode {
                    return Err(anyhow::anyhow!(
                        "{label} native tool transport error (fallback forbidden in strict mode): {clean_err}"
                    ));
                }
                let shown_provider = crate::security::redaction::redact_provider_text(label);
                tracing::event!(
                    tracing::Level::WARN,
                    provider = %shown_provider,
                    error = %clean_err,
                    "native tool transport error; falling back to plain history completion"
                );
                let prose = self.chat_with_history(h, m, t).await?;
                return Ok(plain_text_chat_response(prose));
            }
        };

        let observed_tv_headers = super::tensvode_strict::ObservedTvHeaders::from_header_map(http_reply.headers());
        let header_tv_req_id = super::tensvode_strict::header_tv_request_id_from_headers(http_reply.headers());
        let header_resp_id = super::traits::response_id_from_headers(http_reply.headers());

        if !http_reply.status().is_success() {
            let api_err = super::api_error(label, http_reply).await;
            if let (Some(eval), Some(attempt)) = (eval_session.as_ref(), eval_attempt.as_ref()) {
                eval.record_request_attempt(
                    attempt,
                    None,
                    header_tv_req_id.as_deref().or(header_resp_id.as_deref()),
                    Some(observed_tv_headers),
                    &[],
                    "",
                    super::tensvode_strict::MonotonicClockRecord::default(),
                    "protocol_error",
                    Some("http_error"),
                    Some(&api_err.to_string()),
                );
            }
            return Err(api_err);
        }

        let raw_body = match http_reply.text().await.map_err(reqwest::Error::without_url) {
            Ok(body) => body,
            Err(err) => {
                if let (Some(eval), Some(attempt)) = (eval_session.as_ref(), eval_attempt.as_ref()) {
                    eval.record_request_attempt(
                        attempt,
                        None,
                        header_tv_req_id.as_deref().or(header_resp_id.as_deref()),
                        Some(observed_tv_headers),
                        &[],
                        "",
                        super::tensvode_strict::MonotonicClockRecord::default(),
                        "protocol_error",
                        Some("response_body_read_error"),
                        Some(&err.to_string()),
                    );
                }
                return Err(err.into());
            }
        };
        let decoded = match parse_chat_response_body(label, &raw_body) {
            Ok(parsed_doc) => parsed_doc,
            Err(err) => {
                if let (Some(eval), Some(attempt)) = (eval_session.as_ref(), eval_attempt.as_ref()) {
                    eval.record_request_attempt(
                        attempt,
                        None,
                        header_tv_req_id.as_deref().or(header_resp_id.as_deref()),
                        Some(observed_tv_headers),
                        &[],
                        "",
                        super::tensvode_strict::MonotonicClockRecord::default(),
                        "protocol_error",
                        Some("response_parse_error"),
                        Some(&err.to_string()),
                    );
                }
                return Err(err);
            }
        };
        let resp_model = decoded.model.clone();
        let resp_id = decoded
            .id
            .as_deref()
            .and_then(sanitize_provider_response_id)
            .or(header_resp_id);
        let primary_msg = match take_primary_choice_message(label, decoded) {
            Ok(msg) => msg,
            Err(err) => {
                if let (Some(eval), Some(attempt)) = (eval_session.as_ref(), eval_attempt.as_ref()) {
                    eval.record_request_attempt(
                        attempt,
                        resp_model.as_deref(),
                        resp_id.as_deref().or(header_tv_req_id.as_deref()),
                        Some(observed_tv_headers),
                        &[],
                        "",
                        super::tensvode_strict::MonotonicClockRecord::default(),
                        "protocol_error",
                        Some("empty_choices"),
                        Some(&err.to_string()),
                    );
                }
                return Err(err);
            }
        };

        let visible_prose = primary_msg.visible_content_optional();
        let reasoning_trace = primary_msg.reasoning();
        let mut extracted_calls = Vec::new();
        let mut strict_tool_err: Option<anyhow::Error> = None;
        for (idx, wire_tc) in primary_msg.tool_calls.unwrap_or_default().into_iter().enumerate() {
            let Some(fn_part) = wire_tc.function else {
                if strict_mode {
                    strict_tool_err = Some(anyhow::anyhow!(
                        "strict Tensvode chat_with_tools tool_calls[{idx}] missing function object"
                    ));
                    break;
                }
                continue;
            };
            let Some(fn_name) = fn_part.name.filter(|s| !s.trim().is_empty()) else {
                if strict_mode {
                    strict_tool_err = Some(anyhow::anyhow!(
                        "strict Tensvode chat_with_tools tool_calls[{idx}] missing function.name"
                    ));
                    break;
                }
                continue;
            };
            let id = match wire_tc.id.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                Some(server_id) => server_id.to_owned(),
                None if strict_mode => {
                    strict_tool_err = Some(anyhow::anyhow!(
                        "strict Tensvode chat_with_tools tool_calls[{idx}] ('{fn_name}') missing server-assigned id"
                    ));
                    break;
                }
                None => fresh_tool_call_id(),
            };
            let fn_args = match fn_part.arguments.as_deref().filter(|s| !s.trim().is_empty()) {
                Some(raw) => raw.to_owned(),
                None if strict_mode => {
                    strict_tool_err = Some(anyhow::anyhow!(
                        "strict Tensvode chat_with_tools tool_calls[{idx}] ('{fn_name}', id='{id}') missing arguments"
                    ));
                    break;
                }
                None => "{}".to_owned(),
            };
            extracted_calls.push(ProviderToolCall {
                id,
                name: fn_name,
                arguments: fn_args,
            });
        }
        if let Some(err) = strict_tool_err {
            if let (Some(eval), Some(attempt)) = (eval_session.as_ref(), eval_attempt.as_ref()) {
                let mut clocks = super::tensvode_strict::MonotonicClockRecord::default();
                clocks.response_end_mono_us = Some(eval.elapsed_us());
                eval.record_request_attempt(
                    attempt,
                    resp_model.as_deref(),
                    resp_id.as_deref().or(header_tv_req_id.as_deref()),
                    Some(observed_tv_headers),
                    &extracted_calls,
                    visible_prose.as_deref().unwrap_or(""),
                    clocks,
                    "protocol_error",
                    Some("strict_tool_call_error"),
                    Some(&err.to_string()),
                );
            }
            return Err(err);
        }

        if let (Some(eval), Some(attempt)) = (eval_session.as_ref(), eval_attempt.as_ref()) {
            let mut clocks = super::tensvode_strict::MonotonicClockRecord::default();
            clocks.response_end_mono_us = Some(eval.elapsed_us());
            let visible_ref = visible_prose.as_deref().unwrap_or("");
            if let Err(err) = eval.verify_response_integrity(
                attempt,
                resp_model.as_deref(),
                header_tv_req_id.as_deref(),
                resp_id.as_deref(),
                Some(&observed_tv_headers),
                &extracted_calls,
            ) {
                let detail = err.to_string();
                eval.record_request_attempt(
                    attempt,
                    resp_model.as_deref(),
                    resp_id.as_deref().or(header_tv_req_id.as_deref()),
                    Some(observed_tv_headers),
                    &extracted_calls,
                    visible_ref,
                    clocks,
                    "protocol_error",
                    Some("response_integrity_failed"),
                    Some(&detail),
                );
                return Err(err);
            }
            eval.record_request_attempt(
                attempt,
                resp_model.as_deref(),
                resp_id.as_deref().or(header_tv_req_id.as_deref()),
                Some(observed_tv_headers),
                &extracted_calls,
                visible_ref,
                clocks,
                "completed",
                None,
                None,
            );
        }

        Ok(StructuredReply {
            text: visible_prose,
            tool_calls: extracted_calls,
            reasoning_content: reasoning_trace,
        })
    }

    async fn chat(&self, req: ProviderChatRequest<'_>, m: &str, temp: f64) -> ReplyOut {
        let (reply, _usage, _id) = self.execute_metered_chat(req, m, temp).await?;
        Ok(reply)
    }

    async fn chat_traced(&self, req: ProviderChatRequest<'_>, m: &str, temp: f64) -> anyhow::Result<ChatTrace> {
        let started_at = chrono::Utc::now();
        let (response, tokens_used, provider_response_id) = self.execute_metered_chat(req, m, temp).await?;
        let finished_at = chrono::Utc::now();
        Ok(ChatTrace {
            response,
            attempts: vec![ProviderAttempt {
                seq: 1,
                provider: self.name.clone(),
                model: m.to_owned(),
                started_at,
                finished_at,
                status: AttemptStatus::Success,
                error_class: None,
                error_message: None,
                provider_response_id,
            }],
            final_provider: self.name.clone(),
            final_model: m.to_owned(),
            served_member: None,
            tokens_used,
        })
    }

    fn supports_native_tools(&'_ self) -> core::primitive::bool {
        true
    }

    fn supports_streaming(&'_ self) -> core::primitive::bool {
        true
    }

    fn stream_chat_with_system(&self, sy: OptStr<'_>, pr: &str, md: &str, tp: f64, op: StreamOptions) -> ChunkStream {
        let token = match self.outbound_credential_for_stream() {
            Ok(cred) => cred,
            Err(reason) => return Box::pin(stream::once(async move { Err(StreamError::Provider(reason)) })),
        };

        let mut wire_turns = Vec::with_capacity(2);
        if let Some(sys_text) = sy {
            wire_turns.push(Message {
                role: "system".to_owned(),
                content: sys_text.to_owned(),
            });
        }
        wire_turns.push(Message {
            role: "user".to_owned(),
            content: pr.to_owned(),
        });

        let payload = ApiChatRequest {
            model: md.to_owned(),
            messages: wire_turns,
            temperature: tp,
            stream: Some(op.enabled),
            tools: NO_JSON_TOOLS,
            tool_choice: NO_TOOL_CHOICE,
            stream_options: op.enabled.then_some(StreamUsageOptions { include_usage: true }),
        };

        let target_url = self.chat_completions_url();
        let http = self.make_streaming_client();
        let style = self.auth_header.clone();
        let display_label = self.name.clone();
        let param_key = self.configured_label.clone().unwrap_or_else(|| self.name.clone());
        let count_tokens = op.count_tokens;
        let stream_enabled = op.enabled;
        let eval_session = super::tensvode_strict::current_tv_eval_session();
        let mut eval_turns = Vec::with_capacity(2);
        if let Some(sys_text) = sy {
            eval_turns.push(ChatMessage::system(sys_text));
        }
        eval_turns.push(ChatMessage::user(pr));

        let (tx, rx) = tokio::sync::mpsc::channel::<StreamResult<StreamChunk>>(STREAM_BRIDGE_CAPACITY);

        spawn_until_closed(tx.clone(), async move {
            let eval_attempt = if let Some(ref eval) = eval_session {
                match eval
                    .prepare_request_attempt(&http, &target_url, &payload.model, &eval_turns, None, stream_enabled)
                    .await
                {
                    Ok(attempt) => Some(attempt),
                    Err(err) => {
                        let _ = tx.send(Err(StreamError::Provider(err.to_string()))).await;
                        return;
                    }
                }
            } else {
                None
            };
            let mut attempt_guard = eval_session.as_ref().zip(eval_attempt.as_ref()).map(|(eval, attempt)| {
                super::tensvode_strict::AttemptReceiptGuard::new(std::sync::Arc::clone(eval), attempt.clone())
            });
            let call = super::liveness::CallStart::now();
            let first_doc = super::parameter_wire::request(
                &param_key,
                super::parameter_wire::Format::Compatible,
                &payload.model,
                &payload,
            );
            let mut first_req =
                Self::attach_auth_with_style(http.post(&target_url).json(&first_doc), &style, token.as_deref())
                    .header("Accept", "text/event-stream");
            if let (Some(eval), Some(attempt)) = (eval_session.as_ref(), eval_attempt.as_ref()) {
                first_req = eval.apply_request_headers(first_req, attempt);
            }

            let allow_stream_opts_retry = eval_session.as_ref().is_none_or(|e| e.allows_retries());
            let mut opened = call.send(STREAM_DECODER_LABEL, first_req).await;
            if allow_stream_opts_retry
                && let Ok(ref resp) = opened
                && !resp.status().is_success()
                && payload.stream_options.is_some()
                && Self::stream_options_retry_status(resp.status())
            {
                let rejected_code = resp.status();
                let shown_label = crate::security::redaction::redact_provider_text(&display_label);
                tracing::debug!(provider = %shown_label, code = %rejected_code, "retrying SSE stream without stream_options");
                if let Some(ref eval) = eval_session {
                    eval.note_retry();
                }

                let mut retry_payload = payload;
                retry_payload.stream_options = None;
                let retry_doc = super::parameter_wire::retry_request(
                    &param_key,
                    super::parameter_wire::Format::Compatible,
                    &retry_payload.model,
                    &retry_payload,
                );
                let mut retry_req =
                    Self::attach_auth_with_style(http.post(&target_url).json(&retry_doc), &style, token.as_deref())
                        .header("Accept", "text/event-stream");
                if let (Some(eval), Some(attempt)) = (eval_session.as_ref(), eval_attempt.as_ref()) {
                    retry_req = eval.apply_request_headers(retry_req, attempt);
                }
                opened = call.send(STREAM_DECODER_LABEL, retry_req).await;
            }

            match opened {
                Err(stream_err) => {
                    if let Some(ref mut g) = attempt_guard {
                        g.disarm();
                    }
                    if let (Some(eval), Some(attempt)) = (eval_session.as_ref(), eval_attempt.as_ref()) {
                        eval.record_request_attempt(
                            attempt,
                            None,
                            None,
                            None,
                            &[],
                            "",
                            super::tensvode_strict::MonotonicClockRecord::default(),
                            "protocol_error",
                            Some("stream_connect_error"),
                            Some(&stream_err.to_string()),
                        );
                    }
                    let _ = tx.send(Err(stream_err)).await;
                }
                Ok(http_resp) if !http_resp.status().is_success() => {
                    if let Some(ref mut g) = attempt_guard {
                        g.disarm();
                    }
                    let api_err = super::stream_api_error(&display_label, http_resp).await;
                    if let (Some(eval), Some(attempt)) = (eval_session.as_ref(), eval_attempt.as_ref()) {
                        eval.record_request_attempt(
                            attempt,
                            None,
                            None,
                            None,
                            &[],
                            "",
                            super::tensvode_strict::MonotonicClockRecord::default(),
                            "protocol_error",
                            Some("stream_http_error"),
                            Some(&api_err.to_string()),
                        );
                    }
                    let _ = tx.send(Err(api_err)).await;
                }
                Ok(http_resp) => {
                    if let Some(ref mut g) = attempt_guard {
                        g.disarm();
                    }
                    let eval_ctx = eval_session.zip(eval_attempt);
                    forward_stream_until_closed(sse_bytes_to_chunks_with_eval(http_resp, count_tokens, eval_ctx), &tx)
                        .await;
                }
            }
        });

        stream::unfold(rx, |mut receiver| async move {
            receiver.recv().await.map(|item| (item, receiver))
        })
        .boxed()
    }

    fn stream_chat_with_history(&self, h: TurnSlice<'_>, m: &str, temp: f64, opts: StreamOptions) -> ChunkStream {
        let token = match self.outbound_credential_for_stream() {
            Ok(cred) => cred,
            Err(reason) => return Box::pin(stream::once(async move { Err(StreamError::Provider(reason)) })),
        };

        let count_tokens = opts.count_tokens;
        let stream_enabled = opts.enabled;
        let eval_session = super::tensvode_strict::current_tv_eval_session();
        let eval_tools = opts.tools.clone();
        let eval_turns = if eval_session.is_some() {
            if self.fold_system_into_user {
                Self::flatten_system_messages(h)
            } else {
                h.to_vec()
            }
        } else {
            Vec::new()
        };
        let payload = match self.build_streaming_history_request(h, m, temp, opts) {
            Ok(built) => built,
            Err(lower_err) => {
                let reason = lower_err.to_string();
                return Box::pin(stream::once(async move { Err(StreamError::Provider(reason)) }));
            }
        };

        let target_url = self.chat_completions_url();
        let http = self.make_streaming_client();
        let style = self.auth_header.clone();
        let display_label = self.name.clone();
        let param_key = self.configured_label.clone().unwrap_or_else(|| self.name.clone());
        let combinator_hint = payload
            .tools
            .is_some()
            .then(|| self.root_combinator_declaration_hint(m))
            .flatten();

        let (tx, rx) = tokio::sync::mpsc::channel::<StreamResult<StreamChunk>>(STREAM_BRIDGE_CAPACITY);

        spawn_until_closed(tx.clone(), async move {
            let eval_attempt = if let Some(ref eval) = eval_session {
                match eval
                    .prepare_request_attempt(
                        &http,
                        &target_url,
                        &payload.model,
                        &eval_turns,
                        eval_tools.as_deref(),
                        stream_enabled,
                    )
                    .await
                {
                    Ok(attempt) => Some(attempt),
                    Err(err) => {
                        let _ = tx.send(Err(StreamError::Provider(err.to_string()))).await;
                        return;
                    }
                }
            } else {
                None
            };
            let mut attempt_guard = eval_session.as_ref().zip(eval_attempt.as_ref()).map(|(eval, attempt)| {
                super::tensvode_strict::AttemptReceiptGuard::new(std::sync::Arc::clone(eval), attempt.clone())
            });
            let call = super::liveness::CallStart::now();
            let first_doc = super::parameter_wire::request(
                &param_key,
                super::parameter_wire::Format::Compatible,
                &payload.model,
                &payload,
            );
            let mut first_req =
                Self::attach_auth_with_style(http.post(&target_url).json(&first_doc), &style, token.as_deref())
                    .header("Accept", "text/event-stream");
            if let (Some(eval), Some(attempt)) = (eval_session.as_ref(), eval_attempt.as_ref()) {
                first_req = eval.apply_request_headers(first_req, attempt);
            }

            let allow_stream_opts_retry = eval_session.as_ref().is_none_or(|e| e.allows_retries());
            let mut opened = call.send(STREAM_DECODER_LABEL, first_req).await;
            if allow_stream_opts_retry
                && let Ok(ref resp) = opened
                && !resp.status().is_success()
                && payload.stream_options.is_some()
                && Self::stream_options_retry_status(resp.status())
            {
                let rejected_code = resp.status();
                let shown_label = crate::security::redaction::redact_provider_text(&display_label);
                tracing::debug!(provider = %shown_label, code = %rejected_code, "retrying history SSE stream without stream_options");
                if let Some(ref eval) = eval_session {
                    eval.note_retry();
                }

                let mut retry_payload = payload;
                retry_payload.stream_options = None;
                let retry_doc = super::parameter_wire::retry_request(
                    &param_key,
                    super::parameter_wire::Format::Compatible,
                    &retry_payload.model,
                    &retry_payload,
                );
                let mut retry_req =
                    Self::attach_auth_with_style(http.post(&target_url).json(&retry_doc), &style, token.as_deref())
                        .header("Accept", "text/event-stream");
                if let (Some(eval), Some(attempt)) = (eval_session.as_ref(), eval_attempt.as_ref()) {
                    retry_req = eval.apply_request_headers(retry_req, attempt);
                }
                opened = call.send(STREAM_DECODER_LABEL, retry_req).await;
            }

            match opened {
                Err(stream_err) => {
                    if let Some(ref mut g) = attempt_guard {
                        g.disarm();
                    }
                    if let (Some(eval), Some(attempt)) = (eval_session.as_ref(), eval_attempt.as_ref()) {
                        eval.record_request_attempt(
                            attempt,
                            None,
                            None,
                            None,
                            &[],
                            "",
                            super::tensvode_strict::MonotonicClockRecord::default(),
                            "protocol_error",
                            Some("stream_connect_error"),
                            Some(&stream_err.to_string()),
                        );
                    }
                    let _ = tx.send(Err(stream_err)).await;
                }
                Ok(http_resp) if !http_resp.status().is_success() => {
                    if let Some(ref mut g) = attempt_guard {
                        g.disarm();
                    }
                    let code = http_resp.status();
                    let mapped_err = match super::stream_api_error(&display_label, http_resp).await {
                        StreamError::Provider(detail) => match combinator_hint.as_deref() {
                            Some(hint) if Self::names_a_root_combinator_rejection(code, &detail) => {
                                StreamError::Provider(format!("{detail}{hint}"))
                            }
                            _ => StreamError::Provider(detail),
                        },
                        other => other,
                    };
                    if let (Some(eval), Some(attempt)) = (eval_session.as_ref(), eval_attempt.as_ref()) {
                        eval.record_request_attempt(
                            attempt,
                            None,
                            None,
                            None,
                            &[],
                            "",
                            super::tensvode_strict::MonotonicClockRecord::default(),
                            "protocol_error",
                            Some("stream_http_error"),
                            Some(&mapped_err.to_string()),
                        );
                    }
                    let _ = tx.send(Err(mapped_err)).await;
                }
                Ok(http_resp) => {
                    if let Some(ref mut g) = attempt_guard {
                        g.disarm();
                    }
                    let eval_ctx = eval_session.zip(eval_attempt);
                    forward_stream_until_closed(sse_bytes_to_chunks_with_eval(http_resp, count_tokens, eval_ctx), &tx)
                        .await;
                }
            }
        });

        stream::unfold(rx, |mut receiver| async move {
            receiver.recv().await.map(|item| (item, receiver))
        })
        .boxed()
    }

    async fn warmup(&'_ self) -> anyhow::Result<()> {
        if self.should_skip_warmup() {
            return Ok(());
        }
        if let Some(secret) = self.credential.as_deref() {
            let probe_url = self.chat_completions_url();
            let get_req = self.make_client().get(&probe_url);
            let _probe_reply = self.dispatch_authed_clean(get_req, Some(secret)).await?;
        }
        Ok(())
    }
}

#[cfg(all(test, not(doctest)))]
#[allow(clippy::expect_used, clippy::panic)]
#[path = "compatible/parameter_tests.rs"]
mod parameter_tests;

#[cfg(all(test, not(doctest)))]
#[allow(clippy::expect_used, clippy::panic)]
mod sse_tests;

#[cfg(all(test, not(doctest)))]
#[allow(clippy::expect_used, clippy::panic)]
mod tests;

#[cfg(all(test, not(doctest)))]
#[allow(clippy::expect_used, clippy::panic)]
mod secret_url_tests;
