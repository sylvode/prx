use super::{Host, config_at};
use crate::channels::ramflux::protocol::{CAP_BRIDGE_REACTION_V1, METHOD_REPLY_REACT, reply_react_idempotency_key};
use crate::channels::rich::{DEFAULT_REACTION_TOKEN, ReactReply, RichChannel, RichInbound, TurnState, group_post_body};
use crate::channels::traits::Channel;
use crate::security::{AutonomyLevel, SecurityPolicy};
use crate::tools::Tool;
use crate::tools::message_send::MessageSendTool;
use serde_json::{Value, json};
use std::sync::Arc;
use std::time::Duration;
use tokio_util::sync::CancellationToken;

fn test_security() -> Arc<SecurityPolicy> {
    Arc::new(SecurityPolicy {
        autonomy: AutonomyLevel::Full,
        workspace_dir: std::env::temp_dir(),
        ..SecurityPolicy::default()
    })
}

async fn hello_with_caps(host: &mut Host, capabilities: &[&str]) -> Value {
    host.send(&json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "bridge.hello",
        "params": {
            "protocol_version": "1",
            "agent_account_id": "agent-a",
            "capabilities": capabilities,
            "authorization": "full"
        }
    }))
    .await;
    host.recv().await
}

fn sender_json() -> Value {
    json!({
        "principal_id": "human-1",
        "device_id": "device-1",
        "display_name": "Alice",
        "kind": "human",
        "trust": "verified",
        "is_self": false
    })
}

#[tokio::test]
async fn hello_negotiates_bridge_reaction_capability_and_clears_on_disconnect() {
    let mut host = Host::connect(config_at(std::path::Path::new("/unused"))).await;
    let ack = hello_with_caps(&mut host, &["bridge_v1", CAP_BRIDGE_REACTION_V1]).await;
    let prx_caps = ack["result"]["capabilities"]
        .as_array()
        .expect("test: capabilities array");
    assert!(
        prx_caps.iter().any(|cap| cap == CAP_BRIDGE_REACTION_V1),
        "prx hello ack must advertise {CAP_BRIDGE_REACTION_V1}"
    );
    assert!(host.channel.supports_reaction());
    assert!(host.channel.supports_reactions());

    // Host without bridge_reaction_v1 fails closed.
    let mut legacy = Host::connect(config_at(std::path::Path::new("/unused"))).await;
    let _ = hello_with_caps(&mut legacy, &["bridge_v1"]).await;
    assert!(!legacy.channel.supports_reaction());
    assert!(!legacy.channel.supports_reactions());

    // Dropping the connection clears negotiated capability state.
    let channel = host.channel.clone();
    drop(host.read);
    drop(host.write);
    let cleared = tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            if !channel.supports_reaction() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
    })
    .await;
    assert!(cleared.is_ok(), "disconnect must clear supports_reaction");
}

#[tokio::test]
async fn group_header_and_dm_turn_prompt_expose_inbound_message_id() {
    let mut host = Host::connect(config_at(std::path::Path::new("/unused"))).await;
    let _ = hello_with_caps(&mut host, &["bridge_v1", CAP_BRIDGE_REACTION_V1]).await;

    host.send(&json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "inbound.message",
        "params": {
            "conversation_id": "group:g1",
            "message_id": "m-group-42",
            "sender": sender_json(),
            "chat": {
                "conversation_id": "group:g1",
                "kind": "group",
                "title": "Design",
                "member_count": 3,
                "mentioned": true
            },
            "text": "ship it?",
            "timestamp_ms": 100,
            "idempotency_key": "k-group-42"
        }
    }))
    .await;
    let _ack = host.recv().await;
    let event = tokio::time::timeout(Duration::from_secs(2), host.inbound.recv())
        .await
        .expect("test: inbound timeout")
        .expect("test: inbound event");
    let RichInbound::Message(msg) = event else {
        panic!("test: expected message");
    };
    let channel_msg = msg.to_channel_message();
    assert_eq!(channel_msg.id, "m-group-42");
    assert_eq!(
        channel_msg.content,
        "[group post | from \"Alice\" | principal human-1 | id m-group-42 | trust verified | addressed to you]\nship it?"
    );
    assert_eq!(group_post_body(&channel_msg.content), "ship it?");

    let dm_prompt = host.channel.augment_turn_prompt("Base prompt.", "dm:d1", "m-dm-99");
    assert!(dm_prompt.contains("m-dm-99"));
    assert!(dm_prompt.contains("action: \"react\""));

    let mut legacy = Host::connect(config_at(std::path::Path::new("/unused"))).await;
    let _ = hello_with_caps(&mut legacy, &["bridge_v1"]).await;
    let legacy_prompt = legacy.channel.augment_turn_prompt("Base prompt.", "dm:d1", "m-dm-99");
    assert!(!legacy_prompt.contains("m-dm-99"));
    assert!(!legacy_prompt.contains("action: \"react\""));
}

#[tokio::test]
async fn reply_react_defaults_explicit_target_remove_and_idempotency_key() {
    let mut host = Host::connect(config_at(std::path::Path::new("/unused"))).await;
    let _ = hello_with_caps(&mut host, &["bridge_v1", CAP_BRIDGE_REACTION_V1]).await;

    host.send(&json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "inbound.message",
        "params": {
            "conversation_id": "dm:d1",
            "message_id": "m-trigger-7",
            "sender": sender_json(),
            "chat": {
                "conversation_id": "dm:d1",
                "kind": "dm",
                "member_count": 2,
                "mentioned": false
            },
            "text": "give this a thumbs up",
            "timestamp_ms": 200,
            "turn_id": "wire-turn-7",
            "idempotency_key": "k-dm-7"
        }
    }))
    .await;
    let inbound_ack = host.recv().await;
    assert_eq!(inbound_ack["result"]["ok"], true);
    let wire_turn_id = "wire-turn-7";
    let _inbound = tokio::time::timeout(Duration::from_secs(2), host.inbound.recv())
        .await
        .expect("test: inbound timeout")
        .expect("test: inbound event");

    assert!(host.channel.try_claim_slot("dm:d1", "m-trigger-7", "internal-turn-1"));
    host.channel
        .bind_turn("dm:d1", "internal-turn-1", CancellationToken::new());

    let channel_arc: Arc<dyn Channel> = Arc::new(host.channel.clone());
    let tool = Arc::new(MessageSendTool::new(Arc::clone(&channel_arc), test_security()));

    // 1) Default token ("👍"), omitted message_id (resolves to triggering message), remove=false.
    let call_default = tokio::spawn({
        let tool = Arc::clone(&tool);
        async move {
            crate::channels::rich_turn::scope("dm:d1", "internal-turn-1", async move {
                tool.execute(json!({
                    "action": "react",
                    "_prx_scope": { "chat_id": "dm:d1" }
                }))
                .await
                .expect("test: tool execute")
            })
            .await
        }
    });
    let frame1 = host.recv().await;
    assert_eq!(frame1["method"], METHOD_REPLY_REACT);
    assert_eq!(frame1["params"]["conversation_id"], "dm:d1");
    assert_eq!(frame1["params"]["turn_id"], wire_turn_id);
    assert_eq!(frame1["params"]["message_id"], "m-trigger-7");
    assert_eq!(frame1["params"]["token"], DEFAULT_REACTION_TOKEN);
    assert_eq!(frame1["params"]["remove"], false);
    let expected_key1 = reply_react_idempotency_key(
        "dm:d1",
        "internal-turn-1",
        Some("m-trigger-7"),
        DEFAULT_REACTION_TOKEN,
        false,
    );
    assert_eq!(frame1["params"]["idempotency_key"], expected_key1);
    host.send(&json!({
        "jsonrpc": "2.0",
        "id": frame1["id"],
        "result": {
            "ok": true,
            "message_id": "m-trigger-7",
            "token": DEFAULT_REACTION_TOKEN,
            "removed": false
        }
    }))
    .await;
    let res1 = call_default.await.expect("test: join");
    assert!(res1.success, "expected success, got: {:?}", res1.error);
    assert!(res1.output.contains("m-trigger-7"));
    assert!(host.channel.turn_has_reaction("internal-turn-1"));

    // 2) Explicit earlier message_id, custom emoji, remove=true.
    let call_remove = tokio::spawn({
        let tool = Arc::clone(&tool);
        async move {
            crate::channels::rich_turn::scope("dm:d1", "internal-turn-1", async move {
                tool.execute(json!({
                    "action": "react",
                    "emoji": "🎉",
                    "message_id": "m-earlier-1",
                    "remove": true,
                    "_prx_scope": { "chat_id": "dm:d1" }
                }))
                .await
                .expect("test: tool execute")
            })
            .await
        }
    });
    let frame2 = host.recv().await;
    assert_eq!(frame2["method"], METHOD_REPLY_REACT);
    assert_eq!(frame2["params"]["message_id"], "m-earlier-1");
    assert_eq!(frame2["params"]["token"], "🎉");
    assert_eq!(frame2["params"]["remove"], true);
    let expected_key2 = reply_react_idempotency_key("dm:d1", "internal-turn-1", Some("m-earlier-1"), "🎉", true);
    assert_eq!(frame2["params"]["idempotency_key"], expected_key2);
    assert_ne!(expected_key1, expected_key2);
    host.send(&json!({
        "jsonrpc": "2.0",
        "id": frame2["id"],
        "result": {
            "ok": true,
            "message_id": "m-earlier-1",
            "token": "🎉",
            "removed": true
        }
    }))
    .await;
    let res2 = call_remove.await.expect("test: join");
    assert!(res2.success, "expected success, got: {:?}", res2.error);
    assert!(res2.output.contains("removed from"));
}

#[tokio::test]
async fn reply_react_negative_controls_fail_closed() {
    // 1) Host without bridge_reaction_v1: fail closed, zero wire frames.
    let mut legacy = Host::connect(config_at(std::path::Path::new("/unused"))).await;
    let _ = hello_with_caps(&mut legacy, &["bridge_v1"]).await;
    legacy
        .channel
        .bind_turn("dm:d1", "turn-legacy", CancellationToken::new());
    let legacy_tool = MessageSendTool::new(Arc::new(legacy.channel.clone()), test_security());
    let denied = crate::channels::rich_turn::scope("dm:d1", "turn-legacy", async {
        legacy_tool
            .execute(json!({ "action": "react", "emoji": "👍" }))
            .await
            .expect("test: execute")
    })
    .await;
    assert!(!denied.success);
    assert!(
        denied
            .error
            .as_deref()
            .unwrap_or_default()
            .contains(CAP_BRIDGE_REACTION_V1)
    );
    assert!(!legacy.channel.turn_has_reaction("turn-legacy"));
    let wire_probe = tokio::time::timeout(Duration::from_millis(120), legacy.recv()).await;
    assert!(
        wire_probe.is_err(),
        "no reply.react frame may be emitted without capability"
    );

    // 2) Negotiated host, but invalid scope / no active turn / cross-conversation / channel redirect.
    let mut host = Host::connect(config_at(std::path::Path::new("/unused"))).await;
    let _ = hello_with_caps(&mut host, &["bridge_v1", CAP_BRIDGE_REACTION_V1]).await;
    host.channel.bind_turn("dm:d1", "turn-neg", CancellationToken::new());
    let tool = MessageSendTool::new(Arc::new(host.channel.clone()), test_security());

    let no_turn = tool
        .execute(json!({ "action": "react", "emoji": "👍" }))
        .await
        .expect("test: execute");
    assert!(!no_turn.success);

    let wrong_scope = crate::channels::rich_turn::scope("dm:d1", "turn-neg", async {
        tool.execute(json!({
            "action": "react",
            "_prx_scope": { "chat_id": "dm:other" }
        }))
        .await
        .expect("test: execute")
    })
    .await;
    assert!(!wrong_scope.success);

    let wrong_target = crate::channels::rich_turn::scope("dm:d1", "turn-neg", async {
        tool.execute(json!({
            "action": "react",
            "target": "dm:other"
        }))
        .await
        .expect("test: execute")
    })
    .await;
    assert!(!wrong_target.success);

    let redirected = crate::channels::rich_turn::scope("dm:d1", "turn-neg", async {
        tool.execute(json!({
            "action": "react",
            "channel": "telegram"
        }))
        .await
        .expect("test: execute")
    })
    .await;
    assert!(!redirected.success);
    assert!(
        redirected
            .error
            .as_deref()
            .unwrap_or_default()
            .contains("cannot be redirected")
    );

    // 3) Host responds with ok=false -> fails closed and does NOT mark turn_has_reaction.
    let ok_false_task = tokio::spawn({
        let channel = host.channel.clone();
        async move {
            channel
                .send_reaction(&ReactReply {
                    conversation_id: "dm:d1".to_owned(),
                    turn_id: "turn-neg".to_owned(),
                    message_id: Some("m-1".to_owned()),
                    token: "👍".to_owned(),
                    remove: false,
                })
                .await
        }
    });
    let frame = host.recv().await;
    assert_eq!(frame["method"], METHOD_REPLY_REACT);
    host.send(&json!({
        "jsonrpc": "2.0",
        "id": frame["id"],
        "result": { "ok": false, "message_id": "m-1", "token": "👍", "removed": false }
    }))
    .await;
    let err = ok_false_task.await.expect("test: join");
    assert!(err.is_err(), "ok=false must fail closed");
    assert!(!host.channel.turn_has_reaction("turn-neg"));

    // 4) Host responds with JSON-RPC error -> fails closed and does NOT mark turn_has_reaction.
    let rpc_err_task = tokio::spawn({
        let channel = host.channel.clone();
        async move {
            channel
                .send_reaction(&ReactReply {
                    conversation_id: "dm:d1".to_owned(),
                    turn_id: "turn-neg".to_owned(),
                    message_id: Some("m-missing".to_owned()),
                    token: "👍".to_owned(),
                    remove: false,
                })
                .await
        }
    });
    let frame_err = host.recv().await;
    assert_eq!(frame_err["method"], METHOD_REPLY_REACT);
    host.send(&json!({
        "jsonrpc": "2.0",
        "id": frame_err["id"],
        "error": { "code": -32602, "message": "message not found" }
    }))
    .await;
    let err2 = rpc_err_task.await.expect("test: join");
    assert!(err2.is_err(), "rpc error must fail closed");
    assert!(!host.channel.turn_has_reaction("turn-neg"));
}

#[tokio::test]
async fn react_only_turn_skips_empty_reply_text_and_react_plus_text_sends_both() {
    let mut host = Host::connect(config_at(std::path::Path::new("/unused"))).await;
    let _ = hello_with_caps(&mut host, &["bridge_v1", CAP_BRIDGE_REACTION_V1]).await;

    // Case A: react-only turn closes with turn.status=done and ZERO reply.text.
    host.channel
        .bind_turn("dm:d1", "turn-react-only", CancellationToken::new());
    let react_task = tokio::spawn({
        let channel = host.channel.clone();
        async move {
            channel
                .send_reaction(&ReactReply {
                    conversation_id: "dm:d1".to_owned(),
                    turn_id: "turn-react-only".to_owned(),
                    message_id: Some("m-1".to_owned()),
                    token: "👍".to_owned(),
                    remove: false,
                })
                .await
                .expect("test: react")
        }
    });
    let react_frame = host.recv().await;
    assert_eq!(react_frame["method"], METHOD_REPLY_REACT);
    host.send(&json!({
        "jsonrpc": "2.0",
        "id": react_frame["id"],
        "result": { "ok": true, "message_id": "m-1", "token": "👍", "removed": false }
    }))
    .await;
    let _ = react_task.await.expect("test: join react");
    assert!(host.channel.turn_has_reaction("turn-react-only"));

    let complete_only = tokio::spawn({
        let channel = host.channel.clone();
        async move {
            crate::channels::rich_turn::complete_turn(
                &channel,
                "dm:d1",
                "turn-react-only",
                0,
                "",
                TurnState::Done,
                "done",
            )
            .await;
        }
    });
    let mut methods_only = Vec::new();
    loop {
        let frame = host.recv().await;
        let method = frame["method"].as_str().unwrap_or_default().to_owned();
        let state = frame["params"]["state"].as_str().map(str::to_owned);
        host.send(&json!({ "jsonrpc": "2.0", "id": frame["id"], "result": { "ok": true } }))
            .await;
        methods_only.push(method.clone());
        if method == "turn.status" && state.as_deref() == Some("done") {
            break;
        }
    }
    complete_only.await.expect("test: join complete");
    assert!(
        !methods_only.iter().any(|m| m == "reply.text"),
        "react-only turn must not emit empty reply.text, got: {methods_only:?}"
    );
    assert!(methods_only.iter().any(|m| m == "turn.status"));

    // Case B: react + text turn sends both reply.react and reply.text before turn.status=done.
    host.channel
        .bind_turn("dm:d1", "turn-react-text", CancellationToken::new());
    let react_task2 = tokio::spawn({
        let channel = host.channel.clone();
        async move {
            channel
                .send_reaction(&ReactReply {
                    conversation_id: "dm:d1".to_owned(),
                    turn_id: "turn-react-text".to_owned(),
                    message_id: Some("m-2".to_owned()),
                    token: "❤️".to_owned(),
                    remove: false,
                })
                .await
                .expect("test: react")
        }
    });
    let react_frame2 = host.recv().await;
    assert_eq!(react_frame2["method"], METHOD_REPLY_REACT);
    host.send(&json!({
        "jsonrpc": "2.0",
        "id": react_frame2["id"],
        "result": { "ok": true, "message_id": "m-2", "token": "❤️", "removed": false }
    }))
    .await;
    let _ = react_task2.await.expect("test: join react2");

    let complete_both = tokio::spawn({
        let channel = host.channel.clone();
        async move {
            crate::channels::rich_turn::complete_turn(
                &channel,
                "dm:d1",
                "turn-react-text",
                1,
                "On it!",
                TurnState::Done,
                "done",
            )
            .await;
        }
    });
    let mut saw_text = false;
    loop {
        let frame = host.recv().await;
        let method = frame["method"].as_str().unwrap_or_default().to_owned();
        if method == "reply.text" && frame["params"]["text"] == "On it!" {
            saw_text = true;
        }
        let state = frame["params"]["state"].as_str().map(str::to_owned);
        host.send(&json!({ "jsonrpc": "2.0", "id": frame["id"], "result": { "ok": true } }))
            .await;
        if method == "turn.status" && state.as_deref() == Some("done") {
            break;
        }
    }
    complete_both.await.expect("test: join complete both");
    assert!(saw_text, "react + text turn must still deliver reply.text");
}
