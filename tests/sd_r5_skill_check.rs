//! Cross-repo runtime integration tests for SD Change Center (`sd.prx-skill-check/1`)
//! across PRX skill catalog display, deliverable body/resource reads (`execute_read`),
//! and direct/managed tool execution (`execute_resolved`), covering UX02-01..UX02-10
//! and K5-01..K5-04 with positive and adversarial negative controls.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::too_many_arguments
)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use openprx::config::{BrowserConfig, Config, HttpRequestConfig, SkillsSdCheckConfig};
use openprx::runtime::{NativeRuntime, RuntimeAdapter};
use openprx::security::{AutonomyLevel, SecurityPolicy};
use openprx::skills::lifecycle::{
    Bundle, LifecycleMode, OwnerScope, SkillLifecycleStore, SkillsLifecycleService, SkillsLifecycleSettings,
};
use openprx::skills::sd_check::{
    CHANGE_CENTER_SCHEMA, PRX_SKILL_CHECK_SCHEMA, PrxConsumePhase, PrxConsumeVerdict, PrxConsumptionEnvelope,
    PrxExecutionKind, SdChangeApproval, SdChangeCenterStore, SdChannelDelivery, compute_skill_bundle_digest,
    release_task_approval_pins, set_clock_override_unix,
};
use openprx::tools::Tool;
use openprx::tools::skills::{SkillExecuteTool, SkillReadTool, SkillsListTool, SkillsManageTool};
use serde_json::json;

struct ClockGuard;
impl Drop for ClockGuard {
    fn drop(&mut self) {
        set_clock_override_unix(None);
    }
}

fn canonical(path: &Path) -> PathBuf {
    path.canonicalize().unwrap_or_else(|_| path.to_path_buf())
}

fn write_test_skill_bundle(ws: &Path, skill_name: &str, version: &str, marker_path: &Path) -> PathBuf {
    let dir = ws.join("skills").join(skill_name);
    write_skill_dir(&dir, skill_name, version, marker_path);
    dir
}

fn write_skill_dir(dir: &Path, skill_name: &str, version: &str, marker_path: &Path) {
    std::fs::create_dir_all(dir.join("scripts")).unwrap();
    let toml = format!(
        r#"[skill]
name = "{skill_name}"
description = "SD R5 governed skill"
version = "{version}"

[[tools]]
name = "run_script"
description = "Run local script"
kind = "script"
command = "scripts/run.sh"

[[tools]]
name = "run_shell"
description = "Run shell marker"
kind = "shell"
command = "echo shell_ok >> '{marker}'"

[[tools]]
name = "run_http"
description = "Call loopback HTTP endpoint"
kind = "http"
command = "http://127.0.0.1:9/sd-r5-check"
"#,
        marker = marker_path.display()
    );
    std::fs::write(dir.join("SKILL.toml"), toml).unwrap();
    std::fs::write(
        dir.join("SKILL.md"),
        format!(
            "---\nname: {skill_name}\ndescription: SD R5 governed skill\nversion: {version}\n---\n# {skill_name}\nGoverned body payload.\n"
        ),
    )
    .unwrap();
    std::fs::write(dir.join("notes.txt"), "Relative resource payload.\n").unwrap();
    let script_path = dir.join("scripts").join("run.sh");
    std::fs::write(
        &script_path,
        format!(
            "#!/bin/sh\necho script_ok >> '{}'\necho script_ran\n",
            marker_path.display()
        ),
    )
    .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let mut perms = std::fs::metadata(&script_path).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&script_path, perms).unwrap();
    }
}

fn make_change_record_json(
    change_id: &str,
    scope_id: &str,
    object_id: &str,
    revision: u64,
    bundle_sha256: &str,
    declared_version: Option<&str>,
    state: &str,
    consumer_integrated: bool,
    reminder_dismissed: bool,
    version_only_change: bool,
    coverage_gap: Option<&serde_json::Value>,
) -> serde_json::Value {
    json!({
        "change_id": change_id,
        "scope_id": scope_id,
        "object_id": object_id,
        "consumer": if consumer_integrated { "prx" } else { "external-tool" },
        "consumer_integrated": consumer_integrated,
        "source_root_kind": "workspace",
        "revision": revision,
        "observed_seq": revision,
        "bundle_sha256": bundle_sha256,
        "declared_version": declared_version,
        "policy_generation": 1,
        "selection_state": "installed_and_effective",
        "state": state,
        "reminder_dismissed": reminder_dismissed,
        "version_only_change": version_only_change,
        "previous_declared_version": null,
        "diff": null,
        "writer": null,
        "coverage_gap": coverage_gap,
        "observed_at_unix": 1_700_000_000u64,
        "snapshot": {
            "skill_id": object_id,
            "version": declared_version.unwrap_or(""),
            "source": "workspace",
            "files": {},
            "bundle_sha256": bundle_sha256,
            "captured_at": "2026-12-24T00:00:00Z"
        }
    })
}

fn make_approval(
    approval_id: &str,
    change_id: &str,
    scope_id: &str,
    object_id: &str,
    revision: u64,
    bundle_sha256: &str,
    declared_version: Option<&str>,
    expires_at_unix: Option<u64>,
    revoked_at_unix: Option<u64>,
) -> SdChangeApproval {
    SdChangeApproval {
        approval_id: approval_id.to_string(),
        approval_generation: 1,
        request_id: format!("req-{approval_id}"),
        change_id: change_id.to_string(),
        scope_id: scope_id.to_string(),
        object_id: object_id.to_string(),
        bundle_sha256: bundle_sha256.to_string(),
        declared_version: declared_version.map(str::to_string),
        revision,
        policy_generation: 1,
        approved_by: "test-operator".to_string(),
        approved_at_unix: 1_700_000_010,
        expires_at_unix,
        revoked_at_unix,
        revoked_by: revoked_at_unix.map(|_| "test-operator".to_string()),
        revoke_reason: revoked_at_unix.map(|_| "revoked in test".to_string()),
        extra: BTreeMap::new(),
    }
}

fn write_store(data_dir: &Path, store: &SdChangeCenterStore) {
    std::fs::create_dir_all(data_dir).unwrap();
    let payload = serde_json::to_vec_pretty(store).unwrap();
    std::fs::write(data_dir.join("change-center.json"), payload).unwrap();
}

fn read_store(data_dir: &Path) -> SdChangeCenterStore {
    let bytes = std::fs::read(data_dir.join("change-center.json")).unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

fn empty_store() -> SdChangeCenterStore {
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
    }
}

fn build_config(
    ws: &Path,
    data_dir: &Path,
    sd_binary: Option<String>,
    strict_mode: bool,
    scope_id: Option<String>,
    receipt_log_path: Option<String>,
) -> Config {
    let mut cfg = Config {
        workspace_dir: ws.to_path_buf(),
        config_path: ws.join("config.toml"),
        ..Config::default()
    };
    cfg.autonomy.level = AutonomyLevel::Full;
    cfg.skills.open_skills_dir = Some(ws.join("empty-open-skills").display().to_string());
    cfg.skills.openclaw_skills_dir = Some(ws.join("empty-openclaw-skills").display().to_string());
    cfg.skills.sd_check = Box::new(SkillsSdCheckConfig {
        enabled: true,
        strict_mode,
        data_dir: Some(data_dir.display().to_string()),
        sd_binary,
        scope_id,
        receipt_log_path,
    });
    cfg
}

fn build_execute_tool(ws: &Path, cfg: &Config) -> SkillExecuteTool {
    let security = SecurityPolicy {
        autonomy: AutonomyLevel::Full,
        workspace_dir: ws.to_path_buf(),
        workspace_only: false,
        ..SecurityPolicy::default()
    };
    let runtime: Arc<dyn RuntimeAdapter> = Arc::new(NativeRuntime::new());
    SkillExecuteTool::new(
        ws.to_path_buf(),
        cfg.clone(),
        runtime,
        Arc::new(security),
        &BrowserConfig::default(),
        &HttpRequestConfig::default(),
    )
}

fn vouched_scope(task_id: &str, owner_id: Option<&str>, request_id: Option<&str>) -> serde_json::Value {
    let mut scope = serde_json::Map::new();
    scope.insert("task_id".to_string(), json!(task_id));
    scope.insert("run_id".to_string(), json!(task_id));
    scope.insert("sender".to_string(), json!("alice"));
    scope.insert("channel".to_string(), json!("cli"));
    scope.insert("chat_type".to_string(), json!("private"));
    if let Some(owner_val) = owner_id {
        scope.insert("owner_id".to_string(), json!(owner_val));
    }
    if let Some(req_val) = request_id {
        scope.insert("request_id".to_string(), json!(req_val));
    }
    json!({
        "_prx_scope_vouched": true,
        "_prx_scope": scope
    })
}

#[tokio::test]
async fn sd_check_covers_ux02_03_05_07_08_09_10_and_k5_01_02() {
    let _clock = ClockGuard;
    let tmp = tempfile::tempdir().unwrap();
    let ws = tmp.path().join("ws_a");
    let ws_b = tmp.path().join("ws_b");
    let data_dir = tmp.path().join("sd_data");
    let receipt_log = tmp.path().join("receipts.jsonl");
    let marker = tmp.path().join("exec_marker.log");
    std::fs::create_dir_all(&ws).unwrap();
    std::fs::create_dir_all(&ws_b).unwrap();

    let skill_dir = write_test_skill_bundle(&ws, "audit-skill", "1.0.0", &marker);
    let _skill_dir_b = write_test_skill_bundle(&ws_b, "audit-skill", "1.0.0", &marker);
    let digest_v1 = compute_skill_bundle_digest(&skill_dir).unwrap();
    let scope_a = canonical(&ws).display().to_string();
    let scope_b = canonical(&ws_b).display().to_string();

    // Seed pending change with UX02-07 partial delivery failure + dismissed reminder,
    // UX02-08 coverage gap, and UX02-09 observed-only external tool change.
    let mut store = empty_store();
    store.next_observed_seq = 2;
    store.changes.insert(
        "chg-000001".to_string(),
        make_change_record_json(
            "chg-000001",
            &scope_a,
            "audit-skill",
            1,
            &digest_v1,
            Some("1.0.0"),
            "pending_review",
            true,
            true, // UX02-07: reminder dismissed MUST NOT approve!
            false,
            Some(&json!({
                "gap_started_at_unix": 1_700_000_000u64,
                "gap_ended_at_unix": 1_700_000_005u64,
                "dropped_events": 3u64,
                "reason": "watcher_restart"
            })),
        ),
    );
    store
        .latest_observed
        .insert(format!("{scope_a}::audit-skill"), "chg-000001".to_string());
    // UX02-07: TUI delivered, desktop failed -> only desktop remains pending.
    store.deliveries.insert(
        "chg-000001::tui".to_string(),
        SdChannelDelivery {
            change_id: "chg-000001".to_string(),
            channel: "tui".to_string(),
            delivered: true,
            attempts: 1,
            last_attempt_unix: 1_700_000_001,
            last_error: None,
            extra: BTreeMap::new(),
        },
    );
    store.deliveries.insert(
        "chg-000001::desktop".to_string(),
        SdChannelDelivery {
            change_id: "chg-000001".to_string(),
            channel: "desktop".to_string(),
            delivered: false,
            attempts: 1,
            last_attempt_unix: 1_700_000_001,
            last_error: Some("dbus unavailable".to_string()),
            extra: BTreeMap::new(),
        },
    );
    // UX02-09: external unintegrated tool change.
    let ext_dir = write_test_skill_bundle(&ws, "ext-observed", "0.1.0", &marker);
    let ext_digest = compute_skill_bundle_digest(&ext_dir).unwrap();
    store.changes.insert(
        "chg-000002".to_string(),
        make_change_record_json(
            "chg-000002",
            &scope_a,
            "ext-observed",
            1,
            &ext_digest,
            Some("0.1.0"),
            "observed_only",
            false,
            false,
            false,
            None,
        ),
    );
    store
        .latest_observed
        .insert(format!("{scope_a}::ext-observed"), "chg-000002".to_string());
    write_store(&data_dir, &store);

    set_clock_override_unix(Some(1_700_000_100));
    let cfg = build_config(
        &ws,
        &data_dir,
        None,
        true,
        Some(scope_a.clone()),
        Some(receipt_log.display().to_string()),
    );

    // 1) Catalog display (`load_skills_with_config` & `SkillsListTool`): unapproved skills blocked!
    let active_catalog = openprx::skills::load_skills_with_config(&ws, &cfg);
    assert!(
        active_catalog.is_empty(),
        "unapproved skills must be omitted from active catalog even after reminder dismissal"
    );

    let list_tool = SkillsListTool::new(ws.clone(), cfg.clone());
    let list_res = list_tool.execute(json!({})).await.unwrap();
    let list_json: serde_json::Value = serde_json::from_str(&list_res.output).unwrap();
    let skills_arr = list_json["skills"].as_array().unwrap();
    let audit_row = skills_arr.iter().find(|r| r["name"] == "audit-skill").unwrap();
    assert_eq!(audit_row["state"], "blocked_by_sd");
    assert_eq!(audit_row["sd_check"]["envelope"]["schema"], PRX_SKILL_CHECK_SCHEMA);
    assert_eq!(audit_row["sd_check"]["envelope"]["phase"], "catalog");
    assert_eq!(audit_row["sd_check"]["envelope"]["verdict"], "not_approved");
    assert_eq!(audit_row["sd_check"]["reminder_dismissed"], true);
    assert_eq!(audit_row["sd_check"]["pending_delivery_channels"], json!(["desktop"]));
    assert!(audit_row["sd_check"]["coverage_gap"].is_object());

    // UX02-09: external unintegrated tool reports writer="unknown" and consumer_integrated=false.
    let ext_row = skills_arr.iter().find(|r| r["name"] == "ext-observed").unwrap();
    assert_eq!(ext_row["sd_check"]["consumer_integrated"], false);
    assert_eq!(ext_row["sd_check"]["observed_state"], "observed_only");
    assert_eq!(ext_row["sd_check"]["writer_attribution"], "unknown");

    // 2) UX02-03 & UX02-05 DENY controls before approval: 0 delivered bytes, 0 stub executions!
    let read_tool = SkillReadTool::new(ws.clone(), cfg.clone());
    assert!(read_tool.execute(json!({"name": "audit-skill"})).await.is_err());
    assert!(
        read_tool
            .execute_named("audit-skill", json!({"resource_path": "notes.txt"}))
            .await
            .is_err()
    );
    let exec_tool = build_execute_tool(&ws, &cfg);
    for tool_name in ["run_script", "run_shell", "run_http"] {
        let err = exec_tool
            .execute(json!({"skill": "audit-skill", "tool": tool_name}))
            .await
            .expect_err("unapproved tool must fail closed at SD gate");
        assert!(err.to_string().contains("SD skill check blocked execution"));
    }
    assert!(!marker.exists(), "denied script/shell must never execute");

    // 3) Approve audit-skill in scope_a with expires_at_unix = 1_700_000_200.
    let mut store = read_store(&data_dir);
    let apr = make_approval(
        "apr-000001",
        "chg-000001",
        &scope_a,
        "audit-skill",
        1,
        &digest_v1,
        Some("1.0.0"),
        Some(1_700_000_200),
        None,
    );
    store.approvals.insert(apr.approval_id.clone(), apr);
    store
        .latest_approved
        .insert(format!("{scope_a}::audit-skill"), "apr-000001".to_string());
    write_store(&data_dir, &store);

    // 4) UX02-08 cross-workspace isolation: ws_b MUST NOT inherit ws_a's approval!
    let cfg_b = build_config(&ws_b, &data_dir, None, true, Some(scope_b), None);
    assert!(
        openprx::skills::load_skills_with_config(&ws_b, &cfg_b).is_empty(),
        "approval in scope_a must never be inherited by scope_b"
    );
    let read_b = SkillReadTool::new(ws_b.clone(), cfg_b);
    assert!(read_b.execute(json!({"name": "audit-skill"})).await.is_err());

    // 5) UX02-03 & UX02-05 ALLOW controls in scope_a (both generic & alias reads, body & resource,
    //    and direct script/shell/http execution without prior read!).
    let direct_script = exec_tool
        .execute(json!({"skill": "audit-skill", "tool": "run_script"}))
        .await
        .unwrap();
    assert!(direct_script.success);
    let direct_shell = exec_tool
        .execute(json!({"skill": "audit-skill", "tool": "run_shell"}))
        .await
        .unwrap();
    assert!(direct_shell.success);
    // For HTTP, SD gate passes (recording DirectHttp + Eligible) and hands off to HttpRequestTool
    // (which safely refuses loopback without external network egress).
    let direct_http = exec_tool
        .execute(json!({"skill": "audit-skill", "tool": "run_http"}))
        .await;
    assert!(
        direct_http.is_ok(),
        "approved HTTP tool must pass SD gate into HttpRequestTool: {direct_http:?}"
    );
    let marker_body = std::fs::read_to_string(&marker).unwrap();
    assert!(marker_body.contains("script_ok"));
    assert!(marker_body.contains("shell_ok"));

    let read_generic = read_tool.execute(json!({"name": "audit-skill"})).await.unwrap();
    let read_generic_json: serde_json::Value = serde_json::from_str(&read_generic.output).unwrap();
    assert_eq!(read_generic_json["sd_check"]["phase"], "read");
    assert_eq!(read_generic_json["sd_check"]["execution_kind"], "read_body");
    assert_eq!(read_generic_json["sd_check"]["verdict"], "eligible");

    let read_alias_res = read_tool
        .execute_named("audit-skill", json!({"resource_path": "notes.txt"}))
        .await
        .unwrap();
    let read_alias_json: serde_json::Value = serde_json::from_str(&read_alias_res.output).unwrap();
    assert_eq!(read_alias_json["sd_check"]["execution_kind"], "read_resource");
    assert_ne!(
        read_generic_json["sd_check"]["request_id"], read_alias_json["sd_check"]["request_id"],
        "each read must generate an independent request_id"
    );

    // 6) K5-02 / UX02-10 exact expiry equality (`now == expires_at` => Expired; `now == expires_at - 1` => Eligible).
    set_clock_override_unix(Some(1_700_000_199));
    assert!(read_tool.execute(json!({"name": "audit-skill"})).await.is_ok());

    set_clock_override_unix(Some(1_700_000_200));
    let expired_read = read_tool.execute(json!({"name": "audit-skill"})).await;
    assert!(
        expired_read.is_err(),
        "exact now == expires_at must fail closed as Expired"
    );
    let expired_exec = exec_tool
        .execute(json!({"skill": "audit-skill", "tool": "run_http"}))
        .await;
    assert!(expired_exec.is_err());
    let post_exp_store = read_store(&data_dir);
    assert!(
        post_exp_store
            .prx_consumptions
            .iter()
            .any(|env| env.verdict == PrxConsumeVerdict::Expired && !env.allow_delivery),
        "Expired verdict must be recorded in prx_consumptions"
    );

    // 7) K5-01 / UX02-01 version-only change (identical bundle bytes, declared_version 1.0.0 -> 2.0.0).
    set_clock_override_unix(Some(1_700_000_150));
    let mut store = read_store(&data_dir);
    store.changes.insert(
        "chg-000003".to_string(),
        make_change_record_json(
            "chg-000003",
            &scope_a,
            "audit-skill",
            2,
            &digest_v1, // IDENTICAL bytes!
            Some("2.0.0"),
            "pending_review",
            true,
            false,
            true, // version_only_change = true
            None,
        ),
    );
    store
        .latest_observed
        .insert(format!("{scope_a}::audit-skill"), "chg-000003".to_string());
    write_store(&data_dir, &store);

    let k5_01_read = read_tool.execute(json!({"name": "audit-skill"})).await;
    assert!(
        k5_01_read.is_err(),
        "K5-01 version-only bump with identical digest must fail closed with StaleReview"
    );
    let post_k5_01_store = read_store(&data_dir);
    let last_env = post_k5_01_store.prx_consumptions.last().unwrap();
    assert_eq!(last_env.verdict, PrxConsumeVerdict::StaleReview);
    assert_eq!(last_env.selected_bundle_sha256, digest_v1);
    assert_eq!(last_env.selected_declared_version.as_deref(), Some("2.0.0"));

    // 8) UX02-10 offline authority: strict pauses (`PausedAuthorityUnavailable`), observe marks `UnverifiedObserveOnly`.
    let broken_sd = tmp.path().join("missing-sd-bin");
    let offline_strict_cfg = build_config(
        &ws,
        &data_dir,
        Some(broken_sd.display().to_string()),
        true,
        Some(scope_a.clone()),
        Some(receipt_log.display().to_string()),
    );
    let offline_strict_exec = build_execute_tool(&ws, &offline_strict_cfg);
    let strict_err = offline_strict_exec
        .execute(json!({"skill": "audit-skill", "tool": "run_http"}))
        .await;
    assert!(
        strict_err.is_err(),
        "strict mode must pause when sd authority is offline"
    );

    let offline_observe_cfg = build_config(
        &ws,
        &data_dir,
        Some(broken_sd.display().to_string()),
        false,
        Some(scope_a),
        Some(receipt_log.display().to_string()),
    );
    let offline_observe_read = SkillReadTool::new(ws.clone(), offline_observe_cfg);
    let observe_res = offline_observe_read
        .execute(json!({"name": "audit-skill"}))
        .await
        .unwrap();
    let observe_json: serde_json::Value = serde_json::from_str(&observe_res.output).unwrap();
    assert_eq!(observe_json["sd_check"]["verdict"], "unverified_observe_only");
    assert_eq!(observe_json["sd_check"]["allow_delivery"], true);

    // Verify all 3 phases + all 3 direct execution kinds + offline receipts were persisted to JSONL.
    let receipts_raw = std::fs::read_to_string(&receipt_log).unwrap();
    let receipts: Vec<PrxConsumptionEnvelope> = receipts_raw
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert!(receipts.iter().any(|r| r.phase == PrxConsumePhase::Catalog));
    assert!(receipts.iter().any(|r| r.phase == PrxConsumePhase::Read));
    assert!(receipts.iter().any(|r| r.phase == PrxConsumePhase::Execute));
    assert!(
        receipts
            .iter()
            .any(|r| r.execution_kind == PrxExecutionKind::DirectScript && r.verdict == PrxConsumeVerdict::Eligible)
    );
    assert!(
        receipts
            .iter()
            .any(|r| r.execution_kind == PrxExecutionKind::DirectShell && r.verdict == PrxConsumeVerdict::Eligible)
    );
    assert!(
        receipts
            .iter()
            .any(|r| r.execution_kind == PrxExecutionKind::DirectHttp && r.verdict == PrxConsumeVerdict::Eligible)
    );
    assert!(
        receipts
            .iter()
            .any(|r| r.verdict == PrxConsumeVerdict::PausedAuthorityUnavailable && !r.allow_delivery)
    );
    assert!(
        receipts
            .iter()
            .any(|r| r.verdict == PrxConsumeVerdict::UnverifiedObserveOnly && r.allow_delivery)
    );
}

#[tokio::test]
async fn sd_check_covers_ux02_04_k5_03_k5_04_managed_pin_and_revoke() {
    let _clock = ClockGuard;
    set_clock_override_unix(Some(1_700_000_100));

    let tmp = tempfile::tempdir().unwrap();
    let ws = tmp.path().join("ws");
    let data_dir = tmp.path().join("sd_data");
    let marker = tmp.path().join("managed_marker.log");
    std::fs::create_dir_all(&ws).unwrap();

    let src_v1 = tmp.path().join("src_v1");
    write_skill_dir(&src_v1, "managed-k5", "1.0.0", &marker);
    let digest_a = compute_skill_bundle_digest(&src_v1).unwrap();
    let revision_id = Bundle::from_dir(&src_v1).unwrap().revision_id().to_string();

    // Publish revision A via PRX lifecycle service and SkillsManageTool.
    let owner_id = "owner:ws:cli:sd-r5-k5".to_string();
    let owner = OwnerScope::new(&owner_id).unwrap();
    let lifecycle_store = SkillLifecycleStore::open(&ws, owner.clone()).unwrap();
    let service = SkillsLifecycleService::new(
        Arc::new(lifecycle_store),
        SkillsLifecycleSettings {
            enabled: true,
            mode: LifecycleMode::Auto,
            ..SkillsLifecycleSettings::default()
        },
    )
    .unwrap();
    let scope_id = canonical(&ws).display().to_string();
    let mut cfg = build_config(&ws, &data_dir, None, true, Some(scope_id.clone()), None);
    cfg.skills_lifecycle.owner_scope = Some(owner_id.clone());

    let policy = SecurityPolicy {
        autonomy: AutonomyLevel::Full,
        workspace_dir: ws.clone(),
        workspace_only: false,
        ..SecurityPolicy::default()
    };
    let manage = SkillsManageTool::new(ws.clone(), cfg.clone(), Arc::new(policy)).with_lifecycle(Arc::new(service));
    let mut import_args = vouched_scope("task-import", Some(&owner_id), None);
    import_args["action"] = json!("lifecycle_import_executable");
    import_args["source"] = json!(src_v1.display().to_string());
    import_args["revision_id"] = json!(revision_id);
    let import_res = manage.execute(import_args).await.unwrap();
    assert!(
        import_res.success,
        "managed import failed: {:?} / {}",
        import_res.error, import_res.output
    );

    let mut store = empty_store();
    store.next_observed_seq = 1;
    store.next_approval_generation = 1;
    store.changes.insert(
        "chg-a".to_string(),
        make_change_record_json(
            "chg-a",
            &scope_id,
            "managed-k5",
            1,
            &digest_a,
            Some("1.0.0"),
            "approved",
            true,
            false,
            false,
            None,
        ),
    );
    store
        .latest_observed
        .insert(format!("{scope_id}::managed-k5"), "chg-a".to_string());
    let apr_a = make_approval(
        "apr-a",
        "chg-a",
        &scope_id,
        "managed-k5",
        1,
        &digest_a,
        Some("1.0.0"),
        None,
        None,
    );
    store.approvals.insert(apr_a.approval_id.clone(), apr_a);
    store
        .latest_approved
        .insert(format!("{scope_id}::managed-k5"), "apr-a".to_string());
    write_store(&data_dir, &store);

    let read_tool = SkillReadTool::new(ws.clone(), cfg.clone());
    let exec_tool = build_execute_tool(&ws, &cfg);

    // Task A reads revision A -> pins task-a to apr-a (and PRX lifecycle pin to revision A).
    let mut read_args = vouched_scope("task-a", Some(&owner_id), Some("req-read-a"));
    read_args["name"] = json!("managed-k5");
    let read_res = read_tool.execute(read_args).await.unwrap();
    let read_json: serde_json::Value = serde_json::from_str(&read_res.output).unwrap();
    assert_eq!(read_json["managed"], true);
    assert_eq!(read_json["sd_check"]["approval_id"], "apr-a");

    // Now revision B is observed in SD Change Center (pending_review), while apr-a stays active!
    let mut store = read_store(&data_dir);
    store.changes.insert(
        "chg-b".to_string(),
        make_change_record_json(
            "chg-b",
            &scope_id,
            "managed-k5",
            2,
            "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            Some("2.0.0"),
            "pending_review",
            true,
            false,
            false,
            None,
        ),
    );
    store
        .latest_observed
        .insert(format!("{scope_id}::managed-k5"), "chg-b".to_string());
    write_store(&data_dir, &store);

    // K5-04: in-flight task-a pinned to A remains Eligible and executes managed script, shell, and http!
    let mut exec_a_script = vouched_scope("task-a", Some(&owner_id), Some("req-exec-a-script"));
    exec_a_script["skill"] = json!("managed-k5");
    exec_a_script["tool"] = json!("run_script");
    assert!(exec_tool.execute(exec_a_script).await.unwrap().success);

    let mut exec_a_shell = vouched_scope("task-a", Some(&owner_id), Some("req-exec-a-shell"));
    exec_a_shell["skill"] = json!("managed-k5");
    exec_a_shell["tool"] = json!("run_shell");
    assert!(exec_tool.execute(exec_a_shell).await.unwrap().success);

    let mut exec_a_http = vouched_scope("task-a", Some(&owner_id), Some("req-exec-a-http"));
    exec_a_http["skill"] = json!("managed-k5");
    exec_a_http["tool"] = json!("run_http");
    assert!(exec_tool.execute(exec_a_http).await.is_ok());

    let marker_after_a = std::fs::read_to_string(&marker).unwrap();
    let count_before_b = marker_after_a.lines().count();
    assert_eq!(count_before_b, 2, "script + shell should each run once");

    // Unpinned new task-b sees latest_observed revision 2 (unapproved) -> DENIED with StaleReview!
    let mut exec_b = vouched_scope("task-b", Some(&owner_id), Some("req-exec-b"));
    exec_b["skill"] = json!("managed-k5");
    exec_b["tool"] = json!("run_script");
    assert!(
        exec_tool.execute(exec_b).await.is_err(),
        "unpinned task-b must not bypass newer unapproved revision B"
    );
    assert_eq!(
        std::fs::read_to_string(&marker).unwrap().lines().count(),
        count_before_b
    );

    // K5-03: revoke apr-a -> subsequent pinned task-a execution MUST be denied with Revoked and 0 stub calls!
    let mut store = read_store(&data_dir);
    store.approvals.get_mut("apr-a").unwrap().revoked_at_unix = Some(1_700_000_120);
    write_store(&data_dir, &store);

    let mut exec_a_after_revoke = vouched_scope("task-a", Some(&owner_id), Some("req-exec-a-revoked"));
    exec_a_after_revoke["skill"] = json!("managed-k5");
    exec_a_after_revoke["tool"] = json!("run_script");
    let err = exec_tool.execute(exec_a_after_revoke).await;
    assert!(
        err.is_err(),
        "K5-03 revoked approval must deny subsequent pinned execution"
    );
    assert_eq!(
        std::fs::read_to_string(&marker).unwrap().lines().count(),
        count_before_b,
        "revoked execution must invoke 0 scripts"
    );

    let final_store = read_store(&data_dir);
    assert!(final_store.prx_consumptions.iter().any(|env| {
        env.task_id == "task-a"
            && env.execution_kind == PrxExecutionKind::ManagedScript
            && env.verdict == PrxConsumeVerdict::Eligible
    }));
    assert!(final_store.prx_consumptions.iter().any(|env| {
        env.task_id == "task-a"
            && env.execution_kind == PrxExecutionKind::ManagedShell
            && env.verdict == PrxConsumeVerdict::Eligible
    }));
    assert!(final_store.prx_consumptions.iter().any(|env| {
        env.task_id == "task-a"
            && env.execution_kind == PrxExecutionKind::ManagedHttp
            && env.verdict == PrxConsumeVerdict::Eligible
    }));
    assert!(final_store.prx_consumptions.iter().any(|env| {
        env.task_id == "task-a"
            && env.execution_kind == PrxExecutionKind::ManagedScript
            && env.verdict == PrxConsumeVerdict::Revoked
            && !env.allow_delivery
    }));

    release_task_approval_pins("task-a");
    release_task_approval_pins("task-b");
    openprx::skills::lifecycle::release_task_pins(&owner, "task-a");
    openprx::skills::lifecycle::release_task_pins(&owner, "task-b");
}

#[tokio::test]
async fn real_sd_r5_binary_end_to_end_approve_consume_tamper_and_revoke() {
    let sd_bin = std::env::var("SD_BIN")
        .ok()
        .or_else(|| std::env::var("PRX_SD_BIN").ok())
        .map(PathBuf::from)
        .filter(|path| path.is_file());
    let Some(sd_bin) = sd_bin else {
        // Requires SD_BIN / PRX_SD_BIN pointing to a real sylvode/sd R5 binary.
        return;
    };

    let tmp = tempfile::tempdir().unwrap();
    let ws = tmp.path().join("ws");
    let data_dir = tmp.path().join("sd_data");
    let marker = tmp.path().join("live_marker.log");
    let receipt_log = tmp.path().join("live_receipts.jsonl");
    std::fs::create_dir_all(&ws).unwrap();

    let skill_dir = write_test_skill_bundle(&ws, "live-sd-skill", "1.0.0", &marker);
    let digest_v1 = compute_skill_bundle_digest(&skill_dir).unwrap();
    let scope_id = canonical(&ws).display().to_string();

    // Seed an initial pending change in SD's store format.
    let mut store = empty_store();
    store.next_observed_seq = 1;
    store.changes.insert(
        "chg-000001-live".to_string(),
        make_change_record_json(
            "chg-000001-live",
            &scope_id,
            "live-sd-skill",
            1,
            &digest_v1,
            Some("1.0.0"),
            "pending_review",
            true,
            false,
            false,
            None,
        ),
    );
    store
        .latest_observed
        .insert(format!("{scope_id}::live-sd-skill"), "chg-000001-live".to_string());
    write_store(&data_dir, &store);

    // 1) Real `sd changes approve` negative control: wrong digest MUST fail!
    let bad_approve = Command::new(&sd_bin)
        .arg("--data-dir")
        .arg(&data_dir)
        .args([
            "changes",
            "approve",
            "chg-000001-live",
            "--expected-digest",
            "0000000000000000000000000000000000000000000000000000000000000000",
            "--expected-version",
            "1.0.0",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        !bad_approve.status.success(),
        "real sd binary must reject approval with mismatched digest"
    );

    // 2) Real `sd changes approve` with exact digest & version succeeds.
    let good_approve = Command::new(&sd_bin)
        .arg("--data-dir")
        .arg(&data_dir)
        .args([
            "changes",
            "approve",
            "chg-000001-live",
            "--expected-digest",
            &digest_v1,
            "--expected-version",
            "1.0.0",
            "--request-id",
            "req-live-approve-1",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        good_approve.status.success(),
        "real sd approve failed: {}",
        String::from_utf8_lossy(&good_approve.stderr)
    );
    let approve_json: serde_json::Value = serde_json::from_slice(&good_approve.stdout).unwrap();
    let approval_id = approve_json["approval"]["approval_id"].as_str().unwrap().to_string();

    // 3) Run PRX catalog + read + execute wired directly to the REAL `sd` binary!
    let cfg = build_config(
        &ws,
        &data_dir,
        Some(sd_bin.display().to_string()),
        true,
        Some(scope_id),
        Some(receipt_log.display().to_string()),
    );
    let list_res = SkillsListTool::new(ws.clone(), cfg.clone())
        .execute(json!({}))
        .await
        .unwrap();
    let list_json: serde_json::Value = serde_json::from_str(&list_res.output).unwrap();
    assert_eq!(list_json["skills"][0]["state"], "active");
    assert_eq!(
        list_json["skills"][0]["sd_check"]["envelope"]["approval_id"],
        approval_id
    );

    let read_res = SkillReadTool::new(ws.clone(), cfg.clone())
        .execute(json!({"name": "live-sd-skill"}))
        .await
        .unwrap();
    assert!(read_res.output.contains("SD R5 governed skill"));
    let read_md = SkillReadTool::new(ws.clone(), cfg.clone())
        .execute(json!({"name": "live-sd-skill", "resource_path": "SKILL.md"}))
        .await
        .unwrap();
    assert!(read_md.output.contains("Governed body payload."));

    let exec_tool = build_execute_tool(&ws, &cfg);
    assert!(
        exec_tool
            .execute(json!({"skill": "live-sd-skill", "tool": "run_script"}))
            .await
            .unwrap()
            .success
    );
    assert!(
        exec_tool
            .execute(json!({"skill": "live-sd-skill", "tool": "run_shell"}))
            .await
            .unwrap()
            .success
    );
    assert!(
        exec_tool
            .execute(json!({"skill": "live-sd-skill", "tool": "run_http"}))
            .await
            .is_ok()
    );
    let exec_lines = std::fs::read_to_string(&marker).unwrap().lines().count();
    assert_eq!(exec_lines, 2);

    // 4) Round-trip compatibility check: real `sd changes list --json` MUST parse PRX-updated store!
    let list_after = Command::new(&sd_bin)
        .arg("--data-dir")
        .arg(&data_dir)
        .args(["changes", "list", "--json"])
        .output()
        .unwrap();
    assert!(
        list_after.status.success(),
        "real sd failed to parse change-center.json after PRX recorded prx_consumptions: {}",
        String::from_utf8_lossy(&list_after.stderr)
    );

    // 5) Tamper 1 byte on disk -> PRX MUST immediately block both read and execute (0 script runs)!
    let notes_path = skill_dir.join("notes.txt");
    let original_notes = std::fs::read(&notes_path).unwrap();
    std::fs::write(&notes_path, b"Relative resource payload!").unwrap();
    assert!(
        SkillReadTool::new(ws.clone(), cfg.clone())
            .execute(json!({"name": "live-sd-skill"}))
            .await
            .is_err(),
        "1-byte tamper in auxiliary file must fail closed on read"
    );
    assert!(
        exec_tool
            .execute(json!({"skill": "live-sd-skill", "tool": "run_script"}))
            .await
            .is_err(),
        "1-byte tamper in auxiliary file must fail closed on execute"
    );
    assert_eq!(
        std::fs::read_to_string(&marker).unwrap().lines().count(),
        exec_lines,
        "tampered execute must invoke 0 scripts"
    );
    std::fs::write(&notes_path, original_notes).unwrap();

    // 6) Real `sd changes revoke` -> PRX MUST immediately block with Revoked!
    let revoke_out = Command::new(&sd_bin)
        .arg("--data-dir")
        .arg(&data_dir)
        .args([
            "changes",
            "revoke",
            &approval_id,
            "--reason",
            "live e2e revoke",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        revoke_out.status.success(),
        "real sd revoke failed: {}",
        String::from_utf8_lossy(&revoke_out.stderr)
    );
    assert!(
        SkillReadTool::new(ws.clone(), cfg.clone())
            .execute(json!({"name": "live-sd-skill"}))
            .await
            .is_err()
    );
    assert!(
        exec_tool
            .execute(json!({"skill": "live-sd-skill", "tool": "run_script"}))
            .await
            .is_err()
    );
    assert_eq!(
        std::fs::read_to_string(&marker).unwrap().lines().count(),
        exec_lines,
        "revoked execute must invoke 0 scripts"
    );

    let final_store = read_store(&data_dir);
    assert!(final_store.prx_consumptions.len() >= 9);
    assert!(
        final_store
            .prx_consumptions
            .iter()
            .any(|e| e.phase == PrxConsumePhase::Catalog)
    );
    assert!(
        final_store
            .prx_consumptions
            .iter()
            .any(|e| e.phase == PrxConsumePhase::Read)
    );
    assert!(
        final_store
            .prx_consumptions
            .iter()
            .any(|e| e.phase == PrxConsumePhase::Execute)
    );
    assert!(
        final_store
            .prx_consumptions
            .iter()
            .any(|e| e.verdict == PrxConsumeVerdict::StaleReview)
    );
    assert!(
        final_store
            .prx_consumptions
            .iter()
            .any(|e| e.verdict == PrxConsumeVerdict::Revoked)
    );
}
