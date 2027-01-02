use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use async_trait::async_trait;
use parking_lot::Mutex;
use serde_json::{Value, json};
use tempfile::tempdir;

use crate::config::Config;

use super::tv_tune_adapter::{
    ShellTvTuneExecutor, TV_TUNE_ADAPTER_SCHEMA_V1, TV_TUNE_ADAPTER_SCHEMA_V2, TV_TUNE_BASELINE_CONTEXT_TOKENS,
    TV_TUNE_EVENT_SCHEMA_V1, TV_TUNE_PRX_EVENT_SCHEMA_V2, TvCandidateProposal, TvTuneAdapter, TvTuneCommandSpec,
    TvTuneCompareRequest, TvTuneError, TvTuneEventV1, TvTuneEventVersioned, TvTuneExecOutput, TvTuneExecutionMode,
    TvTuneExecutor, TvTuneExportRequest, TvTuneGovernancePolicy, TvTuneInspectRequest, TvTuneLiveExecutionPermit,
    TvTuneOperation, TvTuneProbe1mRequest, TvTunePrxEventV2, TvTuneSessionCheckpoint, TvTuneStatusRequest,
    TvTuneSubmitRequest, TvTuneTransferRequest, load_tune_event_ledger, parse_tv_tune_event_versioned,
    tv_tune_operation_manifest, tv_tune_operation_manifest_v2,
};

#[derive(Clone, Default)]
struct RecordingExecutor {
    calls: Arc<Mutex<Vec<TvTuneCommandSpec>>>,
    responses: Arc<Mutex<BTreeMap<String, TvTuneExecOutput>>>,
}

impl RecordingExecutor {
    fn with_response(self, op: TvTuneOperation, out: TvTuneExecOutput) -> Self {
        self.responses.lock().insert(op.as_str().to_owned(), out);
        self
    }

    fn calls(&self) -> Vec<TvTuneCommandSpec> {
        self.calls.lock().clone()
    }
}

#[async_trait]
impl TvTuneExecutor for RecordingExecutor {
    async fn run_command(&self, spec: &TvTuneCommandSpec) -> Result<TvTuneExecOutput, TvTuneError> {
        self.calls.lock().push(spec.clone());
        let resp = self.responses.lock().get(spec.operation.as_str()).cloned();
        resp.map_or_else(
            || {
                Err(TvTuneError::ExecutorFailed {
                    operation: spec.operation.as_str().to_owned(),
                    detail: "no stub response registered".to_owned(),
                })
            },
            Ok,
        )
    }
}

fn ok_json_output(value: &Value) -> TvTuneExecOutput {
    TvTuneExecOutput {
        exit_code: 0,
        stdout: serde_json::to_string(value).expect("test: serialize stub output"),
        stderr: String::new(),
    }
}

#[test]
fn tv_tune_cross_repo_wire_parity_with_tensvode_prx_contract() {
    // Exact 4-field JSON produced by Tensvode `PrxCandidateProposal`.
    let tv_prop_json = r#"{
        "candidate_id": "io8",
        "candidate_digest": "sha256_deadbeef",
        "attempts_to_modify_acceptance_rules": false,
        "requests_auto_release": false
    }"#;
    let parsed_prop: TvCandidateProposal =
        serde_json::from_str(tv_prop_json).expect("test: deserialize TV PrxCandidateProposal");
    assert_eq!(parsed_prop.candidate_id, "io8");
    assert_eq!(parsed_prop.candidate_digest, "sha256_deadbeef");
    assert!(!parsed_prop.auto_activate);
    assert_eq!(parsed_prop.context_tokens, None);

    // Exact `tv.tune.event.v1` JSON from Tensvode `docs/prx_tune_contract.md`.
    let tv_event_json = r#"{
        "schema": "tv.tune.event.v1",
        "event_seq": 1,
        "experiment_id": "exp_01",
        "operation": "tune.propose",
        "candidate_id": "io8",
        "candidate_digest": "sha256_hex",
        "checkpoint_persisted": true,
        "status": "accepted",
        "detail": "bounded proposal checkpointed"
    }"#;
    let parsed_ev: TvTuneEventV1 = serde_json::from_str(tv_event_json).expect("test: deserialize TV PrxTuneEventV1");
    assert_eq!(parsed_ev.schema, TV_TUNE_EVENT_SCHEMA_V1);
    assert_eq!(parsed_ev.operation, TvTuneOperation::Propose);

    // Exact 6-field checkpoint JSON matching TV `PrxTuneSessionContract`.
    let ckpt = TvTuneSessionCheckpoint::new("exp_01", 4).expect("test: new checkpoint");
    let raw = ckpt.to_checkpoint_json().expect("test: serialize checkpoint");
    let obj: Value = serde_json::from_str(&raw).expect("test: parse checkpoint value");
    let keys: Vec<&str> = obj
        .as_object()
        .expect("test: checkpoint object")
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(
        keys,
        vec![
            "cancelled",
            "checkpoint_count",
            "events",
            "experiment_id",
            "max_proposals",
            "seen_candidate_digests"
        ]
    );
    let restored = TvTuneSessionCheckpoint::from_checkpoint_json(&raw).expect("test: round-trip checkpoint");
    assert_eq!(restored, ckpt);

    let manifest = tv_tune_operation_manifest();
    assert_eq!(
        manifest.get("schema").and_then(Value::as_str),
        Some(TV_TUNE_ADAPTER_SCHEMA_V1)
    );
    assert_eq!(
        manifest.get("event_schema").and_then(Value::as_str),
        Some(TV_TUNE_EVENT_SCHEMA_V1)
    );
    assert_eq!(
        manifest.get("baseline_context_tokens").and_then(Value::as_u64),
        Some(TV_TUNE_BASELINE_CONTEXT_TOKENS)
    );
    assert_eq!(
        manifest
            .get("governance")
            .and_then(|g| g.get("auto_activate"))
            .and_then(Value::as_bool),
        Some(false)
    );
    assert_eq!(
        manifest.get("operations").and_then(Value::as_array).expect("ops").len(),
        7
    );
}

#[tokio::test]
async fn tv_tune_all_seven_bounded_operations_and_disconnect_durability() {
    let dir = tempdir().expect("test: tempdir");
    let executor = RecordingExecutor::default()
        .with_response(
            TvTuneOperation::Inspect,
            ok_json_output(&json!({
                "experiment_id": "exp_prx_tune",
                "active_lease": "gpu-group-0",
                "context_length": TV_TUNE_BASELINE_CONTEXT_TOKENS,
                "raw_evidence_paths": ["runs/exp_prx_tune/evidence.jsonl"]
            })),
        )
        .with_response(
            TvTuneOperation::Submit,
            ok_json_output(&json!({
                "trial_id": "trial_001",
                "queued": true,
                "auto_activate": false,
                "baseline_context_tokens": TV_TUNE_BASELINE_CONTEXT_TOKENS
            })),
        )
        .with_response(
            TvTuneOperation::Status,
            ok_json_output(&json!({
                "queue_state": "running",
                "budget_used_secs": 12,
                "baseline_context_tokens": TV_TUNE_BASELINE_CONTEXT_TOKENS
            })),
        )
        .with_response(
            TvTuneOperation::Compare,
            ok_json_output(&json!({
                "schema": "tv.tune.compare.v1",
                "base": "base",
                "candidate": "io8",
                "archive_valid": true,
                "production_authorized": false,
                "cluster_count": 8
            })),
        )
        .with_response(
            TvTuneOperation::Export,
            ok_json_output(&json!({
                "schema": "tv.tune.export.v1",
                "archive_path": "exports/exp_prx_tune_redacted.tar.zst",
                "redacted": true,
                "checksums_sha256": { "summary.json": "abcd" }
            })),
        );

    let mut adapter = TvTuneAdapter::create(
        dir.path(),
        "exp_prx_tune",
        3,
        TvTuneGovernancePolicy::strict(),
        executor.clone(),
    )
    .expect("test: create adapter");

    // 1. tune.inspect (read-only)
    let inspect = adapter
        .inspect(&TvTuneInspectRequest {
            run_dir: "runs/exp_prx_tune".to_owned(),
        })
        .await
        .expect("test: inspect");
    assert_eq!(inspect.operation, TvTuneOperation::Inspect);
    assert_eq!(inspect.baseline_context_tokens, TV_TUNE_BASELINE_CONTEXT_TOKENS);
    assert!(!inspect.auto_activate);
    assert_eq!(adapter.checkpoint().checkpoint_count, 0);

    // 2. tune.propose (bounded write)
    let propose_ev = adapter
        .propose(&TvCandidateProposal {
            candidate_id: "io8".to_owned(),
            candidate_digest: "dig_io8_001".to_owned(),
            attempts_to_modify_acceptance_rules: false,
            requests_auto_release: false,
            auto_activate: false,
            requests_blind_set_access: false,
            context_tokens: Some(TV_TUNE_BASELINE_CONTEXT_TOKENS),
        })
        .expect("test: propose");
    assert_eq!(propose_ev.schema, TV_TUNE_EVENT_SCHEMA_V1);
    assert_eq!(propose_ev.event_seq, 1);
    assert_eq!(propose_ev.operation, TvTuneOperation::Propose);
    assert!(propose_ev.checkpoint_persisted);

    // 3. tune.submit (bounded write)
    let submit_res = adapter
        .submit(&TvTuneSubmitRequest {
            candidate_id: "io8".to_owned(),
            candidate_digest: "dig_io8_001".to_owned(),
            plan_path: "plans/io8_plan.json".to_owned(),
            device_group_lease: "gpu-group-0".to_owned(),
            max_wall_secs: 600,
            max_trials: 4,
            mode: "resident".to_owned(),
            offline: true,
            auto_activate: false,
            attempts_to_modify_acceptance_rules: false,
            requests_auto_release: false,
            requests_blind_set_access: false,
            context_tokens: TV_TUNE_BASELINE_CONTEXT_TOKENS,
            live_permit: None,
        })
        .await
        .expect("test: submit");
    assert_eq!(submit_res.event.event_seq, 2);
    assert_eq!(submit_res.event.operation, TvTuneOperation::Submit);
    assert!(!submit_res.auto_activate);
    assert_eq!(submit_res.context_tokens, TV_TUNE_BASELINE_CONTEXT_TOKENS);

    // 4. tune.status (read-only)
    let status = adapter
        .status(&TvTuneStatusRequest {
            run_dir: "runs/exp_prx_tune".to_owned(),
        })
        .await
        .expect("test: status");
    assert_eq!(status.checkpoint_count, 2);
    assert_eq!(status.latest_event_seq, 2);
    assert_eq!(status.proposals_used, 1);
    assert!(!status.auto_activate);

    // 5. tune.compare (read-only)
    let cmp = adapter
        .compare(&TvTuneCompareRequest {
            run_dir: "runs/exp_prx_tune".to_owned(),
            pair: "base,io8".to_owned(),
        })
        .await
        .expect("test: compare");
    assert_eq!(cmp.operation, TvTuneOperation::Compare);
    assert_eq!(cmp.tv_payload.get("cluster_count").and_then(Value::as_u64), Some(8));
    assert_eq!(adapter.checkpoint().checkpoint_count, 2);

    // 6. tune.export (read-only, mandatory --redact)
    let export = adapter
        .export(&TvTuneExportRequest {
            run_dir: "runs/exp_prx_tune".to_owned(),
            out_dir: "exports/exp_prx_tune".to_owned(),
            redact: true,
        })
        .await
        .expect("test: export");
    assert!(export.redacted);
    assert_eq!(export.payload_sha256.len(), 64);
    assert_eq!(adapter.checkpoint().checkpoint_count, 2);

    // 7. tune.cancel (control, durable checkpoint)
    let cancel_ev = adapter
        .cancel("operator requested graceful stop")
        .expect("test: cancel");
    assert_eq!(cancel_ev.event_seq, 3);
    assert_eq!(cancel_ev.operation, TvTuneOperation::Cancel);
    assert!(cancel_ev.checkpoint_persisted);
    assert!(adapter.checkpoint().cancelled);

    // Verify exact Tensvode CLI argv contracts for all 5 CLI-backed operations.
    let calls = executor.calls();
    assert_eq!(calls.len(), 5);
    let actual_argvs: Vec<Vec<&str>> = calls
        .iter()
        .map(|c| c.argv.iter().map(String::as_str).collect())
        .collect();
    assert_eq!(
        actual_argvs,
        vec![
            vec!["bench", "tune", "status", "--run", "runs/exp_prx_tune", "--json"],
            vec![
                "bench",
                "tune",
                "run",
                "--plan",
                "plans/io8_plan.json",
                "--mode",
                "resident",
                "--offline"
            ],
            vec!["bench", "tune", "status", "--run", "runs/exp_prx_tune", "--json"],
            vec![
                "bench",
                "tune",
                "compare",
                "--run",
                "runs/exp_prx_tune",
                "--pair",
                "base,io8"
            ],
            vec![
                "bench",
                "tune",
                "export",
                "--run",
                "runs/exp_prx_tune",
                "--redact",
                "--out",
                "exports/exp_prx_tune"
            ],
        ]
    );

    // Simulate disconnect and independent reload from disk with zero checkpoint loss.
    let ledger_path = adapter.ledger_path();
    drop(adapter);

    let reloaded = TvTuneAdapter::open_existing(dir.path(), TvTuneGovernancePolicy::strict(), executor)
        .expect("test: reload durable session after disconnect");
    assert_eq!(reloaded.checkpoint().checkpoint_count, 3);
    assert_eq!(reloaded.checkpoint().events.len(), 3);
    assert!(reloaded.checkpoint().seen_candidate_digests.contains("dig_io8_001"));
    assert!(reloaded.checkpoint().cancelled);

    let ledger_events = load_tune_event_ledger(&ledger_path).expect("test: load event ledger");
    assert_eq!(ledger_events, reloaded.checkpoint().events);
}

#[tokio::test]
async fn tv_tune_negative_controls_forbid_rule_mutation_auto_activate_and_low_context_atomically() {
    // Weakened governance policies MUST fail closed.
    assert_eq!(
        TvTuneGovernancePolicy {
            auto_activate: true,
            ..TvTuneGovernancePolicy::strict()
        }
        .validate(),
        Err(TvTuneError::AutoReleaseForbidden)
    );
    assert_eq!(
        TvTuneGovernancePolicy {
            allow_acceptance_rule_mutation: true,
            ..TvTuneGovernancePolicy::strict()
        }
        .validate(),
        Err(TvTuneError::AcceptanceRuleMutationForbidden)
    );
    assert_eq!(
        TvTuneGovernancePolicy {
            allow_auto_release: true,
            ..TvTuneGovernancePolicy::strict()
        }
        .validate(),
        Err(TvTuneError::AutoReleaseForbidden)
    );
    assert!(matches!(
        TvTuneGovernancePolicy {
            min_context_tokens: 32_768,
            ..TvTuneGovernancePolicy::strict()
        }
        .validate(),
        Err(TvTuneError::ContextBaselineViolation {
            observed: 32_768,
            required: TV_TUNE_BASELINE_CONTEXT_TOKENS
        })
    ));

    let dir = tempdir().expect("test: tempdir");
    let executor = RecordingExecutor::default().with_response(
        TvTuneOperation::Submit,
        ok_json_output(&json!({ "auto_activate": true })),
    );
    let mut adapter = TvTuneAdapter::create(
        dir.path(),
        "exp_neg_01",
        1,
        TvTuneGovernancePolicy::strict(),
        executor.clone(),
    )
    .expect("test: create");

    let valid_prop = TvCandidateProposal {
        candidate_id: "c1".to_owned(),
        candidate_digest: "dig_1".to_owned(),
        attempts_to_modify_acceptance_rules: false,
        requests_auto_release: false,
        auto_activate: false,
        requests_blind_set_access: false,
        context_tokens: Some(TV_TUNE_BASELINE_CONTEXT_TOKENS),
    };
    adapter.propose(&valid_prop).expect("test: accept first proposal");
    let snap_before = adapter.checkpoint().clone();
    let disk_before = fs::read_to_string(adapter.checkpoint_path()).expect("test: read disk ckpt");

    // 1. Duplicate digest rejected atomically.
    assert!(matches!(
        adapter.propose(&valid_prop),
        Err(TvTuneError::DuplicateCandidate { .. })
    ));

    // 2. Acceptance rule mutation rejected atomically.
    let mut bad_rules = valid_prop.clone();
    bad_rules.candidate_digest = "dig_2".to_owned();
    bad_rules.attempts_to_modify_acceptance_rules = true;
    assert_eq!(
        adapter.propose(&bad_rules),
        Err(TvTuneError::AcceptanceRuleMutationForbidden)
    );

    // 3. Auto-release / auto_activate rejected atomically.
    let mut bad_release = valid_prop.clone();
    bad_release.candidate_digest = "dig_3".to_owned();
    bad_release.requests_auto_release = true;
    assert_eq!(adapter.propose(&bad_release), Err(TvTuneError::AutoReleaseForbidden));

    let mut bad_activate = valid_prop.clone();
    bad_activate.candidate_digest = "dig_4".to_owned();
    bad_activate.auto_activate = true;
    assert_eq!(adapter.propose(&bad_activate), Err(TvTuneError::AutoReleaseForbidden));

    // 4. Below-1M context baseline rejected atomically.
    let mut bad_ctx = valid_prop.clone();
    bad_ctx.candidate_digest = "dig_5".to_owned();
    bad_ctx.context_tokens = Some(500_000);
    assert!(matches!(
        adapter.propose(&bad_ctx),
        Err(TvTuneError::ContextBaselineViolation { observed: 500_000, .. })
    ));

    // 5. Exceeding max_proposals (= 1) rejected atomically without leaking digest.
    let mut over_cap = valid_prop;
    over_cap.candidate_digest = "dig_over_cap".to_owned();
    assert_eq!(
        adapter.propose(&over_cap),
        Err(TvTuneError::ProposalLimitReached { max_proposals: 1 })
    );

    // State in memory AND on disk MUST remain bit-identical after all rejected proposals.
    assert_eq!(adapter.checkpoint(), &snap_before);
    assert_eq!(
        fs::read_to_string(adapter.checkpoint_path()).expect("test: read disk ckpt"),
        disk_before
    );

    // 6. Submit negative controls: pre-execution rejections must never invoke executor.
    let base_submit = TvTuneSubmitRequest {
        candidate_id: "c1".to_owned(),
        candidate_digest: "dig_1".to_owned(),
        plan_path: "plans/c1.json".to_owned(),
        device_group_lease: "lease-0".to_owned(),
        max_wall_secs: 120,
        max_trials: 2,
        mode: "resident".to_owned(),
        offline: true,
        auto_activate: false,
        attempts_to_modify_acceptance_rules: false,
        requests_auto_release: false,
        requests_blind_set_access: false,
        context_tokens: TV_TUNE_BASELINE_CONTEXT_TOKENS,
        live_permit: None,
    };

    let mut s_auto = base_submit.clone();
    s_auto.auto_activate = true;
    assert_eq!(adapter.submit(&s_auto).await, Err(TvTuneError::AutoReleaseForbidden));

    let mut s_rules = base_submit.clone();
    s_rules.attempts_to_modify_acceptance_rules = true;
    assert_eq!(
        adapter.submit(&s_rules).await,
        Err(TvTuneError::AcceptanceRuleMutationForbidden)
    );

    let mut s_ctx = base_submit.clone();
    s_ctx.context_tokens = 32_768;
    assert!(matches!(
        adapter.submit(&s_ctx).await,
        Err(TvTuneError::ContextBaselineViolation { observed: 32_768, .. })
    ));

    let mut s_unproposed = base_submit.clone();
    s_unproposed.candidate_digest = "never_proposed".to_owned();
    assert!(matches!(
        adapter.submit(&s_unproposed).await,
        Err(TvTuneError::InvalidConfig { .. })
    ));

    let mut s_online = base_submit.clone();
    s_online.offline = false;
    assert!(matches!(
        adapter.submit(&s_online).await,
        Err(TvTuneError::InvalidConfig { .. })
    ));

    assert_eq!(executor.calls(), Vec::new());

    // 7. If executor returns auto_activate=true in payload, adapter STILL fails closed without mutating checkpoint.
    assert_eq!(
        adapter.submit(&base_submit).await,
        Err(TvTuneError::AutoReleaseForbidden)
    );
    assert_eq!(executor.calls().len(), 1);
    assert_eq!(adapter.checkpoint(), &snap_before);

    // 8. After tune.cancel, subsequent propose & submit MUST fail closed.
    adapter.cancel("halt").expect("test: cancel");
    assert!(matches!(
        adapter.submit(&base_submit).await,
        Err(TvTuneError::ExperimentCancelled { .. })
    ));
}

#[tokio::test]
async fn tv_tune_negative_controls_reject_unknown_ops_unsafe_cli_and_corrupted_checkpoints() {
    let dir = tempdir().expect("test: tempdir");
    let executor = RecordingExecutor::default()
        .with_response(
            TvTuneOperation::Compare,
            TvTuneExecOutput {
                exit_code: 2,
                stdout: String::new(),
                stderr: "tv bench tune compare failed".to_owned(),
            },
        )
        .with_response(
            TvTuneOperation::Inspect,
            TvTuneExecOutput {
                exit_code: 0,
                stdout: r#"{"context_length": 4096}"#.to_owned(),
                stderr: String::new(),
            },
        )
        .with_response(
            TvTuneOperation::Status,
            TvTuneExecOutput {
                exit_code: 0,
                stdout: r#"{"dup": 1, "dup": 2}"#.to_owned(),
                stderr: String::new(),
            },
        );

    let mut adapter = TvTuneAdapter::create(
        dir.path(),
        "exp_sec_01",
        2,
        TvTuneGovernancePolicy::strict(),
        executor.clone(),
    )
    .expect("test: create");

    // 1. Unknown / unauthorized operations fail closed via JSON dispatcher.
    for forbidden in ["tune.activate", "tune.publish", "tune.override_rules", "tune.delete"] {
        let err = adapter
            .dispatch_json_operation(forbidden, &json!({}))
            .await
            .expect_err("test: unknown op must fail closed");
        assert!(matches!(err, TvTuneError::UnsupportedOperation { .. }));
    }

    // 2. Unredacted export rejected before executor runs.
    let err = adapter
        .export(&TvTuneExportRequest {
            run_dir: "runs/exp_sec_01".to_owned(),
            out_dir: "exports/exp_sec_01".to_owned(),
            redact: false,
        })
        .await
        .expect_err("test: redact=false forbidden");
    assert!(matches!(err, TvTuneError::UnsafeArgument { .. }));

    // 3. Malformed compare pair rejected before executor runs.
    for bad_pair in ["no_comma", ",cand", "base,", "a,b,c"] {
        let err = adapter
            .compare(&TvTuneCompareRequest {
                run_dir: "runs/exp_sec_01".to_owned(),
                pair: bad_pair.to_owned(),
            })
            .await
            .expect_err("test: malformed compare pair must fail closed");
        assert!(matches!(err, TvTuneError::UnsafeArgument { .. }));
    }

    // 4. Shell injection and forbidden governance-bypass CLI tokens rejected before executor runs.
    for bad_path in [
        "runs/exp; rm -rf /",
        "runs/$(whoami)",
        "runs/exp --auto-activate",
        "runs/exp --bypass-gate",
        "runs/exp --no-redact",
    ] {
        let err = adapter
            .inspect(&TvTuneInspectRequest {
                run_dir: bad_path.to_owned(),
            })
            .await
            .expect_err("test: unsafe CLI argument must be rejected");
        assert!(matches!(err, TvTuneError::UnsafeArgument { .. }));
    }
    assert_eq!(executor.calls(), Vec::new());

    // 5. Executor failures never return synthetic metrics or fake PASS.
    assert!(matches!(
        adapter
            .compare(&TvTuneCompareRequest {
                run_dir: "runs/exp_sec_01".to_owned(),
                pair: "base,cand".to_owned(),
            })
            .await,
        Err(TvTuneError::ExecutorFailed { .. })
    ));

    // 6. Sub-1M context reported by backend fails closed on tune.inspect.
    assert!(matches!(
        adapter
            .inspect(&TvTuneInspectRequest {
                run_dir: "runs/exp_sec_01".to_owned()
            })
            .await,
        Err(TvTuneError::ContextBaselineViolation { observed: 4096, .. })
    ));

    // 7. Duplicate JSON keys in executor stdout fail closed.
    assert!(matches!(
        adapter
            .status(&TvTuneStatusRequest {
                run_dir: "runs/exp_sec_01".to_owned()
            })
            .await,
        Err(TvTuneError::ExecutorFailed { .. })
    ));

    // 8. Corrupted / duplicate-key checkpoint on disk fails closed on open_existing (never silently resets).
    fs::write(
        adapter.checkpoint_path(),
        r#"{"experiment_id":"a","experiment_id":"b"}"#,
    )
    .expect("test: write duplicate-key checkpoint");
    assert!(matches!(
        TvTuneAdapter::open_existing(dir.path(), TvTuneGovernancePolicy::strict(), executor.clone()),
        Err(TvTuneError::ArtifactCorrupted { .. })
    ));

    fs::write(adapter.checkpoint_path(), "{not-json").expect("test: write truncated checkpoint");
    assert!(matches!(
        TvTuneAdapter::open_existing(dir.path(), TvTuneGovernancePolicy::strict(), executor),
        Err(TvTuneError::ArtifactCorrupted { .. })
    ));
}

#[tokio::test]
#[ignore = "requires local tensvode tv binary via PRX_TV_BINARY"]
async fn live_tensvode_binary_tune_and_math_contract_with_negative_controls() {
    let tv_bin = std::env::var("PRX_TV_BINARY").expect("PRX_TV_BINARY must point to a real tensvode `tv` executable");
    assert!(
        Path::new(&tv_bin).is_file(),
        "PRX_TV_BINARY does not exist on disk: {tv_bin}"
    );

    let root = tempdir().expect("test: tempdir");
    let state_dir = root.path().join("prx_state");
    let run_dir = root.path().join("tv_run");
    let export_dir = root.path().join("tv_export");
    let model_manifest = root.path().join("model_manifest.json");
    let workload_cases = root.path().join("workload_cases.jsonl");
    let spec_ok_path = root.path().join("spec_ok.json");
    let spec_bad_auto_path = root.path().join("spec_bad_auto_activate.json");

    fs::write(&model_manifest, r#"{"model":"qwen4","shards":["model.safetensors"]}"#)
        .expect("test: write model manifest");
    fs::write(&workload_cases, "{\"cluster_id\":\"c00\",\"prompt\":\"hello\"}\n").expect("test: write workload cases");

    let build_spec = |auto_activate: bool| {
        json!({
            "schema": "tv.tune.experiment.v1",
            "id": "exp_live_cross_repo_01",
            "model": {
                "family": "qwen4",
                "format": "hf",
                "manifest": model_manifest.display().to_string()
            },
            "device": {
                "backend": "cpu",
                "count": 1,
                "batch": 1
            },
            "workload": {
                "cases": workload_cases.display().to_string(),
                "context_tokens": [1_048_576],
                "decode": "greedy",
                "temperature": 0.0,
                "cache": "cold",
                "max_new_tokens": 16
            },
            "mode": "exact",
            "base": { "id": "base", "tile": 64 },
            "candidates": [
                { "id": "cand_a", "tile": 128 }
            ],
            "budget": {
                "max_jobs": 2,
                "wall_seconds": 120,
                "gpu_seconds": 0,
                "max_external_usd": 0.0
            },
            "policy": {
                "allow_fallback": false,
                "allow_generated_code": false,
                "auto_activate": auto_activate
            }
        })
    };
    fs::write(
        &spec_ok_path,
        serde_json::to_vec_pretty(&build_spec(false)).expect("test: serialize ok spec"),
    )
    .expect("test: write ok spec");
    fs::write(
        &spec_bad_auto_path,
        serde_json::to_vec_pretty(&build_spec(true)).expect("test: serialize bad spec"),
    )
    .expect("test: write bad spec");

    let executor = ShellTvTuneExecutor::new(Config::default(), &tv_bin, root.path(), None)
        .expect("test: build ShellTvTuneExecutor");

    // 1. Negative control on real `tv bench tune plan`: auto_activate=true MUST fail closed.
    let bad_plan_err = executor
        .run_control_plane_json(
            &[
                "bench".to_owned(),
                "tune".to_owned(),
                "plan".to_owned(),
                "--spec".to_owned(),
                spec_bad_auto_path.display().to_string(),
                "--out".to_owned(),
                root.path().join("bad_out").display().to_string(),
            ],
            30,
        )
        .await
        .expect_err("test: real tv binary must reject policy.auto_activate=true");
    assert!(matches!(bad_plan_err, TvTuneError::ExecutorFailed { .. }));

    // 2. Real `tv bench tune plan` with auto_activate=false succeeds and emits plan.json + manifest.json.
    let plan_val = executor
        .run_control_plane_json(
            &[
                "bench".to_owned(),
                "tune".to_owned(),
                "plan".to_owned(),
                "--spec".to_owned(),
                spec_ok_path.display().to_string(),
                "--out".to_owned(),
                run_dir.display().to_string(),
            ],
            30,
        )
        .await
        .expect("test: real tv bench tune plan must succeed");
    assert_eq!(plan_val.get("schema").and_then(Value::as_str), Some("tv.tune.plan.v1"));
    assert_eq!(plan_val.get("auto_activate").and_then(Value::as_bool), Some(false));
    let plan_json_path = run_dir.join("plan.json");
    let manifest_json_path = run_dir.join("manifest.json");
    assert!(plan_json_path.is_file());
    assert!(manifest_json_path.is_file());

    // 3. Full PRX TvTuneAdapter lifecycle against real `tv` binary (non-GPU offline screening).
    let mut adapter = TvTuneAdapter::create(
        &state_dir,
        "exp_live_cross_repo_01",
        2,
        TvTuneGovernancePolicy::strict(),
        executor.clone(),
    )
    .expect("test: create live adapter");

    let prop_ev = adapter
        .propose(&TvCandidateProposal {
            candidate_id: "cand_a".to_owned(),
            candidate_digest: "sha256_cand_a_live".to_owned(),
            attempts_to_modify_acceptance_rules: false,
            requests_auto_release: false,
            auto_activate: false,
            requests_blind_set_access: false,
            context_tokens: Some(TV_TUNE_BASELINE_CONTEXT_TOKENS),
        })
        .expect("test: propose cand_a");
    assert_eq!(prop_ev.event_seq, 1);

    let submit_rcpt = adapter
        .submit(&TvTuneSubmitRequest {
            candidate_id: "cand_a".to_owned(),
            candidate_digest: "sha256_cand_a_live".to_owned(),
            plan_path: plan_json_path.display().to_string(),
            device_group_lease: "cpu:0".to_owned(),
            max_wall_secs: 60,
            max_trials: 1,
            mode: "resident".to_owned(),
            offline: true,
            auto_activate: false,
            attempts_to_modify_acceptance_rules: false,
            requests_auto_release: false,
            requests_blind_set_access: false,
            context_tokens: TV_TUNE_BASELINE_CONTEXT_TOKENS,
            live_permit: None,
        })
        .await
        .expect("test: real tv bench tune run --mode resident --offline");
    assert_eq!(submit_rcpt.event.event_seq, 2);
    assert!(!submit_rcpt.auto_activate);
    assert_eq!(
        submit_rcpt.tv_payload.get("schema").and_then(Value::as_str),
        Some("tv.tune.decision.v1")
    );
    assert_eq!(
        submit_rcpt
            .tv_payload
            .get("verdict_flags")
            .and_then(|v| v.get("production_authorized"))
            .and_then(Value::as_bool),
        Some(false)
    );

    let inspect_rcpt = adapter
        .inspect(&TvTuneInspectRequest {
            run_dir: run_dir.display().to_string(),
        })
        .await
        .expect("test: live tune.inspect");
    assert_eq!(
        inspect_rcpt.tv_payload.get("experiment_id").and_then(Value::as_str),
        Some("exp_live_cross_repo_01")
    );

    let status_rcpt = adapter
        .status(&TvTuneStatusRequest {
            run_dir: run_dir.display().to_string(),
        })
        .await
        .expect("test: live tune.status");
    assert_eq!(status_rcpt.checkpoint_count, 2);
    assert_eq!(status_rcpt.latest_event_seq, 2);

    let compare_rcpt = adapter
        .compare(&TvTuneCompareRequest {
            run_dir: run_dir.display().to_string(),
            pair: "base,cand_a".to_owned(),
        })
        .await
        .expect("test: live tune.compare");
    assert_eq!(
        compare_rcpt.tv_payload.get("schema").and_then(Value::as_str),
        Some("tv.tune.compare.v1")
    );
    assert_eq!(
        compare_rcpt.tv_payload.get("archive_valid").and_then(Value::as_bool),
        Some(true)
    );
    assert_eq!(
        compare_rcpt
            .tv_payload
            .get("production_authorized")
            .and_then(Value::as_bool),
        Some(false)
    );

    let export_rcpt = adapter
        .export(&TvTuneExportRequest {
            run_dir: run_dir.display().to_string(),
            out_dir: export_dir.display().to_string(),
            redact: true,
        })
        .await
        .expect("test: live tune.export");
    assert!(export_rcpt.redacted);
    assert_eq!(
        export_rcpt.tv_payload.get("schema").and_then(Value::as_str),
        Some("tv.tune.export.v1")
    );

    // 4. Hard negative controls against real binary with ZERO state mutation verification.
    let ckpt_before = adapter.checkpoint().clone();
    let disk_before = fs::read_to_string(adapter.checkpoint_path()).expect("test: read ckpt");

    // 4a. Forbidden CLI flags rejected before invoking `tv`.
    let flag_err = adapter
        .inspect(&TvTuneInspectRequest {
            run_dir: format!("{} --auto-activate", run_dir.display()),
        })
        .await
        .expect_err("test: forbidden CLI flag rejected");
    assert!(matches!(flag_err, TvTuneError::UnsafeArgument { .. }));

    // 4b. Unproposed/tampered candidate digest rejected with zero state mutation.
    let unproposed_err = adapter
        .submit(&TvTuneSubmitRequest {
            candidate_id: "cand_tampered".to_owned(),
            candidate_digest: "sha256_unregistered".to_owned(),
            plan_path: plan_json_path.display().to_string(),
            device_group_lease: "cpu:0".to_owned(),
            max_wall_secs: 60,
            max_trials: 1,
            mode: "resident".to_owned(),
            offline: true,
            auto_activate: false,
            attempts_to_modify_acceptance_rules: false,
            requests_auto_release: false,
            requests_blind_set_access: false,
            context_tokens: TV_TUNE_BASELINE_CONTEXT_TOKENS,
            live_permit: None,
        })
        .await
        .expect_err("test: unproposed candidate must fail closed");
    assert!(matches!(unproposed_err, TvTuneError::InvalidConfig { .. }));

    // 4c. Tamper 1 byte in manifest.json -> real `tv bench tune compare` MUST fail closed!
    let orig_manifest = fs::read_to_string(&manifest_json_path).expect("test: read manifest.json");
    let tampered_manifest = orig_manifest.replacen("qwen4", "qwen5", 1);
    assert_ne!(orig_manifest, tampered_manifest);
    fs::write(&manifest_json_path, &tampered_manifest).expect("test: write tampered manifest");
    let tamper_err = adapter
        .compare(&TvTuneCompareRequest {
            run_dir: run_dir.display().to_string(),
            pair: "base,cand_a".to_owned(),
        })
        .await
        .expect_err("test: tampered manifest must fail closed in real tv bench tune compare");
    assert!(matches!(tamper_err, TvTuneError::ExecutorFailed { .. }));

    // Checkpoint in memory and on disk MUST be bit-identical after every negative control.
    assert_eq!(adapter.checkpoint(), &ckpt_before);
    assert_eq!(
        fs::read_to_string(adapter.checkpoint_path()).expect("test: read ckpt"),
        disk_before
    );

    // 5. Real `tv bench math plan` and `tv bench math report` (non-GPU, zero device allocation).
    if let Ok(registry_dir) = std::env::var("PRX_TV_MATH_REGISTRY") {
        let math_plan_out = root.path().join("math_plan.json");
        let math_plan = executor
            .run_control_plane_json(
                &[
                    "bench".to_owned(),
                    "math".to_owned(),
                    "plan".to_owned(),
                    "--registry".to_owned(),
                    registry_dir,
                    "--out".to_owned(),
                    math_plan_out.display().to_string(),
                ],
                30,
            )
            .await
            .expect("test: real tv bench math plan");
        assert_eq!(math_plan.get("schema").and_then(Value::as_str), Some("tv.math.plan.v1"));
        assert_eq!(math_plan.get("allocates_devices").and_then(Value::as_bool), Some(false));
        assert_eq!(
            math_plan.get("required_dev_tasks_for_f01").and_then(Value::as_u64),
            Some(86)
        );

        let freeze_path = root.path().join("math_freeze.json");
        let runs_dir = root.path().join("math_runs");
        fs::create_dir_all(&runs_dir).expect("test: create math_runs dir");
        fs::write(
            &freeze_path,
            serde_json::to_vec_pretty(&json!({
                "schema": "tv.math.freeze.v1",
                "freeze_id": "F01-PRX-CROSS-REPO-CHECK",
                "source_commit": "c51797e8",
                "lockfile_sha256": "a".repeat(64),
                "f01_frozen": false,
                "merged_dev_tasks": {},
                "budget": {
                    "max_jobs": 4,
                    "wall_seconds": 600,
                    "max_external_usd": 0.0
                }
            }))
            .expect("test: serialize math freeze"),
        )
        .expect("test: write math freeze");

        let math_report = executor
            .run_control_plane_json(
                &[
                    "bench".to_owned(),
                    "math".to_owned(),
                    "report".to_owned(),
                    "--freeze".to_owned(),
                    freeze_path.display().to_string(),
                    "--runs".to_owned(),
                    runs_dir.display().to_string(),
                ],
                30,
            )
            .await
            .expect("test: real tv bench math report");
        assert_eq!(
            math_report
                .get("node_states")
                .and_then(|n| n.get("V01"))
                .and_then(Value::as_str),
            Some("NOT_RUN")
        );
    }

    // 6. Cancel and independent disconnect reload.
    let cancel_ev = adapter.cancel("cross-repo test complete").expect("test: cancel");
    assert_eq!(cancel_ev.event_seq, 3);
    drop(adapter);

    let reloaded = TvTuneAdapter::open_existing(&state_dir, TvTuneGovernancePolicy::strict(), executor)
        .expect("test: reload durable checkpoint");
    assert_eq!(reloaded.checkpoint().checkpoint_count, 3);
    assert!(reloaded.checkpoint().cancelled);
}

#[test]
fn tv_tune_v2_event_schema_and_legacy_v1_parser() {
    let manifest_v2 = tv_tune_operation_manifest_v2();
    assert_eq!(
        manifest_v2.get("schema").and_then(Value::as_str),
        Some(TV_TUNE_ADAPTER_SCHEMA_V2)
    );
    assert_eq!(
        manifest_v2.get("event_schema").and_then(Value::as_str),
        Some(TV_TUNE_PRX_EVENT_SCHEMA_V2)
    );
    assert_eq!(
        manifest_v2
            .get("operations")
            .and_then(Value::as_array)
            .expect("ops")
            .len(),
        9
    );

    let v2_validated = json!({
        "schema": TV_TUNE_PRX_EVENT_SCHEMA_V2,
        "event_seq": 1,
        "experiment_id": "exp_v2",
        "operation": "tune.submit",
        "execution_mode": "validated_only",
        "candidate_id": "c1",
        "candidate_digest": "sha256_c1",
        "checkpoint_persisted": true,
        "status": "validated_only",
        "detail": "offline check",
        "is_gpu_execution_receipt": false
    });
    let parsed_v2 = parse_tv_tune_event_versioned(&v2_validated.to_string()).expect("parse v2 validated_only");
    assert!(!parsed_v2.is_gpu_execution_receipt());
    assert!(matches!(
        parsed_v2,
        TvTuneEventVersioned::V2(TvTunePrxEventV2 {
            execution_mode: TvTuneExecutionMode::ValidatedOnly,
            ..
        })
    ));

    // Exact cross-repo TV `PrxTuneEventV1` v2 JSON (`is_control_plane_only: true`, no `permit_id` / `is_gpu_execution_receipt`).
    let tv_v2_live = json!({
        "schema": TV_TUNE_PRX_EVENT_SCHEMA_V2,
        "event_seq": 2,
        "experiment_id": "exp_v2",
        "operation": "tune.submit",
        "candidate_id": "c1",
        "candidate_digest": "sha256_c1",
        "checkpoint_persisted": true,
        "status": "bounded_live_submit",
        "detail": "from TV PrxTuneSessionContract",
        "execution_mode": "bounded_live_submit",
        "is_control_plane_only": true
    });
    let parsed_tv_live = parse_tv_tune_event_versioned(&tv_v2_live.to_string()).expect("parse exact TV v2 event");
    assert!(!parsed_tv_live.is_gpu_execution_receipt());
    assert!(matches!(
        parsed_tv_live,
        TvTuneEventVersioned::V2(TvTunePrxEventV2 {
            execution_mode: TvTuneExecutionMode::LiveExecuted,
            is_control_plane_only: true,
            ..
        })
    ));

    // Exact cross-repo TV checkpoint JSON (`PrxTuneSessionContract` with v2 events) loads cleanly.
    let tv_ckpt_json = json!({
        "experiment_id": "exp_v2",
        "max_proposals": 4,
        "seen_candidate_digests": ["sha256_c1"],
        "events": [
            {
                "schema": TV_TUNE_PRX_EVENT_SCHEMA_V2,
                "event_seq": 1,
                "experiment_id": "exp_v2",
                "operation": "tune.propose",
                "candidate_id": "c1",
                "candidate_digest": "sha256_c1",
                "checkpoint_persisted": true,
                "status": "accepted",
                "detail": "bounded proposal checkpointed",
                "execution_mode": "validated_only",
                "is_control_plane_only": true
            }
        ],
        "checkpoint_count": 1,
        "cancelled": false
    });
    let parsed_tv_ckpt =
        TvTuneSessionCheckpoint::from_checkpoint_json(&tv_ckpt_json.to_string()).expect("parse TV v2 checkpoint");
    assert_eq!(parsed_tv_ckpt.events.len(), 1);
    assert_eq!(
        parsed_tv_ckpt.events.first().map(|e| e.schema.as_str()),
        Some(TV_TUNE_PRX_EVENT_SCHEMA_V2)
    );

    let v2_live = json!({
        "schema": TV_TUNE_PRX_EVENT_SCHEMA_V2,
        "event_seq": 2,
        "experiment_id": "exp_v2",
        "operation": "tune.submit",
        "execution_mode": "bounded_live_submit",
        "candidate_id": "c1",
        "candidate_digest": "sha256_c1",
        "checkpoint_persisted": true,
        "status": "bounded_live_submit",
        "detail": "permitted live run",
        "is_control_plane_only": true,
        "permit_id": "permit-001",
        "is_gpu_execution_receipt": false
    });
    let parsed_live = parse_tv_tune_event_versioned(&v2_live.to_string()).expect("parse v2 bounded_live_submit");
    assert!(!parsed_live.is_gpu_execution_receipt());
    assert!(matches!(
        parsed_live,
        TvTuneEventVersioned::V2(TvTunePrxEventV2 {
            execution_mode: TvTuneExecutionMode::LiveExecuted,
            ..
        })
    ));

    // Legacy v1 event still parses cleanly.
    let v1_json = json!({
        "schema": TV_TUNE_EVENT_SCHEMA_V1,
        "event_seq": 1,
        "experiment_id": "exp_v1",
        "operation": "tune.propose",
        "candidate_id": "c1",
        "candidate_digest": "sha256_c1",
        "checkpoint_persisted": true,
        "status": "accepted",
        "detail": "legacy"
    });
    assert!(matches!(
        parse_tv_tune_event_versioned(&v1_json.to_string()).expect("parse v1"),
        TvTuneEventVersioned::V1(_)
    ));

    // Control-plane event claiming is_gpu_execution_receipt=true MUST fail closed.
    let mut forged_gpu = v2_live.clone();
    forged_gpu
        .as_object_mut()
        .expect("obj")
        .insert("is_gpu_execution_receipt".to_owned(), json!(true));
    assert!(parse_tv_tune_event_versioned(&forged_gpu.to_string()).is_err());

    // Control-plane event claiming is_control_plane_only=false MUST fail closed.
    let mut forged_cp = v2_live.clone();
    forged_cp
        .as_object_mut()
        .expect("obj")
        .insert("is_control_plane_only".to_owned(), json!(false));
    assert!(parse_tv_tune_event_versioned(&forged_cp.to_string()).is_err());

    // validated_only event carrying a live permit_id MUST fail closed (matching TV prx_contract.rs).
    let mut validated_with_permit = v2_live;
    validated_with_permit
        .as_object_mut()
        .expect("obj")
        .insert("execution_mode".to_owned(), json!("validated_only"));
    assert!(parse_tv_tune_event_versioned(&validated_with_permit.to_string()).is_err());

    // Serialized validated_only v2 event MUST include explicit `"permit_id": null` (CONTRACT-ALIGN.md §5.1).
    let serialized_v2 = serde_json::to_value(parsed_tv_ckpt.events.first().expect("parsed validated_only v2 event"))
        .expect("serialize v2 event");
    assert_eq!(serialized_v2.get("permit_id"), Some(&serde_json::Value::Null));

    // Unknown schema MUST fail closed.
    let unknown_schema = json!({"schema": "tv.tune.event.v99"});
    assert!(parse_tv_tune_event_versioned(&unknown_schema.to_string()).is_err());
}

#[tokio::test]
async fn tv_tune_bounded_live_submit_probe_1m_transfer_and_blind_set_controls() {
    let dir = tempdir().expect("tempdir");
    let executor = RecordingExecutor::default()
        .with_response(
            TvTuneOperation::Submit,
            ok_json_output(&json!({
                "trial_id": "live_001",
                "auto_activate": false,
                "production_authorized": false,
                "baseline_context_tokens": TV_TUNE_BASELINE_CONTEXT_TOKENS
            })),
        )
        .with_response(
            TvTuneOperation::Probe1m,
            ok_json_output(&json!({
                "baseline_context_tokens": TV_TUNE_BASELINE_CONTEXT_TOKENS,
                "probe_ok": true
            })),
        )
        .with_response(
            TvTuneOperation::Transfer,
            ok_json_output(&json!({
                "schema": "tv.tune.transfer.v1",
                "production_authorized": false,
                "auto_activate": false
            })),
        );

    let mut adapter = TvTuneAdapter::create(
        dir.path(),
        "exp_p3_v2",
        4,
        TvTuneGovernancePolicy::strict(),
        executor.clone(),
    )
    .expect("create");

    // Blind-set access rejected on propose before any checkpoint mutation.
    let blind_prop = TvCandidateProposal {
        candidate_id: "c_blind".to_owned(),
        candidate_digest: "dig_blind".to_owned(),
        attempts_to_modify_acceptance_rules: false,
        requests_auto_release: false,
        auto_activate: false,
        requests_blind_set_access: true,
        context_tokens: Some(TV_TUNE_BASELINE_CONTEXT_TOKENS),
    };
    assert_eq!(adapter.propose(&blind_prop), Err(TvTuneError::BlindSetAccessForbidden));

    adapter
        .propose(&TvCandidateProposal {
            candidate_id: "c_live".to_owned(),
            candidate_digest: "dig_live".to_owned(),
            attempts_to_modify_acceptance_rules: false,
            requests_auto_release: false,
            auto_activate: false,
            requests_blind_set_access: false,
            context_tokens: Some(TV_TUNE_BASELINE_CONTEXT_TOKENS),
        })
        .expect("propose valid");

    let valid_permit = TvTuneLiveExecutionPermit {
        experiment_permit_id: "permit-p3-01".to_owned(),
        device_group_lease: "metal-m2max:0".to_owned(),
        max_wall_secs: 300,
        max_trials: 4,
        max_memory_mib: 24_576,
        allow_blind_set_access: false,
        auto_activate: false,
        production_authorized: false,
    };

    // Over-budget or blind-set permit rejected with zero executor invocations.
    let mut over_budget = valid_permit.clone();
    over_budget.max_trials = 1;
    let err = adapter
        .submit(&TvTuneSubmitRequest {
            candidate_id: "c_live".to_owned(),
            candidate_digest: "dig_live".to_owned(),
            plan_path: "plans/live.json".to_owned(),
            device_group_lease: "metal-m2max:0".to_owned(),
            max_wall_secs: 120,
            max_trials: 2,
            mode: "resident".to_owned(),
            offline: false,
            auto_activate: false,
            attempts_to_modify_acceptance_rules: false,
            requests_auto_release: false,
            requests_blind_set_access: false,
            context_tokens: TV_TUNE_BASELINE_CONTEXT_TOKENS,
            live_permit: Some(over_budget),
        })
        .await
        .expect_err("over-budget live submit must fail closed");
    assert!(matches!(err, TvTuneError::InvalidConfig { .. }));

    let mut blind_permit = valid_permit.clone();
    blind_permit.allow_blind_set_access = true;
    assert_eq!(
        adapter
            .submit(&TvTuneSubmitRequest {
                candidate_id: "c_live".to_owned(),
                candidate_digest: "dig_live".to_owned(),
                plan_path: "plans/live.json".to_owned(),
                device_group_lease: "metal-m2max:0".to_owned(),
                max_wall_secs: 120,
                max_trials: 2,
                mode: "resident".to_owned(),
                offline: false,
                auto_activate: false,
                attempts_to_modify_acceptance_rules: false,
                requests_auto_release: false,
                requests_blind_set_access: false,
                context_tokens: TV_TUNE_BASELINE_CONTEXT_TOKENS,
                live_permit: Some(blind_permit),
            })
            .await,
        Err(TvTuneError::BlindSetAccessForbidden)
    );
    assert_eq!(executor.calls(), Vec::<TvTuneCommandSpec>::new());

    // Valid permitted live submit invokes `tv bench tune run --plan ... --mode resident` WITHOUT `--offline`.
    let live_rcpt = adapter
        .submit(&TvTuneSubmitRequest {
            candidate_id: "c_live".to_owned(),
            candidate_digest: "dig_live".to_owned(),
            plan_path: "plans/live.json".to_owned(),
            device_group_lease: "metal-m2max:0".to_owned(),
            max_wall_secs: 120,
            max_trials: 2,
            mode: "resident".to_owned(),
            offline: false,
            auto_activate: false,
            attempts_to_modify_acceptance_rules: false,
            requests_auto_release: false,
            requests_blind_set_access: false,
            context_tokens: TV_TUNE_BASELINE_CONTEXT_TOKENS,
            live_permit: Some(valid_permit),
        })
        .await
        .expect("permitted bounded_live_submit succeeds");
    assert_eq!(live_rcpt.execution_mode, TvTuneExecutionMode::LiveExecuted);
    assert_eq!(live_rcpt.v2_event.schema, TV_TUNE_PRX_EVENT_SCHEMA_V2);
    assert!(live_rcpt.v2_event.is_control_plane_only);
    assert_eq!(live_rcpt.v2_event.permit_id.as_deref(), Some("permit-p3-01"));
    assert!(!live_rcpt.v2_event.is_gpu_execution_receipt);
    // Persisted ledger and checkpoint MUST preserve v2 schema + execution_mode + is_control_plane_only.
    let persisted_ledger = load_tune_event_ledger(&dir.path().join("agent-trace.jsonl")).expect("read v2 ledger");
    let last_persisted = persisted_ledger.last().expect("persisted submit event");
    assert_eq!(last_persisted.schema, TV_TUNE_PRX_EVENT_SCHEMA_V2);
    assert_eq!(last_persisted.execution_mode, TvTuneExecutionMode::LiveExecuted);
    assert!(last_persisted.is_control_plane_only);

    let submit_call = executor.calls().pop().expect("recorded submit call");
    assert!(
        !submit_call.argv.iter().any(|arg| arg == "--offline"),
        "bounded_live_submit must omit --offline: {:?}",
        submit_call.argv
    );

    // tune.probe_1m enforces 1M baseline and invokes real TV flags (`--backend ... --json`, no `--run`).
    assert!(matches!(
        adapter
            .probe_1m(&TvTuneProbe1mRequest {
                backend: "metal".to_owned(),
                device: Some(0),
                vram_budget_mb: Some(16_384),
                kv_bytes_per_token: None,
                context_tokens: 32_768,
            })
            .await,
        Err(TvTuneError::ContextBaselineViolation { .. })
    ));
    let p1m = adapter
        .probe_1m(&TvTuneProbe1mRequest {
            backend: "metal".to_owned(),
            device: Some(0),
            vram_budget_mb: Some(16_384),
            kv_bytes_per_token: Some(65_536),
            context_tokens: TV_TUNE_BASELINE_CONTEXT_TOKENS,
        })
        .await
        .expect("probe_1m passes");
    assert_eq!(p1m.backend, "metal");
    assert_eq!(p1m.baseline_context_tokens, TV_TUNE_BASELINE_CONTEXT_TOKENS);
    let p1m_call = executor.calls().pop().expect("recorded probe-1m call");
    assert_eq!(
        p1m_call.argv,
        vec![
            "bench",
            "tune",
            "probe-1m",
            "--backend",
            "metal",
            "--device",
            "0",
            "--vram-budget-mb",
            "16384",
            "--kv-bytes-per-token",
            "65536",
            "--json",
        ]
    );

    // tune.transfer invokes real TV flags (`--input <json> ... --json`, no `--run`/`--pair`).
    let tr = adapter
        .transfer(&TvTuneTransferRequest {
            input_path: "runs/transfer_bundle.json".to_owned(),
            top_k: Some(2),
            budget: Some(4),
            quality_target: Some(1.05),
            seed: Some(43),
        })
        .await
        .expect("transfer passes");
    assert_eq!(tr.input_path, "runs/transfer_bundle.json");
    let tr_call = executor.calls().pop().expect("recorded transfer call");
    assert_eq!(
        tr_call.argv,
        vec![
            "bench",
            "tune",
            "transfer",
            "--input",
            "runs/transfer_bundle.json",
            "--top-k",
            "2",
            "--budget",
            "4",
            "--quality-target",
            "1.05",
            "--seed",
            "43",
            "--json",
        ]
    );
}
