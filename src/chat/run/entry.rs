//! Local chat entry construction; remote/config paths cannot create a producer.
use crate::{
    config::Config,
    runtime::{
        bootstrap::{AppContext, BootstrapProfile, RuntimeBootstrap},
        h2_entry::{EntryKind, EntryLimits, TerminalInputProducer},
    },
};
use std::sync::Arc;
use tokio_util::sync::CancellationToken;

#[allow(clippy::too_many_arguments)]
pub async fn run(
    config: Config,
    provider: Option<String>,
    model: Option<String>,
    temperature: f64,
    plain: bool,
    session: Option<String>,
    list: bool,
    shutdown: CancellationToken,
) -> anyhow::Result<()> {
    super::run_internal(
        config,
        provider,
        model,
        temperature,
        plain,
        session,
        list,
        shutdown,
        None,
        None,
    )
    .await
    .map(|_| ())
}

/// Interactive or plain chat entry point with optional strict Tensvode evaluation manifest and receipt logging.
#[allow(clippy::too_many_arguments)]
pub async fn run_with_eval(
    mut config: Config,
    provider: Option<String>,
    model: Option<String>,
    temperature: f64,
    plain: bool,
    session: Option<String>,
    list: bool,
    shutdown: CancellationToken,
    eval_options: crate::providers::tensvode_strict::ChatEvaluationOptions,
) -> anyhow::Result<()> {
    let resolved_provider = provider
        .as_deref()
        .unwrap_or_else(|| crate::providers::selection::default_provider(&config))
        .to_owned();
    let resolved_model = model
        .as_deref()
        .unwrap_or_else(|| crate::providers::selection::default_model(&config))
        .to_owned();
    let eval_session = crate::providers::tensvode_strict::StrictTvEvalSession::build(
        &eval_options,
        &resolved_provider,
        &resolved_model,
        config.api_url.as_deref(),
        &config.reliability,
        &config.model_routes,
    )?;
    if eval_session.as_ref().is_some_and(|s| !s.allows_retries()) {
        config.reliability.provider_retries = 0;
    }
    let result = crate::providers::tensvode_strict::scope_tv_eval_session(
        eval_session.clone(),
        super::run_internal(
            config,
            provider,
            model,
            temperature,
            plain,
            session,
            list,
            shutdown,
            None,
            None,
        ),
    )
    .await
    .map(|_| ());
    if let (Err(err), Some(eval)) = (&result, eval_session.as_ref()) {
        let _ = eval.record_turn_summary(None, "aborted", Some(1), Some(&err.to_string()));
    }
    result
}

/// Only the direct OS command supplies these bounded bootstrap intentions.
#[allow(clippy::too_many_arguments)]
pub async fn run_controlled(
    config: Config,
    provider: Option<String>,
    model: Option<String>,
    temperature: f64,
    plain: bool,
    session: Option<String>,
    shutdown: CancellationToken,
    limits_json: String,
    authority_seconds: u64,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        provider
            .as_ref()
            .is_none_or(|value| config.default_provider.as_ref() == Some(value))
            && model
                .as_ref()
                .is_none_or(|value| config.default_model.as_ref() == Some(value))
            && temperature.to_bits() == config.default_temperature.to_bits(),
        "controlled chat requires its fixed configured provider, model and temperature"
    );
    anyhow::ensure!(
        limits_json.len() <= 256 * 1024,
        "controlled launch intent exceeds its input bound"
    );
    let limits: EntryLimits =
        serde_json::from_str(&limits_json).map_err(|_| anyhow::anyhow!("invalid controlled experiment ceilings"))?;
    let expires = chrono::Utc::now()
        .checked_add_signed(
            chrono::Duration::try_seconds(i64::try_from(authority_seconds)?)
                .ok_or_else(|| anyhow::anyhow!("controlled authority duration exceeds its supported range"))?,
        )
        .ok_or_else(|| anyhow::anyhow!("controlled authority expiry overflow"))?;
    anyhow::ensure!(
        cfg!(feature = "terminal-tui") && !plain && std::env::var("PRX_TUI").as_deref() != Ok("0"),
        "controlled chat requires the cancellable foreground TUI reader"
    );
    let producer = TerminalInputProducer::open(&config, EntryKind::Terminal, None, expires, limits)?;
    producer.confirm_local_launch(&shutdown).await?;
    let profile = producer.profile();
    let result = super::run_internal(
        config,
        provider,
        model,
        temperature,
        plain,
        session,
        false,
        shutdown,
        Some(producer),
        None,
    )
    .await
    .map(|_| ());
    let cleanup = profile.close_reader().await;
    cleanup?;
    result
}

pub(super) async fn build_context(
    config: Config,
    list: bool,
    producer: Option<TerminalInputProducer>,
) -> anyhow::Result<Arc<AppContext>> {
    // `list_sessions` is a CLI flag known before any subsystem is built, so we
    // pick the profile once: `MemoryOnly` early-exits after memory (no tools),
    // `Interactive` builds the full memory + tools set. Either way memory is
    // built exactly once — no duplicate construction. The bootstrap wires
    // observer → security(+audit) → memory → runtime → tools in the hard-ordered
    // sequence, replacing the former hand-wired block (behaviour-equivalent).
    let profile = if list {
        BootstrapProfile::MemoryOnly
    } else {
        BootstrapProfile::Interactive
    };
    match producer {
        Some(producer) => {
            anyhow::ensure!(!list, "controlled experiments cannot use a list-only entry");
            RuntimeBootstrap::build_controlled(config, profile, producer).await
        }
        None => RuntimeBootstrap::build(config, profile).await,
    }
}

pub(super) fn validate_input(controlled: bool, proof: bool, text: &str) -> anyhow::Result<()> {
    if !controlled {
        return Ok(());
    }
    if let Some(command) = text.trim().strip_prefix('/') {
        let verb = command.split_whitespace().next().unwrap_or_default();
        anyhow::ensure!(
            proof
                && matches!(
                    verb,
                    "help"
                        | "new"
                        | "save"
                        | "resume"
                        | "approve"
                        | "deny"
                        | "cancel"
                        | "queue"
                        | "cost"
                        | "exit"
                        | "quit"
                        | "clear"
                ),
            "command is unavailable in a controlled experiment session"
        );
    }
    Ok(())
}

#[cfg(feature = "terminal-tui")]
pub(super) fn take_producer(context: &AppContext) -> Option<TerminalInputProducer> {
    context.terminal_producer.lock().take()
}

pub(super) fn prepare_origin(
    origin: Option<crate::runtime::h2_entry::TerminalInputProof>,
    message: &crate::channels::traits::ChannelMessage,
    routed: &str,
) -> anyhow::Result<Option<crate::runtime::h2_entry::TerminalInputProof>> {
    origin
        .map(|proof| {
            anyhow::ensure!(
                proof.matches_message(&message.id, routed),
                "terminal input changed before source admission"
            );
            Ok(proof)
        })
        .transpose()
}
