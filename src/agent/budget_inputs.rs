//! Window-relative budget inputs shared by the turn engine preflight and the
//! chat front end.
//!
//! Three fixed numbers used to be applied whatever the context window was: the
//! reply reserve, the measured tool surface and the count of messages a
//! `switch` keeps word for word. On a small window they consumed it. Each is
//! now bounded by a share of the window, and an operator's explicit value is
//! honoured as an upper bound.

use crate::agent::context_budget::{budgeted_tokens, estimate_history_tokens_with_source};
use crate::config::AgentCompactionConfig;
use crate::providers::ChatMessage;

/// The reply reserve never exceeds `1 / REPLY_RESERVE_WINDOW_DIVISOR` of the window.
pub(crate) const REPLY_RESERVE_WINDOW_DIVISOR: usize = 4;

/// The reply reserve plus the tool surface never exceed
/// `1 / TOTAL_RESERVE_WINDOW_DIVISOR` of the window.
pub(crate) const TOTAL_RESERVE_WINDOW_DIVISOR: usize = 2;

/// The published tool definitions may take at most
/// `1 / TOOL_SURFACE_WINDOW_DIVISOR` of the window and still be published in
/// full. A quarter is what is left of the half that [`reserved_budget_config`]
/// allows reply plus tools once the reply reserve has taken its own quarter,
/// so a surface within it never meets the total cap.
pub(crate) const TOOL_SURFACE_WINDOW_DIVISOR: usize = 4;

/// Absolute upper bound on automatic direct tool-definition tokens.
///
/// On very large context windows (for example 1M-token models), a 25% share
/// would be 262,144 tokens, which would never trigger automatic deferral and
/// would dump every tool schema on every turn. Capping the automatic direct
/// budget at `min(window_tokens / 4, ABSOLUTE_TOOL_BUDGET_TOKENS)` ensures
/// large tool surfaces automatically defer into `capability_search` unless the
/// operator explicitly sets `defer_unlisted = false`.
pub(crate) const ABSOLUTE_TOOL_BUDGET_TOKENS: usize = 4_096;

/// Tighter automatic direct tool-definition token threshold for local
/// inference providers where prompt prefill cost scales linearly with every
/// schema byte.
pub(crate) const LOCAL_PROVIDER_TOOL_BUDGET_TOKENS: usize = 1_536;

/// Whether `provider` resolves to a local inference backend whose default
/// `defer_unlisted = None` policy prefers a compact deferred tool surface.
#[must_use]
pub(crate) fn is_local_inference_provider(provider: &str) -> bool {
    let lowered = provider.trim().to_ascii_lowercase();
    let canonical = crate::providers::model_discovery::canonical_provider_name(&lowered);
    matches!(
        canonical,
        "tensvode" | "ollama" | "llamacpp" | "lmstudio" | "vllm" | "sglang"
    )
}

/// Maximum tool-definition tokens allowed before automatic window-fit defers
/// unlisted tools: `min(window_tokens / TOOL_SURFACE_WINDOW_DIVISOR, ABSOLUTE_TOOL_BUDGET_TOKENS)`.
#[must_use]
pub(crate) const fn max_automatic_tool_surface_tokens(window_tokens: usize) -> usize {
    let share = window_tokens / TOOL_SURFACE_WINDOW_DIVISOR;
    if share < ABSOLUTE_TOOL_BUDGET_TOKENS {
        share
    } else {
        ABSOLUTE_TOOL_BUDGET_TOKENS
    }
}

/// Maximum automatic direct tool-definition tokens for `provider` and `window_tokens`.
#[must_use]
pub(crate) fn max_automatic_tool_surface_tokens_for_provider(window_tokens: usize, provider: &str) -> usize {
    let cap = max_automatic_tool_surface_tokens(window_tokens);
    if is_local_inference_provider(provider) {
        cap.min(LOCAL_PROVIDER_TOOL_BUDGET_TOKENS)
    } else {
        cap
    }
}

/// Whether `tool_tokens` of tool definitions fit their automatic direct budget
/// for `window_tokens`.
pub(crate) const fn tool_surface_fits_window(window_tokens: usize, tool_tokens: usize) -> bool {
    tool_tokens <= max_automatic_tool_surface_tokens(window_tokens)
}

/// Whether `tool_tokens` fit the automatic direct budget for `provider` on `window_tokens`.
pub(crate) fn tool_surface_fits_window_for_provider(window_tokens: usize, tool_tokens: usize, provider: &str) -> bool {
    if is_local_inference_provider(provider) {
        tool_tokens <= max_automatic_tool_surface_tokens_for_provider(window_tokens, provider)
    } else {
        tool_surface_fits_window(window_tokens, tool_tokens)
    }
}

/// The share of the window the tool definitions may take, in percent.
pub(crate) const fn tool_surface_share_percent() -> usize {
    100 / TOOL_SURFACE_WINDOW_DIVISOR
}

/// The messages a switch keeps word for word occupy at most
/// `1 / KEEP_RECENT_WINDOW_DIVISOR` of the window.
pub(crate) const KEEP_RECENT_WINDOW_DIVISOR: usize = 4;

/// The reply reserve for a window: the configured value, bounded by its share
/// of the window.
pub(crate) const fn capped_reply_reserve(max_context_tokens: usize, reserve_tokens: usize) -> usize {
    let cap = max_context_tokens / REPLY_RESERVE_WINDOW_DIVISOR;
    if reserve_tokens < cap { reserve_tokens } else { cap }
}

/// The config one request is budgeted with: the reply reserve plus
/// `tool_tokens` (the budgeted tool surface), the sum bounded by its share of
/// the window and never below the configured reserve itself.
///
/// The turn engine preflight and the chat pre-turn check both derive their
/// budget here, so the same inputs give the same limit.
pub(crate) fn reserved_budget_config(config: &AgentCompactionConfig, tool_tokens: usize) -> AgentCompactionConfig {
    let total_cap = (config.max_context_tokens / TOTAL_RESERVE_WINDOW_DIVISOR).max(config.reserve_tokens);
    AgentCompactionConfig {
        reserve_tokens: config.reserve_tokens.saturating_add(tool_tokens).min(total_cap),
        ..config.clone()
    }
}

/// Token budget of the messages kept word for word.
pub(crate) fn keep_recent_token_budget(config: &AgentCompactionConfig) -> usize {
    let window_share = config.max_context_tokens / KEEP_RECENT_WINDOW_DIVISOR;
    let input_share = config.max_context_tokens.saturating_sub(config.reserve_tokens) / 2;
    window_share.min(input_share)
}

/// The most messages a switch may keep word for word out of `non_system_len`:
/// the configured `keep_recent_messages`, at least one and at most the messages
/// there are.
pub(crate) fn keep_recent_cap(config: &AgentCompactionConfig, non_system_len: usize) -> usize {
    config.keep_recent_messages.max(1).min(non_system_len)
}

/// How many of the newest messages a switch keeps word for word, given the
/// budgeted token weight of each message.
///
/// `weights` is index-aligned with the non-system messages, oldest first.
/// Newest first, a message is kept while the kept messages stay within a share
/// of the window; the newest one is always kept. `cap` (see
/// [`keep_recent_cap`]) is an upper bound, so a short history of large messages
/// folds, and a long one keeps at most the configured count.
pub(crate) fn effective_keep_recent_weighted(weights: &[usize], cap: usize, config: &AgentCompactionConfig) -> usize {
    let budget = keep_recent_token_budget(config);
    let mut used = 0usize;
    let mut kept = 0usize;
    for tokens in weights.iter().rev().take(cap) {
        used = used.saturating_add(*tokens);
        if kept >= 1 && used > budget {
            break;
        }
        kept += 1;
    }
    kept
}

/// How many of the newest `non_system` messages a switch keeps word for word,
/// each weighed by its own text. See [`effective_keep_recent_weighted`].
pub(crate) fn effective_keep_recent_messages(non_system: &[ChatMessage], config: &AgentCompactionConfig) -> usize {
    let cap = keep_recent_cap(config, non_system.len());
    let weights: Vec<usize> = non_system
        .get(non_system.len().saturating_sub(cap)..)
        .unwrap_or_default()
        .iter()
        .map(|message| budgeted_tokens(estimate_history_tokens_with_source(std::slice::from_ref(message))))
        .collect();
    effective_keep_recent_weighted(&weights, cap, config)
}

#[cfg(test)]
mod tool_budget_tests {
    use super::*;

    #[test]
    fn one_million_context_caps_automatic_tool_budget_and_defers_large_surface() {
        const ONE_MILLION: usize = 1_048_576;
        assert_eq!(
            max_automatic_tool_surface_tokens(ONE_MILLION),
            ABSOLUTE_TOOL_BUDGET_TOKENS
        );
        assert!(
            !tool_surface_fits_window(ONE_MILLION, ABSOLUTE_TOOL_BUDGET_TOKENS + 1),
            "1M context must defer once full tool schemas exceed the absolute cap"
        );
        assert!(
            !tool_surface_fits_window(ONE_MILLION, 14_000),
            "1M context must not dump 14k tokens of tool schemas automatically"
        );
        assert!(tool_surface_fits_window(ONE_MILLION, ABSOLUTE_TOOL_BUDGET_TOKENS));
        // Small context windows still honor the 1/4 window share when smaller than the absolute cap.
        assert_eq!(max_automatic_tool_surface_tokens(8_192), 2_048);
        assert!(!tool_surface_fits_window(8_192, 2_049));
        assert!(tool_surface_fits_window(8_192, 2_048));
    }

    #[test]
    fn local_providers_enforce_tighter_automatic_defer_budget() {
        const ONE_MILLION: usize = 1_048_576;
        for provider in [
            "tensvode",
            "ollama",
            "llamacpp",
            "llama.cpp",
            "lmstudio",
            "vllm",
            "sglang",
        ] {
            assert!(
                is_local_inference_provider(provider),
                "{provider} must be recognized as local"
            );
            assert_eq!(
                max_automatic_tool_surface_tokens_for_provider(ONE_MILLION, provider),
                LOCAL_PROVIDER_TOOL_BUDGET_TOKENS
            );
            assert!(!tool_surface_fits_window_for_provider(
                ONE_MILLION,
                LOCAL_PROVIDER_TOOL_BUDGET_TOKENS + 1,
                provider
            ));
        }
        for remote in ["openai", "anthropic", "openrouter", "openai-codex"] {
            assert!(!is_local_inference_provider(remote), "{remote} is not a local provider");
            assert_eq!(
                max_automatic_tool_surface_tokens_for_provider(ONE_MILLION, remote),
                ABSOLUTE_TOOL_BUDGET_TOKENS
            );
        }
    }
}
