//! Per-host request headers for OpenAI-compatible coding endpoints (Kimi
//! coding agents, OpenCode Go/Zen session ids).

pub(crate) const KIMI_CODING_USER_AGENT: &str = "claude-cli/1.0.0";
pub(crate) const KIMI_CODING_X_APP: &str = "cli";

pub(crate) fn is_kimi_coding_api_base(api_base: &str) -> bool {
    let Ok(url) = reqwest::Url::parse(api_base) else {
        return false;
    };
    matches!(url.host_str(), Some("api.kimi.com"))
        && url.path().trim_end_matches('/').starts_with("/coding")
}

pub(crate) fn is_coding_agent_api_base(api_base: &str) -> bool {
    let Ok(url) = reqwest::Url::parse(api_base) else {
        return false;
    };
    let host = url.host_str().unwrap_or_default();
    let path = url.path().trim_end_matches('/');
    is_kimi_coding_api_base(api_base)
        || host == "coding.dashscope.aliyuncs.com"
        || host == "coding-intl.dashscope.aliyuncs.com"
        || (host == "api.z.ai" && path.starts_with("/api/coding/paas"))
}

pub(crate) fn is_kimi_model_name(model: &str) -> bool {
    model.to_ascii_lowercase().contains("kimi")
}

pub(crate) fn should_send_kimi_coding_agent_headers(api_base: &str, model: Option<&str>) -> bool {
    is_coding_agent_api_base(api_base) || model.map(is_kimi_model_name).unwrap_or(false)
}

pub(crate) fn apply_kimi_coding_agent_headers(
    req: reqwest::RequestBuilder,
    api_base: &str,
    model: Option<&str>,
) -> reqwest::RequestBuilder {
    if should_send_kimi_coding_agent_headers(api_base, model) {
        req.header("User-Agent", KIMI_CODING_USER_AGENT)
            .header("x-app", KIMI_CODING_X_APP)
    } else {
        req
    }
}

/// Hosts that require the `x-opencode-session` header (issue #1167).
pub(crate) fn is_opencode_api_base(api_base: &str) -> bool {
    let Ok(url) = reqwest::Url::parse(api_base) else {
        return false;
    };
    matches!(
        url.host_str(),
        Some(host) if host == "opencode.ai" || host.ends_with(".opencode.ai")
    )
}

pub(crate) fn new_conversation_id() -> String {
    uuid::Uuid::new_v4().to_string()
}

/// OpenCode Go/Zen require a stable per-conversation `x-opencode-session`
/// header on inference requests (rejected from 2026-09-05 without it).
pub(crate) fn apply_opencode_session_header(
    req: reqwest::RequestBuilder,
    api_base: &str,
    conversation_id: &str,
) -> reqwest::RequestBuilder {
    if is_opencode_api_base(api_base) {
        req.header(OPENCODE_SESSION_HEADER, conversation_id)
    } else {
        req
    }
}

pub(crate) const OPENCODE_SESSION_HEADER: &str = "x-opencode-session";

/// Explicit operator override for the cache-routing key, mirroring the
/// OpenAI runtime's `JCODE_OPENAI_PROMPT_CACHE_KEY`. When set, the value is
/// sent as the body `prompt_cache_key` even on routes that would otherwise
/// omit it, because the operator has opted that endpoint in.
pub(crate) fn prompt_cache_key_env_override() -> Option<String> {
    jcode_env::var("JCODE_OPENROUTER_PROMPT_CACHE_KEY")
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

/// Whether the top-level `prompt_cache_key` body field is safe to send.
///
/// Unknown body fields are the risky direction for OpenAI-compatible
/// proxies: strict validators (Mistral's schema, some gateways) reject
/// extra fields with 422, wedging the session. So the field is sent only
/// where the receiving protocol is known to accept it:
/// - an explicit `JCODE_OPENROUTER_PROMPT_CACHE_KEY` operator opt-in;
/// - the Responses API wire (OpenAI-compatible by definition), including
///   OpenCode Go's Responses models and native Muse;
/// - GPT-family models on any non-strict route (their upstreams are
///   OpenAI-shaped and honor/ignore the field; gateways for
///   `a6/gpt-*` / `openminds/gpt-*` forward it).
/// DeepSeek/Gemini/agy-cli chat routes rely on implicit prefix caching and
/// get stickiness from the `x-session-id` header instead of a body field.
pub(crate) fn should_send_prompt_cache_key(
    model: &str,
    responses_api: bool,
    strict_openai_schema: bool,
    env_override: Option<&str>,
) -> bool {
    if env_override.is_some_and(|v| !v.trim().is_empty()) {
        return true;
    }
    if strict_openai_schema {
        return false;
    }
    if responses_api {
        return true;
    }
    let model = model.trim().to_ascii_lowercase();
    model.contains("gpt")
}

/// Sticky-routing header for OpenAI-compatible endpoints. Unlike an unknown
/// body field, an extra header is ignored by servers that do not honor it,
/// so it is safe to send broadly; gateways that do sticky routing by
/// session (LiteLLM-style `x-session-id`) can pin the request to the same
/// backend that holds the prefix cache. OpenCode hosts additionally get
/// `x-opencode-session` from `apply_opencode_session_header`.
pub(crate) fn apply_openai_compatible_session_header(
    req: reqwest::RequestBuilder,
    routing_key: &str,
) -> reqwest::RequestBuilder {
    if routing_key.trim().is_empty() {
        req
    } else {
        req.header("x-session-id", routing_key)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_cache_key_policy_by_route_and_model() {
        // Responses wire always accepts the field.
        assert!(should_send_prompt_cache_key("muse-ember-1.1", true, false, None));
        assert!(should_send_prompt_cache_key("gpt-5.6-luna", true, false, None));
        // GPT-family chat models on compatible gateways.
        assert!(should_send_prompt_cache_key("a6/gpt-6.2-sol", false, false, None));
        assert!(should_send_prompt_cache_key("openminds/gpt-6.1-sol", false, false, None));
        assert!(should_send_prompt_cache_key("openai/gpt-5.4", false, false, None));
        // Implicit-cache families stay body-field-free by default.
        assert!(!should_send_prompt_cache_key("a6/deepseek-v4.1-flash-1214", false, false, None));
        assert!(!should_send_prompt_cache_key("opencode-go/deepseek-v4.1-flash", false, false, None));
        assert!(!should_send_prompt_cache_key("agy-cli/gemini-4-neon", false, false, None));
        // Strict-schema endpoints reject unknown body fields.
        assert!(!should_send_prompt_cache_key("gpt-5.4", false, true, None));
        // Explicit operator opt-in wins over every default, even strict.
        assert!(should_send_prompt_cache_key("deepseek-v4", false, true, Some("op-key")));
        assert!(should_send_prompt_cache_key("agy-cli/gemini-4-neon", false, false, Some("op-key")));
        // A blank env override is not an opt-in; normal policy applies.
        assert!(should_send_prompt_cache_key("gpt-5.4", false, false, Some("  ")));
        assert!(!should_send_prompt_cache_key("deepseek-v4", false, false, Some("  ")));
    }

    #[test]
    fn session_header_applied_only_for_nonempty_routing_key() {
        let client = reqwest::Client::new();
        let req = apply_openai_compatible_session_header(
            client.post("https://example.test/v1/chat/completions"),
            "route-123",
        )
        .build()
        .unwrap();
        assert_eq!(
            req.headers().get("x-session-id").and_then(|v| v.to_str().ok()),
            Some("route-123")
        );
        let req = apply_openai_compatible_session_header(
            client.post("https://example.test/v1/chat/completions"),
            "  ",
        )
        .build()
        .unwrap();
        assert!(req.headers().get("x-session-id").is_none());
    }
}
