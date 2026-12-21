//! Automatic upstream quota discovery for local/configured Magpie relays.
//!
//! When a user configures a Magpie profile under `[providers.<name>]` in
//! `~/.jcode/config.toml`, Magpie exposes aggregated upstream subscription
//! windows, plans, and balances at `<base_url>/magpie/quotas`. Querying this
//! endpoint surfaces those quotas natively in `jcode usage` and `jcode-desktop`
//! without requiring duplicate OAuth logins.

use super::ProviderUsage;
use super::UsageLimit;
use super::provider_fetch::usage_percent_from_used_limit;
use crate::config::{Config, NamedProviderAuth, NamedProviderConfig};
use serde::Deserialize;
use std::collections::{BTreeMap, HashSet};
use std::sync::OnceLock;
use std::time::Duration;

const MAGPIE_HTTP_TIMEOUT: Duration = Duration::from_secs(4);
const MAGPIE_REFRESH_TIMEOUT: Duration = Duration::from_secs(15);
const MAGPIE_DEFERRED_REFRESH_AGE_SECS: u64 = 300;
const MAGPIE_MAX_REFRESH_TARGETS: usize = 3;
const MAGPIE_DEFAULT_PORT: u16 = 3425;
const MAX_NOTICE_CHARS: usize = 160;
const FORCE_REFRESH_ENV: &str = "JCODE_USAGE_FORCE_REFRESH";
const DEFERRED_CACHE_NOTICE: &str = "Cached by Magpie (deferred read); click Refresh to update.";

#[derive(Debug, Clone)]
pub(super) struct MagpieEndpoint {
    pub profile_name: String,
    pub profile_names: Vec<String>,
    pub quotas_url: String,
    pub auth: NamedProviderAuth,
    pub auth_header: Option<String>,
    pub api_key: Option<String>,
    pub headers: BTreeMap<String, String>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum MagpieQuotasEnvelope {
    Wrapped {
        #[serde(default)]
        data: Vec<MagpieQuotaEntry>,
    },
    List(Vec<MagpieQuotaEntry>),
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct MagpieQuotaEntry {
    #[serde(default)]
    provider: String,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    kind: Option<String>,
    #[serde(default)]
    plan: Option<String>,
    #[serde(default)]
    user: Option<String>,
    #[serde(default)]
    windows: Vec<MagpieQuotaWindow>,
    #[serde(default)]
    balance: Option<String>,
    #[serde(default)]
    read_error: Option<String>,
    #[serde(default)]
    as_of: Option<String>,
    #[serde(default)]
    read_at: Option<String>,
    #[serde(default)]
    read_deferred: bool,
    #[serde(default)]
    read_when_asked: bool,
    #[serde(default)]
    last_served_at: Option<String>,
    #[serde(default)]
    last: bool,
    #[serde(default)]
    pin: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct MagpieQuotaWindow {
    #[serde(default)]
    name: String,
    #[serde(default)]
    used: Option<f64>,
    #[serde(default)]
    remaining: Option<f64>,
    #[serde(default)]
    resets_at: Option<String>,
    #[serde(default)]
    display: Option<String>,
    #[serde(default)]
    amount: Option<f64>,
    #[serde(default)]
    limit: Option<f64>,
    #[serde(default)]
    aside: bool,
}

fn local_no_proxy_client() -> reqwest::Client {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    CLIENT
        .get_or_init(|| {
            reqwest::Client::builder()
                .no_proxy()
                .connect_timeout(MAGPIE_HTTP_TIMEOUT)
                .build()
                .unwrap_or_else(|_| crate::provider::shared_http_client())
        })
        .clone()
}

fn profile_name_looks_like_magpie(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    lower == "magpie"
        || lower
            .split(|c: char| !c.is_ascii_alphanumeric())
            .any(|part| part == "magpie")
}

fn url_looks_like_magpie(parsed: &url::Url) -> bool {
    let host = parsed
        .host_str()
        .map(|h| h.trim().to_ascii_lowercase())
        .unwrap_or_default();
    if host.contains("magpie") {
        return true;
    }
    let path_lower = parsed.path().to_ascii_lowercase();
    if path_lower.contains("/magpie") {
        return true;
    }
    let is_loopback = matches!(host.as_str(), "127.0.0.1" | "localhost" | "::1" | "[::1]");
    is_loopback && parsed.port() == Some(MAGPIE_DEFAULT_PORT)
}

pub(super) fn build_quotas_url(base_url: &str) -> Option<String> {
    let trimmed = base_url.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return None;
    }
    let parsed = url::Url::parse(trimmed).ok()?;
    if !matches!(parsed.scheme(), "http" | "https") || parsed.host_str().is_none() {
        return None;
    }
    let path = parsed.path().trim_end_matches('/');
    if path.ends_with("/magpie/quotas") {
        return Some(trimmed.to_string());
    }
    if path.ends_with("/v1") {
        return Some(format!("{trimmed}/magpie/quotas"));
    }
    if path.is_empty() {
        return Some(format!("{trimmed}/v1/magpie/quotas"));
    }
    Some(format!("{trimmed}/magpie/quotas"))
}

pub(super) fn build_quotas_refresh_url(
    quotas_url: &str,
    provider: &str,
    user: Option<&str>,
) -> Option<String> {
    let provider = provider.trim();
    if provider.is_empty() {
        return None;
    }
    let mut parsed = url::Url::parse(quotas_url.trim()).ok()?;
    if !matches!(parsed.scheme(), "http" | "https") || parsed.host_str().is_none() {
        return None;
    }
    let trimmed_path = parsed.path().trim_end_matches('/');
    let refresh_path = if trimmed_path.ends_with("/refresh") {
        trimmed_path.to_string()
    } else {
        format!("{trimmed_path}/refresh")
    };
    parsed.set_path(&refresh_path);
    {
        let mut pairs = parsed.query_pairs_mut();
        pairs.clear();
        pairs.append_pair("provider", provider);
        if let Some(user) = user.map(str::trim).filter(|u| !u.is_empty()) {
            pairs.append_pair("user", user);
        }
    }
    Some(parsed.to_string())
}

fn resolve_profile_api_key(profile_name: &str, cfg: &NamedProviderConfig) -> Option<String> {
    if cfg.auth == NamedProviderAuth::None {
        return None;
    }
    if let Some(env_key) = cfg
        .api_key_env
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let env_file = cfg
            .env_file
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        if let Some(file) = env_file {
            if let Some(key) =
                crate::provider_catalog::load_api_key_from_env_or_config(env_key, file)
            {
                return Some(key);
            }
        } else {
            let default_file = format!("{}.env", profile_name.trim().to_ascii_lowercase());
            if let Some(key) =
                crate::provider_catalog::load_api_key_from_env_or_config(env_key, &default_file)
            {
                return Some(key);
            }
        }
    }
    cfg.api_key
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

pub(super) fn configured_magpie_endpoints_from_map(
    providers: &BTreeMap<String, NamedProviderConfig>,
) -> Vec<MagpieEndpoint> {
    let mut endpoints: Vec<MagpieEndpoint> = Vec::new();
    for (name, cfg) in providers {
        let Ok(base_parsed) = url::Url::parse(cfg.base_url.trim()) else {
            continue;
        };
        if !profile_name_looks_like_magpie(name) && !url_looks_like_magpie(&base_parsed) {
            continue;
        }
        let Some(quotas_url) = build_quotas_url(&cfg.base_url) else {
            continue;
        };
        if let Some(existing) = endpoints
            .iter_mut()
            .find(|endpoint| endpoint.quotas_url.eq_ignore_ascii_case(&quotas_url))
        {
            if !existing
                .profile_names
                .iter()
                .any(|existing_name| existing_name.eq_ignore_ascii_case(name))
            {
                existing.profile_names.push(name.clone());
            }
            continue;
        }
        endpoints.push(MagpieEndpoint {
            profile_name: name.clone(),
            profile_names: vec![name.clone()],
            quotas_url,
            auth: cfg.auth.clone(),
            auth_header: cfg.auth_header.clone(),
            api_key: resolve_profile_api_key(name, cfg),
            headers: cfg.headers.clone(),
        });
    }
    endpoints
}

pub(super) fn configured_magpie_endpoints() -> Vec<MagpieEndpoint> {
    configured_magpie_endpoints_from_map(&Config::load().providers)
}

pub(super) fn activity_source_is_magpie_profile(source_key: &str) -> bool {
    let normalized = source_key.trim().to_ascii_lowercase();
    let stripped = normalized
        .strip_prefix("openai-compatible:")
        .unwrap_or(&normalized);
    configured_magpie_endpoints().into_iter().any(|endpoint| {
        endpoint
            .profile_names
            .iter()
            .any(|name| name.eq_ignore_ascii_case(stripped))
    })
}

pub(super) fn enqueue(tasks: &mut tokio::task::JoinSet<Vec<ProviderUsage>>) -> usize {
    let endpoints = configured_magpie_endpoints();
    let count = endpoints.len();
    for endpoint in endpoints {
        tasks.spawn(async move { fetch_endpoint_reports(endpoint).await });
    }
    count
}

fn fallback_activity_reports(endpoint: &MagpieEndpoint) -> Vec<ProviderUsage> {
    let wanted: HashSet<String> = endpoint
        .profile_names
        .iter()
        .flat_map(|name| {
            let lower = name.trim().to_ascii_lowercase();
            [lower.clone(), format!("openai-compatible:{lower}")]
        })
        .collect();
    let mut reports = Vec::new();
    for (source_key, entry) in crate::provider_activity::all_entries() {
        if !wanted.contains(&source_key.trim().to_ascii_lowercase()) {
            continue;
        }
        let mut extra_info = Vec::new();
        if let Some(spend) = entry.spend {
            extra_info.push((
                "Local spend (this machine)".to_string(),
                format!(
                    "${:.2} today · ${:.2} this month · ${:.2} all-time",
                    spend.day_usd, spend.month_usd, spend.all_time_usd
                ),
            ));
        }
        let mut report = ProviderUsage {
            oauth_source_key: Some(format!("magpie:{}:fallback", endpoint.profile_name)),
            provider_name: crate::provider_activity::display_name_for_source_key(&source_key),
            extra_info,
            ..Default::default()
        };
        if let Some(used) = entry.last_used_unix_secs {
            report.last_used_unix_secs = Some(used);
            report.extra_info.push((
                "Last used".to_string(),
                crate::provider_activity::format_relative_age(used),
            ));
        }
        reports.push(report);
    }
    reports
}

fn force_refresh_enabled() -> bool {
    jcode_env::var(FORCE_REFRESH_ENV)
        .ok()
        .is_some_and(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
}

fn parse_rfc3339_unix_secs(raw: Option<&str>) -> Option<u64> {
    raw.map(str::trim)
        .filter(|s| !s.is_empty())
        .and_then(|ts| chrono::DateTime::parse_from_rfc3339(ts).ok())
        .map(|dt| dt.timestamp().max(0) as u64)
}

fn entry_snapshot_age_secs(entry: &MagpieQuotaEntry, now_unix_secs: u64) -> Option<u64> {
    let ts = parse_rfc3339_unix_secs(entry.as_of.as_deref())
        .or_else(|| parse_rfc3339_unix_secs(entry.read_at.as_deref()))?;
    Some(now_unix_secs.saturating_sub(ts))
}

fn magpie_refresh_targets(
    entries: &[MagpieQuotaEntry],
    now_unix_secs: u64,
    force_refresh: bool,
) -> Vec<(String, Option<String>)> {
    let mut targets: Vec<(String, Option<String>)> = Vec::new();
    let mut seen: HashSet<(String, String)> = HashSet::new();
    for entry in entries {
        let provider = entry.provider.trim();
        if provider.is_empty() {
            continue;
        }
        // Never auto-refresh an account whose sign-in has an error/expiry:
        // asking Magpie to renew it may open an interactive browser login.
        if entry
            .read_error
            .as_deref()
            .is_some_and(|err| !err.trim().is_empty())
        {
            continue;
        }
        let eligible = if force_refresh {
            entry.read_deferred || entry.read_when_asked || entry.as_of.is_some()
        } else {
            entry.last
                && entry.read_deferred
                && entry.read_when_asked
                && entry_snapshot_age_secs(entry, now_unix_secs)
                    .is_none_or(|age| age >= MAGPIE_DEFERRED_REFRESH_AGE_SECS)
        };
        if !eligible {
            continue;
        }
        let user = entry
            .user
            .as_deref()
            .map(str::trim)
            .filter(|u| !u.is_empty())
            .map(str::to_string);
        let dedup_key = (
            provider.to_ascii_lowercase(),
            user.as_deref().unwrap_or_default().to_ascii_lowercase(),
        );
        if seen.insert(dedup_key) {
            targets.push((provider.to_string(), user));
            if targets.len() >= MAGPIE_MAX_REFRESH_TARGETS {
                break;
            }
        }
    }
    targets
}

fn parse_magpie_entries(body: &str) -> Option<Vec<MagpieQuotaEntry>> {
    match serde_json::from_str::<MagpieQuotasEnvelope>(body).ok()? {
        MagpieQuotasEnvelope::Wrapped { data } => Some(data),
        MagpieQuotasEnvelope::List(data) => Some(data),
    }
}

fn apply_endpoint_auth_and_headers(
    mut request: reqwest::RequestBuilder,
    endpoint: &MagpieEndpoint,
) -> reqwest::RequestBuilder {
    match endpoint.auth {
        NamedProviderAuth::Bearer => {
            if let Some(key) = endpoint.api_key.as_deref() {
                request = request.bearer_auth(key);
            }
        }
        NamedProviderAuth::Header => {
            if let Some(key) = endpoint.api_key.as_deref() {
                let header_name = endpoint
                    .auth_header
                    .as_deref()
                    .map(str::trim)
                    .filter(|h| !h.is_empty())
                    .unwrap_or("x-api-key");
                request = request.header(header_name, key);
            }
        }
        NamedProviderAuth::None => {}
    }

    for (header_name, header_value) in &endpoint.headers {
        let name = header_name.trim();
        let value = header_value.trim();
        if !name.is_empty() && !value.is_empty() {
            request = request.header(name, value);
        }
    }
    request
}

async fn refresh_magpie_target(
    endpoint: &MagpieEndpoint,
    provider: &str,
    user: Option<&str>,
) -> bool {
    let Some(refresh_url) = build_quotas_refresh_url(&endpoint.quotas_url, provider, user) else {
        return false;
    };
    let client = if crate::provider_catalog::api_base_uses_localhost(&refresh_url) {
        local_no_proxy_client()
    } else {
        crate::provider::shared_http_client()
    };
    let request = apply_endpoint_auth_and_headers(
        client
            .post(&refresh_url)
            .header("Accept", "application/json")
            .timeout(MAGPIE_REFRESH_TIMEOUT),
        endpoint,
    );
    match request.send().await {
        Ok(response) => response.status().is_success(),
        Err(_) => false,
    }
}

async fn fetch_endpoint_reports(endpoint: MagpieEndpoint) -> Vec<ProviderUsage> {
    let Some(mut body) = fetch_magpie_quotas_raw(&endpoint).await else {
        return fallback_activity_reports(&endpoint);
    };
    if let Some(entries) = parse_magpie_entries(&body) {
        let now_unix_secs = chrono::Utc::now().timestamp().max(0) as u64;
        let targets = magpie_refresh_targets(&entries, now_unix_secs, force_refresh_enabled());
        if !targets.is_empty() {
            let mut joins = tokio::task::JoinSet::new();
            for (provider, user) in targets {
                let ep = endpoint.clone();
                joins.spawn(async move {
                    refresh_magpie_target(&ep, &provider, user.as_deref()).await
                });
            }
            let mut any_refreshed = false;
            while let Some(joined) = joins.join_next().await {
                if matches!(joined, Ok(true)) {
                    any_refreshed = true;
                }
            }
            if any_refreshed && let Some(fresh_body) = fetch_magpie_quotas_raw(&endpoint).await {
                body = fresh_body;
            }
        }
    }
    let reports = parse_magpie_quotas_response(&endpoint.profile_name, &body);
    if reports.is_empty() {
        fallback_activity_reports(&endpoint)
    } else {
        reports
    }
}

async fn fetch_magpie_quotas_raw(endpoint: &MagpieEndpoint) -> Option<String> {
    let client = if crate::provider_catalog::api_base_uses_localhost(&endpoint.quotas_url) {
        local_no_proxy_client()
    } else {
        crate::provider::shared_http_client()
    };

    let request = apply_endpoint_auth_and_headers(
        client
            .get(&endpoint.quotas_url)
            .header("Accept", "application/json")
            .timeout(MAGPIE_HTTP_TIMEOUT),
        endpoint,
    );

    let response = request.send().await.ok()?;
    if !response.status().is_success() {
        return None;
    }
    response.text().await.ok()
}

fn clean_display_name(provider_slug: &str, raw_name: Option<&str>) -> String {
    let raw = raw_name.map(str::trim).filter(|s| !s.is_empty());
    let base = match raw {
        Some(name) => {
            if provider_slug.eq_ignore_ascii_case("agy-cli") {
                name.strip_suffix(" (local agy CLI)")
                    .or_else(|| name.strip_suffix(" (local agy cli)"))
                    .unwrap_or(name)
                    .trim()
                    .to_string()
            } else {
                name.to_string()
            }
        }
        None => super::display::humanize_key(&provider_slug.replace('-', " ")),
    };
    if base.is_empty() {
        provider_slug.to_string()
    } else {
        base
    }
}

fn format_magpie_user(raw_user: Option<&str>) -> Option<String> {
    let trimmed = raw_user?.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.contains('@') {
        return Some(crate::auth::account_store::mask_email(trimmed));
    }
    let mut cleaned = String::with_capacity(trimmed.len());
    let mut prev_dot = false;
    for ch in trimmed.chars() {
        if ch.is_control() || ('\u{E000}'..='\u{F8FF}').contains(&ch) {
            continue;
        }
        if ch == '.' {
            if prev_dot {
                continue;
            }
            prev_dot = true;
        } else {
            prev_dot = false;
        }
        cleaned.push(ch);
    }
    let cleaned = cleaned.trim().trim_matches('.').trim();
    (!cleaned.is_empty()).then(|| cleaned.to_string())
}

fn summarize_read_error(raw: &str) -> Option<String> {
    let first_line = raw.lines().map(str::trim).find(|line| !line.is_empty())?;
    let candidate = first_line
        .split_once(". ")
        .map(|(sentence, _)| format!("{sentence}."))
        .unwrap_or_else(|| first_line.to_string());
    if candidate.chars().count() <= MAX_NOTICE_CHARS {
        return Some(candidate);
    }
    let truncated: String = candidate.chars().take(MAX_NOTICE_CHARS - 1).collect();
    Some(format!("{}…", truncated.trim_end()))
}

fn window_usage_percent(window: &MagpieQuotaWindow) -> f32 {
    if let Some(used) = window.used
        && used.is_finite()
    {
        return used.clamp(0.0, 100.0) as f32;
    }
    if let Some(remaining) = window.remaining
        && remaining.is_finite()
    {
        return (100.0 - remaining).clamp(0.0, 100.0) as f32;
    }
    if let (Some(amount), Some(limit)) = (window.amount, window.limit) {
        return usage_percent_from_used_limit(amount, limit).clamp(0.0, 100.0);
    }
    0.0
}

fn map_window(window: &MagpieQuotaWindow) -> Option<UsageLimit> {
    let base_name = window.name.trim();
    if base_name.is_empty() {
        return None;
    }
    let name = match window
        .display
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(display) => format!("{base_name} ({display})"),
        None => base_name.to_string(),
    };
    let resets_at = window
        .resets_at
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    Some(UsageLimit {
        name,
        usage_percent: window_usage_percent(window),
        resets_at,
    })
}

pub(super) fn parse_magpie_quotas_response(profile_name: &str, body: &str) -> Vec<ProviderUsage> {
    let Some(entries) = parse_magpie_entries(body) else {
        return Vec::new();
    };

    let mut reports = Vec::with_capacity(entries.len());
    for (idx, entry) in entries.into_iter().enumerate() {
        let provider_slug = entry.provider.trim().to_ascii_lowercase();
        let brand = clean_display_name(&provider_slug, entry.name.as_deref());
        let masked_user = format_magpie_user(entry.user.as_deref());
        let active_suffix = if entry.last { " ✦" } else { "" };
        let provider_name = match masked_user.as_deref() {
            Some(user) => format!("{brand} ({user}) [Magpie]{active_suffix}"),
            None => format!("{brand} [Magpie]{active_suffix}"),
        };

        let limits: Vec<UsageLimit> = entry
            .windows
            .iter()
            .filter(|w| !w.aside)
            .chain(entry.windows.iter().filter(|w| w.aside))
            .filter_map(map_window)
            .collect();

        let hard_limit_reached = limits.iter().any(|limit| limit.usage_percent >= 100.0);

        let mut extra_info = Vec::new();
        extra_info.push(("Magpie relay".to_string(), profile_name.to_string()));
        if !provider_slug.is_empty() {
            extra_info.push(("Magpie provider".to_string(), provider_slug.clone()));
        }
        if let Some(kind) = entry
            .kind
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            extra_info.push(("Magpie kind".to_string(), kind.to_string()));
        }
        if let Some(plan) = entry
            .plan
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            extra_info.push(("Plan".to_string(), plan.to_string()));
        }
        let balance = entry
            .balance
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        if let Some(balance_text) = balance.as_ref() {
            extra_info.push(("Balance".to_string(), balance_text.clone()));
        }

        let mut error = None;
        let mut has_notice = false;
        if let Some(read_err) = entry.read_error.as_deref().and_then(summarize_read_error) {
            if limits.is_empty() && balance.is_none() {
                error = Some(read_err);
            } else {
                extra_info.push(("Notice".to_string(), read_err));
                has_notice = true;
            }
        }
        if let Some(cached_at) = parse_rfc3339_unix_secs(entry.as_of.as_deref()) {
            extra_info.push((
                "Cached snapshot".to_string(),
                crate::provider_activity::format_relative_age(cached_at),
            ));
        }
        if entry.read_deferred && !has_notice && error.is_none() {
            extra_info.push(("Notice".to_string(), DEFERRED_CACHE_NOTICE.to_string()));
        }

        let last_used_unix_secs = parse_rfc3339_unix_secs(entry.last_served_at.as_deref());
        if let Some(used) = last_used_unix_secs {
            extra_info.push((
                "Last used".to_string(),
                crate::provider_activity::format_relative_age(used),
            ));
        }

        let pin_key = entry
            .pin
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| format!("{provider_slug}#{idx}"));

        reports.push(ProviderUsage {
            oauth_source_key: Some(format!("magpie:{profile_name}:{pin_key}")),
            provider_name,
            limits,
            extra_info,
            hard_limit_reached,
            error,
            last_used_unix_secs,
            ..Default::default()
        });
    }
    reports
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_magpie_quotas_urls_cleanly() {
        assert_eq!(
            build_quotas_url("http://127.0.0.1:3425/v1").as_deref(),
            Some("http://127.0.0.1:3425/v1/magpie/quotas")
        );
        assert_eq!(
            build_quotas_url("http://127.0.0.1:3425/v1/").as_deref(),
            Some("http://127.0.0.1:3425/v1/magpie/quotas")
        );
        assert_eq!(
            build_quotas_url("http://127.0.0.1:3425").as_deref(),
            Some("http://127.0.0.1:3425/v1/magpie/quotas")
        );
        assert_eq!(
            build_quotas_url("http://127.0.0.1:3425/v1/magpie/quotas").as_deref(),
            Some("http://127.0.0.1:3425/v1/magpie/quotas")
        );
        assert_eq!(build_quotas_url(""), None);
    }

    #[test]
    fn detects_magpie_profiles_and_ignores_unrelated_local_servers() {
        let mut providers = BTreeMap::new();
        providers.insert(
            "magpie".to_string(),
            NamedProviderConfig {
                base_url: "http://127.0.0.1:3425/v1".to_string(),
                api_key: Some("magpie-jcode".to_string()),
                ..Default::default()
            },
        );
        providers.insert(
            "ollama".to_string(),
            NamedProviderConfig {
                base_url: "http://127.0.0.1:11434/v1".to_string(),
                ..Default::default()
            },
        );
        providers.insert(
            "custom-relay".to_string(),
            NamedProviderConfig {
                base_url: "http://localhost:3425/v1".to_string(),
                ..Default::default()
            },
        );

        let endpoints = configured_magpie_endpoints_from_map(&providers);
        assert_eq!(endpoints.len(), 2);
        assert!(endpoints.iter().any(|e| e.profile_name == "magpie"));
        assert!(endpoints.iter().any(|e| e.profile_name == "custom-relay"));
        assert!(!endpoints.iter().any(|e| e.profile_name == "ollama"));
    }

    #[test]
    fn parses_live_magpie_subscription_plan_balance_and_read_error_entries() {
        let payload = r#"{
          "data": [
            {
              "provider": "codex",
              "name": "ChatGPT",
              "kind": "subscription",
              "plan": "free",
              "user": "qq2326678784@gmail.com",
              "windows": [
                { "name": "30 days", "used": 7, "remaining": 93, "resetsAt": "2027-01-18T14:14:45+08:00" }
              ],
              "lastServedAt": "2026-12-15T16:08:32Z",
              "pin": "codex/b167a3d6d0a8b3e2"
            },
            {
              "provider": "workbuddy",
              "name": "WorkBuddy",
              "kind": "subscription",
              "plan": "Pro",
              "user": "薄荷老头.\ue529.⁴³¹",
              "windows": [
                { "name": "Credits", "used": 0, "remaining": 100, "display": "0 / 1500", "limit": 1500, "aside": true },
                { "name": "Total credits", "used": 70.07, "remaining": 29.93, "display": "10553.16 / 15061", "amount": 10553.16, "limit": 15061 }
              ],
              "lastServedAt": "2026-12-19T10:13:01Z",
              "pin": "workbuddy/a3c267fbe0608678"
            },
            {
              "provider": "agy-cli",
              "name": "Antigravity (local agy CLI)",
              "kind": "subscription",
              "plan": "Antigravity Starter Quota",
              "user": "oiio.esseen@gmail.com",
              "windows": [
                { "name": "Gemini · 7 days", "used": 99.5, "remaining": 0.5, "resetsAt": "2026-12-27T13:13:37Z", "aside": true }
              ],
              "readError": "agy's sign-in is due to be renewed. Refresh this account's usage in magpie to renew it.",
              "lastServedAt": "2026-12-21T07:42:55Z",
              "pin": "agy-cli/b5581b5366d88fe8"
            },
            {
              "provider": "agy-cli",
              "name": "Antigravity (local agy CLI)",
              "kind": "subscription",
              "plan": "Google AI Ultra",
              "user": "qq2326678784@gmail.com",
              "windows": [
                { "name": "Gemini · 7 days", "used": 37.75, "remaining": 62.25, "resetsAt": "2026-12-24T15:01:22Z", "aside": true },
                { "name": "Claude & GPT · 7 days", "used": 50.62, "remaining": 49.38, "resetsAt": "2026-12-23T15:14:37Z", "aside": true }
              ],
              "lastServedAt": "2026-12-21T13:27:45Z",
              "last": true,
              "pin": "agy-cli/2d702280bf9c4411"
            },
            {
              "provider": "omni",
              "name": "OMNI",
              "kind": "balance",
              "windows": [],
              "balance": "$5887.76",
              "lastServedAt": "2026-12-18T14:54:54Z",
              "pin": "omni/30e60e74ab"
            },
            {
              "provider": "broken",
              "name": "Broken Relay",
              "kind": "subscription",
              "windows": [],
              "readError": "token expired. Sign in again.",
              "pin": "broken/1"
            }
          ],
          "object": "list"
        }"#;

        let reports = parse_magpie_quotas_response("magpie", payload);
        assert_eq!(reports.len(), 6);

        // ChatGPT masks email and maps percentage window directly.
        assert_eq!(reports[0].provider_name, "ChatGPT (q***4@gmail.com) [Magpie]");
        assert_eq!(reports[0].limits.len(), 1);
        assert_eq!(reports[0].limits[0].name, "30 days");
        assert!((reports[0].limits[0].usage_percent - 7.0).abs() < 0.01);

        // WorkBuddy strips private-use glyph, prioritizes non-aside Total credits first, and keeps display ratio.
        assert_eq!(reports[1].provider_name, "WorkBuddy (薄荷老头.⁴³¹) [Magpie]");
        assert_eq!(reports[1].limits[0].name, "Total credits (10553.16 / 15061)");
        assert!((reports[1].limits[0].usage_percent - 70.07).abs() < 0.05);
        assert_eq!(reports[1].limits[1].name, "Credits (0 / 1500)");

        // Antigravity #1 has cached limits + readError -> keeps limits and surfaces concise Notice instead of hiding behind error.
        assert_eq!(reports[2].provider_name, "Antigravity (o***n@gmail.com) [Magpie]");
        assert!(reports[2].error.is_none());
        assert_eq!(reports[2].limits.len(), 1);
        assert!(reports[2].extra_info.iter().any(|(k, v)| k == "Notice" && v == "agy's sign-in is due to be renewed."));

        // Antigravity #2 has last=true -> trailing star for active login selection.
        assert_eq!(reports[3].provider_name, "Antigravity (q***4@gmail.com) [Magpie] ✦");
        assert!(reports[3].extra_info.iter().any(|(k, v)| k == "Plan" && v == "Google AI Ultra"));
        assert!(reports[3].extra_info.iter().any(|(k, v)| k == "Magpie provider" && v == "agy-cli"));
        assert_eq!(reports[3].limits.len(), 2);

        // Balance entry maps Balance extra_info cleanly.
        assert_eq!(reports[4].provider_name, "OMNI [Magpie]");
        assert!(reports[4].limits.is_empty());
        assert!(reports[4].extra_info.iter().any(|(k, v)| k == "Balance" && v == "$5887.76"));

        // Entry with readError and no limits/balance populates report.error.
        assert_eq!(reports[5].error.as_deref(), Some("token expired."));
    }

    #[test]
    fn builds_magpie_refresh_urls_with_encoded_query() {
        assert_eq!(
            build_quotas_refresh_url(
                "http://127.0.0.1:3425/v1/magpie/quotas",
                "agy-cli",
                Some("user+1@gmail.com"),
            )
            .as_deref(),
            Some(
                "http://127.0.0.1:3425/v1/magpie/quotas/refresh?provider=agy-cli&user=user%2B1%40gmail.com"
            )
        );
        assert_eq!(
            build_quotas_refresh_url("http://127.0.0.1:3425/v1/magpie/quotas", "agy-cli", None)
                .as_deref(),
            Some("http://127.0.0.1:3425/v1/magpie/quotas/refresh?provider=agy-cli")
        );
        assert_eq!(
            build_quotas_refresh_url("http://127.0.0.1:3425/v1/magpie/quotas", "   ", None),
            None
        );
    }

    #[test]
    fn selects_safe_deferred_refresh_targets_and_surfaces_cached_snapshot_metadata() {
        let payload = r#"{
          "data": [
            {
              "provider": "agy-cli",
              "name": "Antigravity (local agy CLI)",
              "user": "expired@gmail.com",
              "windows": [{ "name": "Gemini · 7 days", "used": 99.5, "aside": true }],
              "asOf": "2026-12-21T07:54:00Z",
              "readDeferred": true,
              "readWhenAsked": true,
              "readError": "agy's sign-in is due to be renewed.",
              "last": true
            },
            {
              "provider": "agy-cli",
              "name": "Antigravity (local agy CLI)",
              "user": "active@gmail.com",
              "windows": [{ "name": "Gemini · 7 days", "used": 50.1, "aside": true }],
              "asOf": "2026-12-21T15:42:00Z",
              "readDeferred": true,
              "readWhenAsked": true,
              "last": true
            },
            {
              "provider": "agy-cli",
              "name": "Antigravity (local agy CLI)",
              "user": "fresh@gmail.com",
              "windows": [{ "name": "Gemini · 7 days", "used": 51.0, "aside": true }],
              "readAt": "2026-12-21T16:28:00Z",
              "readDeferred": true,
              "readWhenAsked": true,
              "last": true
            },
            {
              "provider": "agy-cli",
              "name": "Antigravity (local agy CLI)",
              "user": "idle@gmail.com",
              "windows": [{ "name": "Gemini · 7 days", "used": 10.0, "aside": true }],
              "asOf": "2026-12-21T15:00:00Z",
              "readDeferred": true,
              "readWhenAsked": true,
              "last": false
            }
          ]
        }"#;
        let entries = parse_magpie_entries(payload).expect("entries parse");
        let now = parse_rfc3339_unix_secs(Some("2026-12-21T16:30:00Z")).unwrap();

        // Background poll refreshes only the stale, non-error, active deferred account.
        let bg = magpie_refresh_targets(&entries, now, false);
        assert_eq!(
            bg,
            vec![("agy-cli".to_string(), Some("active@gmail.com".to_string()))]
        );

        // Explicit manual refresh includes all non-error deferred/cached accounts,
        // still skipping the expired sign-in account so no browser prompt pops up.
        let manual = magpie_refresh_targets(&entries, now, true);
        assert_eq!(
            manual,
            vec![
                ("agy-cli".to_string(), Some("active@gmail.com".to_string())),
                ("agy-cli".to_string(), Some("fresh@gmail.com".to_string())),
                ("agy-cli".to_string(), Some("idle@gmail.com".to_string())),
            ]
        );

        let reports = parse_magpie_quotas_response("magpie", payload);
        // Active deferred entry surfaces both Cached snapshot age and deferred notice.
        assert!(
            reports[1]
                .extra_info
                .iter()
                .any(|(k, v)| k == "Cached snapshot" && !v.is_empty())
        );
        assert!(
            reports[1]
                .extra_info
                .iter()
                .any(|(k, v)| k == "Notice" && v == DEFERRED_CACHE_NOTICE)
        );
        // Expired entry keeps its readError notice instead of overwriting with deferred notice.
        assert!(
            reports[0]
                .extra_info
                .iter()
                .any(|(k, v)| k == "Notice" && v == "agy's sign-in is due to be renewed.")
        );
        assert!(
            reports[0]
                .extra_info
                .iter()
                .any(|(k, _)| k == "Cached snapshot")
        );
    }
}
