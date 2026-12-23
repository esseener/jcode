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
    super::usage_force_refresh_enabled()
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
    struct Candidate {
        provider: String,
        user: Option<String>,
        priority: u8,
        age_secs: u64,
        order: usize,
    }
    let mut candidates: Vec<Candidate> = Vec::new();
    let mut seen: HashSet<(String, String)> = HashSet::new();
    for (order, entry) in entries.iter().enumerate() {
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
        let age_secs = entry_snapshot_age_secs(entry, now_unix_secs).unwrap_or(u64::MAX);
        let eligible = if force_refresh {
            entry.read_deferred || entry.read_when_asked || entry.as_of.is_some()
        } else {
            // Background polls refresh stale deferred snapshots that Magpie
            // marked safe to read when asked, whether or not this entry is
            // the currently-served (`last`) one: providers such as
            // OpenCode Go may omit `last`, and gating on it left their
            // deferred placeholders stale forever. Priority ordering below
            // still spends the bounded refresh slots on `last` entries first.
            entry.read_deferred
                && entry.read_when_asked
                && age_secs >= MAGPIE_DEFERRED_REFRESH_AGE_SECS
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
        if !seen.insert(dedup_key) {
            continue;
        }
        let priority = match (entry.last, entry.read_deferred, entry.read_when_asked) {
            (true, true, _) => 100,
            (false, true, true) => 80,
            (false, true, false) => 70,
            (_, false, true) => 60,
            _ => 40,
        };
        candidates.push(Candidate {
            provider: provider.to_string(),
            user,
            priority,
            age_secs,
            order,
        });
    }
    // Active deferred providers first, then the oldest snapshots, capped.
    candidates.sort_by(|a, b| {
        b.priority
            .cmp(&a.priority)
            .then_with(|| b.age_secs.cmp(&a.age_secs))
            .then_with(|| a.order.cmp(&b.order))
    });
    candidates.truncate(MAGPIE_MAX_REFRESH_TARGETS);
    candidates
        .into_iter()
        .map(|candidate| (candidate.provider, candidate.user))
        .collect()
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

fn entry_recency_unix_secs(entry: &MagpieQuotaEntry) -> u64 {
    [
        entry.as_of.as_deref(),
        entry.read_at.as_deref(),
        entry.last_served_at.as_deref(),
    ]
    .into_iter()
    .flatten()
    .filter_map(|s| parse_rfc3339_unix_secs(Some(s)))
    .max()
    .unwrap_or(0)
}

fn entry_has_read_error(entry: &MagpieQuotaEntry) -> bool {
    entry
        .read_error
        .as_deref()
        .is_some_and(|err| !err.trim().is_empty())
}

/// Drop exact (provider, user) duplicates and stale sibling accounts.
///
/// Magpie can return several entries for one upstream provider: the live
/// account (often `last: true`) plus an older sign-in whose read failed
/// (for example a stale `oiio.esseen@gmail.com` Antigravity entry next to
/// the live `qq2326678784@gmail.com` one). Keeping both pollutes quota
/// cards and can override the active display downstream, so when a
/// provider has a healthy `last` entry, same-provider entries carrying a
/// read error are dropped. Healthy distinct accounts are kept, and exact
/// duplicates keep the best-ranked copy (active, error-free, freshest).
fn dedupe_magpie_entries(entries: Vec<MagpieQuotaEntry>) -> Vec<MagpieQuotaEntry> {
    fn rank(entry: &MagpieQuotaEntry) -> (bool, bool, u64, usize) {
        (
            entry.last,
            !entry_has_read_error(entry),
            entry_recency_unix_secs(entry),
            entry.windows.len(),
        )
    }
    let mut best_by_key: std::collections::HashMap<(String, String), usize> =
        std::collections::HashMap::new();
    let mut drop_idx: HashSet<usize> = HashSet::new();
    for (idx, entry) in entries.iter().enumerate() {
        let slug = entry.provider.trim().to_ascii_lowercase();
        if slug.is_empty() {
            continue;
        }
        let user = entry
            .user
            .as_deref()
            .map(str::trim)
            .unwrap_or_default()
            .to_ascii_lowercase();
        let key = (slug, user);
        match best_by_key.get(&key) {
            None => {
                best_by_key.insert(key, idx);
            }
            Some(& incumbent) => {
                if rank(entry) > rank(&entries[incumbent]) {
                    drop_idx.insert(incumbent);
                    best_by_key.insert(key, idx);
                } else {
                    drop_idx.insert(idx);
                }
            }
        }
    }
    let survivors: Vec<MagpieQuotaEntry> = entries
        .into_iter()
        .enumerate()
        .filter(|(idx, _)| !drop_idx.contains(idx))
        .map(|(_, entry)| entry)
        .collect();
    let healthy_last_slugs: HashSet<String> = survivors
        .iter()
        .filter(|entry| entry.last && !entry_has_read_error(entry))
        .map(|entry| entry.provider.trim().to_ascii_lowercase())
        .collect();
    survivors
        .into_iter()
        .filter(|entry| {
            let slug = entry.provider.trim().to_ascii_lowercase();
            !(healthy_last_slugs.contains(&slug)
                && !entry.last
                && entry_has_read_error(entry))
        })
        .collect()
}

pub(super) fn parse_magpie_quotas_response(profile_name: &str, body: &str) -> Vec<ProviderUsage> {
    let Some(entries) = parse_magpie_entries(body) else {
        return Vec::new();
    };
    let entries = dedupe_magpie_entries(entries);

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
        // The stale esseen Antigravity entry (read error, not `last`) is
        // dropped because the healthy live entry for the same provider
        // exists; it must not pollute or override the active display.
        assert_eq!(reports.len(), 5);
        assert!(
            !reports
                .iter()
                .any(|report| report.provider_name.contains("o***n@gmail.com"))
        );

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

        // Antigravity live entry has last=true -> trailing star for active login selection.
        assert_eq!(reports[2].provider_name, "Antigravity (q***4@gmail.com) [Magpie] ✦");
        assert!(reports[2].extra_info.iter().any(|(k, v)| k == "Plan" && v == "Google AI Ultra"));
        assert!(reports[2].extra_info.iter().any(|(k, v)| k == "Magpie provider" && v == "agy-cli"));
        assert_eq!(reports[2].limits.len(), 2);

        // Balance entry maps Balance extra_info cleanly.
        assert_eq!(reports[3].provider_name, "OMNI [Magpie]");
        assert!(reports[3].limits.is_empty());
        assert!(reports[3].extra_info.iter().any(|(k, v)| k == "Balance" && v == "$5887.76"));

        // Entry with readError and no limits/balance populates report.error.
        assert_eq!(reports[4].error.as_deref(), Some("token expired."));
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

        // Background poll refreshes stale deferred snapshots Magpie marked
        // safe to read when asked, active (`last`) entries first; the fresh
        // entry and the expired sign-in account are skipped.
        let bg = magpie_refresh_targets(&entries, now, false);
        assert_eq!(
            bg,
            vec![
                ("agy-cli".to_string(), Some("active@gmail.com".to_string())),
                ("agy-cli".to_string(), Some("idle@gmail.com".to_string())),
            ]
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

    #[test]
    fn exact_duplicates_keep_freshest_and_deferred_without_last_is_refreshed() {
        // Same provider+user twice: the older copy must not survive.
        // OpenCode Go has no `last` flag and no user, yet its stale deferred
        // snapshot must still be a background refresh target.
        let payload = r#"{
          "data": [
            {"provider":"opencode-go","name":"OpenCode Go","windows":[{"name":"5 hours","used":90}],"asOf":"2026-12-21T10:00:00Z","readDeferred":true,"readWhenAsked":true,"pin":"opencode-go/old"},
            {"provider":"opencode-go","name":"OpenCode Go","windows":[{"name":"5 hours","used":13},{"name":"7 days","used":39}],"asOf":"2026-12-21T16:00:00Z","readDeferred":true,"readWhenAsked":true,"pin":"opencode-go/new"},
            {"provider":"agy-cli","name":"Antigravity","user":"live@gmail.com","windows":[{"name":"Gemini · 7 days","used":10}],"asOf":"2026-12-21T09:00:00Z","readDeferred":true,"readWhenAsked":true,"last":true}
          ]
        }"#;
        let reports = parse_magpie_quotas_response("magpie", payload);
        assert_eq!(reports.len(), 2);
        let go = reports.iter().find(|r| r.provider_name.contains("OpenCode Go")).unwrap();
        assert_eq!(go.limits.len(), 2);
        assert!((go.limits[0].usage_percent - 13.0).abs() < 0.01);

        let entries = parse_magpie_entries(payload).expect("entries parse");
        let now = parse_rfc3339_unix_secs(Some("2026-12-21T16:30:00Z")).unwrap();
        let bg = magpie_refresh_targets(&entries, now, false);
        // Active agy-cli deferred entry wins the first slot; opencode-go
        // (no `last`) is still refreshed in the background.
        assert_eq!(bg[0], ("agy-cli".to_string(), Some("live@gmail.com".to_string())));
        assert!(bg.contains(&("opencode-go".to_string(), None)));
    }
}
