use super::{ALL_OPENAI_MODELS, openrouter};
use crate::auth;
use crate::provider::models::provider_for_model;
use jcode_provider_core::pricing as core_pricing;
use jcode_provider_core::{RouteCheapnessEstimate, RouteCostConfidence, RouteCostSource};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Route-catalog builds call the pricing helpers once per route, and the
/// Anthropic/OpenAI ones re-read credential files (and re-parse config.toml
/// for external-source trust checks) on every call. Across a 2000+ route
/// catalog that dominated build time, so the auth-derived inputs are memoized
/// here with a short TTL. Invalidated eagerly via
/// [`invalidate_auth_pricing_memos`] whenever auth state changes.
const AUTH_PRICING_MEMO_TTL: Duration = Duration::from_secs(5);

static SUBSCRIPTION_TYPE_MEMO: Mutex<Option<(Instant, Option<String>)>> = Mutex::new(None);
static OPENAI_AUTH_MODE_MEMO: Mutex<Option<(Instant, &'static str)>> = Mutex::new(None);

/// Monotonic generation bumped on every auth invalidation. Route-catalog memos
/// snapshot this at build time so `AuthStatus::invalidate_cache()` immediately
/// invalidates every provider's memoized catalog, not just the pricing inputs.
static AUTH_PRICING_GENERATION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(crate) fn auth_pricing_generation() -> u64 {
    AUTH_PRICING_GENERATION.load(std::sync::atomic::Ordering::Relaxed)
}

/// Drop memoized auth-derived pricing inputs (subscription type, effective
/// OpenAI auth mode). Called from `AuthStatus::invalidate_cache()` so pricing
/// labels update immediately after logins/logouts instead of after the TTL.
pub(crate) fn invalidate_auth_pricing_memos() {
    AUTH_PRICING_GENERATION.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if let Ok(mut memo) = SUBSCRIPTION_TYPE_MEMO.lock() {
        *memo = None;
    }
    if let Ok(mut memo) = OPENAI_AUTH_MODE_MEMO.lock() {
        *memo = None;
    }
}

#[cfg(test)]
pub(crate) fn anthropic_api_pricing(model: &str) -> Option<RouteCheapnessEstimate> {
    core_pricing::anthropic_api_pricing(model)
}

/// Memoization is skipped in test builds: test sandboxes swap `JCODE_HOME`
/// and credential env vars between cases without going through
/// `AuthStatus::invalidate_cache()`, so a TTL'd memo would leak state across
/// tests. `test-support` covers downstream crates' test targets via feature
/// unification.
fn auth_pricing_memos_enabled() -> bool {
    !cfg!(any(test, feature = "test-support"))
}

fn anthropic_oauth_subscription_type() -> Option<String> {
    if auth_pricing_memos_enabled()
        && let Ok(memo) = SUBSCRIPTION_TYPE_MEMO.lock()
        && let Some((cached_at, subscription)) = memo.as_ref()
        && cached_at.elapsed() < AUTH_PRICING_MEMO_TTL
    {
        return subscription.clone();
    }
    let subscription =
        auth::claude::get_subscription_type().map(|raw| raw.trim().to_ascii_lowercase());
    if let Ok(mut memo) = SUBSCRIPTION_TYPE_MEMO.lock() {
        *memo = Some((Instant::now(), subscription.clone()));
    }
    subscription
}

pub(crate) fn anthropic_oauth_pricing(model: &str) -> RouteCheapnessEstimate {
    let subscription = anthropic_oauth_subscription_type();
    core_pricing::anthropic_oauth_pricing(model, subscription.as_deref())
}

pub(crate) fn openai_effective_auth_mode() -> &'static str {
    if auth_pricing_memos_enabled()
        && let Ok(memo) = OPENAI_AUTH_MODE_MEMO.lock()
        && let Some((cached_at, mode)) = memo.as_ref()
        && cached_at.elapsed() < AUTH_PRICING_MEMO_TTL
    {
        return mode;
    }
    let mode = match auth::codex::load_credentials() {
        Ok(creds) if !creds.refresh_token.is_empty() || creds.id_token.is_some() => "oauth",
        Ok(_) => "api-key",
        Err(_) => {
            if crate::provider_catalog::load_api_key_from_env_or_config(
                "OPENAI_API_KEY",
                "openai.env",
            )
            .is_some()
            {
                "api-key"
            } else {
                "oauth"
            }
        }
    };
    if let Ok(mut memo) = OPENAI_AUTH_MODE_MEMO.lock() {
        *memo = Some((Instant::now(), mode));
    }
    mode
}

pub(crate) fn openai_oauth_pricing(model: &str) -> RouteCheapnessEstimate {
    core_pricing::openai_oauth_pricing(model)
}

pub(crate) fn copilot_pricing(model: &str) -> RouteCheapnessEstimate {
    let zero_premium_mode = matches!(
        jcode_env::var("JCODE_COPILOT_PREMIUM").ok().as_deref(),
        Some("0")
    );
    core_pricing::copilot_pricing(model, zero_premium_mode)
}

pub(crate) fn openrouter_pricing_from_model_pricing(
    pricing: &openrouter::ModelPricing,
    source: RouteCostSource,
    confidence: RouteCostConfidence,
    note: Option<String>,
) -> Option<RouteCheapnessEstimate> {
    core_pricing::openrouter_pricing_from_token_prices(
        pricing.prompt.as_deref(),
        pricing.completion.as_deref(),
        pricing.input_cache_read.as_deref(),
        source,
        confidence,
        note,
    )
}

pub(crate) fn openrouter_route_pricing(
    model: &str,
    provider: &str,
) -> Option<RouteCheapnessEstimate> {
    let (model, pinned_provider) = openrouter::parse_model_spec(model);
    let provider = pinned_provider
        .as_ref()
        .map(|pin| pin.name.as_str())
        .unwrap_or(provider);
    let cache = openrouter::load_endpoints_disk_cache_public(&model);
    if let Some((endpoints, _)) = cache.as_ref() {
        if provider == "auto"
            && let Some(best) = endpoints.first()
        {
            return openrouter_pricing_from_model_pricing(
                &best.pricing,
                RouteCostSource::OpenRouterEndpoint,
                RouteCostConfidence::High,
                Some(format!(
                    "OpenRouter auto route currently prefers {}",
                    best.provider_name
                )),
            );
        }
        if let Some(endpoint) = endpoints.iter().find(|ep| ep.provider_name == provider) {
            return openrouter_pricing_from_model_pricing(
                &endpoint.pricing,
                RouteCostSource::OpenRouterEndpoint,
                RouteCostConfidence::High,
                Some(format!("OpenRouter endpoint pricing for {}", provider)),
            );
        }
    }

    openrouter::load_model_pricing_disk_cache_public(&model).and_then(|pricing| {
        openrouter_pricing_from_model_pricing(
            &pricing,
            RouteCostSource::OpenRouterCatalog,
            RouteCostConfidence::Medium,
            Some("OpenRouter model catalog pricing".to_string()),
        )
    })
}

fn usd_to_micros(usd: f64) -> u64 {
    (usd * 1_000_000.0).round() as u64
}

/// Bare model id with any `provider/` prefix and `@pin` suffix removed.
fn bare_pricing_model_id(model: &str) -> &str {
    let model = model.trim();
    let model = model
        .rsplit_once('@')
        .map_or(model, |(bare, _)| bare.trim());
    model
        .rsplit_once('/')
        .map_or(model, |(_, bare)| bare.trim())
}

/// Whether a `[providers.<name>]` table entry is the profile a pricing
/// source key refers to. Matches the full source key, the
/// `openai-compatible:`-stripped profile id, and the pre-colon segment, all
/// case-insensitively (so `openai-compatible:magpie` finds `magpie`).
fn custom_pricing_provider_matches(provider_name: &str, source_key: &str) -> bool {
    let name = provider_name.trim().to_ascii_lowercase();
    let source = source_key.trim().to_ascii_lowercase();
    if name.is_empty() || source.is_empty() {
        return false;
    }
    if name == source {
        return true;
    }
    let stripped = source
        .strip_prefix("openai-compatible:")
        .unwrap_or(source.as_str());
    if name == stripped {
        return true;
    }
    source.split(':').next().is_some_and(|first| first == name)
}

/// Resolve a user-configured price from one provider's `pricing` table:
/// exact model id first, then bare-model match (either side may carry a
/// prefix), then the `"*"` default key.
fn custom_pricing_for_model(
    pricing: &std::collections::BTreeMap<String, crate::config::CustomModelPricing>,
    model: &str,
) -> Option<crate::config::CustomModelPricing> {
    if pricing.is_empty() {
        return None;
    }
    let model = model.trim();
    for (key, value) in pricing {
        if key.trim().eq_ignore_ascii_case(model) {
            return Some(value.clone());
        }
    }
    let bare = bare_pricing_model_id(model);
    for (key, value) in pricing {
        let key = key.trim();
        if key != "*" && bare_pricing_model_id(key).eq_ignore_ascii_case(bare) {
            return Some(value.clone());
        }
    }
    pricing.get("*").cloned()
}

/// Find the `[providers.<name>]` pricing entry matching `source_key` and
/// `model`, if the user configured one. Pure over the providers table so it
/// can be unit-tested without touching the global config cache.
fn custom_pricing_in_providers(
    providers: &std::collections::BTreeMap<String, crate::config::NamedProviderConfig>,
    source_key: &str,
    model: &str,
) -> Option<crate::config::CustomModelPricing> {
    let (_, named) = providers
        .iter()
        .find(|(name, _)| custom_pricing_provider_matches(name, source_key))?;
    custom_pricing_for_model(&named.pricing, model)
}

fn custom_pricing_for_source(
    source_key: &str,
    model: &str,
) -> Option<crate::config::CustomModelPricing> {
    custom_pricing_in_providers(&crate::config::config().providers, source_key, model)
}

/// Unified metered per-token pricing resolver for any provider/model pair.
///
/// `source_key` is the cross-provider activity key (see
/// [`crate::provider_activity::source_key_for_provider_label`]), e.g.
/// `claude:api-key`, `openai:api-key`, `openrouter`,
/// `openai-compatible:deepseek`, `bedrock`.
///
/// Resolution order:
///   0. User-configured `[providers.<name>]` pricing (explicit user prices
///      win over everything, including local relays on `127.0.0.1`).
///   1. Curated static tables (exact, hand-reviewed) for Anthropic/OpenAI.
///   2. OpenRouter endpoint/catalog disk caches for OpenRouter routes.
///   3. The live models.dev pricing catalog cache (140+ providers).
///
/// Returns `None` when nothing can price the route, so callers can
/// distinguish "unknown" from "free" instead of silently guessing.
pub fn metered_pricing_for_source(source_key: &str, model: &str) -> Option<RouteCheapnessEstimate> {
    metered_pricing_for_source_with_tier(source_key, model, None)
}

/// Like [`metered_pricing_for_source`] but honoring the active service tier
/// (`/fast on` priority tier, OpenAI flex) which changes per-token rates on
/// the dual-auth providers' premium models.
pub fn metered_pricing_for_source_with_tier(
    source_key: &str,
    model: &str,
    service_tier: Option<&str>,
) -> Option<RouteCheapnessEstimate> {
    // 0. Explicit user-configured pricing for this provider profile.
    if let Some(custom) = custom_pricing_for_source(source_key, model) {
        return Some(RouteCheapnessEstimate::metered(
            RouteCostSource::Heuristic,
            RouteCostConfidence::High,
            usd_to_micros(custom.input_per_million),
            usd_to_micros(custom.output_per_million),
            custom.cache_read_per_million.map(usd_to_micros),
            Some("user-configured [providers.*] pricing".to_string()),
        ));
    }

    // 1. Curated static tables.
    let static_estimate = match source_key {
        "claude:api-key" => core_pricing::anthropic_api_pricing_with_tier(model, service_tier),
        "openai:api-key" => core_pricing::openai_api_pricing_with_tier(model, service_tier),
        _ => None,
    };
    if static_estimate.is_some() {
        return static_estimate;
    }

    // 2. OpenRouter's own caches carry per-endpoint pricing, which is more
    // precise than any catalog average for the route actually used.
    if source_key == "openrouter"
        && let Some(estimate) = openrouter_route_pricing(model, "auto")
    {
        return Some(estimate);
    }

    // 3. Live models.dev catalog (disk cache; refreshes in the background).
    let (cost, matched) = crate::model_pricing::lookup_with_provenance(source_key, model)?;
    // A price borrowed from other providers' listings (reseller fallback) is
    // a reasonable estimate, not the route's own published rate.
    let (confidence, note) = match matched {
        crate::model_pricing::PricingMatch::ProviderTable => {
            (RouteCostConfidence::High, "models.dev pricing catalog")
        }
        crate::model_pricing::PricingMatch::CrossProvider => (
            RouteCostConfidence::Medium,
            "models.dev pricing catalog (inferred from other providers)",
        ),
    };
    Some(RouteCheapnessEstimate::metered(
        RouteCostSource::ModelsDevCatalog,
        confidence,
        usd_to_micros(cost.input_usd_per_mtok),
        usd_to_micros(cost.output_usd_per_mtok),
        cost.cache_read_usd_per_mtok.map(usd_to_micros),
        Some(note.to_string()),
    ))
}

/// Estimated USD for one request's reported token usage on a per-token route.
///
/// `source_key` uses the activity-ledger convention (`claude:api-key`,
/// `openai:api-key`, `openrouter`, `openai-compatible:<id>`). Returns `None`
/// when the route cannot be priced, so callers can show "unknown" instead of
/// a misleading `$0`.
///
/// Providers report usage in two conventions. Anthropic splits cache reads and
/// writes out of `input`. OpenAI counts both inside `input`. Others are
/// inferred: cache writes or reads larger than input imply split accounting.
pub fn metered_usage_cost_usd(
    source_key: &str,
    model: &str,
    input: u64,
    output: u64,
    cache_read: u64,
    cache_creation: u64,
) -> Option<f64> {
    let per_tok = |micros: u64| micros as f64 / 1_000_000.0 / 1_000_000.0;
    // Explicit per-provider user pricing wins outright; otherwise resolve
    // through the unified estimator and supplement it with the catalog's
    // explicit cache-write price when one is published.
    let (input_price, output_price, read_price, explicit_write_price) =
        match custom_pricing_for_source(source_key, model) {
            Some(custom) => (
                custom.input_per_million,
                custom.output_per_million,
                custom
                    .cache_read_per_million
                    .unwrap_or(custom.input_per_million),
                custom.cache_write_per_million,
            ),
            None => {
                let estimate = metered_pricing_for_source(source_key, model)?;
                let input_price = per_tok(estimate.input_price_per_mtok_micros?);
                let output_price = per_tok(estimate.output_price_per_mtok_micros?);
                let read_price = estimate
                    .cache_read_price_per_mtok_micros
                    .map(per_tok)
                    .unwrap_or(input_price);
                let explicit_write_price =
                    crate::model_pricing::lookup_with_provenance(source_key, model)
                        .and_then(|(cost, _)| cost.cache_write_usd_per_mtok);
                (input_price, output_price, read_price, explicit_write_price)
            }
        };
    let anthropic = source_key.starts_with("claude");
    let openai = source_key.starts_with("openai:");
    let split = anthropic || (!openai && (cache_creation > 0 || cache_read > input));
    let fresh = if split {
        input
    } else {
        input
            .saturating_sub(cache_read)
            .saturating_sub(cache_creation)
    };
    // An explicit cache-write price (user pricing or the models.dev
    // catalog) is used directly; the provider-family multiplier is only a
    // fallback estimate when no explicit price exists.
    let write_price = match explicit_write_price {
        Some(price) => price,
        None => {
            let write_multiplier = if anthropic {
                if super::anthropic::is_cache_ttl_1h() {
                    2.0
                } else {
                    1.25
                }
            } else if openai {
                1.25
            } else {
                1.0
            };
            input_price * write_multiplier
        }
    };
    let cost = fresh as f64 * input_price
        + output as f64 * output_price
        + cache_read as f64 * read_price
        + cache_creation as f64 * write_price;
    cost.is_finite().then_some(cost)
}

pub(crate) fn cheapness_for_route(
    model: &str,
    provider: &str,
    api_method: &str,
) -> Option<RouteCheapnessEstimate> {
    use jcode_provider_core::{AuthMode, AuthRoute, DualAuthProvider};

    // Dual-auth (Anthropic/OpenAI OAuth-vs-API) methods are recognized through
    // the single shared parser so pricing never disagrees with the routing
    // layer about whether a route is subscription (OAuth) or metered (API key).
    if let Some(route) = AuthRoute::parse(api_method) {
        return match (route.provider, route.mode) {
            (DualAuthProvider::Anthropic, AuthMode::Oauth) => Some(anthropic_oauth_pricing(model)),
            (DualAuthProvider::Anthropic, AuthMode::ApiKey) => {
                // Bare `api-key` only means Anthropic when the route's provider
                // label says so; otherwise fall through to the non-dual arms.
                if provider == "Anthropic" {
                    metered_pricing_for_source("claude:api-key", model)
                } else {
                    None
                }
            }
            (DualAuthProvider::OpenAI, AuthMode::ApiKey) => Some(
                metered_pricing_for_source("openai:api-key", model)
                    .unwrap_or_else(|| openai_oauth_pricing(model)),
            ),
            (DualAuthProvider::OpenAI, AuthMode::Oauth) => {
                // An "OAuth" route still bills per token when only an API key is
                // actually configured, so honor the live effective auth mode.
                if openai_effective_auth_mode() == "api-key" {
                    Some(
                        metered_pricing_for_source("openai:api-key", model)
                            .unwrap_or_else(|| openai_oauth_pricing(model)),
                    )
                } else {
                    Some(openai_oauth_pricing(model))
                }
            }
        };
    }

    if let Some(profile_id) = api_method.strip_prefix("openai-compatible:") {
        return metered_pricing_for_source(&format!("openai-compatible:{}", profile_id), model);
    }

    match api_method {
        "copilot" => Some(copilot_pricing(model)),
        "openrouter" => {
            let model_id = if model.contains('/') {
                model.to_string()
            } else if provider_for_model(model) == Some("claude") {
                format!("anthropic/{}", model)
            } else if ALL_OPENAI_MODELS.contains(&model) {
                format!("openai/{}", model)
            } else {
                model.to_string()
            };
            openrouter_route_pricing(&model_id, provider)
                .or_else(|| metered_pricing_for_source("openrouter", &model_id))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env;
    use jcode_provider_core::{RouteBillingKind, RouteCostConfidence, RouteCostSource};

    #[test]
    fn metered_usage_cost_prices_split_and_subset_accounting() {
        // Sonnet 4.5 API: $3 input, $15 output, $0.30 cache read per MTok.
        let anthropic = metered_usage_cost_usd(
            "claude:api-key",
            "claude-sonnet-4-5",
            1_000_000,
            100_000,
            1_000_000,
            0,
        )
        .unwrap();
        assert!((anthropic - (3.0 + 1.5 + 0.3)).abs() < 1e-9, "{anthropic}");
        // Unpriced routes are unknown, never $0.
        assert!(metered_usage_cost_usd("cursor", "whatever", 1, 1, 0, 0).is_none());
    }

    fn with_clean_provider_test_env<T>(f: impl FnOnce() -> T) -> T {
        let _guard = crate::storage::lock_test_env();
        let temp = tempfile::tempdir().expect("tempdir");
        let prev_home = jcode_env::var_os("JCODE_HOME");
        let prev_openai_api_key = jcode_env::var_os("OPENAI_API_KEY");
        let prev_copilot_premium = jcode_env::var_os("JCODE_COPILOT_PREMIUM");
        crate::auth::claude::set_active_account_override(None);
        crate::auth::codex::set_active_account_override(None);
        env::set_var("JCODE_HOME", temp.path());
        env::remove_var("OPENAI_API_KEY");
        env::remove_var("JCODE_COPILOT_PREMIUM");

        let result = f();

        crate::auth::claude::set_active_account_override(None);
        crate::auth::codex::set_active_account_override(None);
        if let Some(prev_home) = prev_home {
            env::set_var("JCODE_HOME", prev_home);
        } else {
            env::remove_var("JCODE_HOME");
        }
        if let Some(prev_openai_api_key) = prev_openai_api_key {
            env::set_var("OPENAI_API_KEY", prev_openai_api_key);
        } else {
            env::remove_var("OPENAI_API_KEY");
        }
        if let Some(prev_copilot_premium) = prev_copilot_premium {
            env::set_var("JCODE_COPILOT_PREMIUM", prev_copilot_premium);
        } else {
            env::remove_var("JCODE_COPILOT_PREMIUM");
        }
        result
    }

    #[test]
    fn anthropic_api_pricing_long_context_uses_standard_rates() {
        // Anthropic bills the 1M context window at standard per-token rates.
        let estimate = anthropic_api_pricing("claude-opus-4-6[1m]").expect("priced model");
        assert_eq!(estimate.billing_kind, RouteBillingKind::Metered);
        assert_eq!(estimate.source, RouteCostSource::PublicApiPricing);
        assert_eq!(estimate.confidence, RouteCostConfidence::Exact);
        assert_eq!(estimate.input_price_per_mtok_micros, Some(5_000_000));
        assert_eq!(estimate.output_price_per_mtok_micros, Some(25_000_000));
        assert_eq!(estimate.cache_read_price_per_mtok_micros, Some(500_000));
    }

    #[test]
    fn openrouter_pricing_from_model_pricing_parses_token_prices() {
        let pricing = openrouter::ModelPricing {
            prompt: Some("0.0000025".to_string()),
            completion: Some("0.000015".to_string()),
            input_cache_read: Some("0.00000025".to_string()),
            input_cache_write: None,
        };
        let estimate = openrouter_pricing_from_model_pricing(
            &pricing,
            RouteCostSource::OpenRouterCatalog,
            RouteCostConfidence::Medium,
            Some("test".to_string()),
        )
        .expect("parsed pricing");

        assert_eq!(estimate.input_price_per_mtok_micros, Some(2_500_000));
        assert_eq!(estimate.output_price_per_mtok_micros, Some(15_000_000));
        assert_eq!(estimate.cache_read_price_per_mtok_micros, Some(250_000));
    }

    #[test]
    fn openrouter_pinned_endpoint_pricing_strips_pin_and_uses_endpoint_price() {
        // Regression for #1095: `model@Provider` pins used to miss both the
        // endpoint cache and the catalog and fall back to generic defaults.
        let _guard = crate::storage::lock_test_env();
        let prev_ns = jcode_env::var_os("JCODE_OPENROUTER_CACHE_NAMESPACE");
        let namespace = format!("pricing-test-{}", std::process::id());
        env::set_var("JCODE_OPENROUTER_CACHE_NAMESPACE", &namespace);

        let model = "deepseek/deepseek-v4-pro-0813";
        let endpoints: Vec<openrouter::EndpointInfo> = serde_json::from_value(serde_json::json!([
            {
                "provider_name": "DeepInfra",
                "pricing": { "prompt": "0.0000003", "completion": "0.0000012" }
            },
            {
                "provider_name": "Sail Research",
                "pricing": { "prompt": "0.0000005", "completion": "0.0000015" }
            }
        ]))
        .expect("endpoints");
        openrouter::save_endpoints_disk_cache(model, &endpoints);

        let pinned = openrouter_route_pricing(&format!("{model}@Sail Research"), "auto")
            .expect("pinned endpoint priced");
        assert_eq!(pinned.source, RouteCostSource::OpenRouterEndpoint);
        assert_eq!(pinned.input_price_per_mtok_micros, Some(500_000));
        assert_eq!(pinned.output_price_per_mtok_micros, Some(1_500_000));

        let bare = openrouter_route_pricing(model, "auto").expect("auto route priced");
        assert_eq!(bare.input_price_per_mtok_micros, Some(300_000));

        let _ = std::fs::remove_file(
            jcode_env::home_dir()
                .unwrap_or_else(|| std::path::PathBuf::from("."))
                .join(".jcode")
                .join("cache")
                .join(format!(
                    "{namespace}_endpoints_deepseek__deepseek-v4-pro-0813.json"
                )),
        );
        match prev_ns {
            Some(prev) => env::set_var("JCODE_OPENROUTER_CACHE_NAMESPACE", prev),
            None => env::remove_var("JCODE_OPENROUTER_CACHE_NAMESPACE"),
        }
    }

    #[test]
    fn cheapness_for_openai_route_falls_back_to_subscription_for_unpriced_api_key_models() {
        with_clean_provider_test_env(|| {
            env::set_var("OPENAI_API_KEY", "test-key");
            let estimate = cheapness_for_route("gpt-4.1-mini", "OpenAI", "openai-oauth")
                .expect("cheapness estimate");
            assert_eq!(estimate.billing_kind, RouteBillingKind::Subscription);
            assert_eq!(estimate.source, RouteCostSource::PublicPlanPricing);
        });
    }

    #[test]
    fn cheapness_for_openai_route_prefers_metered_api_prices_when_available() {
        with_clean_provider_test_env(|| {
            env::set_var("OPENAI_API_KEY", "test-key");
            let estimate = cheapness_for_route("gpt-5.4", "OpenAI", "openai-oauth")
                .expect("cheapness estimate");
            assert_eq!(estimate.billing_kind, RouteBillingKind::Metered);
            assert_eq!(estimate.source, RouteCostSource::PublicApiPricing);
        });
    }

    #[test]
    fn copilot_zero_mode_marks_estimate_high_confidence_and_zero_reference_cost() {
        with_clean_provider_test_env(|| {
            env::set_var("JCODE_COPILOT_PREMIUM", "0");
            let estimate = copilot_pricing("claude-opus-4-6");
            assert_eq!(estimate.billing_kind, RouteBillingKind::IncludedQuota);
            assert_eq!(estimate.confidence, RouteCostConfidence::High);
            assert_eq!(estimate.estimated_reference_cost_micros, Some(0));
        });
    }

    #[test]
    fn unified_resolver_prefers_static_tables_then_models_dev_catalog() {
        with_clean_provider_test_env(|| {
            crate::model_pricing::clear_memory_cache_for_tests();
            crate::model_pricing::save_test_cache(&[
                (
                    "anthropic",
                    "claude-sonnet-4-6",
                    crate::model_pricing::ModelCost {
                        // Deliberately wrong so the test proves the curated
                        // static table wins over the catalog.
                        input_usd_per_mtok: 99.0,
                        output_usd_per_mtok: 99.0,
                        cache_read_usd_per_mtok: None,
                        cache_write_usd_per_mtok: None,
                    },
                ),
                (
                    "deepseek",
                    "deepseek-v4-flash",
                    crate::model_pricing::ModelCost {
                        input_usd_per_mtok: 0.14,
                        output_usd_per_mtok: 0.28,
                        cache_read_usd_per_mtok: Some(0.0028),
                        cache_write_usd_per_mtok: None,
                    },
                ),
            ]);

            // Static table wins for curated Anthropic models.
            let sonnet = metered_pricing_for_source("claude:api-key", "claude-sonnet-4-6")
                .expect("priced model");
            assert_eq!(sonnet.source, RouteCostSource::PublicApiPricing);
            assert_eq!(sonnet.input_price_per_mtok_micros, Some(3_000_000));

            // Compatible profiles resolve through the models.dev catalog.
            let flash =
                metered_pricing_for_source("openai-compatible:deepseek", "deepseek-v4-flash")
                    .expect("priced model");
            assert_eq!(flash.source, RouteCostSource::ModelsDevCatalog);
            assert_eq!(flash.input_price_per_mtok_micros, Some(140_000));
            assert_eq!(flash.output_price_per_mtok_micros, Some(280_000));
            assert_eq!(flash.cache_read_price_per_mtok_micros, Some(2_800));

            // Unknown models return None instead of a fabricated price.
            assert!(
                metered_pricing_for_source("openai-compatible:deepseek", "unknown-model").is_none()
            );

            crate::model_pricing::clear_memory_cache_for_tests();
        });
    }

    #[test]
    fn custom_pricing_lookup_matches_exact_bare_and_wildcard() {
        use crate::config::{CustomModelPricing, NamedProviderConfig};
        use std::collections::BTreeMap;
        let pricing = |input: f64, output: f64| CustomModelPricing {
            input_per_million: input,
            output_per_million: output,
            cache_read_per_million: Some(input / 10.0),
            cache_write_per_million: Some(input + 0.5),
        };
        let mut providers: BTreeMap<String, NamedProviderConfig> = BTreeMap::new();
        let mut named = NamedProviderConfig::default();
        named
            .pricing
            .insert("qwen3-max".to_string(), pricing(2.0, 8.0));
        named
            .pricing
            .insert("deepseek/deepseek-v4".to_string(), pricing(0.2, 0.4));
        named.pricing.insert("*".to_string(), pricing(3.0, 9.0));
        providers.insert("magpie".to_string(), named);

        // Exact model under the compat source key.
        let hit = custom_pricing_in_providers(&providers, "openai-compatible:magpie", "qwen3-max")
            .expect("exact hit");
        assert_eq!(hit.input_per_million, 2.0);
        assert_eq!(hit.cache_write_per_million, Some(2.5));
        // Bare model id matches a prefixed pricing key, and vice versa.
        let hit =
            custom_pricing_in_providers(&providers, "magpie", "deepseek-v4").expect("bare hit");
        assert_eq!(hit.input_per_million, 0.2);
        let hit = custom_pricing_in_providers(&providers, "magpie", "vendor/qwen3-max")
            .expect("prefixed model hit");
        assert_eq!(hit.output_per_million, 8.0);
        // Unlisted model falls back to the "*" default key.
        let hit =
            custom_pricing_in_providers(&providers, "openai-compatible:magpie", "other-model")
                .expect("wildcard hit");
        assert_eq!(hit.input_per_million, 3.0);
        // A different provider has no configured pricing.
        assert!(
            custom_pricing_in_providers(&providers, "openai-compatible:other", "qwen3-max")
                .is_none()
        );
    }

    #[test]
    fn custom_local_relay_pricing_wins_and_uses_explicit_cache_write() {
        with_clean_provider_test_env(|| {
            let config_dir = crate::storage::jcode_dir().expect("jcode dir");
            std::fs::create_dir_all(&config_dir).expect("create config dir");
            std::fs::write(
                config_dir.join("config.toml"),
                r#"
[providers.magpie]
base_url = "http://127.0.0.1:9999/v1"
api_key = "test-key"

[providers.magpie.pricing."qwen3-max"]
input_per_million = 2.0
output_per_million = 8.0
cache_read_per_million = 0.5
cache_write_per_million = 2.5

[providers.magpie.pricing."*"]
input_per_million = 3.0
output_per_million = 9.0
"#,
            )
            .expect("write config");

            // Even though magpie runs on loopback, the explicit pricing
            // table prices the route (estimator path)...
            let estimate = metered_pricing_for_source("openai-compatible:magpie", "qwen3-max")
                .expect("priced");
            assert_eq!(estimate.input_price_per_mtok_micros, Some(2_000_000));
            assert_eq!(estimate.output_price_per_mtok_micros, Some(8_000_000));
            assert_eq!(estimate.cache_read_price_per_mtok_micros, Some(500_000));

            // ...and the metered cost uses the explicit cache-write price
            // (2.5/MTok) instead of input x 1.0 (2.0/MTok).
            // split accounting: fresh 1M*2 + out 0.1M*8 + read 0.5M*0.5 + write 0.5M*2.5
            let cost = metered_usage_cost_usd(
                "openai-compatible:magpie",
                "qwen3-max",
                1_000_000,
                100_000,
                500_000,
                500_000,
            )
            .expect("cost");
            assert!((cost - (2.0 + 0.8 + 0.25 + 1.25)).abs() < 1e-9, "{cost}");

            // The "*" default prices unlisted models on the same relay.
            let wildcard = metered_usage_cost_usd(
                "openai-compatible:magpie",
                "unlisted-model",
                1_000_000,
                0,
                0,
                0,
            )
            .expect("wildcard cost");
            assert!((wildcard - 3.0).abs() < 1e-9, "{wildcard}");
        });
    }

    #[test]
    fn metered_usage_uses_explicit_models_dev_cache_write_price() {
        with_clean_provider_test_env(|| {
            crate::model_pricing::clear_memory_cache_for_tests();
            crate::model_pricing::save_test_cache(&[(
                "deepseek",
                "deepseek-v4-flash",
                crate::model_pricing::ModelCost {
                    input_usd_per_mtok: 0.14,
                    output_usd_per_mtok: 0.28,
                    cache_read_usd_per_mtok: None,
                    cache_write_usd_per_mtok: Some(0.5),
                },
            )]);
            // 1M cache-write tokens at the explicit $0.50/MTok catalog price,
            // not the old input x 1.0 fallback ($0.14/MTok).
            let cost = metered_usage_cost_usd(
                "openai-compatible:deepseek",
                "deepseek-v4-flash",
                0,
                0,
                0,
                1_000_000,
            )
            .expect("priced");
            assert!((cost - 0.5).abs() < 1e-9, "{cost}");
            crate::model_pricing::clear_memory_cache_for_tests();
        });
    }
}
