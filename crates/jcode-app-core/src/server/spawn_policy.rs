use super::*;

pub(in crate::server) fn resolve_swarm_spawn_effort(
    requested_effort: Option<&str>,
    configured_swarm_effort: Option<&str>,
) -> Option<String> {
    let clean = |effort: Option<&str>| {
        effort
            .map(str::trim)
            // Blank values and the placeholder `auto` carry no effort
            // preference (mirroring how `auto` spawn mode defers to config
            // below). Falling through lets the config pin, then the `low`
            // default, decide instead of handing an unrecognized effort
            // string to the provider layer.
            .filter(|effort| !effort.is_empty() && !effort.eq_ignore_ascii_case("auto"))
            .map(str::to_string)
    };
    clean(requested_effort)
        .or_else(|| clean(configured_swarm_effort))
        .or_else(|| Some(DEFAULT_SWARM_WORKER_EFFORT.to_string()))
}

/// Reasoning effort for spawned swarm workers when neither the request nor
/// `agents.swarm_effort` sets one.
pub(in crate::server) const DEFAULT_SWARM_WORKER_EFFORT: &str = "low";

/// Default cap on concurrent swarm workers when `JCODE_SWARM_MAX_WORKERS`
/// is unset or unparsable. Kept deliberately modest: every worker is a
/// live model session, so the ceiling is also a cost ceiling.
pub(in crate::server) const DEFAULT_SWARM_MAX_WORKERS: usize = 8;

/// Hard bounds for [`resolve_swarm_max_workers`]. A value of zero must
/// never silently disable spawning, and an unbounded value must never
/// turn a stray env var into an accidental fleet.
pub(in crate::server) const MIN_SWARM_MAX_WORKERS: usize = 1;
pub(in crate::server) const MAX_SWARM_MAX_WORKERS: usize = 32;

/// Resolve the swarm worker concurrency cap from the
/// `JCODE_SWARM_MAX_WORKERS` override (passed in by the caller so this
/// stays a pure, testable function).
///
/// Unset, blank, or unparsable values fall back to
/// [`DEFAULT_SWARM_MAX_WORKERS`]; parsed values are clamped to
/// `MIN_SWARM_MAX_WORKERS..=MAX_SWARM_MAX_WORKERS`.
#[allow(dead_code)]
pub(in crate::server) fn resolve_swarm_max_workers(env_override: Option<&str>) -> usize {
    env_override
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .and_then(|value| value.parse::<usize>().ok())
        .map(|value| value.clamp(MIN_SWARM_MAX_WORKERS, MAX_SWARM_MAX_WORKERS))
        .unwrap_or(DEFAULT_SWARM_MAX_WORKERS)
}

/// Spawn mode for one swarm spawn. An explicit per-call mode wins, except
/// `auto`: a model passing `auto` expresses no preference, so the user's
/// configured `agents.swarm_spawn_mode` (inline by default) decides. Without
/// this, `auto` tried a visible window first and, from terminals jcode cannot
/// target (VS Code, Cursor), opened a separate terminal app instead of the
/// inline gallery the user configured. Configuring `auto` still works.
pub(in crate::server) fn resolve_swarm_spawn_mode(
    requested: Option<SwarmSpawnMode>,
    configured: SwarmSpawnMode,
) -> SwarmSpawnMode {
    match requested {
        Some(SwarmSpawnMode::Auto) | None => configured,
        Some(mode) => mode,
    }
}

pub(in crate::server) fn is_inherit_sentinel(model: &str) -> bool {
    let trimmed = model.trim();
    trimmed.eq_ignore_ascii_case("inherit") || trimmed.eq_ignore_ascii_case("coordinator")
}

/// Selection that inherits the coordinator's model, provider key, and route.
pub(super) fn inherit_coordinator_selection(
    coordinator: &CoordinatorSpawnIdentity,
) -> SwarmSpawnSelection {
    SwarmSpawnSelection {
        model: coordinator.model.clone(),
        provider_key: coordinator
            .provider_key
            .clone()
            .or_else(|| provider_key_for_spawn_model(coordinator.model.as_deref(), None)),
        route_api_method: coordinator.route_api_method.clone(),
        allow_account_failover: coordinator.allow_account_failover,
    }
}

#[cfg(test)]
mod spawn_policy_tests {
    use super::{
        DEFAULT_SWARM_MAX_WORKERS, MAX_SWARM_MAX_WORKERS, MIN_SWARM_MAX_WORKERS,
        resolve_swarm_max_workers, resolve_swarm_spawn_effort,
    };

    #[test]
    fn swarm_spawn_effort_auto_and_blank_fall_back_to_config_then_low() {
        // `auto` carries no effort preference: it defers to the config pin,
        // exactly like a blank spawn argument.
        assert_eq!(
            resolve_swarm_spawn_effort(Some("auto"), Some("medium")),
            Some("medium".to_string())
        );
        assert_eq!(
            resolve_swarm_spawn_effort(Some(" AUTO "), Some("high")),
            Some("high".to_string())
        );
        // With no usable pin either, workers run at the low default.
        assert_eq!(
            resolve_swarm_spawn_effort(Some("auto"), None),
            Some("low".to_string())
        );
        assert_eq!(
            resolve_swarm_spawn_effort(Some("Auto"), Some("auto")),
            Some("low".to_string())
        );
        assert_eq!(
            resolve_swarm_spawn_effort(Some("  "), Some("")),
            Some("low".to_string())
        );
        // Concrete efforts are still passed through untouched.
        assert_eq!(
            resolve_swarm_spawn_effort(Some("high"), Some("medium")),
            Some("high".to_string())
        );
    }

    #[test]
    fn swarm_max_workers_defaults_and_clamps() {
        assert_eq!(resolve_swarm_max_workers(None), DEFAULT_SWARM_MAX_WORKERS);
        assert_eq!(
            resolve_swarm_max_workers(Some("")),
            DEFAULT_SWARM_MAX_WORKERS
        );
        assert_eq!(
            resolve_swarm_max_workers(Some("   ")),
            DEFAULT_SWARM_MAX_WORKERS
        );
        assert_eq!(
            resolve_swarm_max_workers(Some("not-a-number")),
            DEFAULT_SWARM_MAX_WORKERS
        );
        assert_eq!(
            resolve_swarm_max_workers(Some("-3")),
            DEFAULT_SWARM_MAX_WORKERS
        );
        assert_eq!(resolve_swarm_max_workers(Some("4")), 4);
        assert_eq!(resolve_swarm_max_workers(Some(" 12 ")), 12);
        assert_eq!(resolve_swarm_max_workers(Some("0")), MIN_SWARM_MAX_WORKERS);
        assert_eq!(
            resolve_swarm_max_workers(Some("9999")),
            MAX_SWARM_MAX_WORKERS
        );
        assert_eq!(DEFAULT_SWARM_MAX_WORKERS, 8);
        assert_eq!(MIN_SWARM_MAX_WORKERS, 1);
        assert_eq!(MAX_SWARM_MAX_WORKERS, 32);
    }
}
