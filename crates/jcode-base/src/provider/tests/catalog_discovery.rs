//! Catalog refresh fanout and read-only discovery regression tests.
use super::*;

#[test]
fn catalog_refresh_reaches_every_runtime_slot_and_compatible_profile() {
    #[derive(Clone, Default)]
    struct CatalogProbe {
        prefetches: Arc<std::sync::atomic::AtomicUsize>,
        forced: Arc<std::sync::atomic::AtomicUsize>,
        fail: Arc<std::sync::atomic::AtomicBool>,
    }
    #[async_trait::async_trait]
    impl Provider for CatalogProbe {
        async fn complete(
            &self,
            _: &[Message],
            _: &[ToolDefinition],
            _: &str,
            _: Option<&str>,
        ) -> Result<EventStream> {
            unreachable!("catalog refresh must not complete a prompt")
        }
        fn name(&self) -> &str {
            "catalog-probe"
        }
        fn model(&self) -> String {
            "static-fallback".into()
        }
        fn fork(&self) -> Arc<dyn Provider> {
            Arc::new(self.clone())
        }
        fn available_models_display(&self) -> Vec<String> {
            vec![self.model()]
        }
        async fn prefetch_models(&self) -> Result<()> {
            self.prefetches
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(())
        }
        async fn refresh_model_catalog(&self) -> Result<ModelCatalogRefreshSummary> {
            self.forced
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if self.fail.load(std::sync::atomic::Ordering::SeqCst) {
                anyhow::bail!("probe catalog unavailable");
            }
            Ok(ModelCatalogRefreshSummary::default())
        }
    }

    with_clean_provider_test_env(|| {
        let runtime = enter_test_runtime();
        let _enter = runtime.enter();
        let provider = test_multi_provider_with_openai();
        let slots = [
            ("anthropic", &provider.anthropic),
            ("openai", &provider.openai),
            ("openrouter", &provider.openrouter),
            ("copilot", &provider.copilot_api),
            ("antigravity", &provider.antigravity),
            ("gemini", &provider.gemini),
            ("cursor", &provider.cursor),
        ];
        let mut probes = Vec::new();
        for (name, slot) in slots {
            let probe = Arc::new(CatalogProbe::default());
            *slot.write().unwrap() = Some(probe.clone());
            probes.push((name, probe));
        }
        for id in [GROK_BUILD_PROFILE_ID, "custom-endpoint"] {
            let probe = Arc::new(CatalogProbe::default());
            ProviderRegistry::new(&provider).install_compatible_profile(id, probe.clone());
            probes.push((id, probe));
        }
        runtime.block_on(provider.prefetch_models()).unwrap();
        runtime.block_on(provider.refresh_model_catalog()).unwrap();
        for (name, probe) in &probes {
            assert_eq!(
                probe.prefetches.load(std::sync::atomic::Ordering::SeqCst),
                1,
                "startup must prefetch {name} exactly once"
            );
            assert_eq!(
                probe.forced.load(std::sync::atomic::Ordering::SeqCst),
                1,
                "manual refresh must honor {name}'s force-refresh override"
            );
        }
        // A compatible endpoint is not the real OpenRouter runtime. An
        // optional OpenRouter failure must not fail the active profile refresh.
        *provider.active.write().unwrap() = ActiveProvider::OpenRouter;
        ProviderRegistry::new(&provider).set_active_compatible_profile(GROK_BUILD_PROFILE_ID);
        let real_openrouter = &probes
            .iter()
            .find(|(name, _)| *name == "openrouter")
            .unwrap()
            .1;
        real_openrouter
            .fail
            .store(true, std::sync::atomic::Ordering::SeqCst);
        runtime.block_on(provider.refresh_model_catalog()).unwrap();
        let active = &probes
            .iter()
            .find(|(name, _)| *name == GROK_BUILD_PROFILE_ID)
            .unwrap()
            .1;
        active.fail.store(true, std::sync::atomic::Ordering::SeqCst);
        let generation_before = catalog_generation();
        let error = runtime
            .block_on(provider.refresh_model_catalog())
            .unwrap_err();
        assert!(error.to_string().contains(GROK_BUILD_PROFILE_ID));
        assert!(
            catalog_generation() > generation_before,
            "partial success must invalidate route memos even when the active catalog fails"
        );
    });
}

/// Rendering the route catalog must never schedule network work.
///
/// Regression guard for the "spawning a session refetches every provider
/// catalog" bug: route building used to schedule a background `/models` fetch
/// for each stale or missing profile cache, so every session attach and picker
/// open fanned out dozens of HTTP requests. Refresh cadence now belongs solely
/// to the background catalog scheduler.
#[test]
fn building_direct_profile_routes_does_not_schedule_catalog_refreshes() {
    with_clean_provider_test_env(|| {
        let runtime = enter_test_runtime();
        runtime.block_on(async {
            crate::provider_catalog::save_env_value_to_env_file(
                "OPENROUTER_API_KEY",
                "openrouter.env",
                Some("sk-test-openrouter"),
            )
            .expect("save openrouter key");

            // Deliberately leave every profile cache missing/stale: under the
            // old behavior this was the worst case that scheduled a refresh
            // for each configured profile.
            jcode_provider_openrouter_runtime::reset_profile_catalog_refresh_tracker_for_tests();

            for profile in crate::provider_catalog::openai_compatible_profiles()
                .iter()
                .copied()
            {
                let _ = super::direct_openai_compatible_profile_routes(profile);
            }

            // If route building had scheduled refreshes, the profile tracker
            // would have recorded attempts, and this direct call for the
            // standard OpenRouter namespace would be throttled/in-flight.
            assert!(
                openrouter::maybe_schedule_standard_openrouter_catalog_refresh(
                    "unit test post-render scheduling"
                ),
                "route building must leave the refresh tracker untouched"
            );
        });
    });
}

/// The scheduler's staleness predicate must treat a missing or mismatched
/// cache as needing a refresh, so the sweeper actually populates cold caches.
#[test]
fn profile_catalog_cache_needs_refresh_for_missing_cache() {
    with_clean_provider_test_env(|| {
        let profile = crate::provider_catalog::openai_compatible_profiles()
            .first()
            .copied()
            .expect("at least one OpenAI-compatible profile is defined");
        assert!(
            crate::provider::catalog_scheduler::profile_catalog_cache_needs_refresh(profile),
            "a missing catalog cache must be reported as needing a refresh"
        );
    });
}

/// Multi-request fake `/models` endpoint for hot-sync tests: serves the
/// same catalog to every connection until the test process exits.
fn spawn_multi_models_server(body: &'static str) -> String {
    use std::io::{Read, Write};
    use std::net::TcpListener;

    let listener = TcpListener::bind("127.0.0.1:0").expect("bind fake provider server");
    let addr = listener.local_addr().expect("fake provider addr");
    std::thread::spawn(move || {
        loop {
            let Ok((mut stream, _)) = listener.accept() else {
                return;
            };
            let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(2)));
            let mut buf = vec![0u8; 8192];
            let _ = stream.read(&mut buf);
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = stream.write_all(response.as_bytes());
        }
    });
    format!("http://{addr}/v1")
}

fn write_provider_config(contents: &str) {
    let home = jcode_env::var_os("JCODE_HOME").expect("test JCODE_HOME should be set");
    let path = std::path::PathBuf::from(home).join("config.toml");
    std::fs::write(&path, contents).expect("write test config");
    // Deliberately do not invalidate the config cache: forced catalog
    // refresh must pick the edit up on its own.
}

fn magpie_routes(provider: &MultiProvider) -> Vec<ModelRoute> {
    provider
        .model_routes()
        .into_iter()
        .filter(|route| route.api_method == "openai-compatible:magpie")
        .collect()
}

/// A `[providers.<name>]` profile added mid-session must appear in the
/// picker (static models + `default_model` + discovered `/models`) after a
/// forced refresh, edits must resync, and deleting the profile must remove
/// both its routes and its hot-synced runtime.
#[test]
fn forced_refresh_hot_syncs_named_providers_from_config() {
    with_clean_provider_test_env(|| {
        let runtime = enter_test_runtime();
        let _enter = runtime.enter();
        let provider = test_multi_provider_with_openai();
        let base_url = spawn_multi_models_server(
            r#"{
                "object": "list",
                "data": [
                    {"id": "live-magpie-model", "object": "model", "context_length": 131072},
                    {"id": "magpie-static", "object": "model", "context_length": 131072}
                ]
            }"#,
        );
        let config_with_models = |model_ids: &[&str]| {
            let mut src = format!(
                r#"
[providers.magpie]
type = "openai-compatible"
base_url = "{base_url}"
auth = "Bearer"
api_key = "sk-magpie-test"
model_catalog = true
default_model = "magpie-default"
"#
            );
            for id in model_ids {
                src.push_str(&format!("\n[[providers.magpie.models]]\nid = \"{id}\"\n"));
            }
            src
        };

        // Add the profile mid-session and refresh.
        write_provider_config(&config_with_models(&["magpie-static", "magpie-custom"]));
        runtime
            .block_on(provider.refresh_model_catalog())
            .expect("forced refresh after adding [providers.magpie]");

        let routes = magpie_routes(&provider);
        let route_models: Vec<&str> = routes.iter().map(|route| route.model.as_str()).collect();
        for expected in [
            "magpie-static",
            "magpie-custom",
            "magpie-default",
            "live-magpie-model",
        ] {
            assert!(
                route_models.contains(&expected),
                "picker routes must contain {expected} after hot-sync refresh: {route_models:?}"
            );
        }
        assert_eq!(
            route_models
                .iter()
                .filter(|model| **model == "magpie-static")
                .count(),
            1,
            "static and live catalog entries must be deduplicated: {route_models:?}"
        );
        assert!(
            ProviderRegistry::new(&provider)
                .compatible_profile("magpie")
                .is_some(),
            "forced refresh must install a runtime for the new named profile"
        );

        // Switching to the new profile exposes the merged catalog.
        provider
            .set_model("magpie:live-magpie-model")
            .expect("switch to hot-synced named profile");
        let switching = provider.available_models_for_switching();
        for expected in ["magpie-static", "magpie-custom", "live-magpie-model"] {
            assert!(
                switching.iter().any(|model| model == expected),
                "available_models_for_switching must contain {expected}: {switching:?}"
            );
        }

        // Edit the profile: drop one static model, add another.
        write_provider_config(&config_with_models(&["magpie-static", "magpie-next"]));
        runtime
            .block_on(provider.refresh_model_catalog())
            .expect("forced refresh after editing [providers.magpie]");
        let switching = provider.available_models_for_switching();
        assert!(
            switching.iter().any(|model| model == "magpie-next"),
            "edited static model must appear after refresh: {switching:?}"
        );
        assert!(
            !switching.iter().any(|model| model == "magpie-custom"),
            "removed static model must disappear after refresh: {switching:?}"
        );
        assert!(
            switching.iter().any(|model| model == "live-magpie-model"),
            "live catalog model must survive the edit refresh: {switching:?}"
        );

        // Delete the profile entirely.
        write_provider_config("");
        runtime
            .block_on(provider.refresh_model_catalog())
            .expect("forced refresh after deleting [providers.magpie]");
        assert!(
            magpie_routes(&provider).is_empty(),
            "deleted profile must not contribute picker routes"
        );
        assert!(
            ProviderRegistry::new(&provider)
                .compatible_profile("magpie")
                .is_none(),
            "deleted profile runtime must be removed by hot-sync"
        );
    });
}

/// When the endpoint's `/models` fetch fails, statically configured models
/// must still be offered after a forced refresh.
#[test]
fn forced_refresh_keeps_static_models_when_live_catalog_unreachable() {
    with_clean_provider_test_env(|| {
        let runtime = enter_test_runtime();
        let _enter = runtime.enter();
        let provider = test_multi_provider_with_openai();
        write_provider_config(
            r#"
[providers.magpie]
type = "openai-compatible"
base_url = "http://127.0.0.1:1/v1"
auth = "Bearer"
api_key = "sk-magpie-test"
model_catalog = true
default_model = "magpie-default"

[[providers.magpie.models]]
id = "magpie-static"
"#,
        );
        runtime
            .block_on(provider.refresh_model_catalog())
            .expect("non-active profile fetch failure must not fail the refresh");
        let route_models: Vec<String> = magpie_routes(&provider)
            .into_iter()
            .map(|route| route.model)
            .collect();
        assert!(
            route_models.iter().any(|model| model == "magpie-static"),
            "static model must survive a failed /models fetch: {route_models:?}"
        );
        assert!(
            route_models.iter().any(|model| model == "magpie-default"),
            "default_model must survive a failed /models fetch: {route_models:?}"
        );
    });
}

/// When `default_provider = "magpie"` boots the named profile directly into
/// `self.openrouter` (with `model_catalog = false` and static `models`),
/// editing `[[providers.magpie.models]]` mid-session and running a forced
/// refresh must hot-sync `self.openrouter` so newly added models appear right
/// away without a daemon restart, and deleting the profile clears the slot.
#[test]
fn forced_refresh_hot_syncs_named_provider_in_openrouter_startup_slot() {
    with_clean_provider_test_env(|| {
        let runtime = enter_test_runtime();
        let _enter = runtime.enter();

        write_provider_config(
            r#"
[provider]
default_provider = "magpie"
default_model = "magpie-default"

[providers.magpie]
type = "openai-compatible"
base_url = "http://127.0.0.1:3425/v1"
auth = "bearer"
api_key = "magpie-test-key"
default_model = "magpie-default"
model_catalog = false

[[providers.magpie.models]]
id = "magpie-default"

[[providers.magpie.models]]
id = "magpie-old"
"#,
        );
        crate::config::Config::invalidate_cache();
        let initial_cfg = crate::config::config()
            .providers
            .get("magpie")
            .cloned()
            .expect("initial magpie config");
        let initial_runtime = external::instantiate_openrouter_runtime(
            external::OpenRouterRuntimeSpec::NamedProfile {
                name: "magpie".to_string(),
                config: initial_cfg,
            },
        )
        .expect("initial magpie runtime");

        let provider = test_multi_provider_with_openai();
        ProviderRegistry::new(&provider).replace_real_openrouter(Some(initial_runtime));
        provider.set_active_provider(ActiveProvider::OpenRouter);

        let before: Vec<String> = magpie_routes(&provider)
            .into_iter()
            .map(|route| route.model)
            .collect();
        assert!(before.iter().any(|model| model == "magpie-old"));
        assert!(!before.iter().any(|model| model == "magpie-added-mid-session"));

        // Mid-session edit: add a new static model and drop `magpie-old`.
        write_provider_config(
            r#"
[provider]
default_provider = "magpie"
default_model = "magpie-default"

[providers.magpie]
type = "openai-compatible"
base_url = "http://127.0.0.1:3425/v1"
auth = "bearer"
api_key = "magpie-test-key"
default_model = "magpie-default"
model_catalog = false

[[providers.magpie.models]]
id = "magpie-default"

[[providers.magpie.models]]
id = "magpie-added-mid-session"
"#,
        );

        runtime
            .block_on(provider.refresh_model_catalog())
            .expect("forced refresh after editing active startup named profile");

        let after: Vec<String> = magpie_routes(&provider)
            .into_iter()
            .map(|route| route.model)
            .collect();
        assert!(
            after.iter().any(|model| model == "magpie-added-mid-session"),
            "newly added static model on active startup named profile must appear after refresh: {after:?}"
        );
        assert!(
            !after.iter().any(|model| model == "magpie-old"),
            "removed static model on active startup named profile must disappear after refresh: {after:?}"
        );
        assert_eq!(
            provider.model(),
            "magpie-default",
            "active model selection on startup named profile should be preserved"
        );

        // Delete the profile entirely and verify the startup OpenRouter slot clears.
        write_provider_config("");
        runtime
            .block_on(provider.refresh_model_catalog())
            .expect("forced refresh after deleting startup named profile");
        assert!(
            magpie_routes(&provider).is_empty(),
            "deleted startup named profile must not retain stale routes"
        );
        assert!(
            ProviderRegistry::new(&provider).real_openrouter().is_none(),
            "deleted startup named profile must clear the startup OpenRouter slot"
        );
    });
}
