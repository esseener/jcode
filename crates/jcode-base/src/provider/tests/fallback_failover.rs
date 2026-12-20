include!("agent_failover.rs");

#[test]
fn test_fallback_sequence_includes_all_providers() {
    assert_eq!(
        MultiProvider::fallback_sequence(ActiveProvider::Claude),
        vec![
            ActiveProvider::Claude,
            ActiveProvider::OpenAI,
            ActiveProvider::Copilot,
            ActiveProvider::Gemini,
            ActiveProvider::Cursor,
            ActiveProvider::Bedrock,
            ActiveProvider::OpenRouter,
        ]
    );
    assert_eq!(
        MultiProvider::fallback_sequence(ActiveProvider::OpenAI),
        vec![
            ActiveProvider::OpenAI,
            ActiveProvider::Claude,
            ActiveProvider::Copilot,
            ActiveProvider::Gemini,
            ActiveProvider::Cursor,
            ActiveProvider::Bedrock,
            ActiveProvider::OpenRouter,
        ]
    );
    assert_eq!(
        MultiProvider::fallback_sequence(ActiveProvider::Copilot),
        vec![
            ActiveProvider::Copilot,
            ActiveProvider::Claude,
            ActiveProvider::OpenAI,
            ActiveProvider::Antigravity,
            ActiveProvider::Gemini,
            ActiveProvider::Cursor,
            ActiveProvider::Bedrock,
            ActiveProvider::OpenRouter,
        ]
    );
    assert_eq!(
        MultiProvider::fallback_sequence(ActiveProvider::Gemini),
        vec![
            ActiveProvider::Gemini,
            ActiveProvider::Claude,
            ActiveProvider::OpenAI,
            ActiveProvider::Antigravity,
            ActiveProvider::Copilot,
            ActiveProvider::Cursor,
            ActiveProvider::Bedrock,
            ActiveProvider::OpenRouter,
        ]
    );
    assert_eq!(
        MultiProvider::fallback_sequence(ActiveProvider::OpenRouter),
        vec![
            ActiveProvider::OpenRouter,
            ActiveProvider::Claude,
            ActiveProvider::OpenAI,
            ActiveProvider::Copilot,
            ActiveProvider::Antigravity,
            ActiveProvider::Gemini,
            ActiveProvider::Cursor,
        ]
    );
}

#[test]
fn test_parse_provider_hint_supports_known_values() {
    assert_eq!(
        MultiProvider::parse_provider_hint("claude"),
        Some(ActiveProvider::Claude)
    );
    assert_eq!(
        MultiProvider::parse_provider_hint("Anthropic"),
        Some(ActiveProvider::Claude)
    );
    assert_eq!(
        MultiProvider::parse_provider_hint("openai"),
        Some(ActiveProvider::OpenAI)
    );
    assert_eq!(
        MultiProvider::parse_provider_hint("copilot"),
        Some(ActiveProvider::Copilot)
    );
    assert_eq!(
        MultiProvider::parse_provider_hint("gemini"),
        Some(ActiveProvider::Gemini)
    );
    assert_eq!(
        MultiProvider::parse_provider_hint("openrouter"),
        Some(ActiveProvider::OpenRouter)
    );
    assert_eq!(
        MultiProvider::parse_provider_hint("cursor"),
        Some(ActiveProvider::Cursor)
    );
}

#[test]
fn test_active_provider_env_only_seeds_sessions_when_explicitly_selected() {
    with_clean_provider_test_env(|| {
        crate::env::set_var("JCODE_ACTIVE_PROVIDER", "openai");
        assert_eq!(MultiProvider::initial_provider_from_env(), None);

        crate::provider::activation::select_initial_runtime_provider_key("openai");
        assert_eq!(
            MultiProvider::initial_provider_from_env(),
            Some(ActiveProvider::OpenAI)
        );

        crate::provider::activation::clear_initial_runtime_provider();
        assert_eq!(MultiProvider::initial_provider_from_env(), None);
    });
}

#[test]
fn test_cursor_models_are_included_in_available_models_display_when_configured() {
    with_clean_provider_test_env(|| {
        let provider = test_multi_provider_with_cursor();
        let models = provider.available_models_display();
        assert!(models.iter().any(|model| model == "composer-2-fast"));
        assert!(models.iter().any(|model| model == "composer-2"));
    });
}

#[test]
fn test_cursor_models_are_included_in_model_routes_when_configured() {
    with_clean_provider_test_env(|| {
        let provider = test_multi_provider_with_cursor();
        let routes = provider.model_routes();
        assert!(routes.iter().any(|route| {
            route.model == "composer-2-fast"
                && route.provider == "Cursor"
                && route.api_method == "cursor"
                && route.available
        }));
    });
}

#[test]
fn test_set_model_switches_to_cursor_for_cursor_models() {
    with_clean_provider_test_env(|| {
        let provider = test_multi_provider_with_cursor();
        *provider.active.write().unwrap() = ActiveProvider::Claude;

        provider
            .set_model("composer-2-fast")
            .expect("cursor model should route to Cursor");

        assert_eq!(provider.active_provider(), ActiveProvider::Cursor);
        assert_eq!(provider.model(), "composer-2-fast");
    });
}

#[test]
fn test_set_model_supports_explicit_cursor_prefix() {
    with_clean_provider_test_env(|| {
        let provider = test_multi_provider_with_cursor();
        *provider.active.write().unwrap() = ActiveProvider::OpenAI;

        provider
            .set_model("cursor:gpt-5")
            .expect("explicit cursor prefix should force Cursor route");

        assert_eq!(provider.active_provider(), ActiveProvider::Cursor);
        assert_eq!(provider.model(), "gpt-5");
    });
}

#[test]
fn test_initial_provider_allows_cross_provider_switch_and_reports_target_credentials() {
    with_clean_provider_test_env(|| {
        let runtime = enter_test_runtime();
        let _enter = runtime.enter();
        let provider = MultiProvider {
            anthropic: RwLock::new(None),
            openai: RwLock::new(None),
            copilot_api: RwLock::new(None),
            antigravity: RwLock::new(None),
            gemini: RwLock::new(None),
            cursor: RwLock::new(None),
            bedrock: RwLock::new(None),
            openrouter: RwLock::new(None),
            openai_compatible_profiles: RwLock::new(std::collections::HashMap::new()),
            active_openai_compatible_profile: RwLock::new(None),
            session_id: RwLock::new(None),
            active: RwLock::new(ActiveProvider::OpenAI),
            startup_notices: RwLock::new(Vec::new()),
            initial_provider: Some(ActiveProvider::OpenAI),
            catalog_scope: next_catalog_scope(),
            routes_memo: std::sync::Mutex::new(None),
            post_auth_refreshes_pending: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        };

        let err = provider
            .set_model("claude:claude-sonnet-4-6")
            .expect_err("the target provider should report its missing credentials");
        assert!(
            err.to_string().contains("Claude credentials not available"),
            "expected target-provider credential error, got: {}",
            err
        );
    });
}

#[test]
fn test_auto_default_prefers_claude_over_openai_when_both_available() {
    let active = MultiProvider::auto_default_provider(ProviderAvailability {
        openai: true,
        claude: true,
        copilot: false,
        antigravity: false,
        gemini: false,
        cursor: false,
        bedrock: false,
        openrouter: false,
        copilot_premium_zero: false,
    });
    assert_eq!(active, ActiveProvider::Claude);
}

#[test]
fn test_auto_default_prefers_copilot_when_zero_premium_mode_enabled() {
    let active = MultiProvider::auto_default_provider(ProviderAvailability {
        openai: true,
        claude: true,
        copilot: true,
        antigravity: true,
        gemini: true,
        cursor: true,
        bedrock: false,
        openrouter: true,
        copilot_premium_zero: true,
    });
    assert_eq!(active, ActiveProvider::Copilot);
}

#[test]
fn nested_terminal_cause_blocks_account_rotation_and_usage_reset() {
    for cause in [
        jcode_provider_core::recovery::INFERENCE_NO_REPLAY,
        jcode_tool_types::UnknownToolOutcome::MARKER,
    ] {
        let error = anyhow::anyhow!(cause).context("429 Too Many Requests: quota exhausted");
        assert_eq!(
            MultiProvider::classify_failover_error(&error),
            FailoverDecision::None
        );
    }
}

#[test]
fn test_should_failover_on_403_forbidden() {
    let err = anyhow::anyhow!(
        "Copilot token exchange failed (HTTP 403 Forbidden): not accessible by integration"
    );
    assert!(MultiProvider::classify_failover_error(&err).should_failover());
}

#[test]
fn test_should_failover_on_token_exchange_failed() {
    let msg = r#"Copilot token exchange failed (HTTP 403 Forbidden): {"error_details":{"title":"Contact Support"}}"#;
    let err = anyhow::anyhow!("{}", msg);
    assert!(MultiProvider::classify_failover_error(&err).should_failover());
}

#[test]
fn test_should_failover_on_access_denied() {
    let err = anyhow::anyhow!("Access denied: account suspended");
    assert!(MultiProvider::classify_failover_error(&err).should_failover());
}

#[test]
fn test_should_failover_when_status_code_starts_message() {
    let err = anyhow::anyhow!("401 unauthorized");
    assert!(MultiProvider::classify_failover_error(&err).should_failover());
    assert_eq!(
        MultiProvider::classify_failover_error(&err),
        FailoverDecision::RetryAndMarkUnavailable
    );
}

#[test]
fn test_should_not_failover_on_non_independent_status_digits() {
    let err = anyhow::anyhow!("backend returned code 14290");
    assert!(!MultiProvider::classify_failover_error(&err).should_failover());
}

#[test]
fn test_context_limit_error_fails_over_without_marking_provider_unavailable() {
    let err = anyhow::anyhow!("Context length exceeded maximum context window");
    assert!(MultiProvider::classify_failover_error(&err).should_failover());
    assert_eq!(
        MultiProvider::classify_failover_error(&err),
        FailoverDecision::RetryNextProvider
    );
}

#[test]
fn test_should_not_failover_on_generic_error() {
    let err = anyhow::anyhow!("Connection timed out");
    assert!(!MultiProvider::classify_failover_error(&err).should_failover());
}

fn failover_provider_without_runtimes(active: ActiveProvider) -> MultiProvider {
    MultiProvider {
        anthropic: RwLock::new(None),
        openai: RwLock::new(None),
        copilot_api: RwLock::new(None),
        antigravity: RwLock::new(None),
        gemini: RwLock::new(None),
        cursor: RwLock::new(None),
        bedrock: RwLock::new(None),
        openrouter: RwLock::new(None),
        openai_compatible_profiles: RwLock::new(std::collections::HashMap::new()),
        active_openai_compatible_profile: RwLock::new(None),
        session_id: RwLock::new(None),
        active: RwLock::new(active),
        startup_notices: RwLock::new(Vec::new()),
        initial_provider: None,
        catalog_scope: next_catalog_scope(),
        routes_memo: std::sync::Mutex::new(None),
        post_auth_refreshes_pending: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
    }
}

#[test]
fn test_failover_missing_runtime_guides_login_in_both_completion_modes() {
    with_clean_provider_test_env(|| {
        enter_test_runtime().block_on(async {
            let provider = failover_provider_without_runtimes(ActiveProvider::Claude);
            for split in [false, true] {
                let result = if split {
                    provider
                        .complete_split(&[], &[], "static", "dynamic", None)
                        .await
                } else {
                    provider.complete(&[], &[], "system", None).await
                };
                let text = result
                    .err()
                    .expect("no runtime can serve the request")
                    .to_string();
                assert!(
                    text.starts_with("No model provider configured for this request."),
                    "{text}"
                );
                assert!(text.contains("/login") && text.contains("/model"));
                assert!(!text.contains("No tokens/providers left"));
                assert!(!text.contains("exhausted") && !text.contains("/usage"));
            }
        });
    });
}

#[test]
fn test_failover_missing_runtime_still_offers_approved_route() {
    with_clean_provider_test_env(|| {
        enter_test_runtime().block_on(async {
            let provider = failover_provider_without_runtimes(ActiveProvider::Claude);
            *provider.cursor.write().unwrap() = Some(Arc::new(StubExternalRuntime::new(
                "cursor",
                "Cursor",
                "cursor",
                &["gpt-5.4"],
            )));
            crate::auth::account_pool::AccountPool {
                members: vec!["anthropic-api".into(), "cursor".into()],
                ..Default::default()
            }
            .save()
            .unwrap();

            let err = provider
                .complete(&[], &[], "system", None)
                .await
                .err()
                .expect("prompt first");
            let prompt = parse_failover_prompt_message(&err.to_string()).expect("approved route");
            assert_eq!(prompt.target_route.as_deref(), Some("cursor:gpt-5.4"));
            assert_eq!(provider.active_provider(), ActiveProvider::Claude);
        });
    });
}

#[test]
fn test_failover_configured_runtime_does_not_infer_missing_login_from_error_text() {
    with_clean_provider_test_env(|| {
        enter_test_runtime().block_on(async {
            let provider = test_multi_provider_with_cursor();
            for reason in ["not configured", "401 Unauthorized", "429 usage exhausted"] {
                record_provider_unavailable_for_account("cursor", reason);
                let result = provider.complete(&[], &[], "system", None).await;
                clear_provider_unavailable_for_account("cursor");
                let text = result.err().expect("cached failure").to_string();
                assert!(!text.starts_with("No model provider configured for this request."));
                assert!(text.contains(reason), "{text}");
            }
        });
    });
}

#[test]
fn test_no_provider_error_mentions_tokens_and_details() {
    with_clean_provider_test_env(|| {
        let provider = failover_provider_without_runtimes(ActiveProvider::OpenAI);
        let err = provider.no_provider_available_error(&[
            "OpenAI: rate limited".to_string(),
            "GitHub Copilot: not configured".to_string(),
        ]);
        let text = err.to_string();
        assert!(text.contains("No tokens/providers left"));
        assert!(text.contains("OpenAI: rate limited"));
        assert!(text.contains("GitHub Copilot: not configured"));
    });
}

/// Regression for issue #358: after switching to a direct OpenAI-compatible
/// profile (e.g. `minimax:MiniMax-M3`), the OpenRouter slot's configured check
/// must see the *active profile runtime*, not just the real-OpenRouter slot.
/// With no OPENROUTER_API_KEY, the old check reported "not configured" and the
/// failover loop silently rerouted the request to another provider (the user
/// saw an OpenAI token refresh against api.openai.com).
#[test]
fn test_active_compat_profile_counts_as_configured_openrouter_slot() {
    with_clean_provider_test_env(|| {
        with_env_var("DEEPSEEK_API_KEY", "test-deepseek-key", || {
            crate::env::remove_var("OPENROUTER_API_KEY");
            let provider = MultiProvider {
                anthropic: RwLock::new(None),
                openai: RwLock::new(None),
                copilot_api: RwLock::new(None),
                antigravity: RwLock::new(None),
                gemini: RwLock::new(None),
                cursor: RwLock::new(None),
                bedrock: RwLock::new(None),
                openrouter: RwLock::new(None),
                openai_compatible_profiles: RwLock::new(std::collections::HashMap::new()),
                active_openai_compatible_profile: RwLock::new(None),
                session_id: RwLock::new(None),
                active: RwLock::new(ActiveProvider::OpenRouter),
                startup_notices: RwLock::new(Vec::new()),
                initial_provider: None,
                catalog_scope: next_catalog_scope(),
                routes_memo: std::sync::Mutex::new(None),
                post_auth_refreshes_pending: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            };

            // Activate a direct compat profile exactly like
            // `set_model("deepseek:<model>")` does.
            provider
                .set_model("deepseek:deepseek-v4-flash")
                .expect("compat profile switch should succeed with profile key set");
            assert_eq!(provider.active_provider(), ActiveProvider::OpenRouter);
            assert_eq!(provider.model(), "deepseek-v4-flash");

            // The real OpenRouter slot is still empty...
            assert!(provider.openrouter_provider().is_none());
            // ...but the slot check (used by the dispatch "not configured"
            // precheck) must consider the slot available through the active
            // compat profile runtime. `provider_slot_available` is asserted
            // directly because `provider_is_configured` would reconcile auth
            // from disk and could hot-install a real OpenRouter runtime from
            // ambient developer credentials, masking the regression.
            assert!(
                provider.provider_slot_available(ActiveProvider::OpenRouter),
                "active OpenAI-compatible profile must count as a configured OpenRouter slot"
            );
        })
    });
}

/// Regression: a single upstream model's 429 behind a multi-model gateway
/// (OpenRouter or a custom `[providers.<name>]` relay such as `magpie`) must
/// not poison the shared `openrouter` transport slot for other models.
#[derive(Clone)]
struct OpenRouter429OnceRelay {
    attempts: Arc<Mutex<Vec<String>>>,
    model: Arc<RwLock<String>>,
}

#[async_trait::async_trait]
impl Provider for OpenRouter429OnceRelay {
    async fn complete(
        &self,
        _messages: &[Message],
        _tools: &[ToolDefinition],
        _system: &str,
        _resume_session_id: Option<&str>,
    ) -> Result<EventStream> {
        let model = self.model.read().unwrap().clone();
        let attempt = {
            let mut attempts = self.attempts.lock().unwrap();
            attempts.push(model.clone());
            attempts.len()
        };
        if attempt == 1 {
            anyhow::bail!("429 Too Many Requests: model {} is rate limited", model);
        }
        let event = crate::message::StreamEvent::TextDelta(format!("served by {model}"));
        Ok(Box::pin(futures::stream::iter(vec![Ok(event)])))
    }

    fn name(&self) -> &str {
        "openrouter"
    }

    fn model(&self) -> String {
        self.model.read().unwrap().clone()
    }

    fn set_model(&self, model: &str) -> Result<()> {
        let trimmed = model.trim();
        if trimmed.is_empty() {
            anyhow::bail!("Model cannot be empty");
        }
        *self.model.write().unwrap() = trimmed.to_string();
        Ok(())
    }

    fn fork(&self) -> Arc<dyn Provider> {
        Arc::new(self.clone())
    }
}

#[test]
fn openrouter_model_429_does_not_blacklist_other_models_after_switch() {
    with_clean_provider_test_env(|| {
        enter_test_runtime().block_on(async {
            clear_provider_unavailable_for_account("openrouter");
            let provider = failover_provider_without_runtimes(ActiveProvider::OpenRouter);
            let relay = Arc::new(OpenRouter429OnceRelay {
                attempts: Arc::new(Mutex::new(Vec::new())),
                model: Arc::new(RwLock::new(
                    "magpie:opencode-go/deepseek-v4.1-flash-free".to_string(),
                )),
            });
            let runtime: Arc<dyn Provider> = relay.clone();
            *provider
                .openrouter
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(runtime);

            let first = provider.complete(&[], &[], "system", None).await;
            assert!(first.is_err(), "first request should surface the 429");
            assert_eq!(
                provider_unavailability_detail_for_account("openrouter"),
                None,
                "a single model's 429 must not blacklist the shared openrouter slot"
            );
            assert_eq!(
                relay.attempts.lock().unwrap().as_slice(),
                &["magpie:opencode-go/deepseek-v4.1-flash-free".to_string()]
            );
            // The 429 cools down only this (account, model) pair: the other
            // model on the same gateway has no cooldown, and an immediate
            // retry of the limited model is skipped without reaching the
            // runtime again.
            assert!(
                relay_model_cooldown_remaining(
                    "openrouter",
                    "magpie:opencode-go/deepseek-v4.1-flash-free"
                )
                .is_some(),
                "model-level 429 should start a per-model cooldown"
            );
            assert!(
                relay_model_cooldown_remaining("openrouter", "magpie:omni/gpt-6.1-sol").is_none(),
                "second model on the same gateway must not be cooled down"
            );
            let retry = provider.complete(&[], &[], "system", None).await;
            assert!(retry.is_err(), "cooling-down model should be skipped");
            assert_eq!(
                relay.attempts.lock().unwrap().len(),
                1,
                "skipped retry must not reach the relay runtime"
            );

            provider
                .set_model("openrouter:magpie:omni/gpt-6.1-sol")
                .expect("switching to another model on the relay should succeed");
            assert_eq!(provider.active_provider(), ActiveProvider::OpenRouter);
            // Switching away precisely clears the old model's cooldown...
            assert!(
                relay_model_cooldown_remaining(
                    "openrouter",
                    "magpie:opencode-go/deepseek-v4.1-flash-free"
                )
                .is_none(),
                "set_model should clear only the previous model's cooldown"
            );

            let _stream = provider
                .complete(&[], &[], "system", None)
                .await
                .expect("the next model must still reach the OpenRouter runtime");
            assert_eq!(
                relay.attempts.lock().unwrap().as_slice(),
                &[
                    "magpie:opencode-go/deepseek-v4.1-flash-free".to_string(),
                    "magpie:omni/gpt-6.1-sol".to_string(),
                ]
            );
            clear_provider_unavailable_for_account("openrouter");
            clear_relay_model_cooldown("openrouter", "magpie:opencode-go/deepseek-v4.1-flash-free");
            clear_relay_model_cooldown("openrouter", "magpie:omni/gpt-6.1-sol");
        });
    });
}

#[test]
fn relay_model_cooldown_backoff_increases_and_caps() {
    use std::time::Duration;
    assert_eq!(relay_model_cooldown_duration(1), Duration::from_secs(30));
    assert_eq!(relay_model_cooldown_duration(2), Duration::from_secs(60));
    assert_eq!(relay_model_cooldown_duration(3), Duration::from_secs(120));
    assert_eq!(relay_model_cooldown_duration(4), Duration::from_secs(240));
    assert_eq!(relay_model_cooldown_duration(5), Duration::from_secs(300));
    assert_eq!(relay_model_cooldown_duration(6), Duration::from_secs(300));
    assert_eq!(
        relay_model_cooldown_duration(u32::MAX),
        Duration::from_secs(300)
    );
}

#[test]
fn relay_model_rate_limit_classification() {
    assert!(error_is_relay_model_rate_limit(
        "429 Too Many Requests: model x is rate limited"
    ));
    assert!(error_is_relay_model_rate_limit("HTTP 429"));
    assert!(error_is_relay_model_rate_limit(
        "rate limit exceeded for model y"
    ));
    assert!(!error_is_relay_model_rate_limit(
        "HTTP 500 Internal Server Error"
    ));
    assert!(!error_is_relay_model_rate_limit(
        "backend returned code 14290"
    ));
    assert!(!error_is_relay_model_rate_limit("connection refused"));
}

#[test]
fn relay_model_cooldown_is_per_model_and_clear_is_precise() {
    with_clean_provider_test_env(|| {
        use std::time::Duration;
        clear_provider_unavailable_for_account("openrouter");
        let key = "openrouter";
        let model_a = "relay-cooldown-test/model-a";
        let model_b = "relay-cooldown-test/model-b";
        clear_relay_model_cooldown(key, model_a);
        clear_relay_model_cooldown(key, model_b);

        // First 429: 30s backoff, only model A is affected.
        assert_eq!(
            record_relay_model_rate_limit(key, model_a),
            Duration::from_secs(30)
        );
        let remaining = relay_model_cooldown_remaining(key, model_a).expect("cooling down");
        assert!(remaining > Duration::ZERO && remaining <= Duration::from_secs(30));
        assert!(relay_model_cooldown_remaining(key, model_b).is_none());

        // Repeated 429s back off exponentially and cap at 300s.
        assert_eq!(
            record_relay_model_rate_limit(key, model_a),
            Duration::from_secs(60)
        );
        assert_eq!(
            record_relay_model_rate_limit(key, model_a),
            Duration::from_secs(120)
        );
        assert_eq!(
            record_relay_model_rate_limit(key, model_a),
            Duration::from_secs(240)
        );
        assert_eq!(
            record_relay_model_rate_limit(key, model_a),
            Duration::from_secs(300)
        );
        assert_eq!(
            record_relay_model_rate_limit(key, model_a),
            Duration::from_secs(300)
        );

        // Model B has its own independent strike count.
        assert_eq!(
            record_relay_model_rate_limit(key, model_b),
            Duration::from_secs(30)
        );

        // Clearing A precisely leaves B (and the global marker) untouched.
        clear_relay_model_cooldown(key, model_a);
        assert!(relay_model_cooldown_remaining(key, model_a).is_none());
        assert!(relay_model_cooldown_remaining(key, model_b).is_some());
        assert_eq!(
            provider_unavailability_detail_for_account("openrouter"),
            None,
            "per-model cooldowns must never mark the whole gateway unavailable"
        );

        clear_relay_model_cooldown(key, model_b);
        assert!(relay_model_cooldown_remaining(key, model_b).is_none());
    });
}
