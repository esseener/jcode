use super::*;

#[tokio::test]
async fn failed_refresh_still_publishes_successful_partial_catalog() {
    struct PartialCatalogProvider(std::sync::atomic::AtomicBool);
    #[async_trait]
    impl Provider for PartialCatalogProvider {
        async fn complete(
            &self,
            _: &[Message],
            _: &[ToolDefinition],
            _: &str,
            _: Option<&str>,
        ) -> anyhow::Result<EventStream> {
            unreachable!()
        }
        fn name(&self) -> &str {
            "partial-catalog"
        }
        fn model(&self) -> String {
            "fallback".into()
        }
        fn fork(&self) -> Arc<dyn Provider> {
            Arc::new(Self(std::sync::atomic::AtomicBool::new(
                self.0.load(Ordering::SeqCst),
            )))
        }
        fn available_models_display(&self) -> Vec<String> {
            if self.0.load(Ordering::SeqCst) {
                vec!["fallback".into(), "new-from-successful-provider".into()]
            } else {
                vec!["fallback".into()]
            }
        }
        async fn refresh_model_catalog(&self) -> anyhow::Result<ModelCatalogRefreshSummary> {
            self.0.store(true, Ordering::SeqCst);
            anyhow::bail!("another provider failed")
        }
    }
    let provider: Arc<dyn Provider> = Arc::new(PartialCatalogProvider(
        std::sync::atomic::AtomicBool::new(false),
    ));
    let agent = Arc::new(Mutex::new(Agent::new(provider.clone(), Registry::empty())));
    let (tx, mut rx) = mpsc::unbounded_channel();
    handle_refresh_models(81, &provider, &agent, &tx).await;
    let mut saw_catalog = false;
    tokio::time::timeout(std::time::Duration::from_secs(2), async {
        while let Some(event) = rx.recv().await {
            match event {
                ServerEvent::AvailableModelsUpdated {
                    available_models, ..
                } => {
                    assert!(
                        available_models
                            .iter()
                            .any(|model| model == "new-from-successful-provider")
                    );
                    saw_catalog = true;
                }
                ServerEvent::Error {
                    id: 81, message, ..
                } => {
                    assert!(message.contains("another provider failed"));
                    return;
                }
                _ => {}
            }
        }
        panic!("refresh must report the provider error");
    })
    .await
    .expect("partial refresh must finish");
    assert!(
        saw_catalog,
        "partial successes must reach the picker even on error"
    );
}

#[tokio::test]
async fn refresh_models_emits_available_models_updated_after_prefetch() {
    crate::bus::reset_models_updated_publish_state_for_tests();
    let provider: Arc<dyn Provider> = Arc::new(AuthChangeMockProvider::new());
    let registry = Registry::empty();
    let agent = Arc::new(Mutex::new(Agent::new(provider.clone(), registry)));
    let (client_event_tx, mut client_event_rx) = mpsc::unbounded_channel();

    handle_refresh_models(7, &provider, &agent, &client_event_tx).await;

    let mut saw_done = false;
    let mut saw_models = None;
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(2);
    while tokio::time::Instant::now() < deadline {
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        let event = tokio::time::timeout(remaining, client_event_rx.recv())
            .await
            .expect("receive server event before timeout");
        match event.expect("channel open") {
            ServerEvent::Done { id } => {
                assert_eq!(id, 7);
                saw_done = true;
            }
            ServerEvent::AvailableModelsUpdated {
                provider_name,
                provider_model,
                available_models,
                available_model_routes,
            } => {
                saw_models = Some((
                    provider_name,
                    provider_model,
                    available_models,
                    available_model_routes,
                ));
                break;
            }
            _ => {}
        }
    }

    assert!(saw_done, "expected immediate Done ack");
    let (provider_name, provider_model, available_models, available_model_routes) =
        saw_models.expect("expected AvailableModelsUpdated event");
    assert_eq!(provider_name.as_deref(), Some("mock-auth"));
    assert_eq!(provider_model.as_deref(), Some("logged-out-model"));
    assert_eq!(available_models, vec!["logged-out-model".to_string()]);
    assert!(available_model_routes.iter().any(|route| {
        route.model == "logged-out-model"
            && route.provider == "MockAuth"
            && route.api_method == "mock-auth"
    }));
}

/// Provider whose catalog gains a model once refreshed.
struct RefreshListProvider(std::sync::atomic::AtomicBool);

#[async_trait]
impl Provider for RefreshListProvider {
    async fn complete(
        &self,
        _: &[Message],
        _: &[ToolDefinition],
        _: &str,
        _: Option<&str>,
    ) -> anyhow::Result<EventStream> {
        unreachable!()
    }
    fn name(&self) -> &str {
        "refresh-list"
    }
    fn model(&self) -> String {
        "fallback".into()
    }
    fn fork(&self) -> Arc<dyn Provider> {
        Arc::new(Self(std::sync::atomic::AtomicBool::new(
            self.0.load(Ordering::SeqCst),
        )))
    }
    fn available_models_display(&self) -> Vec<String> {
        if self.0.load(Ordering::SeqCst) {
            vec!["fallback".into(), "refreshed-model".into()]
        } else {
            vec!["fallback".into()]
        }
    }
    fn available_models_for_switching(&self) -> Vec<String> {
        self.available_models_display()
    }
    fn model_routes(&self) -> Vec<ModelRoute> {
        self.available_models_display()
            .into_iter()
            .map(|model| ModelRoute {
                model,
                provider: "RefreshList".to_string(),
                api_method: "refresh-list".to_string(),
                available: true,
                detail: String::new(),
                usage: None,
                cheapness: None,
            })
            .collect()
    }
    async fn refresh_model_catalog(&self) -> anyhow::Result<ModelCatalogRefreshSummary> {
        self.0.store(true, Ordering::SeqCst);
        Ok(ModelCatalogRefreshSummary::default())
    }
}

fn refresh_list_provider() -> Arc<dyn Provider> {
    Arc::new(RefreshListProvider(std::sync::atomic::AtomicBool::new(
        false,
    )))
}

#[tokio::test]
async fn refresh_model_list_idle_returns_fresh_routes() {
    let provider = refresh_list_provider();
    let agent = Arc::new(Mutex::new(Agent::new(provider.clone(), Registry::empty())));
    let (data, _message) = refresh_model_list_result(&provider, &agent).await;
    assert_eq!(data["refreshed"], serde_json::json!(true));
    assert_eq!(data["busy"], serde_json::json!(false));
    let models = data["models"]
        .as_array()
        .expect("refresh result must carry models");
    assert!(
        models.iter().any(|model| model == "refreshed-model"),
        "idle refresh must return the fresh catalog: {models:?}"
    );
    let routes = data["routes"]
        .as_array()
        .expect("refresh result must carry routes");
    assert!(
        routes
            .iter()
            .any(|route| route["model"] == "refreshed-model"),
        "idle refresh must return fresh routes: {routes:?}"
    );
}

#[tokio::test]
async fn refresh_model_list_busy_returns_provider_routes_without_waiting() {
    let provider = refresh_list_provider();
    let agent = Arc::new(Mutex::new(Agent::new(provider.clone(), Registry::empty())));
    // Hold the agent lock as a running turn would.
    let _agent_guard = agent.lock().await;
    let (data, _message) = tokio::time::timeout(
        std::time::Duration::from_secs(2),
        refresh_model_list_result(&provider, &agent),
    )
    .await
    .expect("busy refresh must not wait for the session lock");
    assert_eq!(data["refreshed"], serde_json::json!(true));
    assert_eq!(data["busy"], serde_json::json!(true));
    let models = data["models"]
        .as_array()
        .expect("busy refresh must still carry models");
    assert!(
        models.iter().any(|model| model == "refreshed-model"),
        "busy refresh must return the shared provider catalog: {models:?}"
    );
    let routes = data["routes"]
        .as_array()
        .expect("busy refresh must still carry routes");
    assert!(
        routes
            .iter()
            .any(|route| route["model"] == "refreshed-model"),
        "busy refresh must return shared provider routes: {routes:?}"
    );

    // The catalog-updated event used by handle_refresh_models must also be
    // buildable while the session is busy.
    let event = tokio::time::timeout(
        std::time::Duration::from_secs(2),
        available_models_updated_event_or_provider(&agent, &provider),
    )
    .await
    .expect("busy catalog event must not wait for the session lock");
    match event {
        ServerEvent::AvailableModelsUpdated {
            available_models, ..
        } => assert!(
            available_models
                .iter()
                .any(|model| model == "refreshed-model"),
            "busy catalog event must carry fresh models: {available_models:?}"
        ),
        other => panic!("expected AvailableModelsUpdated, got {other:?}"),
    }
}
