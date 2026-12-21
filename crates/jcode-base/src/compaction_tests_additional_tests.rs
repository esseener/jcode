use super::*;

#[test]
fn test_new_manager() {
    let manager = CompactionManager::new();
    assert_eq!(manager.compacted_count, 0);
    assert!(manager.active_summary.is_none());
    assert!(!manager.is_compacting());
}

#[test]
fn test_notify_message_added() {
    let mut manager = CompactionManager::new();
    manager.notify_message_added();
    manager.notify_message_added();
    assert_eq!(manager.total_turns, 2);
}

#[test]
fn test_restored_messages_do_not_trigger_compaction_immediately() {
    let mut manager = CompactionManager::new().with_budget(1_000);
    let mut messages = Vec::new();
    for i in 0..20 {
        messages.push(make_text_message(Role::User, &format!("restored {}", i)));
    }
    manager.seed_restored_messages(messages.len());
    manager.update_observed_input_tokens(900);

    assert!(
        !manager.should_compact_with(&messages),
        "restored history should not compact until a new message is added"
    );
}

#[test]
fn test_new_message_after_restore_reenables_compaction() {
    let mut manager = CompactionManager::new().with_budget(1_000);
    let mut messages = Vec::new();
    for i in 0..20 {
        messages.push(make_text_message(Role::User, &format!("restored {}", i)));
    }
    manager.seed_restored_messages(messages.len());
    manager.update_observed_input_tokens(900);
    assert!(!manager.should_compact_with(&messages));

    messages.push(make_text_message(Role::User, "new turn after restore"));
    manager.notify_message_added();

    assert!(
        manager.should_compact_with(&messages),
        "compaction should resume once a genuinely new message is added"
    );
}

#[test]
fn test_token_estimate() {
    let _lock = crate::storage::lock_test_env();
    let manager = CompactionManager::new();
    // 100 chars = ~25 tokens (plus 18k overhead for full budget)
    let messages = vec![make_text_message(Role::User, &"x".repeat(100))];
    let estimate = manager.token_estimate_with(&messages);
    // With DEFAULT_TOKEN_BUDGET and 18k overhead: 25 + 18000 = 18025
    assert!((18_000..19_000).contains(&estimate));
}

#[test]
fn test_should_compact() {
    let mut manager = CompactionManager::new().with_budget(100); // Very small budget

    let mut messages = Vec::new();
    for i in 0..20 {
        messages.push(make_text_message(
            Role::User,
            &format!("Message {} with some content", i),
        ));
        manager.notify_message_added();
    }

    assert!(manager.should_compact_with(&messages));
}

#[test]
fn test_context_usage_prefers_observed_tokens() {
    let mut manager = CompactionManager::new().with_budget(1_000);
    let messages = vec![make_text_message(Role::User, "short message")];
    manager.notify_message_added();
    manager.update_observed_input_tokens(900);

    assert!(manager.context_usage_with(&messages) >= 0.90);
    assert!(manager.effective_token_count_with(&messages) >= 900);
}

#[test]
fn reactive_threshold_accepts_tokens_or_percentage() {
    let _lock = crate::storage::lock_test_env();
    let mut manager = CompactionManager::new().with_budget(1_000_000);
    manager.set_mode(crate::config::CompactionMode::Reactive);
    manager.compaction_config.reactive_threshold = 0.80;
    manager.compaction_config.reactive_threshold_tokens = 200_000;
    let messages: Vec<_> = (0..20)
        .map(|_| make_text_message(Role::User, "x"))
        .collect();
    for _ in &messages {
        manager.notify_message_added();
    }
    manager.update_observed_input_tokens(199_999);
    assert!(!manager.should_compact_with(&messages));
    manager.update_observed_input_tokens(200_000);
    assert!(manager.should_compact_with(&messages));
    assert!(!manager.should_compact_with(&messages[..1]));

    manager.compaction_config.reactive_threshold_tokens = 0;
    assert!(!manager.should_compact_with(&messages));
    manager.update_observed_input_tokens(800_000);
    assert!(manager.should_compact_with(&messages));

    manager.compaction_config.reactive_threshold_tokens = 200_000;
    manager.compaction_config.reactive_threshold = 0.60;
    manager.set_budget(100_000);
    manager.update_observed_input_tokens(59_999);
    assert!(!manager.should_compact_with(&messages));
    manager.update_observed_input_tokens(60_000);
    assert!(manager.should_compact_with(&messages));
    manager.suppress_compaction_until_new_message = true;
    assert!(!manager.should_compact_with(&messages));
}

#[test]
fn per_provider_reactive_threshold_overrides_global() {
    let _lock = crate::storage::lock_test_env();
    let mut manager = CompactionManager::new().with_budget(1_000_000);
    manager.set_mode(crate::config::CompactionMode::Reactive);
    manager.compaction_config.reactive_threshold = 0.80;
    manager.compaction_config.reactive_threshold_tokens = 400_000;
    manager.compaction_config.providers.insert(
        "gemini".to_string(),
        crate::config::ProviderCompactionConfig {
            reactive_threshold_tokens: Some(300_000),
            ..Default::default()
        },
    );

    let messages: Vec<_> = (0..20)
        .map(|_| make_text_message(Role::User, "x"))
        .collect();
    for _ in &messages {
        manager.notify_message_added();
    }

    // Without provider or on Claude, global 400k applies
    manager.active_provider = Some("Claude".to_string());
    manager.update_observed_input_tokens(300_000);
    assert!(!manager.should_compact_with(&messages));
    manager.update_observed_input_tokens(400_000);
    assert!(manager.should_compact_with(&messages));

    // On Gemini, 300k override applies (case-insensitive)
    manager.active_provider = Some("Gemini".to_string());
    manager.update_observed_input_tokens(299_999);
    assert!(!manager.should_compact_with(&messages));
    manager.update_observed_input_tokens(300_000);
    assert!(manager.should_compact_with(&messages));
}

#[test]
fn proactive_and_semantic_modes_respect_reactive_threshold_tokens() {
    let _lock = crate::storage::lock_test_env();
    let messages: Vec<_> = (0..20)
        .map(|_| make_text_message(Role::User, "x"))
        .collect();

    for mode in [
        crate::config::CompactionMode::Proactive,
        crate::config::CompactionMode::Semantic,
    ] {
        let mut manager = CompactionManager::new().with_budget(524_288);
        manager.compaction_config = crate::config::CompactionConfig::default();
        manager.set_mode(mode.clone());
        manager.compaction_config.reactive_threshold = 0.80;
        manager.compaction_config.reactive_threshold_tokens = 220_000;
        manager.compaction_config.proactive_floor = 0.40;
        manager.compaction_config.proactive_floor_tokens = 150_000;
        manager.compaction_config.lookahead_turns = 2;
        manager.turns_since_last_compact = 10;
        for _ in &messages {
            manager.notify_message_added();
        }

        // Below projected threshold (170k + 2*10k = 190k < 220k): do not compact yet.
        manager.token_history = [150_000, 160_000, 170_000].into_iter().collect();
        manager.update_observed_input_tokens(170_000);
        assert!(
            !manager.should_compact_with(&messages),
            "{mode:?} should stay below 220k target when projected is 190k"
        );

        // Projected crosses 220k (205k + 2*10k = 225k >= 220k), even though 205k is well below 80% of 524k.
        manager.token_history = [185_000, 195_000, 205_000].into_iter().collect();
        manager.update_observed_input_tokens(205_000);
        assert!(
            manager.should_compact_with(&messages),
            "{mode:?} should project against reactive_threshold_tokens=220k instead of hardcoded 80% budget"
        );

        // Hard fallback: even when token history has too few samples for EWMA, crossing 220k still compacts.
        manager.token_history.clear();
        manager.update_observed_input_tokens(220_000);
        assert!(
            manager.should_compact_with(&messages),
            "{mode:?} must not exceed reactive_threshold_tokens when history is sparse"
        );
    }
}

#[test]
fn test_should_compact_uses_observed_tokens() {
    let mut manager = CompactionManager::new().with_budget(1_000);

    let mut messages = Vec::new();
    for _ in 0..12 {
        messages.push(make_text_message(Role::User, "x"));
        manager.notify_message_added();
    }
    manager.update_observed_input_tokens(850);

    assert!(manager.should_compact_with(&messages));
}

#[test]
fn test_messages_for_api_no_summary() {
    let mut manager = CompactionManager::new();
    let messages = vec![
        make_text_message(Role::User, "Hello"),
        make_text_message(Role::Assistant, "Hi!"),
    ];
    manager.notify_message_added();
    manager.notify_message_added();

    let msgs = manager.messages_for_api_with(&messages);
    assert_eq!(msgs.len(), 2);
}

#[tokio::test]
async fn test_force_compact_applies_summary() {
    let mut manager = CompactionManager::new().with_budget(1_000);
    let mut messages = Vec::new();
    for i in 0..30 {
        messages.push(make_text_message(
            Role::User,
            &format!("Turn {} {}", i, "x".repeat(120)),
        ));
        manager.notify_message_added();
    }

    let provider: Arc<dyn Provider> = Arc::new(MockSummaryProvider);
    manager
        .force_compact_with(&messages, provider)
        .expect("manual compaction should start");

    let deadline = Instant::now() + Duration::from_secs(2);
    while Instant::now() < deadline {
        manager.check_and_apply_compaction();
        if manager.stats().has_summary {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    assert!(
        manager.stats().has_summary,
        "summary should be applied after compaction task completes"
    );

    // After compaction, compacted_count should be > 0
    assert!(manager.compacted_count > 0);

    let msgs = manager.messages_for_api_with(&messages);
    assert!(msgs.len() < 30);
    let first = msgs.first().expect("summary message missing");
    assert_eq!(first.role, Role::User);
    match &first.content[0] {
        ContentBlock::Text { text, .. } => {
            assert!(text.contains("Previous Conversation Summary"));
        }
        _ => panic!("expected text summary block"),
    }
}

#[tokio::test]
async fn test_guard_below_80_does_nothing() {
    let mut manager = CompactionManager::new().with_budget(10_000);
    let mut messages = Vec::new();
    for i in 0..15 {
        messages.push(make_text_message(Role::User, &format!("msg {}", i)));
        manager.notify_message_added();
    }
    // Char estimate is tiny, observed tokens well below 80%
    manager.update_observed_input_tokens(5_000);

    let provider: Arc<dyn Provider> = Arc::new(MockSummaryProvider);
    let action = manager.ensure_context_fits(&messages, provider);
    assert_eq!(
        action,
        CompactionAction::None,
        "should do nothing below 80%"
    );
    assert!(
        !manager.is_compacting(),
        "should NOT start background compaction below 80%"
    );
    assert_eq!(manager.compacted_count, 0);
}

#[tokio::test]
async fn test_guard_between_80_and_95_starts_background_only() {
    let mut manager = CompactionManager::new().with_budget(1_000);
    manager.set_mode(crate::config::CompactionMode::Reactive);
    let mut messages = Vec::new();
    for i in 0..20 {
        messages.push(make_text_message(Role::User, &format!("msg {}", i)));
        manager.notify_message_added();
    }
    // 85% usage — above 80% threshold but below 95% critical
    manager.update_observed_input_tokens(850);

    let provider: Arc<dyn Provider> = Arc::new(MockSummaryProvider);
    let action = manager.ensure_context_fits(&messages, provider);
    assert_eq!(
        action,
        CompactionAction::BackgroundStarted {
            trigger: "reactive".to_string()
        },
        "should start background compaction at 85%"
    );
    assert!(
        manager.is_compacting(),
        "SHOULD start background compaction at 85%"
    );
    assert_eq!(
        manager.compacted_count, 0,
        "compacted_count should stay 0 (no hard compact)"
    );
}
