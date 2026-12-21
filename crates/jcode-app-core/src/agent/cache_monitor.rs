use super::*;

impl Agent {
    /// Provider identity used for cache retention lookups. Generic OpenAI is
    /// only refined when the credential mode is explicitly pinned.
    pub(super) fn kv_cache_provider_identity(&self) -> String {
        let name = self.provider.name().to_string();
        if !name.eq_ignore_ascii_case("openai") {
            return name;
        }
        match self.provider.active_explicit_credential() {
            Some(jcode_provider_core::ResolvedCredential::ApiKey) => "openai-api".into(),
            Some(jcode_provider_core::ResolvedCredential::Oauth) => "openai-oauth".into(),
            None => name,
        }
    }

    /// OAuth account serving this request. Prompt caches are per account, so
    /// a failover between accounts must be attributed, not reported as an
    /// unexplained provider eviction.
    pub(super) fn kv_cache_account_identity(&self) -> Option<String> {
        if self.provider.active_resolved_credential()
            != Some(jcode_provider_core::ResolvedCredential::Oauth)
        {
            return None;
        }
        // An unbound runtime authenticates with the globally active account.
        self.provider.oauth_account_label().or_else(|| {
            match jcode_provider_core::parse_provider_hint(self.provider.name()) {
                Some(jcode_provider_core::ActiveProvider::Claude) => {
                    crate::auth::claude::active_account_label()
                }
                Some(jcode_provider_core::ActiveProvider::OpenAI) => {
                    crate::auth::codex::active_account_label()
                }
                _ => None,
            }
        })
    }

    pub(super) fn begin_kv_cache_monitor_request(&mut self, event: &ServerEvent, model: &str) {
        let ServerEvent::KvCacheRequest {
            system_static_hash,
            tools_hash,
            messages_hash,
            message_hashes,
            message_count,
            tool_count,
            ..
        } = event
        else {
            return;
        };
        let provider = self.kv_cache_provider_identity();
        let route = crate::kv_cache_monitor::RequestRoute {
            cache_ttl_secs: crate::provider::cache_ttl_for_provider_model(&provider, Some(model)),
            ttl_is_estimate: crate::provider::cache_ttl_is_estimate(&provider),
            provider,
            model: model.to_string(),
            upstream_provider: self.last_upstream_provider.clone(),
            account: self.kv_cache_account_identity(),
        };
        let signature = crate::kv_cache_monitor::RequestSignature {
            system_static_hash: *system_static_hash,
            tools_hash: *tools_hash,
            tool_count: *tool_count,
            messages_hash: *messages_hash,
            message_hashes: message_hashes.clone(),
            message_count: *message_count,
        };
        // Providers that own the agent loop (native Antigravity ACP) receive
        // only the latest user task; the server-side ACP session owns the
        // transcript. Their request signature is therefore a one-message
        // delta (system_chars=0, tools="[]", message_count=1), and diffing
        // two deltas fabricates `prefix_changed` on every turn. Feed the
        // monitor an "unknown prefix" signature instead: route identity
        // (provider/model/account) is still tracked, so model/account
        // switches are attributed, but no local prefix evidence is claimed.
        // Serverless is exempt: it sends the full provider transcript.
        let signature = if self.provider.owns_agent_loop()
            && !self.provider.name().eq_ignore_ascii_case("serverless")
        {
            crate::kv_cache_monitor::RequestSignature::default()
        } else {
            signature
        };
        self.kv_cache_monitor.begin_request(route, signature);
    }

    /// Classify the completed request's usage. Returns the event to send when
    /// the request missed the KV cache.
    pub(super) fn finish_kv_cache_monitor_request(
        &mut self,
        input: Option<u64>,
        cache_read: Option<u64>,
        cache_creation: Option<u64>,
    ) -> Option<ServerEvent> {
        let reusable = crate::compaction::reusable_cache_tokens_from_usage(
            self.provider.name(),
            input.unwrap_or(0),
            cache_read,
            cache_creation,
        );
        let miss = self.kv_cache_monitor.finish_request(reusable, cache_read);
        // Structured daemon-side usage record for every completed request
        // with reported usage, plus an explicit `usage_not_reported` record
        // when the provider emitted no usage at all. KV_CACHE_USAGE
        // historically existed only in the local TUI, leaving
        // daemon/desktop/swarm-worker sessions with no on-disk cache
        // telemetry. `None` is logged as such (unknown), never normalised
        // to 0; calling this also consumes the pending monitor request so
        // a usage-less ACP turn cannot leak stale pending state into the
        // next request.
        logging::info(&format!(
            "KV_CACHE_USAGE_DAEMON: session={} provider={} model={} input={:?} cache_read={:?} cache_creation={:?} reusable={} miss={} agent_prefix_unchanged={} usage_not_reported={}",
            self.session.id,
            self.kv_cache_provider_identity(),
            self.provider.model(),
            input,
            cache_read,
            cache_creation,
            reusable,
            miss.as_ref().map_or("none", |m| m.reason.id()),
            miss.as_ref().is_some_and(|m| m.prefix_unchanged),
            input.is_none() && cache_read.is_none() && cache_creation.is_none(),
        ));
        let miss = miss?;
        let expected_refresh = matches!(
            miss.reason,
            crate::kv_cache_monitor::MissReason::Compaction
                | crate::kv_cache_monitor::MissReason::DailyRollover
        );
        let label = if expected_refresh {
            "KV_CACHE_REFRESH"
        } else {
            "KV_CACHE_MISS"
        };
        let diagnostic = format!(
            "{label} session={} reason={} harness_caused={} missed={} expected={} read={} agent_prefix_unchanged={} wire={:?} documented={:?} detail={:?}",
            self.session.id,
            miss.reason.id(),
            miss.reason.harness_caused(),
            miss.missed_tokens,
            miss.expected_tokens,
            miss.read_tokens,
            miss.prefix_unchanged,
            miss.wire,
            miss.documented_cause,
            miss.detail,
        );
        if expected_refresh {
            logging::info(&diagnostic);
        } else {
            logging::warn(&diagnostic);
        }
        Some(ServerEvent::KvCacheMiss {
            reason: miss.reason.id().to_string(),
            harness_caused: miss.reason.harness_caused(),
            missed_tokens: miss.missed_tokens,
            expected_tokens: miss.expected_tokens,
            read_tokens: miss.read_tokens,
            message: miss.message(),
            documented_cause: miss.documented_cause,
        })
    }
}
