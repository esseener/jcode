//! Model catalog refresh fanout across runtime slots and compatible profiles.
use super::*;

async fn refresh_child_catalog(provider: &dyn Provider, force: bool) -> Result<()> {
    if force {
        provider.refresh_model_catalog().await.map(|_| ())
    } else {
        provider.prefetch_models().await
    }
}

impl MultiProvider {
    /// Hot-sync user-defined `[providers.<name>]` OpenAI-compatible profiles
    /// from the latest config into `openai_compatible_profiles`.
    ///
    /// Runs on forced refresh so a provider added or edited mid-session in
    /// `config.toml` gains a live runtime (which then fetches its `/models`
    /// catalog during the fanout below) without a restart. Deleted profiles
    /// are removed, edits replace the runtime so URL/key/static-models and
    /// in-memory catalog TTL state reset, and the previous model selection is
    /// preserved on the replacement when there was one. Built-in compatible
    /// profiles and the Grok Build subscription runtime are never removed.
    fn sync_named_openai_compatible_profiles_from_config(&self) {
        let cfg = crate::config::config();
        let desired: Vec<(String, crate::config::NamedProviderConfig)> = cfg
            .providers
            .iter()
            .filter(|(_, profile)| {
                !matches!(
                    profile.provider_type,
                    crate::config::NamedProviderType::AnthropicCompatible
                )
            })
            .map(|(name, profile)| (name.clone(), profile.clone()))
            .collect();
        let desired_ids: std::collections::HashSet<&str> =
            desired.iter().map(|(name, _)| name.as_str()).collect();
        let builtin_ids: std::collections::HashSet<String> =
            crate::provider_catalog::openai_compatible_profiles()
                .iter()
                .map(|profile| profile.id.to_string())
                .chain(std::iter::once(GROK_BUILD_PROFILE_ID.to_string()))
                .collect();

        let registry = ProviderRegistry::new(self);
        let is_named_runtime = |provider: &dyn Provider, id: &str| {
            provider
                .direct_openai_compatible_route_parts()
                .map(|(_provider, api_method, _detail)| {
                    api_method == format!("openai-compatible:{id}")
                })
                .unwrap_or(false)
        };
        let existing_openrouter = registry.real_openrouter();
        let openrouter_named_id = existing_openrouter.as_deref().and_then(|provider| {
            let (_label, api_method, _detail) = provider.direct_openai_compatible_route_parts()?;
            let id = api_method.strip_prefix("openai-compatible:")?;
            (!id.is_empty() && !builtin_ids.contains(id)).then(|| id.to_string())
        });

        // If `self.openrouter` holds a startup named profile (e.g. `default_provider = "magpie"`)
        // that was removed from config.toml (or switched away from openai-compatible), clear it
        // so stale static routes are not retained.
        if let Some(id) = openrouter_named_id.as_deref()
            && !desired_ids.contains(id)
        {
            registry.replace_real_openrouter(None);
            crate::logging::info(&format!(
                "Cleared startup OpenRouter slot for deleted provider profile '{id}' during catalog refresh"
            ));
        }

        // Remove runtimes for profiles deleted from config.toml. Only entries
        // that are recognizably named-profile runtimes are dropped, so
        // built-in profiles installed on demand are left untouched.
        let existing: Vec<(String, Arc<dyn Provider>)> = self
            .openai_compatible_profiles
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .iter()
            .map(|(id, provider)| (id.clone(), Arc::clone(provider)))
            .collect();
        for (id, existing_runtime) in existing {
            if desired_ids.contains(id.as_str())
                || builtin_ids.contains(&id)
                || !is_named_runtime(existing_runtime.as_ref(), &id)
            {
                continue;
            }
            registry.remove_compatible_profile(&id);
            if registry.active_compatible_profile_id().as_deref() == Some(id.as_str()) {
                registry.clear_active_compatible_profile();
            }
            crate::logging::info(&format!(
                "Removed OpenAI-compatible profile '{id}' deleted from config during catalog refresh"
            ));
        }

        // Add or replace runtimes for every currently configured profile.
        let active_compat_id = registry.active_compatible_profile_id();
        for (name, profile_config) in desired {
            let matches_openrouter = openrouter_named_id.as_deref() == Some(name.as_str());
            match external::instantiate_openrouter_runtime(
                external::OpenRouterRuntimeSpec::NamedProfile {
                    name: name.clone(),
                    config: profile_config,
                },
            ) {
                Ok(runtime) => {
                    let preserved_model = if active_compat_id.as_deref() == Some(name.as_str()) {
                        registry
                            .compatible_profile(&name)
                            .filter(|existing| is_named_runtime(existing.as_ref(), &name))
                            .map(|existing| existing.model())
                            .or_else(|| {
                                matches_openrouter
                                    .then(|| existing_openrouter.as_deref().map(Provider::model))
                                    .flatten()
                            })
                    } else if matches_openrouter {
                        existing_openrouter
                            .as_deref()
                            .map(Provider::model)
                            .or_else(|| {
                                registry
                                    .compatible_profile(&name)
                                    .filter(|existing| is_named_runtime(existing.as_ref(), &name))
                                    .map(|existing| existing.model())
                            })
                    } else {
                        registry
                            .compatible_profile(&name)
                            .filter(|existing| is_named_runtime(existing.as_ref(), &name))
                            .map(|existing| existing.model())
                    };
                    if let Some(model) = preserved_model
                        && !model.trim().is_empty()
                    {
                        let _ = runtime.set_model(&model);
                    }
                    if matches_openrouter {
                        registry.replace_real_openrouter(Some(Arc::clone(&runtime)));
                    }
                    registry.install_compatible_profile(name, runtime);
                }
                Err(err) => {
                    crate::logging::warn(&format!(
                        "Failed to hot-sync provider profile '{name}' during catalog refresh: {err}"
                    ));
                    if matches_openrouter {
                        registry.replace_real_openrouter(None);
                    }
                    if let Some(existing_runtime) = registry.compatible_profile(&name)
                        && is_named_runtime(existing_runtime.as_ref(), &name)
                    {
                        registry.remove_compatible_profile(&name);
                        if registry.active_compatible_profile_id().as_deref() == Some(name.as_str())
                        {
                            registry.clear_active_compatible_profile();
                        }
                    }
                }
            }
        }
    }

    pub(super) async fn refresh_catalogs(&self, force: bool) -> Result<()> {
        // Live config.toml edits (`[providers.<name>]`, hidden providers, ...)
        // must be visible to route building and to the fanout below, which
        // reads `crate::config::config()` snapshots.
        crate::config::Config::invalidate_cache();
        self.invalidate_routes_memo_globally();
        if force {
            self.sync_named_openai_compatible_profiles_from_config();
        }
        let anthropic = self.anthropic_provider();
        let openai = self.openai_provider();
        let openrouter = self.openrouter_provider();
        let copilot = self
            .copilot_api
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        let antigravity = self.antigravity_provider();
        let gemini = self.gemini_provider();
        let cursor = self.cursor_provider();
        let bedrock = self.bedrock_provider();
        // Compatible profiles (including Grok Build) have independent catalogs
        // and do not occupy the OpenRouter slot. Skip any profile sharing the
        // exact same runtime Arc already refreshed in `openrouter`.
        let compatible_profiles: Vec<_> = self
            .openai_compatible_profiles
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .iter()
            .filter(|(_, provider)| {
                !openrouter
                    .as_ref()
                    .is_some_and(|active_or| Arc::ptr_eq(active_or, provider))
            })
            .map(|(id, provider)| (id.clone(), Arc::clone(provider)))
            .collect();

        let (
            anthropic_result,
            openai_result,
            openrouter_result,
            copilot_result,
            antigravity_result,
            gemini_result,
            cursor_result,
            bedrock_result,
            compatible_results,
        ) = tokio::join!(
            async {
                match anthropic {
                    Some(provider) => refresh_child_catalog(provider.as_ref(), force).await,
                    None => Ok(()),
                }
            },
            async {
                match openai {
                    Some(provider) => refresh_child_catalog(provider.as_ref(), force).await,
                    None => Ok(()),
                }
            },
            async {
                match openrouter {
                    Some(provider) => refresh_child_catalog(provider.as_ref(), force).await,
                    None => Ok(()),
                }
            },
            async {
                match copilot {
                    Some(provider) => refresh_child_catalog(provider.as_ref(), force).await,
                    None => Ok(()),
                }
            },
            async {
                match antigravity {
                    Some(provider) => refresh_child_catalog(provider.as_ref(), force).await,
                    None => Ok(()),
                }
            },
            async {
                match gemini {
                    Some(provider) => refresh_child_catalog(provider.as_ref(), force).await,
                    None => Ok(()),
                }
            },
            async {
                match cursor {
                    Some(provider) => refresh_child_catalog(provider.as_ref(), force).await,
                    None => Ok(()),
                }
            },
            async {
                match bedrock {
                    Some(provider) => refresh_child_catalog(provider.as_ref(), force).await,
                    None => Ok(()),
                }
            },
            futures::future::join_all(compatible_profiles.into_iter().map(
                |(id, provider)| async move {
                    (id, refresh_child_catalog(provider.as_ref(), force).await)
                }
            )),
        );

        let active_provider = self.active_provider();
        let mut errors = Vec::new();
        let mut optional_errors = Vec::new();
        let active_profile = ProviderRegistry::new(self).active_compatible_profile_id();
        for (id, result) in compatible_results {
            if let Err(err) = result {
                let message = format!("{id}: {err}");
                if active_profile.as_deref() == Some(id.as_str()) {
                    errors.push(message);
                } else {
                    optional_errors.push(message);
                }
            }
        }
        for (provider_name, result) in [
            ("anthropic", anthropic_result),
            ("openai", openai_result),
            ("openrouter", openrouter_result),
            ("copilot", copilot_result),
            ("antigravity", antigravity_result),
            ("gemini", gemini_result),
            ("cursor", cursor_result),
            ("bedrock", bedrock_result),
        ] {
            if let Err(err) = result {
                let is_active = (provider_name != "openrouter" || active_profile.is_none())
                    && matches!(
                        (active_provider, provider_name),
                        (ActiveProvider::Claude, "anthropic" | "claude")
                            | (ActiveProvider::OpenAI, "openai")
                            | (ActiveProvider::OpenRouter, "openrouter")
                            | (ActiveProvider::Copilot, "copilot")
                            | (ActiveProvider::Antigravity, "antigravity")
                            | (ActiveProvider::Gemini, "gemini")
                            | (ActiveProvider::Cursor, "cursor")
                            | (ActiveProvider::Bedrock, "bedrock")
                    );
                if !is_active || matches!(provider_name, "bedrock") {
                    optional_errors.push(format!("{provider_name}: {err}"));
                } else {
                    errors.push(format!("{provider_name}: {err}"));
                }
            }
        }

        if !optional_errors.is_empty() {
            crate::logging::warn(&format!(
                "Optional model catalog refresh failed: {}",
                optional_errors.join("; ")
            ));
        }

        // Bedrock's built-in default is a 2024 model; once its catalog (live
        // or cached) is known, land on the newest usable Claude flagship.
        if let Some(bedrock) = self.bedrock_provider() {
            promote_bedrock_placeholder_default(&bedrock);
        }

        // Other providers may have refreshed successfully even if the active
        // provider failed. Never retain a stale memo after partial success.
        self.invalidate_routes_memo_globally();
        if !errors.is_empty() {
            return Err(anyhow!("{}", errors.join("; ")));
        }
        Ok(())
    }
}
