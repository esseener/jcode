//! Official Antigravity agent transport. Authentication and tools belong to agy.
#![deny(unsafe_code)]
use anyhow::{Context, Result, ensure};
use async_trait::async_trait;
use jcode_message_types::{ContentBlock, Message, Role, StreamEvent, ToolDefinition};
use jcode_provider_antigravity::{CatalogModel, CatalogSnapshot};
use jcode_provider_core::{EventStream, Provider};
use serde_json::{Value, json};
use std::{
    process::Stdio,
    sync::{Arc, RwLock},
    time::{Duration, Instant},
};
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    process::{Child, ChildStdin, ChildStdout},
    sync::{Mutex, mpsc},
};
use tokio_stream::wrappers::ReceiverStream;

mod transport;
use transport::Agent;

#[derive(Clone)]
pub struct AntigravityProvider {
    model: Arc<RwLock<String>>,
    swarm_mode: Arc<RwLock<bool>>,
    catalog: Arc<RwLock<CatalogSnapshot>>,
    refreshed: Arc<RwLock<Option<Instant>>>,
    agent: Arc<Mutex<Option<(String, std::path::PathBuf, Agent)>>>,
    binding: Arc<RwLock<(String, std::path::PathBuf)>>,
    context_lost: Arc<RwLock<std::collections::HashSet<(String, std::path::PathBuf)>>>,
    #[cfg(test)]
    test_command: Option<std::path::PathBuf>,
}
impl Default for AntigravityProvider {
    fn default() -> Self {
        Self::new()
    }
}
impl AntigravityProvider {
    pub fn new() -> Self {
        // Legacy private-API snapshots are deliberately not reused for ACP.
        Self {
            model: Arc::new(RwLock::new(
                jcode_env::var("JCODE_ANTIGRAVITY_MODEL").unwrap_or_else(|_| "default".into()),
            )),
            swarm_mode: Arc::new(RwLock::new(false)),
            catalog: Arc::new(RwLock::new(CatalogSnapshot::default())),
            refreshed: Arc::new(RwLock::new(None)),
            agent: Arc::new(Mutex::new(None)),
            binding: Arc::new(RwLock::new((
                String::new(),
                std::env::current_dir().unwrap_or_else(|_| ".".into()),
            ))),
            context_lost: Arc::new(RwLock::new(std::collections::HashSet::new())),
            #[cfg(test)]
            test_command: None,
        }
    }
    fn effective_model_for_effort(&self) -> String {
        let current = self.model();
        if current.trim().is_empty() || current.eq_ignore_ascii_case("default") {
            self.snapshot()
                .default_model_id
                .unwrap_or_else(|| current)
        } else {
            current
        }
    }
    fn snapshot(&self) -> CatalogSnapshot {
        self.catalog
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }
    fn remember(&self, snapshot: CatalogSnapshot) {
        if !snapshot.models.is_empty() {
            *self.catalog.write().unwrap_or_else(|e| e.into_inner()) = snapshot;
            *self.refreshed.write().unwrap_or_else(|e| e.into_inner()) = Some(Instant::now());
            jcode_base::bus::Bus::global().publish_models_updated();
        }
    }
    async fn start_agent(&self, cwd: &std::path::Path) -> Result<Agent> {
        #[cfg(test)]
        if let Some(path) = &self.test_command {
            return Agent::start_command(jcode_env::tokio_command(path), cwd).await;
        }
        Agent::start(cwd).await
    }
    async fn start_session_agent(&self, cwd: &std::path::Path, app_session: &str) -> Result<Agent> {
        // Unbound discovery/doctor probes must never attach to a user conversation.
        if app_session.is_empty() {
            return self.start_agent(cwd).await;
        }
        #[cfg(test)]
        if let Some(path) = &self.test_command {
            let state = path
                .parent()
                .context("Synthetic ACP executable parent")?
                .join("session-state");
            return Agent::start_command_session(
                jcode_env::tokio_command(path),
                cwd,
                Some(app_session),
                Some(&state),
            )
            .await;
        }
        Agent::start_session(cwd, Some(app_session)).await
    }
    async fn discover(&self) -> Result<CatalogSnapshot> {
        // Discovery never disturbs the ongoing conversation's session.
        let cwd = self
            .binding
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .1
            .clone();
        let agent = self.start_agent(&cwd).await?;
        ensure!(
            !agent.catalog.models.is_empty(),
            "Antigravity ACP advertised no model catalog"
        );
        let snapshot = agent.catalog.clone();
        self.remember(snapshot.clone());
        Ok(snapshot)
    }
    pub async fn resolve_account_for_doctor(&self) -> Result<String> {
        let cwd = self
            .binding
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .1
            .clone();
        let _agent = self.start_agent(&cwd).await?;
        // ACP does not advertise account identity. Never read legacy OAuth tokens.
        Ok(String::new())
    }
    pub async fn fetch_live_model_ids_for_doctor(&self) -> Result<Vec<String>> {
        Ok(self
            .discover()
            .await?
            .models
            .into_iter()
            .map(|m| m.id)
            .collect())
    }
    pub async fn fetch_catalog_snapshot_for_usage(&self) -> Result<CatalogSnapshot> {
        self.discover().await
    }
}

fn latest_task(messages: &[Message]) -> Result<Vec<Value>> {
    let message = messages
        .iter()
        .rev()
        .find(|m| m.role == Role::User)
        .context("Antigravity requires a user task")?;
    let mut prompt = Vec::new();
    for block in &message.content {
        match block {
            ContentBlock::Text { text, .. } => {
                if !text.trim().is_empty() {
                    prompt.push(json!({"type":"text", "text":text}));
                }
            }
            ContentBlock::Image { media_type, data } => {
                ensure!(
                    media_type.starts_with("image/") && !data.is_empty(),
                    "ACP image needs an image MIME type and base64 data"
                );
                prompt.push(json!({"type":"image", "mimeType":media_type, "data":data}));
            }
            _ => anyhow::bail!(
                "Antigravity ACP supports text and image user input, not this attachment type"
            ),
        }
    }
    ensure!(
        !prompt.is_empty(),
        "Antigravity requires a text or image user task"
    );
    ensure!(
        serde_json::to_vec(&prompt)?.len() <= transport::MAX_PROMPT_BYTES,
        "Antigravity ACP prompt exceeds 24 MiB limit"
    );
    Ok(prompt)
}

#[async_trait]
impl Provider for AntigravityProvider {
    fn supports_image_input(&self) -> bool {
        // The runtime's negotiated capability is checked again before sending.
        true
    }
    fn owns_agent_loop(&self) -> bool {
        true
    }
    fn set_session_id(&self, session_id: &str) {
        let mut binding = self.binding.write().unwrap_or_else(|e| e.into_inner());
        if binding.0 != session_id {
            binding.0 = session_id.into();
        }
    }
    fn set_working_dir(&self, cwd: &std::path::Path) {
        self.binding.write().unwrap_or_else(|e| e.into_inner()).1 = cwd.to_path_buf();
    }
    async fn complete(
        &self,
        messages: &[Message],
        _tools: &[ToolDefinition],
        _system: &str,
        _resume: Option<&str>,
    ) -> Result<EventStream> {
        let task = latest_task(messages)?;
        let provider = self.clone();
        let model = self.model();
        let mut binding = self
            .binding
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        binding.1 = binding
            .1
            .canonicalize()
            .context("Resolve Antigravity working directory")?;
        ensure!(
            !self
                .context_lost
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .contains(&binding),
            "Antigravity ACP conversation context was lost after cancellation or transport failure and this agent does not advertise loadSession. Start a new Jcode session or use an agent supporting session/load"
        );
        let (tx, rx) = mpsc::channel(64);
        tokio::spawn(async move {
            let mut slot =
                tokio::select! { _ = tx.closed() => return, slot = provider.agent.lock() => slot };
            if provider
                .context_lost
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .contains(&binding)
            {
                let _ = tx.send(Err(anyhow::anyhow!("Antigravity ACP context was lost and this agent does not advertise loadSession. Start a new Jcode session or use an agent supporting session/load"))).await;
                return;
            }
            if slot
                .as_ref()
                .is_some_and(|(session, cwd, _)| session != &binding.0 || cwd != &binding.1)
            {
                // A binding switch drops the live ACP process. When the old
                // agent cannot be restored via session/load the previous
                // binding is pinned in context_lost below; either way make
                // the switch visible instead of silently restarting cold.
                let _ = tx
                    .send(Ok(StreamEvent::StatusDetail {
                        detail: "Antigravity ACP session switched (session or working directory changed); previous live session dropped"
                            .into(),
                    }))
                    .await;
                if let Some((session, cwd, _)) =
                    slot.as_ref().filter(|(_, _, agent)| !agent.can_restore)
                {
                    provider
                        .context_lost
                        .write()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert((session.clone(), cwd.clone()));
                }
                *slot = None;
            }
            let mut prompt_started = false;
            let result = tokio::select! {
                _ = tx.closed() => {
                    if slot.as_ref().is_some_and(|(_, _, agent)| !agent.can_restore) { provider.context_lost.write().unwrap_or_else(|e| e.into_inner()).insert(binding.clone()); }
                    *slot = None; return;
                }
                result = async {
                    if slot.is_none() {
                        let agent = provider.start_session_agent(&binding.1, &binding.0).await?;
                        if provider.snapshot().models.is_empty() { provider.remember(agent.catalog.clone()); }
                        *slot = Some((binding.0.clone(), binding.1.clone(), agent));
                    }
                    let (_, _, agent) = slot.as_mut().context("Missing ACP agent")?;
                    agent.validate_prompt(&task)?;
                    tx.send(Ok(StreamEvent::ConnectionType {
                        connection: "acp".into(),
                    }))
                    .await
                    .context("ACP stream closed")?;
                    prompt_started = true;
                    agent.prompt(&model, &task, &tx).await
                } => result
            };
            if let Err(error) = result {
                if slot.is_some()
                    && (!prompt_started || error.is::<transport::ServiceUnavailable>())
                {
                    // Local rejection or a complete 503 RPC response leaves the transport usable.
                    // Retain it even when the server cannot load old sessions.
                    let _ = tx.send(Err(error)).await;
                    return;
                }
                if slot
                    .as_ref()
                    .is_some_and(|(_, _, agent)| !agent.can_restore)
                {
                    provider
                        .context_lost
                        .write()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(binding);
                }
                *slot = None;
                let _ = tx.send(Err(error)).await;
            }
        });
        Ok(Box::pin(ReceiverStream::new(rx)))
    }
    async fn complete_split(
        &self,
        messages: &[Message],
        tools: &[ToolDefinition],
        _static: &str,
        _dynamic: &str,
        resume: Option<&str>,
    ) -> Result<EventStream> {
        self.complete(messages, tools, "", resume).await
    }
    fn name(&self) -> &'static str {
        "antigravity"
    }
    fn model(&self) -> String {
        self.model.read().unwrap_or_else(|e| e.into_inner()).clone()
    }
    fn set_model(&self, model: &str) -> Result<()> {
        let model = jcode_provider_core::strip_own_model_prefix(model, "antigravity:");
        ensure!(
            !model.trim().is_empty(),
            "Antigravity model cannot be empty"
        );
        *self.swarm_mode.write().unwrap_or_else(|e| e.into_inner()) = false;
        *self.model.write().unwrap_or_else(|e| e.into_inner()) = model.into();
        Ok(())
    }
    fn reasoning_effort(&self) -> Option<String> {
        let effective = self.effective_model_for_effort();
        if *self.swarm_mode.read().unwrap_or_else(|e| e.into_inner())
            && !self.available_efforts().is_empty()
        {
            return Some("swarm".into());
        }
        jcode_provider_core::split_antigravity_model_effort(&effective)
            .map(|(_, effort)| effort.to_string())
    }
    fn set_reasoning_effort(&self, effort: &str) -> Result<()> {
        let requested = effort.trim().to_ascii_lowercase();
        if requested.is_empty() || matches!(requested.as_str(), "default" | "auto") {
            *self.swarm_mode.write().unwrap_or_else(|e| e.into_inner()) = false;
            if let Some(default_id) = self.snapshot().default_model_id {
                *self.model.write().unwrap_or_else(|e| e.into_inner()) = default_id;
            }
            return Ok(());
        }
        let available = self.available_efforts();
        ensure!(
            !available.is_empty(),
            "Current Antigravity model '{}' does not expose reasoning effort variants",
            self.effective_model_for_effort()
        );
        ensure!(
            available.iter().any(|candidate| *candidate == requested),
            "Unsupported Antigravity reasoning effort '{}'; expected {}",
            effort,
            available.join("|")
        );
        let effective = self.effective_model_for_effort();
        let (base, _) = jcode_provider_core::split_antigravity_model_effort(&effective)
            .with_context(|| {
                format!(
                    "Antigravity model '{effective}' does not map reasoning effort via model suffix"
                )
            })?;
        let target_effort = if requested == "swarm" {
            jcode_base::prompt::swarm_root_reasoning_effort(&requested)
                .filter(|candidate| available.iter().any(|entry| entry == candidate))
                .or_else(|| {
                    available
                        .iter()
                        .rev()
                        .copied()
                        .find(|candidate| *candidate != "swarm")
                })
                .context("Antigravity swarm mode requires a sibling effort model")?
        } else {
            requested.as_str()
        };
        let target_model = self
            .snapshot()
            .models
            .iter()
            .find_map(|entry| {
                let (candidate_base, candidate_effort) =
                    jcode_provider_core::split_antigravity_model_effort(&entry.id)?;
                (candidate_base.eq_ignore_ascii_case(base) && candidate_effort == target_effort)
                    .then(|| entry.id.clone())
            })
            .unwrap_or_else(|| format!("{base}-{target_effort}"));
        // Switching effort updates the selected ACP model ID without dropping
        // the live ACP subprocess/session; the next prompt sends session/set_model.
        *self.swarm_mode.write().unwrap_or_else(|e| e.into_inner()) = requested == "swarm";
        *self.model.write().unwrap_or_else(|e| e.into_inner()) = target_model;
        Ok(())
    }
    fn available_efforts(&self) -> Vec<&'static str> {
        let effective = self.effective_model_for_effort();
        let snapshot = self.snapshot();
        if !snapshot.models.is_empty() {
            return jcode_provider_core::antigravity_efforts_from_catalog(
                &effective,
                snapshot.models.iter().map(|m| m.id.as_str()),
            );
        }
        jcode_provider_core::inferred_reasoning_efforts(Some("antigravity"), Some(&effective))
    }
    fn handles_tools_internally(&self) -> bool {
        true
    }
    fn transport(&self) -> Option<String> {
        Some("acp".into())
    }
    fn available_models(&self) -> Vec<&'static str> {
        vec!["default"]
    }
    fn available_models_display(&self) -> Vec<String> {
        let mut ids: Vec<_> = self.snapshot().models.into_iter().map(|m| m.id).collect();
        if !ids.contains(&self.model()) {
            ids.push(self.model());
        }
        ids
    }
    fn available_models_for_switching(&self) -> Vec<String> {
        self.available_models_display()
    }
    fn model_routes(&self) -> Vec<jcode_provider_core::ModelRoute> {
        self.available_models_display()
            .into_iter()
            .map(|model| jcode_provider_core::ModelRoute {
                model,
                provider: "Antigravity".into(),
                api_method: "acp".into(),
                available: true,
                detail: "Official agy agent".into(),
                usage: None,
                cheapness: None,
            })
            .collect()
    }
    async fn prefetch_models(&self) -> Result<()> {
        if self
            .refreshed
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .is_some_and(|t| t.elapsed() < Duration::from_secs(300))
        {
            return Ok(());
        }
        self.discover().await.map(|_| ())
    }
    async fn refresh_model_catalog(
        &self,
    ) -> Result<jcode_provider_core::ModelCatalogRefreshSummary> {
        let before = self.available_models_display();
        let routes = self.model_routes();
        self.discover().await?;
        Ok(jcode_provider_core::summarize_model_catalog_refresh(
            before,
            self.available_models_display(),
            routes,
            self.model_routes(),
        ))
    }
    fn on_auth_changed(&self) {
        let provider = self.clone();
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn(async move {
                let _ = provider.discover().await;
            });
        }
    }
    fn fork(&self) -> Arc<dyn Provider> {
        Arc::new(Self {
            model: Arc::new(RwLock::new(self.model())),
            swarm_mode: Arc::new(RwLock::new(
                *self.swarm_mode.read().unwrap_or_else(|e| e.into_inner()),
            )),
            catalog: self.catalog.clone(),
            refreshed: self.refreshed.clone(),
            agent: Arc::new(Mutex::new(None)),
            binding: Arc::new(RwLock::new(
                self.binding
                    .read()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone(),
            )),
            context_lost: Arc::new(RwLock::new(std::collections::HashSet::new())),
            #[cfg(test)]
            test_command: self.test_command.clone(),
        })
    }
}

#[cfg(test)]
#[path = "antigravity_tests.rs"]
mod antigravity_tests;

#[cfg(all(test, unix))]
mod session_restore_tests;
