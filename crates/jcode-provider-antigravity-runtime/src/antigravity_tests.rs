use super::*;
#[cfg(unix)]
use tokio_stream::StreamExt;

/// Single lock shared by every test in this module that mutates process-wide
/// environment (`JCODE_HOME`/`HOME`/`JCODE_ANTIGRAVITY_MODEL`) or the global
/// config cache, so those tests can never race each other.
static ENV_TEST_LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();

fn env_test_lock() -> std::sync::MutexGuard<'static, ()> {
    ENV_TEST_LOCK
        .get_or_init(|| std::sync::Mutex::new(()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[test]
fn discovers_future_models_in_both_protocol_shapes() {
    for value in [
        json!({"models":{"currentModelId":"future-2099","availableModels":[{"modelId":"future-2099","name":"Future"}]}}),
        json!({"configOptions":[{"id":"agent-model","category":"model","currentValue":"future-2099","options":[{"group":"Future","options":[{"value":"future-2099","name":"Future"}]}]}]}),
    ] {
        let (snapshot, _) = transport::catalog(&value).unwrap();
        assert_eq!(snapshot.models[0].id, "future-2099");
        let provider = AntigravityProvider::new();
        provider.remember(snapshot);
        assert!(
            provider
                .available_models_for_switching()
                .contains(&"future-2099".into())
        );
        assert!(
            provider
                .model_routes()
                .iter()
                .any(|r| r.model == "future-2099" && r.api_method == "acp")
        );
    }
}
#[test]
fn malformed_catalog_cannot_replace_last_good() {
    let provider = AntigravityProvider::new();
    let (good, _) =
        transport::catalog(&json!({"models":{"availableModels":[{"modelId":"future-2099"}]}}))
            .unwrap();
    provider.remember(good.clone());
    assert!(transport::catalog(&json!({"models":{"availableModels":[{}]}})).is_err());
    provider.remember(CatalogSnapshot::default());
    assert_eq!(provider.snapshot(), good);
}
#[tokio::test]
async fn cached_prefetch_does_not_launch_agent_and_fork_is_isolated() {
    let provider = AntigravityProvider::new();
    let (good, _) =
        transport::catalog(&json!({"models":{"availableModels":[{"modelId":"future-2099"}]}}))
            .unwrap();
    provider.remember(good);
    provider.prefetch_models().await.unwrap();
    let fork = provider.fork();
    fork.set_model("antigravity:future-2099").unwrap();
    assert_ne!(provider.model(), fork.model());
    assert!(provider.agent.lock().await.is_none());
    assert!(provider.handles_tools_internally());
}
#[tokio::test]
async fn rpc_streams_only_agent_text_and_retains_transport_across_turns() {
    let (client, server) = tokio::io::duplex(8192);
    let (cr, cw) = tokio::io::split(client);
    let (sr, mut sw) = tokio::io::split(server);
    let server = tokio::spawn(async move {
        let mut reader = BufReader::new(sr);
        for id in 1..=2 {
            let mut line = String::new();
            reader.read_line(&mut line).await.unwrap();
            let req: Value = serde_json::from_str(&line).unwrap();
            assert_eq!(req["method"], "session/prompt");
            assert_eq!(req["params"]["sessionId"], "own-session");
            assert_eq!(
                req["params"]["prompt"],
                json!([{"type":"text","text":format!("task {id}")}])
            );
            for (session, kind, text) in [
                ("other", "agent_message_chunk", "wrong"),
                ("own-session", "agent_thought_chunk", "private"),
                ("own-session", "tool_call", "tool"),
                ("own-session", "tool_call_update", "done"),
                ("own-session", "agent_message_chunk", "hello"),
            ] {
                let event = json!({"jsonrpc":"2.0","method":"session/update","params":{"sessionId":session,"update":{"sessionUpdate":kind,"toolCallId":"42","title":(kind == "tool_call").then_some("Read file"),"content":{"type":"text","text":text}}}});
                sw.write_all(format!("{event}\n").as_bytes()).await.unwrap();
            }
            for (session, used) in [
                ("other", json!(800)),
                ("own-session", json!("malformed")),
                ("own-session", json!(123)),
            ] {
                let event = json!({"jsonrpc":"2.0","method":"session/update","params":{"sessionId":session,"update":{"sessionUpdate":"usage_update","used":used,"size":1000}}});
                sw.write_all(format!("{event}\n").as_bytes()).await.unwrap();
            }
            let response = json!({"jsonrpc":"2.0","id":id,"result":{"stopReason":"end_turn"}});
            sw.write_all(format!("{response}\n").as_bytes())
                .await
                .unwrap();
        }
    });
    let mut rpc = transport::Rpc::new(cr, cw);
    let (tx, mut rx) = mpsc::channel(8);
    for id in 1..=2 {
        let response = rpc.request("session/prompt", json!({"sessionId":"own-session","prompt":[{"type":"text","text":format!("task {id}")}]}), Some("own-session"), Some(&tx)).await.unwrap();
        assert_eq!(response["stopReason"], "end_turn");
        assert!(matches!(
            rx.recv().await.unwrap().unwrap(),
            StreamEvent::StatusDetail { detail } if detail.contains("Read file")
        ));
        assert!(
            matches!(rx.recv().await.unwrap().unwrap(), StreamEvent::StatusDetail { detail } if detail.contains("Read file"))
        );
        assert!(
            matches!(rx.recv().await.unwrap().unwrap(), StreamEvent::TextDelta(s) if s == "hello")
        );
        assert!(
            matches!(rx.recv().await.unwrap().unwrap(), StreamEvent::StatusDetail { detail } if detail == "Antigravity context: 123/1000 tokens")
        );
        assert!(rx.try_recv().is_err());
    }
    server.await.unwrap();
}
#[tokio::test]
async fn malformed_rpc_errors_do_not_echo_secrets() {
    for bytes in [
        "",
        "not-json\n",
        "{}\n",
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"error\":{\"code\":-1,\"data\":\"secret\"}}\n",
    ] {
        let mut rpc = transport::Rpc::new(bytes.as_bytes(), tokio::io::sink());
        let error = rpc
            .request("initialize", json!({}), None, None)
            .await
            .unwrap_err();
        assert!(!error.to_string().contains("secret"));
    }
}
#[tokio::test]
async fn rejects_oversized_line_and_stalled_request_is_cancellable() {
    let bytes = vec![b'x'; 1024 * 1024 + 1];
    let mut rpc = transport::Rpc::new(bytes.as_slice(), tokio::io::sink());
    assert!(
        rpc.request("initialize", json!({}), None, None)
            .await
            .unwrap_err()
            .to_string()
            .contains("size limit")
    );
    let (client, _server) = tokio::io::duplex(8192);
    let (r, w) = tokio::io::split(client);
    let mut rpc = transport::Rpc::new(r, w);
    assert!(
        tokio::time::timeout(
            Duration::from_millis(10),
            rpc.request("initialize", json!({}), None, None)
        )
        .await
        .is_err()
    );
}
#[tokio::test]
async fn complete_rejects_empty_history_without_launching_agent() {
    let provider = AntigravityProvider::new();
    assert!(
        provider
            .complete(&[], &[], "never send", None)
            .await
            .is_err()
    );
}

#[cfg(unix)]
fn synthetic_agent(config: bool) -> (tempfile::TempDir, AntigravityProvider) {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let script = dir.path().join("agy-synthetic");
    std::fs::write(&script, r##"#!/usr/bin/env python3
import json, os, pathlib, sys, time
root = pathlib.Path(__file__).parent
with (root/'launches').open('a') as f: f.write(str(os.getpid())+'\n')
def send(v): print(json.dumps(v), flush=True)
for line in sys.stdin:
    req = json.loads(line)
    with (root/'requests').open('a') as f: f.write(json.dumps(req)+'\n')
    method, p = req['method'], req['params']
    result = {}
    if method == 'initialize':
        assert p['clientCapabilities'] == {}
        result = {'protocolVersion':1, 'agentCapabilities': {'promptCapabilities': {'image': (root/'images').exists()}}}
    elif method == 'session/new':
        assert p['mcpServers'] == []
        model = (root/'model').read_text()
        result = {'sessionId':str(os.getpid())}
        if (root/'broken').exists():
            result['models'] = {'availableModels':[{}]}
        elif (root/'config').exists():
            result['configOptions'] = [{'id':'agent-model','category':'model','type':'select','currentValue':model,'options':[{'value':model,'name':'Future'}]}]
        else:
            result['models'] = {'currentModelId':model,'availableModels':[{'modelId':model,'name':'Future'}]}
    elif method == 'session/prompt':
        if (root/'images').exists():
            assert p['prompt'] == [{'type':'image','mimeType':'image/png','data':'c3ludGhldGlj'}, {'type':'text','text':'inspect'}]
            text = 'image accepted'
        else:
            assert len(p['prompt']) == 1 and p['prompt'][0]['type'] == 'text'
            text = p['prompt'][0]['text']
        send({'jsonrpc':'2.0','method':'session/update','params':{'sessionId':p['sessionId'],'update':{'sessionUpdate':'agent_message_chunk','content':{'type':'text','text':text}}}})
        if text == 'stall':
            while True: time.sleep(60)
        result = {'stopReason':'end_turn'}
    elif method == 'session/set_config_option':
        assert p['configId'] == 'agent-model'
    elif method != 'session/set_model':
        raise AssertionError(method)
    send({'jsonrpc':'2.0','id':req['id'],'result':result})
"##).unwrap();
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o700)).unwrap();
    std::fs::write(dir.path().join("model"), "future-2099").unwrap();
    if config {
        std::fs::write(dir.path().join("config"), "").unwrap();
    }
    let mut provider = AntigravityProvider::new();
    provider.set_model("default").unwrap();
    provider.test_command = Some(script);
    provider.set_working_dir(dir.path());
    provider.set_session_id("app-session-one");
    (dir, provider)
}

#[cfg(unix)]
#[tokio::test]
async fn subprocess_preserves_session_ignores_jcode_inputs_and_switches_models() {
    for config in [false, true] {
        let (dir, provider) = synthetic_agent(config);
        for task in ["first", "second", "third"] {
            let messages = [
                Message::user("old history must not be replayed"),
                Message::user(task),
            ];
            let mut stream = provider
                .complete_split(
                    &messages,
                    &[],
                    "secret static",
                    "secret dynamic",
                    Some("not-acp-session"),
                )
                .await
                .unwrap();
            assert!(matches!(
                stream.next().await.unwrap().unwrap(),
                StreamEvent::ConnectionType { connection } if connection == "acp"
            ));
            assert!(
                matches!(stream.next().await.unwrap().unwrap(), StreamEvent::TextDelta(s) if s == task)
            );
            // The synthetic agent reports no usage block, so a StatusDetail
            // ("cache telemetry unknown, not zero") precedes MessageEnd.
            loop {
                match stream.next().await.unwrap().unwrap() {
                    StreamEvent::MessageEnd { .. } => break,
                    StreamEvent::StatusDetail { detail } => {
                        assert!(detail.contains("no per-turn usage"), "{detail}");
                    }
                    other => panic!("unexpected event {other:?}"),
                }
            }
            assert!(stream.next().await.is_none());
            provider
                .set_model(if task == "first" {
                    "future-2099-choice"
                } else {
                    "default"
                })
                .unwrap();
        }
        let log = std::fs::read_to_string(dir.path().join("requests")).unwrap();
        assert!(!log.contains("secret"));
        assert!(!log.contains("old history"));
        assert_eq!(
            std::fs::read_to_string(dir.path().join("launches"))
                .unwrap()
                .lines()
                .count(),
            1
        );
        assert!(log.contains(if config {
            "session/set_config_option"
        } else {
            "session/set_model"
        }));
        let fork = provider.fork();
        fork.set_session_id("fork-app-session");
        let mut stream = fork
            .complete(&[Message::user("fork")], &[], "", None)
            .await
            .unwrap();
        while let Some(event) = stream.next().await {
            event.unwrap();
        }
        assert_eq!(
            std::fs::read_to_string(dir.path().join("launches"))
                .unwrap()
                .lines()
                .count(),
            2
        );
    }
}

#[cfg(unix)]
#[tokio::test]
async fn forced_refresh_bypasses_fresh_cache_and_failure_keeps_last_good() {
    let (dir, provider) = synthetic_agent(true);
    provider.prefetch_models().await.unwrap();
    std::fs::write(dir.path().join("model"), "future-2100").unwrap();
    provider.prefetch_models().await.unwrap();
    assert!(
        !provider
            .available_models_display()
            .contains(&"future-2100".into())
    );
    provider.refresh_model_catalog().await.unwrap();
    assert!(
        provider
            .available_models_for_switching()
            .contains(&"future-2100".into())
    );
    assert!(
        provider
            .model_routes()
            .iter()
            .any(|r| r.model == "future-2100")
    );
    let good = provider.snapshot();
    std::fs::write(dir.path().join("broken"), "").unwrap();
    assert!(provider.refresh_model_catalog().await.is_err());
    assert_eq!(provider.snapshot(), good);
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn dropping_stream_kills_stalled_process_and_releases_session_mutex() {
    let (dir, provider) = synthetic_agent(false);
    let mut stream = provider
        .complete(&[Message::user("stall")], &[], "", None)
        .await
        .unwrap();
    assert!(matches!(
        stream.next().await.unwrap().unwrap(),
        StreamEvent::ConnectionType { connection } if connection == "acp"
    ));
    assert!(matches!(
        stream.next().await.unwrap().unwrap(),
        StreamEvent::TextDelta(_)
    ));
    let pid = std::fs::read_to_string(dir.path().join("launches")).unwrap();
    let proc = std::path::PathBuf::from(format!("/proc/{}", pid.trim()));
    drop(stream);
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if !proc.exists() && provider.agent.lock().await.is_none() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("stream drop must kill/reap ACP and release worker");
    assert!(
        provider
            .complete(&[Message::user("must not silently restart")], &[], "", None)
            .await
            .is_err()
    );
    provider.set_session_id("new-app-session-after-cancel");
    let mut stream = provider
        .complete(&[Message::user("restarted")], &[], "", None)
        .await
        .unwrap();
    while let Some(event) = stream.next().await {
        event.unwrap();
    }
    assert_eq!(
        std::fs::read_to_string(dir.path().join("launches"))
            .unwrap()
            .lines()
            .count(),
        2
    );
}

#[tokio::test]
async fn native_permission_denial_is_visible_without_jcode_tool_events() {
    let bytes = concat!(
        "{\"jsonrpc\":\"2.0\",\"id\":\"permission\",\"method\":\"session/request_permission\",\"params\":{}}\n",
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{\"stopReason\":\"end_turn\"}}\n"
    );
    let mut output = Vec::new();
    let mut rpc = transport::Rpc::new(bytes.as_bytes(), &mut output);
    let (tx, mut rx) = mpsc::channel(8);
    rpc.request("session/prompt", json!({}), Some("own"), Some(&tx))
        .await
        .unwrap();
    assert!(
        matches!(rx.recv().await.unwrap().unwrap(), StreamEvent::StatusDetail { detail } if detail.contains("permission request declined"))
    );
    drop(rpc);
    assert!(String::from_utf8(output).unwrap().contains("cancelled"));
    assert!(rx.try_recv().is_err());
}

#[test]
fn native_agent_preserves_text_and_image_blocks_in_order() {
    let provider = AntigravityProvider::new();
    assert!(provider.owns_agent_loop());
    assert!(provider.supports_image_input());
    let with_image =
        Message::user_with_images("task", vec![("image/png".into(), "c3ludGhldGlj".into())]);
    assert_eq!(
        latest_task(&[with_image]).unwrap(),
        vec![
            json!({"type":"image","mimeType":"image/png","data":"c3ludGhldGlj"}),
            json!({"type":"text","text":"task"}),
        ]
    );
}

#[test]
fn native_image_capability_is_required_and_image_only_prompts_work() {
    let message = Message::user_with_images("", vec![("image/jpeg".into(), "aW1hZ2U=".into())]);
    let prompt = latest_task(&[message]).unwrap();
    assert_eq!(prompt.len(), 1);
    assert!(transport::validate_prompt_capabilities(&prompt, true).is_ok());
    assert!(
        transport::validate_prompt_capabilities(&prompt, false)
            .unwrap_err()
            .to_string()
            .contains("did not advertise")
    );
    assert!(
        transport::validate_prompt_capabilities(&[json!({"type":"text","text":"task"})], false)
            .is_ok()
    );
    let bad = Message::user_with_images("", vec![("text/plain".into(), "data".into())]);
    assert!(latest_task(&[bad]).is_err());
}

#[cfg(unix)]
#[tokio::test]
async fn image_prompt_uses_official_acp_blocks_and_declines_unsupported_runtime() {
    for supported in [false, true] {
        let (dir, provider) = synthetic_agent(false);
        if supported {
            std::fs::write(dir.path().join("images"), "").unwrap();
        }
        let input =
            Message::user_with_images("inspect", vec![("image/png".into(), "c3ludGhldGlj".into())]);
        let mut stream = provider.complete(&[input], &[], "", None).await.unwrap();
        let mut text = String::new();
        let mut error = None;
        while let Some(event) = stream.next().await {
            match event {
                Ok(StreamEvent::TextDelta(chunk)) => text.push_str(&chunk),
                Err(e) => error = Some(e.to_string()),
                _ => {}
            }
        }
        if supported {
            assert!(error.is_none(), "{error:?}");
            assert_eq!(text, "image accepted");
        } else {
            assert!(error.unwrap().contains("did not advertise"));
            let requests = std::fs::read_to_string(dir.path().join("requests")).unwrap();
            assert!(!requests.contains("session/prompt"));
            // An unsupported image must not poison a healthy conversation.
            let mut followup = provider
                .complete(&[Message::user("text followup")], &[], "", None)
                .await
                .unwrap();
            let mut answer = String::new();
            while let Some(event) = followup.next().await {
                if let StreamEvent::TextDelta(chunk) = event.unwrap() {
                    answer.push_str(&chunk);
                }
            }
            assert_eq!(answer, "text followup");
        }
    }
}

#[tokio::test]
async fn native_image_payload_larger_than_old_text_limit_is_sent_without_loss() {
    let data = "A".repeat(2 * 1024 * 1024);
    let message = Message::user_with_images("inspect", vec![("image/png".into(), data.clone())]);
    let prompt = latest_task(&[message]).unwrap();
    let reply = b"{\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{\"stopReason\":\"end_turn\"}}\n";
    let mut output = Vec::new();
    let mut rpc = transport::Rpc::new(&reply[..], &mut output);
    rpc.request(
        "session/prompt",
        json!({"sessionId":"synthetic-image","prompt":prompt}),
        None,
        None,
    )
    .await
    .unwrap();
    drop(rpc);
    let sent: Value = serde_json::from_slice(&output).unwrap();
    assert!(
        sent["params"]["prompt"][0]["data"]
            .as_str()
            .is_some_and(|sent| sent == data)
    );
    assert_eq!(sent["params"]["prompt"][0]["mimeType"], "image/png");
}

#[cfg(unix)]
#[tokio::test]
async fn application_session_and_working_directory_bindings_are_isolated() {
    let (dir, provider) = synthetic_agent(false);
    async fn finish(provider: &AntigravityProvider, task: &str) {
        let mut stream = provider
            .complete(&[Message::user(task)], &[], "", None)
            .await
            .unwrap();
        while let Some(event) = stream.next().await {
            event.unwrap();
        }
    }
    finish(&provider, "one").await;
    provider.set_session_id("app-session-two");
    finish(&provider, "two").await;
    provider.set_session_id("app-session-one");
    assert!(
        provider
            .complete(&[Message::user("old context")], &[], "", None)
            .await
            .is_err()
    );
    provider.set_session_id("app-session-three");
    let cwd = dir.path().join("different-cwd");
    std::fs::create_dir(&cwd).unwrap();
    provider.set_working_dir(&cwd);
    finish(&provider, "three").await;
    let log = std::fs::read_to_string(dir.path().join("requests")).unwrap();
    let sessions: Vec<Value> = log
        .lines()
        .map(|s| serde_json::from_str(s).unwrap())
        .filter(|v: &Value| v["method"] == "session/new")
        .collect();
    assert_eq!(sessions.len(), 3);
    assert_eq!(sessions[0]["params"]["cwd"], dir.path().to_str().unwrap());
    assert_eq!(sessions[2]["params"]["cwd"], cwd.to_str().unwrap());
    assert_eq!(
        std::fs::read_to_string(dir.path().join("launches"))
            .unwrap()
            .lines()
            .count(),
        3
    );
}
#[test]
fn prompt_usage_parses_canonical_aliases_and_never_fabricates_zero() {
    // Canonical ACP shape (synthetic `agy` used by session_restore_tests).
    let usage = transport::prompt_usage(&json!({
        "stopReason":"end_turn",
        "usage":{"inputTokens":21,"outputTokens":6,"cachedReadTokens":8}
    }));
    assert_eq!(
        usage,
        transport::PromptUsage {
            input_tokens: Some(21),
            output_tokens: Some(6),
            cache_read_tokens: Some(8),
            cache_write_tokens: None,
        }
    );
    assert!(usage.reported());
    // Snake-case / Gemini-style aliases some vendor agents emit instead.
    let aliased = transport::prompt_usage(&json!({
        "usage":{"input_tokens":10,"output_tokens":2,
                 "cachedContentTokenCount":7,"cacheWriteTokens":3}
    }));
    assert_eq!(aliased.cache_read_tokens, Some(7));
    assert_eq!(aliased.cache_write_tokens, Some(3));
    // Real `agy acp` shape observed in production logs: stopReason only.
    // Every counter must stay unknown, never a fabricated zero read/write.
    let silent = transport::prompt_usage(&json!({"stopReason":"end_turn"}));
    assert_eq!(silent, transport::PromptUsage::default());
    assert!(!silent.reported());
    // Explicit zeroes are reported zeroes and must survive as Some(0).
    let zeroed = transport::prompt_usage(&json!({
        "usage":{"inputTokens":5,"outputTokens":1,"cachedReadTokens":0,"cachedWriteTokens":0}
    }));
    assert_eq!(zeroed.cache_read_tokens, Some(0));
    assert_eq!(zeroed.cache_write_tokens, Some(0));
}

#[test]
fn reasoning_effort_discovers_and_switches_sibling_models_including_swarm() {
    // `new()` and the swarm path hot-read the global config (including
    // `agents.swarm_root_effort`); hold the shared env lock so concurrent
    // config-mutating tests cannot swap the cached config mid-test.
    let _lock = env_test_lock();
    let provider = AntigravityProvider::new();
    let (catalog, _) = transport::catalog(&json!({
        "models": {
            "currentModelId": "gemini-4-neon-low",
            "availableModels": [
                {"modelId": "gemini-4-neon-low"},
                {"modelId": "gemini-4-neon-medium"},
                {"modelId": "gemini-4-neon-high"},
                {"modelId": "gemini-4-neon-xhigh"},
                {"modelId": "gemini-3-flash"}
            ]
        }
    }))
    .unwrap();
    provider.remember(catalog);
    provider.set_model("default").unwrap();

    assert_eq!(provider.reasoning_effort().as_deref(), Some("low"));
    assert_eq!(
        provider.available_efforts(),
        vec!["low", "medium", "high", "xhigh", "swarm"]
    );

    provider.set_reasoning_effort("xhigh").unwrap();
    assert_eq!(provider.model(), "gemini-4-neon-xhigh");
    assert_eq!(provider.reasoning_effort().as_deref(), Some("xhigh"));

    provider.set_reasoning_effort("swarm").unwrap();
    assert_eq!(provider.model(), "gemini-4-neon-xhigh");
    assert_eq!(provider.reasoning_effort().as_deref(), Some("swarm"));

    let forked = provider.fork();
    assert_eq!(forked.reasoning_effort().as_deref(), Some("swarm"));
    forked.set_reasoning_effort("medium").unwrap();
    assert_eq!(forked.model(), "gemini-4-neon-medium");
    assert_eq!(forked.reasoning_effort().as_deref(), Some("medium"));
    // Parent stays unchanged across fork.
    assert_eq!(provider.reasoning_effort().as_deref(), Some("swarm"));

    // Explicit model switch clears swarm mode even when switching to a sibling effort variant.
    provider.set_model("gemini-4-neon-low").unwrap();
    assert_eq!(provider.reasoning_effort().as_deref(), Some("low"));

    provider.set_model("gemini-3-flash").unwrap();
    assert_eq!(provider.reasoning_effort(), None);
    assert!(provider.available_efforts().is_empty());
    assert!(provider.set_reasoning_effort("high").is_err());
}

fn neon_catalog() -> CatalogSnapshot {
    let (catalog, _) = transport::catalog(&json!({
        "models": {
            "currentModelId": "gemini-4-neon-low",
            "availableModels": [
                {"modelId": "gemini-4-neon-low"},
                {"modelId": "gemini-4-neon-medium"},
                {"modelId": "gemini-4-neon-high"},
                {"modelId": "gemini-4-neon-xhigh"},
                {"modelId": "gemini-3-flash"}
            ]
        }
    }))
    .unwrap();
    catalog
}

#[test]
fn unified_default_applies_on_default_model_without_catalog() {
    // Fresh `AntigravityProvider::new()` starts on model `default` with no
    // catalog loaded: the unified default must resolve the built-in default
    // family and clamp (`max` -> `xhigh`) instead of failing on the
    // suffix-less `default` id.
    let provider = AntigravityProvider::new();
    provider.set_model("default").unwrap();
    assert_eq!(provider.reasoning_effort(), None);
    match provider.apply_unified_default_reasoning_effort_value(Some("max")) {
        AppliedUnifiedDefault::Applied(effort) => assert_eq!(effort, "xhigh"),
        other => panic!("expected applied xhigh, got {}", other_label(&other)),
    }
    assert_eq!(provider.model(), "gemini-4-neon-xhigh");
    assert_eq!(provider.reasoning_effort().as_deref(), Some("xhigh"));

    // An explicit effort applied after construction still wins.
    provider.set_reasoning_effort("low").unwrap();
    assert_eq!(provider.model(), "gemini-4-neon-low");
    assert_eq!(provider.reasoning_effort().as_deref(), Some("low"));
}

#[test]
fn unified_default_applies_on_no_suffix_model_from_catalog_siblings() {
    // No-suffix model that is its own effort base: the ladder comes from
    // catalog siblings, and applying an effort rewrites the model to the
    // matching sibling.
    let provider = AntigravityProvider::new();
    provider.remember(neon_catalog());
    provider.set_model("gemini-4-neon").unwrap();
    assert_eq!(provider.reasoning_effort(), None);
    assert_eq!(
        provider.available_efforts(),
        vec!["low", "medium", "high", "xhigh", "swarm"]
    );
    match provider.apply_unified_default_reasoning_effort_value(Some("high")) {
        AppliedUnifiedDefault::Applied(effort) => assert_eq!(effort, "high"),
        other => panic!("expected applied high, got {}", other_label(&other)),
    }
    assert_eq!(provider.model(), "gemini-4-neon-high");
    assert_eq!(provider.reasoning_effort().as_deref(), Some("high"));

    // Direct explicit selection on a no-suffix model works the same way.
    provider.set_model("gemini-4-neon").unwrap();
    provider.set_reasoning_effort("medium").unwrap();
    assert_eq!(provider.model(), "gemini-4-neon-medium");
}

#[test]
fn unified_default_applies_on_default_model_with_catalog_default() {
    // `default` selection with a loaded catalog resolves through the
    // catalog's default model id (not the hard-coded family).
    let provider = AntigravityProvider::new();
    provider.remember(neon_catalog());
    provider.set_model("default").unwrap();
    assert_eq!(provider.reasoning_effort().as_deref(), Some("low"));
    match provider.apply_unified_default_reasoning_effort_value(Some("xhigh")) {
        AppliedUnifiedDefault::Applied(effort) => assert_eq!(effort, "xhigh"),
        other => panic!("expected applied xhigh, got {}", other_label(&other)),
    }
    assert_eq!(provider.model(), "gemini-4-neon-xhigh");
}

#[test]
fn unified_default_is_inert_on_effortless_no_suffix_model() {
    let provider = AntigravityProvider::new();
    provider.remember(neon_catalog());
    provider.set_model("gemini-3-flash").unwrap();
    assert!(provider.available_efforts().is_empty());
    match provider.apply_unified_default_reasoning_effort_value(Some("high")) {
        AppliedUnifiedDefault::NoLadderRung(effort) => assert_eq!(effort, "high"),
        other => panic!("expected no-ladder-rung, got {}", other_label(&other)),
    }
    assert_eq!(provider.model(), "gemini-3-flash");
    match provider.apply_unified_default_reasoning_effort_value(None) {
        AppliedUnifiedDefault::NotConfigured => {}
        other => panic!("expected not-configured, got {}", other_label(&other)),
    }
}

fn other_label(outcome: &AppliedUnifiedDefault) -> &'static str {
    match outcome {
        AppliedUnifiedDefault::NotConfigured => "not-configured",
        AppliedUnifiedDefault::Applied(_) => "applied",
        AppliedUnifiedDefault::NoLadderRung(_) => "no-ladder-rung",
        AppliedUnifiedDefault::ExplicitSuffixSkipped(_) => "explicit-suffix-skipped",
        AppliedUnifiedDefault::Failed(_, _) => "failed",
    }
}

/// Regression for the direct `--provider antigravity` entry point (and
/// every other `AntigravityProvider::new()` caller): construction itself
/// must apply `[provider].default_reasoning_effort` from the live config.
#[test]
fn new_constructor_applies_unified_default_from_config() {
    let _lock = env_test_lock();
    let temp = tempfile::tempdir().unwrap();
    let jcode_home = temp.path().join("jcode-home");
    std::fs::create_dir_all(&jcode_home).unwrap();
    std::fs::write(
        jcode_home.join("config.toml"),
        "[provider]\ndefault_reasoning_effort = \"high\"\n",
    )
    .unwrap();
    let _jcode_home = jcode_env::EnvVarGuard::set("JCODE_HOME", &jcode_home);
    let _home = jcode_env::EnvVarGuard::set("HOME", temp.path());
    let _appdata =
        jcode_env::EnvVarGuard::set("APPDATA", temp.path().join("AppData").join("Roaming"));
    let _model_env = jcode_env::EnvVarGuard::remove("JCODE_ANTIGRAVITY_MODEL");
    jcode_base::config::invalidate_config_cache();

    let provider = AntigravityProvider::new();
    let applied_model = provider.model();
    let applied_effort = provider.reasoning_effort();
    drop(provider);
    drop(_jcode_home);
    drop(_home);
    drop(_appdata);
    drop(_model_env);
    jcode_base::config::invalidate_config_cache();

    assert_eq!(
        applied_model, "gemini-4-neon-high",
        "AntigravityProvider::new() must apply the unified default"
    );
    assert_eq!(applied_effort.as_deref(), Some("high"));
}

#[test]
fn unified_default_never_overwrites_explicit_model_suffix() {
    // A model id that already carries an effort suffix is an explicit
    // per-model choice (config `default_model` or env model); the unified
    // default must leave it untouched.
    let provider = AntigravityProvider::new();
    provider.set_model("gemini-4-neon-low").unwrap();
    match provider.apply_unified_default_reasoning_effort_value(Some("high")) {
        AppliedUnifiedDefault::ExplicitSuffixSkipped(model) => {
            assert_eq!(model, "gemini-4-neon-low")
        }
        other => panic!(
            "expected explicit-suffix-skipped, got {}",
            other_label(&other)
        ),
    }
    assert_eq!(provider.model(), "gemini-4-neon-low");
    assert_eq!(provider.reasoning_effort().as_deref(), Some("low"));

    // The same unified value still applies once the suffix is removed.
    provider.set_model("gemini-4-neon").unwrap();
    match provider.apply_unified_default_reasoning_effort_value(Some("high")) {
        AppliedUnifiedDefault::Applied(effort) => assert_eq!(effort, "high"),
        other => panic!("expected applied high, got {}", other_label(&other)),
    }
    assert_eq!(provider.model(), "gemini-4-neon-high");
}

#[test]
fn unified_default_applies_to_known_family_with_empty_catalog() {
    // A fresh provider has an empty catalog; known no-suffix reasoning
    // families infer their ladder instead of silently failing.
    let provider = AntigravityProvider::new();
    provider.set_model("gemini-4-neon").unwrap();
    match provider.apply_unified_default_reasoning_effort_value(Some("high")) {
        AppliedUnifiedDefault::Applied(effort) => assert_eq!(effort, "high"),
        other => panic!("expected applied high, got {}", other_label(&other)),
    }
    assert_eq!(provider.model(), "gemini-4-neon-high");

    // `xhigh` is above this family's top rung and clamps down to `high`.
    provider.set_model("gemini-4-carbon").unwrap();
    match provider.apply_unified_default_reasoning_effort_value(Some("xhigh")) {
        AppliedUnifiedDefault::Applied(effort) => assert_eq!(effort, "high"),
        other => panic!("expected applied high, got {}", other_label(&other)),
    }
    assert_eq!(provider.model(), "gemini-4-carbon-high");

    // Unknown models keep the inert behavior.
    provider.set_model("future-2099").unwrap();
    match provider.apply_unified_default_reasoning_effort_value(Some("high")) {
        AppliedUnifiedDefault::NoLadderRung(effort) => assert_eq!(effort, "high"),
        other => panic!("expected no-ladder-rung, got {}", other_label(&other)),
    }
    assert_eq!(provider.model(), "future-2099");
}

/// `JCODE_ANTIGRAVITY_MODEL=gemini-4-neon-low` in `new()` must survive a
/// configured unified `high`: construction never overwrites an explicit
/// effort suffix.
#[test]
fn new_constructor_preserves_explicit_env_model_suffix() {
    let _lock = env_test_lock();
    let temp = tempfile::tempdir().unwrap();
    let jcode_home = temp.path().join("jcode-home");
    std::fs::create_dir_all(&jcode_home).unwrap();
    std::fs::write(
        jcode_home.join("config.toml"),
        "[provider]\ndefault_reasoning_effort = \"high\"\n",
    )
    .unwrap();
    let _jcode_home = jcode_env::EnvVarGuard::set("JCODE_HOME", &jcode_home);
    let _home = jcode_env::EnvVarGuard::set("HOME", temp.path());
    let _appdata =
        jcode_env::EnvVarGuard::set("APPDATA", temp.path().join("AppData").join("Roaming"));
    let _model_env =
        jcode_env::EnvVarGuard::set("JCODE_ANTIGRAVITY_MODEL", "gemini-4-neon-low");
    jcode_base::config::invalidate_config_cache();

    let provider = AntigravityProvider::new();
    let applied_model = provider.model();
    let applied_effort = provider.reasoning_effort();
    drop(provider);
    drop(_jcode_home);
    drop(_home);
    drop(_appdata);
    drop(_model_env);
    jcode_base::config::invalidate_config_cache();

    assert_eq!(applied_model, "gemini-4-neon-low");
    assert_eq!(applied_effort.as_deref(), Some("low"));
}
