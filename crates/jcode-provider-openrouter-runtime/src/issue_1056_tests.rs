use super::OpenRouterProvider;
use super::tests::{ENV_LOCK, EnvVarGuard};
use futures::StreamExt;
use jcode_message_types::Message;
use jcode_provider_core::Provider;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::mpsc;

#[test]
fn mistral_models_use_their_configured_reasoning_defaults() {
    let _lock = ENV_LOCK.lock();
    let _namespace = EnvVarGuard::remove("JCODE_OPENROUTER_CACHE_NAMESPACE");
    let profile: jcode_base::config::NamedProviderConfig = toml::from_str(
        r#"
type = "openai-compatible"
base_url = "https://api.mistral.ai/v1"
auth = "Bearer"
api_key = "test"
disable_reasoning_heuristics = true

[[models]]
id = "mistral-small-latest"
reasoning = true
reasoning_effort = "high"

[[models]]
id = "mistral-medium-latest"
reasoning = true
reasoning_effort = "max"
"#,
    )
    .expect("issue 1056 Mistral profile parses");

    let provider = OpenRouterProvider::new_named_openai_compatible("mistral", &profile)
        .expect("Mistral provider constructs");
    provider.set_model("mistral-small-latest").unwrap();
    assert_eq!(provider.reasoning_effort().as_deref(), Some("high"));
    provider.set_model("mistral-medium-latest").unwrap();
    assert_eq!(provider.reasoning_effort().as_deref(), Some("max"));
}

#[test]
fn mistral_max_effort_is_sent_as_official_xhigh_value() {
    let _lock = ENV_LOCK.lock();
    let _namespace = EnvVarGuard::remove("JCODE_OPENROUTER_CACHE_NAMESPACE");
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let (request_tx, request_rx) = mpsc::channel();
    std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        stream
            .set_read_timeout(Some(std::time::Duration::from_secs(2)))
            .unwrap();
        let mut bytes = Vec::with_capacity(32 * 1024);
        let mut chunk = [0u8; 4096];
        let mut expected_total: Option<usize> = None;
        loop {
            match stream.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => {
                    bytes.extend_from_slice(&chunk[..n]);
                    if expected_total.is_none()
                        && let Some(end) = bytes.windows(4).position(|part| part == b"\r\n\r\n")
                    {
                        let headers = String::from_utf8_lossy(&bytes[..end]).to_ascii_lowercase();
                        let content_length = headers
                            .lines()
                            .find_map(|line| line.strip_prefix("content-length:"))
                            .and_then(|value| value.trim().parse::<usize>().ok())
                            .unwrap_or(0);
                        expected_total = Some(end + 4 + content_length);
                    }
                    if expected_total.is_some_and(|total| bytes.len() >= total) {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
        request_tx
            .send(String::from_utf8_lossy(&bytes).into_owned())
            .unwrap();
        let body = "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\ndata: [DONE]\n\n";
        write!(
            stream,
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        )
        .unwrap();
    });

    let profile = jcode_base::config::NamedProviderConfig {
        base_url: format!("http://{address}/v1"),
        api_key: Some("test".to_string()),
        default_model: Some("mistral-medium-latest".to_string()),
        disable_reasoning_heuristics: true,
        models: vec![jcode_base::config::NamedProviderModelConfig {
            id: "mistral-medium-latest".to_string(),
            reasoning: Some(true),
            reasoning_effort: Some("max".to_string()),
            ..Default::default()
        }],
        ..Default::default()
    };
    let provider = OpenRouterProvider::new_named_openai_compatible("mistral", &profile).unwrap();
    let messages = vec![Message::user("hello")];

    let runtime = tokio::runtime::Runtime::new().unwrap();
    runtime.block_on(async {
        let mut stream = provider.complete(&messages, &[], "", None).await.unwrap();
        while let Some(event) = stream.next().await {
            event.unwrap();
        }
    });

    let request = request_rx.recv().unwrap();
    assert!(request.contains(r#""reasoning_effort":"xhigh""#));
    assert!(!request.contains(r#""reasoning_effort":"max""#));
}
