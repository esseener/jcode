//! Official `agy usage --json` quota, with local recorded turns as fallback.
//!
//! `agy` reports *remaining* fractions, while [`UsageLimit::usage_percent`]
//! is *used* percent, so every bucket is inverted before it reaches a report.
use super::{ProviderUsage, UsageLimit, attach_activity, auth};
use serde::Deserialize;
use std::process::Stdio;
use std::time::Duration;
use tokio::task::JoinSet;

const CLI_TIMEOUT: Duration = Duration::from_secs(15);
const NO_SUBPROCESS_ENV: &str = "JCODE_ANTIGRAVITY_USAGE_NO_SUBPROCESS";

#[derive(Debug, Deserialize)]
struct AgyUsageEnvelope {
    #[serde(default)]
    status: Option<String>,
    #[serde(default)]
    response: Option<String>,
    #[serde(default)]
    command: Option<AgyCommand>,
}

#[derive(Debug, Deserialize)]
struct AgyCommand {
    #[serde(default)]
    data: Option<AgyData>,
}

#[derive(Debug, Deserialize, Default)]
struct AgyData {
    #[serde(default)]
    groups: Vec<AgyGroup>,
}

#[derive(Debug, Deserialize)]
struct AgyGroup {
    #[serde(default)]
    name: String,
    #[serde(default)]
    buckets: Vec<AgyBucket>,
}

#[derive(Debug, Deserialize)]
struct AgyBucket {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    window: Option<String>,
    #[serde(default)]
    remaining_fraction: Option<f64>,
    #[serde(default)]
    reset_time: Option<String>,
}

pub(super) fn enqueue(tasks: &mut JoinSet<Option<ProviderUsage>>) -> usize {
    if !auth::antigravity::official_cli_available() {
        return 0;
    }
    tasks.spawn(async {
        let turns = tokio::task::spawn_blocking(recorded_turns)
            .await
            .ok()
            .flatten();
        let mut report = match fetch_agy_limits().await {
            Ok(limits) if !limits.is_empty() => report_with_limits(turns, limits),
            _ => local_report(turns),
        };
        attach_activity(&mut report, "antigravity");
        Some(report)
    });
    1
}

fn recorded_turns() -> Option<u64> {
    crate::model_usage::method_usage_counts()
        .ok()
        .map(|counts| counts.get("antigravity").copied().unwrap_or_default())
}

fn turns_text(turns: Option<u64>) -> String {
    turns.map_or_else(|| "Not measured yet".into(), |n| n.to_string())
}

fn report_with_limits(turns: Option<u64>, limits: Vec<UsageLimit>) -> ProviderUsage {
    let hard_limit_reached = limits.iter().any(|limit| limit.usage_percent >= 99.9);
    ProviderUsage {
        provider_name: "Antigravity".into(),
        limits,
        extra_info: vec![("Recorded turns (this machine)".into(), turns_text(turns))],
        hard_limit_reached,
        ..Default::default()
    }
}

fn local_report(turns: Option<u64>) -> ProviderUsage {
    ProviderUsage {
        provider_name: "Antigravity".into(),
        extra_info: vec![
            ("Recorded turns (this machine)".into(), turns_text(turns)),
            ("Account quota".into(), "Unavailable from agy CLI".into()),
        ],
        ..Default::default()
    }
}

fn env_value_is_truthy(value: Option<&str>) -> bool {
    value.is_some_and(|value| {
        matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

fn subprocess_disabled() -> bool {
    env_value_is_truthy(jcode_env::var(NO_SUBPROCESS_ENV).ok().as_deref())
}

async fn fetch_agy_limits() -> Result<Vec<UsageLimit>, String> {
    if subprocess_disabled() {
        return Err("disabled by environment".into());
    }
    let cli =
        auth::antigravity::official_cli_path().ok_or_else(|| "agy CLI not found".to_string())?;
    let mut cmd = jcode_env::command(&cli);
    cmd.args(["usage", "--json"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        use windows_sys::Win32::System::Threading::CREATE_NO_WINDOW;

        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let output = tokio::time::timeout(
        CLI_TIMEOUT,
        tokio::process::Command::from(cmd)
            .kill_on_drop(true)
            .output(),
    )
    .await
    .map_err(|_| "agy usage timed out".to_string())?
    .map_err(|e| format!("agy usage failed to run: {e}"))?;
    if !output.status.success() {
        return Err(format!("agy usage exited with {}", output.status));
    }
    parse_agy_usage_output(&output.stdout).ok_or_else(|| "unparseable agy usage output".into())
}

/// Parse a successful `agy usage --json` payload into used-percent limits.
///
/// Prefers the structured `command.data.groups[].buckets[]`; falls back to
/// the TSV rows in `response` when the structured data is absent or empty.
fn parse_agy_usage_output(stdout: &[u8]) -> Option<Vec<UsageLimit>> {
    let envelope: AgyUsageEnvelope = serde_json::from_slice(stdout).ok()?;
    if let Some(status) = envelope.status.as_deref().map(str::trim) {
        if !status.is_empty() && !status.eq_ignore_ascii_case("SUCCESS") {
            return None;
        }
    }
    let structured = envelope
        .command
        .as_ref()
        .and_then(|command| command.data.as_ref())
        .map(|data| limits_from_groups(&data.groups))
        .filter(|limits| !limits.is_empty());
    if let Some(limits) = structured {
        return Some(limits);
    }
    let limits = parse_tsv_limits(envelope.response.as_deref().unwrap_or_default());
    (!limits.is_empty()).then_some(limits)
}

fn limits_from_groups(groups: &[AgyGroup]) -> Vec<UsageLimit> {
    let mut limits = Vec::new();
    for group in groups {
        let group_name = short_group_name(&group.name);
        for bucket in &group.buckets {
            let Some(remaining) = bucket.remaining_fraction.filter(|v| v.is_finite()) else {
                continue;
            };
            let window_raw = bucket
                .window
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .or_else(|| {
                    bucket
                        .name
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                });
            let Some(limit) = make_limit(
                &group_name,
                window_raw,
                usage_percent_from_remaining_fraction(remaining),
                bucket.reset_time.as_deref(),
            ) else {
                continue;
            };
            limits.push(limit);
        }
    }
    limits
}

/// TSV fallback: `group \t window label \t remaining% \t optional reset_time`.
fn parse_tsv_limits(response: &str) -> Vec<UsageLimit> {
    let mut limits = Vec::new();
    for line in response.lines() {
        let columns: Vec<&str> = line.split('\t').collect();
        if columns.len() < 3 {
            continue;
        }
        let remaining_pct = columns[2]
            .trim()
            .trim_end_matches('%')
            .trim()
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite());
        let Some(remaining_pct) = remaining_pct else {
            continue;
        };
        let reset_time = columns.get(3).copied();
        let Some(limit) = make_limit(
            &short_group_name(columns[0]),
            Some(columns[1].trim()),
            usage_percent_from_remaining_pct(remaining_pct),
            reset_time,
        ) else {
            continue;
        };
        limits.push(limit);
    }
    limits
}

fn make_limit(
    group_name: &str,
    window_raw: Option<&str>,
    usage_percent: f32,
    reset_time: Option<&str>,
) -> Option<UsageLimit> {
    let group = group_name.trim();
    let window = window_raw.and_then(short_window_name);
    let name = match (group.is_empty(), window.as_deref()) {
        (true, Some(window)) => window.to_string(),
        (false, None) => group.to_string(),
        (true, None) => return None,
        (false, Some(window)) => format!("{group} · {window}"),
    };
    // `resets_at` carries the raw timestamp downstream, which renders
    // `reset_in` via `super::display::format_reset_time` (see report_info).
    let resets_at = reset_time
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    Some(UsageLimit {
        name,
        usage_percent,
        resets_at,
    })
}

fn short_group_name(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("Gemini Models") {
        "Gemini".into()
    } else if trimmed.eq_ignore_ascii_case("Claude and GPT models") {
        "Claude & GPT".into()
    } else {
        trimmed.into()
    }
}

fn short_window_name(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower == "weekly" || lower.contains("weekly") {
        Some("Weekly".into())
    } else if lower == "5h" || lower.contains("five hour") || lower == "five_hour" {
        Some("5h".into())
    } else {
        Some(trimmed.into())
    }
}

fn usage_percent_from_remaining_fraction(remaining_fraction: f64) -> f32 {
    ((1.0 - remaining_fraction.clamp(0.0, 1.0)) * 100.0) as f32
}

fn usage_percent_from_remaining_pct(remaining_pct: f64) -> f32 {
    (100.0 - remaining_pct).clamp(0.0, 100.0) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"{
      "status": "SUCCESS",
      "response": "Gemini Models\tWeekly Limit Remaining\t50%\t2026-12-24T15:01:22Z\nGemini Models\tFive Hour Limit Remaining\t97%\t2026-12-21T19:54:25Z\nClaude and GPT models\tWeekly Limit Remaining\t49%\t2026-12-23T15:14:37Z\nClaude and GPT models\tFive Hour Limit Remaining\t100%\t\n",
      "command": {
        "name": "usage",
        "data": {
          "groups": [
            {
              "name": "Gemini Models",
              "buckets": [
                { "id": "gemini-weekly", "name": "Weekly Limit Remaining", "window": "weekly", "remaining_fraction": 0.49978, "reset_time": "2026-12-24T15:01:22Z" },
                { "id": "gemini-5h", "name": "Five Hour Limit Remaining", "window": "5h", "remaining_fraction": 0.96647, "reset_time": "2026-12-21T19:54:25Z" }
              ]
            },
            {
              "name": "Claude and GPT models",
              "buckets": [
                { "id": "3p-weekly", "name": "Weekly Limit Remaining", "window": "weekly", "remaining_fraction": 0.49380, "reset_time": "2026-12-23T15:14:37Z" },
                { "id": "3p-5h", "name": "Five Hour Limit Remaining", "window": "5h", "remaining_fraction": 1 }
              ]
            }
          ]
        }
      }
    }"#;

    fn assert_approx(actual: f32, expected: f32) {
        assert!(
            (actual - expected).abs() < 0.01,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn parses_structured_groups_remaining_to_used() {
        let limits = parse_agy_usage_output(SAMPLE.as_bytes()).expect("structured limits");
        assert_eq!(limits.len(), 4);
        assert_eq!(limits[0].name, "Gemini · Weekly");
        assert_approx(limits[0].usage_percent, 50.022);
        assert_eq!(limits[0].resets_at.as_deref(), Some("2026-12-24T15:01:22Z"));
        assert!(!super::super::display::format_reset_time("2026-12-24T15:01:22Z").is_empty());
        assert_eq!(limits[1].name, "Gemini · 5h");
        assert_approx(limits[1].usage_percent, 3.353);
        assert_eq!(limits[2].name, "Claude & GPT · Weekly");
        assert_approx(limits[2].usage_percent, 50.62);
        assert_eq!(limits[3].name, "Claude & GPT · 5h");
        assert_approx(limits[3].usage_percent, 0.0);
        assert_eq!(limits[3].resets_at, None);
    }

    #[test]
    fn tsv_fallback_when_structured_missing() {
        let payload = r#"{
          "status": "SUCCESS",
          "response": "Gemini Models\tWeekly Limit Remaining\t50%\t2026-12-24T15:01:22Z\nGemini Models\tFive Hour Limit Remaining\t97%\t2026-12-21T19:54:25Z\nClaude and GPT models\tWeekly Limit Remaining\t49%\t2026-12-23T15:14:37Z\nClaude and GPT models\tFive Hour Limit Remaining\t100%\t\n"
        }"#;
        let limits = parse_agy_usage_output(payload.as_bytes()).expect("tsv limits");
        assert_eq!(limits.len(), 4);
        assert_eq!(limits[0].name, "Gemini · Weekly");
        assert_approx(limits[0].usage_percent, 50.0);
        assert_eq!(limits[0].resets_at.as_deref(), Some("2026-12-24T15:01:22Z"));
        assert_eq!(limits[1].name, "Gemini · 5h");
        assert_approx(limits[1].usage_percent, 3.0);
        assert_eq!(limits[2].name, "Claude & GPT · Weekly");
        assert_approx(limits[2].usage_percent, 51.0);
        assert_eq!(limits[3].name, "Claude & GPT · 5h");
        assert_approx(limits[3].usage_percent, 0.0);
        assert_eq!(limits[3].resets_at, None);
    }

    #[test]
    fn tsv_fallback_when_structured_empty() {
        let payload = r#"{"status":"SUCCESS","response":"Gemini Models\tWeekly Limit Remaining\t25%\t\n","command":{"name":"usage","data":{"groups":[]}}}"#;
        let limits = parse_agy_usage_output(payload.as_bytes()).expect("tsv limits");
        assert_eq!(limits.len(), 1);
        assert_eq!(limits[0].name, "Gemini · Weekly");
        assert_approx(limits[0].usage_percent, 75.0);
        assert_eq!(limits[0].resets_at, None);
    }

    #[test]
    fn remaining_to_used_conversion_and_clamping() {
        assert_approx(usage_percent_from_remaining_fraction(1.0), 0.0);
        assert_approx(usage_percent_from_remaining_fraction(0.0), 100.0);
        assert_approx(usage_percent_from_remaining_fraction(0.5), 50.0);
        assert_approx(usage_percent_from_remaining_fraction(1.5), 0.0);
        assert_approx(usage_percent_from_remaining_fraction(-0.5), 100.0);
        assert_approx(usage_percent_from_remaining_pct(100.0), 0.0);
        assert_approx(usage_percent_from_remaining_pct(0.0), 100.0);
        assert_approx(usage_percent_from_remaining_pct(150.0), 0.0);
        assert_approx(usage_percent_from_remaining_pct(-10.0), 100.0);
    }

    #[test]
    fn non_success_and_garbage_degrade_to_none() {
        let failed = SAMPLE.replacen("\"SUCCESS\"", "\"ERROR\"", 1);
        assert!(parse_agy_usage_output(failed.as_bytes()).is_none());
        assert!(parse_agy_usage_output(b"not json").is_none());
        assert!(parse_agy_usage_output(b"{}").is_none());
    }

    #[test]
    fn tsv_skips_malformed_rows() {
        let limits = parse_tsv_limits(
            "garbage line\nGemini Models\tWeekly Limit Remaining\tnot-a-pct\t2026-12-24T15:01:22Z\nGemini Models\tWeekly Limit Remaining\t80%\t2026-12-24T15:01:22Z\n",
        );
        assert_eq!(limits.len(), 1);
        assert_approx(limits[0].usage_percent, 20.0);
    }

    #[test]
    fn unknown_group_and_window_preserved() {
        let payload = r#"{"status":"SUCCESS","command":{"data":{"groups":[{"name":"  Custom Group ","buckets":[{"window":"daily","remaining_fraction":0.25,"reset_time":""}]}]}}}"#;
        let limits = parse_agy_usage_output(payload.as_bytes()).expect("limits");
        assert_eq!(limits[0].name, "Custom Group · daily");
        assert_approx(limits[0].usage_percent, 75.0);
        assert_eq!(limits[0].resets_at, None);
    }

    #[test]
    fn env_truthy_parsing() {
        for value in [
            Some("1"),
            Some("true"),
            Some("TRUE"),
            Some(" yes "),
            Some("on"),
        ] {
            assert!(env_value_is_truthy(value), "{value:?}");
        }
        for value in [None, Some(""), Some("0"), Some("false"), Some("no")] {
            assert!(!env_value_is_truthy(value), "{value:?}");
        }
    }

    #[test]
    fn report_with_limits_keeps_turns_without_misleading_quota_note() {
        let limits = parse_agy_usage_output(SAMPLE.as_bytes()).expect("limits");
        let report = report_with_limits(Some(17), limits);
        assert_eq!(report.provider_name, "Antigravity");
        assert_eq!(report.limits.len(), 4);
        assert_eq!(
            report.extra_info,
            vec![(
                "Recorded turns (this machine)".to_string(),
                "17".to_string()
            )]
        );
        assert!(!report.hard_limit_reached);

        let exhausted = report_with_limits(
            None,
            vec![UsageLimit {
                name: "Gemini · Weekly".into(),
                usage_percent: 99.95,
                resets_at: None,
            }],
        );
        assert!(exhausted.hard_limit_reached);
        assert_eq!(exhausted.extra_info[0].1, "Not measured yet");
    }

    #[test]
    fn antigravity_usage_distinguishes_counts_from_unknown_and_quota() {
        for (count, expected) in [(None, "Not measured yet"), (Some(0), "0"), (Some(17), "17")] {
            let report = local_report(count);
            assert_eq!(report.provider_name, "Antigravity");
            assert_eq!(report.extra_info[0].1, expected);
            assert_eq!(
                report.extra_info[1],
                ("Account quota".into(), "Unavailable from agy CLI".into())
            );
            assert!(report.limits.is_empty());
            assert!(!report.hard_limit_reached);
        }
    }

    #[test]
    fn fetch_degrades_when_subprocess_disabled() {
        let _lock = crate::storage::lock_test_env();
        let _disabled = jcode_env::EnvVarGuard::set(NO_SUBPROCESS_ENV, "1");
        tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap()
            .block_on(async {
                assert!(fetch_agy_limits().await.is_err());
            });
    }

    #[test]
    fn antigravity_usage_collection_reads_deduplicated_turns_without_calling_agy() {
        let _lock = crate::storage::lock_test_env();
        let home = tempfile::tempdir().unwrap();
        let _home = jcode_env::EnvVarGuard::set("JCODE_HOME", home.path());
        let _cli =
            jcode_env::EnvVarGuard::set("JCODE_ANTIGRAVITY_CLI", std::env::current_exe().unwrap());
        let _no_subprocess = jcode_env::EnvVarGuard::set(NO_SUBPROCESS_ENV, "1");
        let route = jcode_provider_core::ModelRoute {
            model: "example-gemini".into(),
            provider: "Antigravity".into(),
            api_method: "acp".into(),
            available: true,
            detail: String::new(),
            cheapness: None,
            usage: None,
        };
        for id in ["fixture-1", "fixture-1", "fixture-2"] {
            crate::model_usage::record_turn(id, &route).unwrap();
        }
        tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap()
            .block_on(async {
                let mut tasks = JoinSet::new();
                assert_eq!(enqueue(&mut tasks), 1);
                let report = tasks.join_next().await.unwrap().unwrap().unwrap();
                assert_eq!(report.extra_info[0].1, "2");
                assert_eq!(
                    report.extra_info[1],
                    ("Account quota".into(), "Unavailable from agy CLI".into())
                );
                assert!(report.limits.is_empty());
                assert!(!report.hard_limit_reached);
                assert!(tasks.is_empty());
            });
    }

    #[test]
    fn enqueue_returns_zero_without_cli() {
        let _lock = crate::storage::lock_test_env();
        let _cli = jcode_env::EnvVarGuard::set(
            "JCODE_ANTIGRAVITY_CLI",
            std::path::Path::new("definitely-missing-agy-cli"),
        );
        let mut tasks = JoinSet::new();
        assert_eq!(enqueue(&mut tasks), 0);
        assert!(tasks.is_empty());
    }
}
