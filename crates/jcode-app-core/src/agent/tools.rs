use crate::message::{ContentBlock, ToolCall};
use crate::terminal_println as println;
use crate::tool::ToolOutput;
use std::hash::{Hash, Hasher};
use std::io::Write;
use std::path::{Path, PathBuf};

pub(super) const MAX_TOOL_OUTPUT_CHARS_FOR_HISTORY: usize = 512 * 1024;

/// Outputs longer than this are spilled to disk (with head/tail preview kept
/// inline) instead of being truncated in place. Override with
/// `JCODE_TOOL_OUTPUT_SPILL_CHARS`; `0` disables spilling and falls back to
/// the `MAX_TOOL_OUTPUT_CHARS_FOR_HISTORY` truncation.
pub(super) const TOOL_OUTPUT_SPILL_THRESHOLD_CHARS: usize = 32 * 1024;

const TOOL_OUTPUT_SPILL_PREVIEW_CHARS: usize = 4096;

fn tool_output_spill_threshold() -> usize {
    match std::env::var("JCODE_TOOL_OUTPUT_SPILL_CHARS") {
        Ok(raw) => raw
            .trim()
            .parse::<usize>()
            .unwrap_or(TOOL_OUTPUT_SPILL_THRESHOLD_CHARS),
        Err(_) => TOOL_OUTPUT_SPILL_THRESHOLD_CHARS,
    }
}

/// Directory spilled tool outputs land in. In test builds spilling through the
/// `cap_*` entry points stays off unless the env override is set explicitly,
/// so existing 512K-cap tests keep their historical behavior; production
/// defaults to `~/.jcode/tool-outputs/`.
fn default_tool_output_spill_dir() -> Option<PathBuf> {
    if cfg!(test) && std::env::var_os("JCODE_TOOL_OUTPUT_SPILL_CHARS").is_none() {
        return None;
    }
    crate::storage::jcode_dir()
        .ok()
        .map(|dir| dir.join("tool-outputs"))
}

fn sanitize_tool_name_for_spill(tool_name: &str) -> String {
    let sanitized: String = tool_name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '-'
            }
        })
        .collect();
    let trimmed = sanitized.trim_matches('-');
    if trimmed.is_empty() {
        "tool".to_string()
    } else {
        trimmed.to_string()
    }
}

fn spill_short_hash(tool_name: &str, text: &str) -> String {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    tool_name.hash(&mut hasher);
    text.len().hash(&mut hasher);
    // Sample head/mid/tail bytes with zero heap allocation on huge logs.
    let bytes = text.as_bytes();
    let sample = 512usize;
    bytes[..bytes.len().min(sample)].hash(&mut hasher);
    let mid = bytes.len() / 2;
    bytes[mid..(mid + sample).min(bytes.len())].hash(&mut hasher);
    let tail_start = bytes.len().saturating_sub(sample);
    bytes[tail_start..].hash(&mut hasher);
    format!("{:08x}", hasher.finish() & 0xffff_ffff)
}

fn write_spilled_tool_output(
    spill_dir: &Path,
    tool_name: &str,
    text: &str,
) -> std::io::Result<PathBuf> {
    std::fs::create_dir_all(spill_dir)?;
    let timestamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let file_name = format!(
        "{}-{}-{}.txt",
        sanitize_tool_name_for_spill(tool_name),
        timestamp,
        spill_short_hash(tool_name, text)
    );
    let final_path = spill_dir.join(&file_name);
    // Atomic-enough publish: write to a sibling temp file, flush, then rename.
    let temp_path = spill_dir.join(format!(".{file_name}.tmp-{}", std::process::id()));
    let result = (|| -> std::io::Result<()> {
        let mut file = std::fs::File::create(&temp_path)?;
        file.write_all(text.as_bytes())?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&temp_path, &final_path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&temp_path);
    }
    result.map(|()| final_path)
}

fn head_chars(text: &str, max_chars: usize) -> &str {
    match text.char_indices().nth(max_chars) {
        Some((byte_index, _)) => &text[..byte_index],
        None => text,
    }
}

fn tail_chars(text: &str, max_chars: usize) -> &str {
    let total = text.chars().count();
    if total <= max_chars {
        return text;
    }
    match text.char_indices().nth(total - max_chars) {
        Some((byte_index, _)) => &text[byte_index..],
        None => text,
    }
}

/// Original 512K truncation, kept as the fallback when spilling is disabled
/// (`spill_threshold == 0`), has no directory, or the write fails.
fn cap_tool_output_text(tool_name: &str, text: &str) -> String {
    let original_chars = text.chars().count();
    if original_chars <= MAX_TOOL_OUTPUT_CHARS_FOR_HISTORY {
        return text.to_string();
    }
    let kept = crate::util::truncate_str(text, MAX_TOOL_OUTPUT_CHARS_FOR_HISTORY);
    format!(
        "{}\n\n[Tool output truncated by jcode: tool `{}` produced {} chars; kept first {} chars to protect the remote protocol, session history, and prompt cache. Redirect large logs to a file and read targeted sections.]",
        kept, tool_name, original_chars, MAX_TOOL_OUTPUT_CHARS_FOR_HISTORY,
    )
}

/// Spill oversized tool output to `spill_dir` and keep head/tail previews
/// inline; otherwise defer to the original 512K cap.
pub(crate) fn spill_or_cap_tool_output_with_dir(
    spill_dir: Option<&Path>,
    tool_name: &str,
    text: &str,
    spill_threshold: usize,
) -> String {
    let total_chars = text.chars().count();
    if spill_threshold == 0 || total_chars <= spill_threshold {
        return cap_tool_output_text(tool_name, text);
    }
    let Some(spill_dir) = spill_dir else {
        return cap_tool_output_text(tool_name, text);
    };
    match write_spilled_tool_output(spill_dir, tool_name, text) {
        Ok(path) => {
            let preview_chars = TOOL_OUTPUT_SPILL_PREVIEW_CHARS.min(total_chars / 2);
            let head = head_chars(text, preview_chars);
            let tail = tail_chars(text, preview_chars);
            let omitted = total_chars.saturating_sub(head.chars().count() + tail.chars().count());
            format!(
                "{}\n\n...[omitted {} chars; full output saved to {} ({} bytes). Use read tool with offset/limit to inspect targeted sections]...\n\n{}",
                head,
                omitted,
                path.display(),
                text.len(),
                tail,
            )
        }
        Err(_) => cap_tool_output_text(tool_name, text),
    }
}

pub(super) fn cap_tool_output_for_history(tool_name: &str, mut output: ToolOutput) -> ToolOutput {
    let spill_dir = default_tool_output_spill_dir();
    output.output = spill_or_cap_tool_output_with_dir(
        spill_dir.as_deref(),
        tool_name,
        &output.output,
        tool_output_spill_threshold(),
    );
    output
}

pub(super) fn cap_sdk_tool_content_for_history(tool_name: &str, content: String) -> String {
    let spill_dir = default_tool_output_spill_dir();
    spill_or_cap_tool_output_with_dir(
        spill_dir.as_deref(),
        tool_name,
        &content,
        tool_output_spill_threshold(),
    )
}

/// Build live media for the session. Each connection filters out videos unless
/// it opted in, since the same turn can have both terminal and mobile viewers.
///
/// This mirrors how `render_messages_and_media` derives media from persisted
/// session history (source = ToolResult), so live-streamed images match what a
/// later History reload would produce. `tool_name` and `tool_input` provide the
/// label fallback (e.g. the `read` tool's `file_path`); `tool_call_id` anchors
/// the image to its tool message in the transcript.
pub(super) fn tool_output_side_pane_images(
    tool_call_id: &str,
    tool_name: &str,
    tool_input: &serde_json::Value,
    output: &ToolOutput,
) -> Vec<jcode_session_types::RenderedImage> {
    if output.images.is_empty() {
        return Vec::new();
    }
    let fallback_label = tool_input
        .get("file_path")
        .and_then(|value| value.as_str())
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string);
    let mut videos = crate::session::RenderedVideoBudget::default();
    output
        .images
        .iter()
        .filter(|img| {
            !img.media_type.starts_with("video/") || videos.accept(&img.media_type, &img.data)
        })
        .map(|img| jcode_session_types::RenderedImage {
            history_message_index: None,
            media_type: img.media_type.clone(),
            data: img.data.clone(),
            label: img
                .label
                .as_ref()
                .map(|label| label.trim().to_string())
                .filter(|label| !label.is_empty())
                .or_else(|| fallback_label.clone()),
            source: jcode_session_types::RenderedImageSource::ToolResult {
                tool_name: tool_name.to_string(),
            },
            anchor: Some(jcode_session_types::RenderedImageAnchor::ToolCall {
                id: tool_call_id.to_string(),
            }),
        })
        .collect()
}

/// Metadata key a tool sets to load deferred tool definitions into context.
/// Value: array of registry tool names (e.g. `mcp__github__create_issue`).
pub(crate) const TOOL_REFERENCES_METADATA_KEY: &str = "tool_references";

/// Tool names a tool output asks to load via provider-native tool references.
pub(crate) fn tool_output_references(output: &ToolOutput) -> Vec<String> {
    output
        .metadata
        .as_ref()
        .and_then(|meta| meta.get(TOOL_REFERENCES_METADATA_KEY))
        .and_then(|refs| refs.as_array())
        .map(|refs| {
            refs.iter()
                .filter_map(|name| name.as_str())
                .filter(|name| !name.is_empty())
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

/// Build the same failed receipt for blocking, streaming and inline turns.
/// Keep completed batch siblings in the transcript, not in the outer error
/// that may travel back through a provider or be written to diagnostic logs.
pub fn tool_error_result(id: &str, error: &mut anyhow::Error) -> (String, Vec<ContentBlock>) {
    let message = format!("Error: {error}");
    let output = if let Some(mut partial) = error
        .downcast_mut::<crate::tool::remote_exec::UnknownToolOutcome>()
        .and_then(|e| e.take_partial())
    {
        partial.output = format!("{message}\n\n{}", partial.output);
        cap_tool_output_for_history("partial result", partial)
    } else {
        ToolOutput::new(message)
    };
    let text = output.output.clone();
    let mut blocks = tool_output_to_content_blocks(id.into(), output);
    if let Some(ContentBlock::ToolResult { is_error, .. }) = blocks.first_mut() {
        *is_error = Some(true);
    }
    (text, blocks)
}

pub(super) fn tool_output_to_content_blocks(
    tool_use_id: String,
    output: ToolOutput,
) -> Vec<ContentBlock> {
    let references = tool_output_references(&output);
    let mut blocks = vec![ContentBlock::ToolResult {
        tool_use_id: tool_use_id.clone(),
        content: output.output,
        is_error: None,
    }];
    for img in output.images {
        let attachment = ContentBlock::attachment(img.media_type, img.data);
        let is_video = matches!(attachment, ContentBlock::Video { .. });
        blocks.push(attachment);
        if is_video {
            continue;
        }
        if let Some(label) = img.label.filter(|label| !label.trim().is_empty()) {
            blocks.push(ContentBlock::Text {
                text: format!(
                    "[Attached image associated with the preceding tool result: {}]",
                    label
                ),
                cache_control: None,
            });
        }
    }
    // References come last so image folding (which expects an image right
    // after its tool_result) is unaffected. Providers without native deferred
    // loading ignore them; the result text still names the tools.
    blocks.extend(
        references
            .into_iter()
            .map(|tool_name| ContentBlock::ToolReference {
                tool_use_id: tool_use_id.clone(),
                tool_name,
            }),
    );
    blocks
}

pub(super) fn print_tool_summary(tool: &ToolCall) {
    match tool.name.as_str() {
        "bash" => {
            if let Some(cmd) = tool.input.get("command").and_then(|v| v.as_str()) {
                let short = if cmd.len() > 60 {
                    format!("{}...", crate::util::truncate_str(cmd, 60))
                } else {
                    cmd.to_string()
                };
                println!("$ {}", short);
            }
        }
        "read" | "write" | "edit" => {
            if let Some(path) = tool.input.get("file_path").and_then(|v| v.as_str()) {
                println!("{}", path);
            }
        }
        "glob" | "grep" => {
            if let Some(pattern) = tool.input.get("pattern").and_then(|v| v.as_str()) {
                println!("'{}'", pattern);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn authoritative_diff_text_survives_history_conversion_and_serialization() {
        let text =
            "Edited f\n\nFile diff:\n```diff\n--- f\n+++ f\n@@ -39,1 +39,1 @@\n-old\n+new\n```\n";
        let blocks = tool_output_to_content_blocks(
            "edit-call".into(),
            cap_tool_output_for_history("edit", ToolOutput::new(text)),
        );
        let serialized = serde_json::to_string(&blocks).unwrap();
        let restored: Vec<ContentBlock> = serde_json::from_str(&serialized).unwrap();
        assert!(
            matches!(&restored[0], ContentBlock::ToolResult { content, tool_use_id, .. }
            if content == text && tool_use_id == "edit-call")
        );
    }

    #[test]
    fn cap_tool_output_leaves_small_output_unchanged() {
        let output = ToolOutput::new("short output");
        let capped = cap_tool_output_for_history("bash", output.clone());
        assert_eq!(capped.output, output.output);
    }

    #[test]
    fn cap_tool_output_adds_visible_truncation_notice() {
        let output = ToolOutput::new("x".repeat(MAX_TOOL_OUTPUT_CHARS_FOR_HISTORY + 10));
        let capped = cap_tool_output_for_history("bash", output);
        assert!(capped.output.len() < MAX_TOOL_OUTPUT_CHARS_FOR_HISTORY + 1_000);
        assert!(capped.output.contains("Tool output truncated by jcode"));
        assert!(capped.output.contains("tool `bash` produced"));
        assert!(capped.output.contains("Redirect large logs to a file"));
    }

    #[test]
    fn cap_sdk_tool_content_adds_same_notice() {
        let capped = cap_sdk_tool_content_for_history(
            "custom",
            "y".repeat(MAX_TOOL_OUTPUT_CHARS_FOR_HISTORY + 10),
        );
        assert!(capped.contains("Tool output truncated by jcode"));
        assert!(capped.contains("tool `custom` produced"));
    }

    #[test]
    fn spill_writes_full_output_and_keeps_head_and_tail() {
        let dir = tempfile::tempdir().expect("tempdir");
        // Distinct head/marker/tail exceeding the 32K default spill threshold.
        let text = format!("HEAD{}", "a".repeat(20_000));
        let text = format!("{text}MIDDLE{}", "b".repeat(20_000));
        let text = format!("{text}TAIL");
        let total_chars = text.chars().count();
        let result = spill_or_cap_tool_output_with_dir(
            Some(dir.path()),
            "bash",
            &text,
            TOOL_OUTPUT_SPILL_THRESHOLD_CHARS,
        );
        assert!(
            result.starts_with("HEAD"),
            "head preview kept: {:.40}",
            result
        );
        assert!(result.ends_with("TAIL"), "tail preview kept");
        assert!(result.contains("full output saved to"), "{result:.120}");
        assert!(
            result.contains("Use read tool with offset/limit"),
            "{result:.200}"
        );
        assert!(!result.contains("MIDDLE"), "middle must be omitted inline");
        let omitted_expected = total_chars - 2 * TOOL_OUTPUT_SPILL_PREVIEW_CHARS;
        assert!(
            result.contains(&format!("[omitted {omitted_expected} chars;")),
            "omitted count {omitted_expected} in: {:.200}",
            result
        );
        // The saved file holds the complete original output.
        let saved: Vec<_> = std::fs::read_dir(dir.path()).expect("read_dir").collect();
        assert_eq!(saved.len(), 1);
        let saved_path = saved[0].as_ref().expect("entry").path();
        assert!(result.contains(&saved_path.display().to_string()));
        assert_eq!(
            std::fs::read_to_string(&saved_path).expect("read saved"),
            text
        );
        assert!(
            saved_path
                .file_name()
                .expect("name")
                .to_string_lossy()
                .starts_with("bash-"),
            "spill file named after tool: {}",
            saved_path.display()
        );
    }

    #[test]
    fn spill_disabled_threshold_zero_falls_back_to_cap() {
        let dir = tempfile::tempdir().expect("tempdir");
        let text = "x".repeat(MAX_TOOL_OUTPUT_CHARS_FOR_HISTORY + 10);
        let result = spill_or_cap_tool_output_with_dir(Some(dir.path()), "bash", &text, 0);
        assert!(result.contains("Tool output truncated by jcode"));
        assert_eq!(
            std::fs::read_dir(dir.path()).expect("read_dir").count(),
            0,
            "disabled spill must not write files"
        );
    }

    #[test]
    fn spill_below_threshold_and_missing_dir_fall_back_to_cap() {
        let small = spill_or_cap_tool_output_with_dir(
            None,
            "bash",
            "short output",
            TOOL_OUTPUT_SPILL_THRESHOLD_CHARS,
        );
        assert_eq!(small, "short output");
        // Over the 32K spill threshold but under the 512K cap, with no spill
        // dir available: content is preserved verbatim (cap is a no-op here).
        let medium = "m".repeat(64 * 1024);
        let result = spill_or_cap_tool_output_with_dir(
            None,
            "bash",
            &medium,
            TOOL_OUTPUT_SPILL_THRESHOLD_CHARS,
        );
        assert_eq!(result, medium);
        // Over both thresholds with no dir: classic truncation notice.
        let huge = "h".repeat(MAX_TOOL_OUTPUT_CHARS_FOR_HISTORY + 1);
        let result = spill_or_cap_tool_output_with_dir(
            None,
            "bash",
            &huge,
            TOOL_OUTPUT_SPILL_THRESHOLD_CHARS,
        );
        assert!(result.contains("Tool output truncated by jcode"));
    }

    #[test]
    fn spill_write_failure_falls_back_to_cap() {
        // A spill path whose parent is a regular file cannot be created.
        let dir = tempfile::tempdir().expect("tempdir");
        let blocker = dir.path().join("blocker");
        std::fs::write(&blocker, b"x").expect("write blocker");
        let impossible = blocker.join("tool-outputs");
        let text = "z".repeat(MAX_TOOL_OUTPUT_CHARS_FOR_HISTORY + 10);
        let result = spill_or_cap_tool_output_with_dir(
            Some(&impossible),
            "bash",
            &text,
            TOOL_OUTPUT_SPILL_THRESHOLD_CHARS,
        );
        assert!(result.contains("Tool output truncated by jcode"));
    }
}

#[cfg(test)]
mod image_anchor_tests {
    use super::*;

    #[test]
    fn invalid_video_is_not_displayed_and_model_input_is_unchanged() {
        let output = ToolOutput::new("Video: screen.mp4").with_image("video/mp4", "bytes");
        assert!(
            tool_output_side_pane_images("call", "read", &serde_json::Value::Null, &output)
                .is_empty()
        );
        let blocks = tool_output_to_content_blocks("call".into(), output);
        assert!(
            matches!(&blocks[..], [ContentBlock::ToolResult { .. }, ContentBlock::Video { data, .. }] if data == "bytes")
        );
    }

    #[test]
    fn live_video_budget_never_suppresses_photos_or_model_blocks() {
        let mut output = ToolOutput::new("batch");
        for _ in 0..5 {
            output = output.with_image("video/webm", "GkXfow==");
        }
        let output = output.with_image("image/png", "photo");
        let media =
            tool_output_side_pane_images("call", "batch", &serde_json::Value::Null, &output);
        assert_eq!(media.len(), 5);
        assert!(media[..4].iter().all(|item| item.data == "GkXfow=="));
        assert_eq!(media[4].data, "photo");
        let blocks = tool_output_to_content_blocks("call".into(), output);
        assert_eq!(
            blocks
                .iter()
                .filter(|b| matches!(b, ContentBlock::Video { .. }))
                .count(),
            5
        );
    }

    #[test]
    fn live_batch_images_anchor_to_parent_and_have_no_history_boundary() {
        let output = ToolOutput::new("batch results")
            .with_labeled_image("image/png", "one", "first.png")
            .with_labeled_image("image/png", "two", "second.png");
        let images =
            tool_output_side_pane_images("parent-batch", "batch", &serde_json::json!({}), &output);
        assert_eq!(images.len(), 2);
        for image in &images {
            assert_eq!(
                image.anchor,
                Some(jcode_session_types::RenderedImageAnchor::ToolCall {
                    id: "parent-batch".into()
                })
            );
            assert_eq!(image.history_message_index, None);
        }
        assert_eq!(images[0].data, "one");
        assert_eq!(images[1].data, "two");
        assert_eq!(images[0].label.as_deref(), Some("first.png"));
    }
}
