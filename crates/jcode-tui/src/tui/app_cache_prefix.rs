use super::*;

impl App {
    /// Native agent-loop providers (Antigravity ACP) send only the latest
    /// user task per request; the server-side session owns the transcript.
    /// Such a signature has no system prompt, no tools (`"[]"` = 2 chars)
    /// and at most one message. Diffing two of those fabricates
    /// `message_prefix_changed=true` on every turn (production:
    /// `system_chars=Some(0) tools_json_chars=Some(2) message_count=Some(1)`),
    /// so prefix evidence must be suppressed, not reported.
    pub(super) fn kv_cache_signature_is_incremental_delta(
        signature: &KvCacheRequestSignature,
    ) -> bool {
        signature.message_count <= 1
            && signature.system_static_chars == 0
            && signature.tools_json_chars <= 2
    }

    pub(super) fn kv_cache_request_is_incremental_delta(
        request: &PendingKvCacheRequest,
    ) -> bool {
        request
            .signature
            .as_ref()
            .is_some_and(Self::kv_cache_signature_is_incremental_delta)
    }

    pub(super) fn kv_cache_checked_prefix_unchanged(request: &PendingKvCacheRequest) -> bool {
        let Some((previous, current)) = request
            .baseline
            .as_ref()
            .and_then(|baseline| baseline.signature.as_ref())
            .zip(request.signature.as_ref())
        else {
            return false;
        };
        previous.message_count > 0
            && previous.system_static_hash != 0
            && previous.tools_hash != 0
            && previous.message_hashes.len() == previous.message_count
            && current.message_hashes.len() == current.message_count
            && current.system_static_hash == previous.system_static_hash
            && current.tools_hash == previous.tools_hash
            && current.tool_count == previous.tool_count
            && Self::kv_cache_signatures_prefix_match(current, previous)
    }
}
