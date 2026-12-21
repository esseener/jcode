use super::*;

/// Mark the last two user messages carrying text with an ephemeral
/// `cache_control` breakpoint (Anthropic allows up to four).
///
/// Marking only the newest user message made the breakpoint migrate every
/// turn: the previously marked message lost its marker on the next request,
/// so its wire form changed in the middle of the prefix. Keeping the
/// previous breakpoint in place for one extra turn means the prefix that
/// was cached last turn is re-sent byte-for-byte, and only the tail grows.
pub(super) fn add_cache_breakpoint(messages: &mut [Message]) -> bool {
    let mut marked_any = false;
    let mut remaining = 2usize;
    for msg in messages.iter_mut().rev() {
        if remaining == 0 {
            break;
        }
        if !matches!(msg.role, Role::User)
            || !msg
                .content
                .iter()
                .any(|b| matches!(b, ContentBlock::Text { .. }))
        {
            continue;
        }
        remaining -= 1;
        marked_any = true;
        if let Some(block_index) = msg
            .content
            .iter()
            .rposition(|block| matches!(block, ContentBlock::Text { .. }))
            && matches!(
                &msg.content[block_index],
                ContentBlock::Text {
                    cache_control: None,
                    ..
                }
            )
            && let ContentBlock::Text { cache_control, .. } = &mut msg.content[block_index]
        {
            *cache_control = Some(CacheControl::ephemeral(None));
        }
    }
    marked_any
}
