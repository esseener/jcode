use crate::DisplayMessage;
use jcode_config_types::{DiagramDisplayMode, DiffDisplayMode, LatexRenderingMode};
use ratatui::layout::Alignment;
use ratatui::text::{Line, Span};
use std::borrow::Cow;
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, OnceLock};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct MessageCacheKey {
    width: u16,
    diff_mode: DiffDisplayMode,
    message_hash: u64,
    content_len: usize,
    diagram_mode: DiagramDisplayMode,
    centered: bool,
    mermaid_epoch: u64,
    mermaid_aspect_bucket: Option<u16>,
    show_agentgrep_output: bool,
    show_bash_output: bool,
    tool_call_details: bool,
    latex_rendering: LatexRenderingMode,
    show_link_urls: bool,
}

struct CachedLineEntry {
    lines: Arc<Vec<Line<'static>>>,
    bytes: usize,
    last_access: u64,
}

struct MessageCacheState {
    entries: HashMap<MessageCacheKey, CachedLineEntry>,
    order: VecDeque<MessageCacheKey>,
    total_bytes: usize,
    access_counter: u64,
    max_bytes: usize,
}

impl Default for MessageCacheState {
    fn default() -> Self {
        Self {
            entries: HashMap::new(),
            order: VecDeque::new(),
            total_bytes: 0,
            access_counter: 0,
            max_bytes: MESSAGE_CACHE_MAX_BYTES,
        }
    }
}

impl MessageCacheState {
    fn next_stamp(&mut self) -> u64 {
        self.access_counter = self.access_counter.wrapping_add(1);
        if self.access_counter == 0 {
            self.access_counter = 1;
        }
        self.access_counter
    }

    #[cfg(test)]
    fn get(&mut self, key: &MessageCacheKey) -> Option<Vec<Line<'static>>> {
        self.get_arc(key).map(|lines| lines.as_ref().clone())
    }

    /// Look up a cached entry and refresh its LRU access stamp.
    fn get_arc(&mut self, key: &MessageCacheKey) -> Option<Arc<Vec<Line<'static>>>> {
        let stamp = self.next_stamp();
        let entry = self.entries.get_mut(key)?;
        entry.last_access = stamp;
        Some(Arc::clone(&entry.lines))
    }

    #[cfg(test)]
    fn insert(&mut self, key: MessageCacheKey, lines: Vec<Line<'static>>) {
        self.insert_arc(key, Arc::new(lines));
    }

    fn insert_arc(&mut self, key: MessageCacheKey, lines: Arc<Vec<Line<'static>>>) {
        let bytes = estimate_lines_bytes(&lines);
        let stamp = self.next_stamp();
        if let Some(existing) = self.entries.get_mut(&key) {
            self.total_bytes = self.total_bytes.saturating_sub(existing.bytes) + bytes;
            existing.lines = lines;
            existing.bytes = bytes;
            existing.last_access = stamp;
        } else {
            if bytes > self.max_bytes {
                return;
            }
            self.entries.insert(
                key.clone(),
                CachedLineEntry {
                    lines,
                    bytes,
                    last_access: stamp,
                },
            );
            self.order.push_back(key);
            self.total_bytes += bytes;
        }
        self.evict_over_budget();
    }

    fn evict_over_budget(&mut self) {
        while !self.entries.is_empty()
            && (self.entries.len() > MESSAGE_CACHE_LIMIT || self.total_bytes > self.max_bytes)
        {
            let Some(lru_key) = self
                .entries
                .iter()
                .min_by_key(|(_, entry)| entry.last_access)
                .map(|(key, _)| key.clone())
            else {
                break;
            };
            if let Some(evicted) = self.entries.remove(&lru_key) {
                self.total_bytes = self.total_bytes.saturating_sub(evicted.bytes);
            }
            if let Some(position) = self.order.iter().position(|key| key == &lru_key) {
                self.order.remove(position);
            }
        }
    }
}

static MESSAGE_CACHE: OnceLock<Mutex<MessageCacheState>> = OnceLock::new();

fn message_cache() -> &'static Mutex<MessageCacheState> {
    MESSAGE_CACHE.get_or_init(|| Mutex::new(MessageCacheState::default()))
}

/// Release cached rendered lines without altering source messages. Existing
/// callers retain their own lines, and the next render rebuilds missing entries.
pub fn clear_message_cache() {
    let Some(cache) = MESSAGE_CACHE.get() else {
        return;
    };
    let mut cache = cache
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    *cache = MessageCacheState::default();
}

const MESSAGE_CACHE_LIMIT: usize = 2048;

/// Maximum estimated bytes retained by the rendered-message cache.
pub(crate) const MESSAGE_CACHE_MAX_BYTES: usize = 64 * 1024 * 1024;

/// Estimate the heap bytes retained by rendered lines: the `Line`/`Span`
/// structures (including span capacity) plus each span's text bytes.
pub(crate) fn estimate_lines_bytes(lines: &[Line<'static>]) -> usize {
    let mut total = 0usize;
    for line in lines {
        total += std::mem::size_of::<Line<'static>>();
        total += line.spans.capacity() * std::mem::size_of::<Span<'static>>();
        for span in &line.spans {
            total += span.content.len();
        }
    }
    total
}

/// Runtime-sensitive inputs that affect message rendering but are not intrinsic to a message.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MessageCacheContext {
    pub diagram_mode: DiagramDisplayMode,
    pub centered: bool,
    pub mermaid_epoch: u64,
    pub mermaid_aspect_bucket: Option<u16>,
    pub show_agentgrep_output: bool,
    pub show_bash_output: bool,
    pub tool_call_details: bool,
    pub latex_rendering: LatexRenderingMode,
    pub show_link_urls: bool,
}

pub fn left_pad_lines_for_centered_mode(lines: &mut [Line<'static>], width: u16) {
    let max_line_width = lines.iter().map(Line::width).max().unwrap_or(0);
    let pad = (width as usize).saturating_sub(max_line_width) / 2;
    if pad == 0 {
        return;
    }

    let pad_str = " ".repeat(pad);
    for line in lines {
        line.spans.insert(0, Span::raw(pad_str.clone()));
        line.alignment = Some(Alignment::Left);
    }
}

pub fn centered_wrap_width(width: u16, centered: bool, centered_max_width: usize) -> usize {
    let width = width as usize;
    if centered {
        width.min(centered_max_width).max(1)
    } else {
        width.max(1)
    }
}

pub fn get_cached_message_lines<F>(
    msg: &DisplayMessage,
    width: u16,
    diff_mode: DiffDisplayMode,
    context: MessageCacheContext,
    render: F,
) -> Vec<Line<'static>>
where
    F: FnOnce(&DisplayMessage, u16, DiffDisplayMode) -> Vec<Line<'static>>,
{
    with_message_lines(msg, width, diff_mode, context, render, |lines| {
        lines.into_owned()
    })
}

/// Inspect cached rendered lines without cloning their spans or text. Misses use
/// the same renderer and cache key as `get_cached_message_lines`.
/// The cache lock is only held for short lookups and inserts; rendering and
/// projection always run outside the lock so they may safely reenter it.
pub fn project_cached_message_lines<F, P, R>(
    msg: &DisplayMessage,
    width: u16,
    diff_mode: DiffDisplayMode,
    context: MessageCacheContext,
    render: F,
    project: P,
) -> R
where
    F: FnOnce(&DisplayMessage, u16, DiffDisplayMode) -> Vec<Line<'static>>,
    P: FnOnce(&[Line<'static>]) -> R,
{
    with_message_lines(msg, width, diff_mode, context, render, |lines| {
        project(&lines)
    })
}

// On a cache miss, move large rendered replies into the prepared body. Small
// renders still serve both the owned and borrowed APIs from the same entry.
fn with_message_lines<R>(
    msg: &DisplayMessage,
    width: u16,
    diff_mode: DiffDisplayMode,
    context: MessageCacheContext,
    render: impl FnOnce(&DisplayMessage, u16, DiffDisplayMode) -> Vec<Line<'static>>,
    project: impl FnOnce(Cow<'_, [Line<'static>]>) -> R,
) -> R {
    if cfg!(test) {
        return project(Cow::Owned(render(msg, width, diff_mode)));
    }

    let key = message_cache_key(msg, width, diff_mode, context);
    let cached = {
        let mut cache = match message_cache().lock() {
            Ok(c) => c,
            Err(poisoned) => poisoned.into_inner(),
        };
        cache.get_arc(&key)
    };
    if let Some(lines) = cached {
        return project(Cow::Borrowed(&lines));
    }
    let lines = render(msg, width, diff_mode);
    if !fits_message_cache(&lines) {
        return project(Cow::Owned(lines));
    }
    let lines = Arc::new(lines);
    let result = project(Cow::Borrowed(&lines));
    {
        let mut cache = match message_cache().lock() {
            Ok(c) => c,
            Err(poisoned) => poisoned.into_inner(),
        };
        cache.insert_arc(key, lines);
    }
    result
}

fn message_cache_key(
    msg: &DisplayMessage,
    width: u16,
    diff_mode: DiffDisplayMode,
    context: MessageCacheContext,
) -> MessageCacheKey {
    // Only messages that actually contain a Mermaid diagram depend on the
    // deferred-render epoch. Zeroing the epoch for every other message keeps
    // one diagram landing on disk from invalidating the whole session cache.
    let mermaid_epoch = if msg.content.contains("```mermaid") {
        context.mermaid_epoch
    } else {
        0
    };
    MessageCacheKey {
        width,
        diff_mode,
        message_hash: msg.stable_cache_hash(),
        content_len: msg.content.len(),
        diagram_mode: context.diagram_mode,
        centered: context.centered,
        mermaid_epoch,
        mermaid_aspect_bucket: context.mermaid_aspect_bucket,
        show_agentgrep_output: context.show_agentgrep_output,
        show_bash_output: context.show_bash_output,
        tool_call_details: context.tool_call_details,
        latex_rendering: context.latex_rendering,
        show_link_urls: context.show_link_urls,
    }
}

#[cfg(test)]
fn project_with_cache<R>(
    cache: &mut MessageCacheState,
    key: MessageCacheKey,
    render: impl FnOnce() -> Vec<Line<'static>>,
    project: impl FnOnce(Cow<'_, [Line<'static>]>) -> R,
) -> R {
    if let Some(lines) = cache.get_arc(&key) {
        return project(Cow::Borrowed(&lines));
    }
    let lines = render();
    if !fits_message_cache(&lines) {
        return project(Cow::Owned(lines));
    }
    let lines = Arc::new(lines);
    let result = project(Cow::Borrowed(&lines));
    cache.insert_arc(key, lines);
    result
}

// This is a second, unwrapped copy of each message at each viewport width.
// Budget the derived allocations, not the input: a short styled list can
// expand to thousands of spans, and a huge collapsed tool can render one row.
const MAX_CACHED_MESSAGE_BYTES: usize = 64 * 1024;

fn fits_message_cache(lines: &Vec<Line<'static>>) -> bool {
    let mut bytes = lines.capacity() * size_of::<Line>();
    for line in lines {
        bytes += line.spans.capacity() * size_of::<Span>();
        if bytes > MAX_CACHED_MESSAGE_BYTES {
            return false;
        }
        for span in &line.spans {
            if let Cow::Owned(text) = &span.content {
                bytes += text.capacity();
            }
        }
    }
    bytes <= MAX_CACHED_MESSAGE_BYTES
}

#[cfg(test)]
mod tests {
    use super::*;

    fn context() -> MessageCacheContext {
        MessageCacheContext {
            diagram_mode: DiagramDisplayMode::default(),
            centered: false,
            mermaid_epoch: 0,
            mermaid_aspect_bucket: None,
            show_agentgrep_output: true,
            show_bash_output: true,
            tool_call_details: true,
            latex_rendering: LatexRenderingMode::Image,
            show_link_urls: false,
        }
    }

    #[test]
    fn projection_borrows_same_lines_on_miss_and_hit_and_caches_empty_results() {
        let msg = DisplayMessage::todos("{}");
        let key = message_cache_key(&msg, 80, DiffDisplayMode::Off, context());
        let mut cache = MessageCacheState::default();
        let lines = vec![Line::from("owned text".to_owned())];
        let text_ptr = lines[0].spans[0].content.as_ptr();
        let ptr = project_with_cache(
            &mut cache,
            key.clone(),
            || lines,
            |lines| {
                assert_eq!(lines[0].spans[0].content.as_ptr(), text_ptr);
                lines.as_ptr()
            },
        );
        project_with_cache(
            &mut cache,
            key.clone(),
            || panic!("cache hit rendered"),
            |lines| {
                assert_eq!(lines.as_ptr(), ptr);
                assert_eq!(lines[0].spans[0].content.as_ptr(), text_ptr);
            },
        );
        cache.insert(key.clone(), Vec::new());
        assert!(project_with_cache(
            &mut cache,
            key,
            || panic!("empty hit rendered"),
            |lines| lines.is_empty()
        ));
    }

    #[test]
    fn oversized_renders_move_to_the_body_without_pinning_or_cloning() {
        let msg = DisplayMessage::assistant("short source");
        let key = message_cache_key(&msg, 80, DiffDisplayMode::Off, context());
        let mut cache = MessageCacheState::default();
        let mut truncated = String::with_capacity(MAX_CACHED_MESSAGE_BYTES);
        truncated.push_str("preview");
        for lines in [
            // Line::from(String) splits and copies the text, losing spare capacity.
            vec![Line::from(Span::raw(truncated))],
            vec![Line::from(vec![
                Span::raw("x");
                MAX_CACHED_MESSAGE_BYTES / size_of::<Span>()
            ])],
            vec![Line::default(); MAX_CACHED_MESSAGE_BYTES / size_of::<Line>() + 1],
        ] {
            let ptr = lines.as_ptr();
            let moved = project_with_cache(&mut cache, key.clone(), || lines, |v| v.into_owned());
            assert_eq!(moved.as_ptr(), ptr);
            assert!(cache.entries.is_empty());
            assert!(cache.order.is_empty());
        }
    }

    #[test]
    fn projection_uses_every_message_key_and_render_context_input() {
        let mut msg = DisplayMessage::todos("{}");
        msg.title = Some("Pinned todos".into());
        let context = context();
        let key = message_cache_key(&msg, 80, DiffDisplayMode::Off, context);
        let mut cache = MessageCacheState::default();
        cache.insert(key.clone(), vec![Line::from("cached")]);
        let mut changed_keys = vec![
            message_cache_key(&msg, 79, DiffDisplayMode::Off, context),
            message_cache_key(&msg, 80, DiffDisplayMode::Inline, context),
        ];
        macro_rules! changed_context {
            ($field:ident, $value:expr) => {
                changed_keys.push(message_cache_key(
                    &msg,
                    80,
                    DiffDisplayMode::Off,
                    MessageCacheContext {
                        $field: $value,
                        ..context
                    },
                ));
            };
        }
        changed_context!(diagram_mode, DiagramDisplayMode::Margin);
        changed_context!(centered, true);
        changed_context!(mermaid_aspect_bucket, Some(7));
        changed_context!(show_agentgrep_output, false);
        changed_context!(show_bash_output, false);
        changed_context!(tool_call_details, false);
        changed_context!(latex_rendering, LatexRenderingMode::Unicode);
        changed_context!(show_link_urls, true);
        // Non-Mermaid messages ignore mermaid_epoch entirely.
        assert_eq!(
            message_cache_key(
                &msg,
                80,
                DiffDisplayMode::Off,
                MessageCacheContext {
                    mermaid_epoch: 1,
                    ..context
                },
            ),
            key
        );
        let mut changed = msg.clone();
        changed.title = None;
        changed_keys.push(message_cache_key(
            &changed,
            80,
            DiffDisplayMode::Off,
            context,
        ));
        changed = msg.clone();
        changed.content = "[]".into();
        changed_keys.push(message_cache_key(
            &changed,
            80,
            DiffDisplayMode::Off,
            context,
        ));
        changed = msg.clone();
        changed.role = "system".into();
        changed_keys.push(message_cache_key(
            &changed,
            80,
            DiffDisplayMode::Off,
            context,
        ));
        changed = msg.clone();
        changed.content = r#"{"todos":[]}"#.into();
        changed_keys.push(message_cache_key(
            &changed,
            80,
            DiffDisplayMode::Off,
            context,
        ));
        for changed_key in changed_keys {
            assert_ne!(changed_key, key);
            assert!(project_with_cache(
                &mut cache,
                changed_key,
                Vec::new,
                |lines| lines.is_empty()
            ));
        }
        assert!(!project_with_cache(
            &mut cache,
            key,
            || panic!("original entry lost"),
            |lines| lines.is_empty()
        ));
    }

    #[test]
    fn clearing_message_cache_releases_owned_lines_and_capacity() {
        let key = MessageCacheKey {
            width: 80,
            diff_mode: DiffDisplayMode::default(),
            message_hash: 9,
            content_len: 100,
            diagram_mode: DiagramDisplayMode::default(),
            centered: false,
            mermaid_epoch: 0,
            mermaid_aspect_bucket: None,
            show_agentgrep_output: true,
            show_bash_output: true,
            tool_call_details: true,
            latex_rendering: LatexRenderingMode::Image,
            show_link_urls: false,
        };
        let mut isolated_cache = MessageCacheState::default();
        isolated_cache.insert(key.clone(), vec![Line::from("image")]);
        let unicode_key = MessageCacheKey {
            latex_rendering: LatexRenderingMode::Unicode,
            show_link_urls: false,
            ..key.clone()
        };
        assert!(isolated_cache.get(&unicode_key).is_none());
        let link_urls_key = MessageCacheKey {
            show_link_urls: true,
            ..key.clone()
        };
        assert!(isolated_cache.get(&link_urls_key).is_none());
        assert!(isolated_cache.get(&key).is_some());
        let weak = {
            let mut cache = message_cache().lock().unwrap();
            cache.insert(key.clone(), vec![Line::from("derived text".repeat(100))]);
            Arc::downgrade(&cache.entries.get(&key).unwrap().lines)
        };
        clear_message_cache();
        assert!(weak.upgrade().is_none());
        let cache = message_cache().lock().unwrap();
        assert!(cache.entries.is_empty());
        assert_eq!(cache.entries.capacity(), 0);
        assert!(cache.order.is_empty());
        assert_eq!(cache.order.capacity(), 0);
        assert_eq!(cache.total_bytes, 0);
    }

    #[test]
    fn centered_wrap_width_caps_centered_width() {
        assert_eq!(centered_wrap_width(120, true, 96), 96);
        assert_eq!(centered_wrap_width(80, true, 96), 80);
        assert_eq!(centered_wrap_width(120, false, 96), 120);
    }

    fn cache_key(message_hash: u64) -> MessageCacheKey {
        MessageCacheKey {
            width: 80,
            diff_mode: DiffDisplayMode::default(),
            message_hash,
            content_len: 10,
            diagram_mode: DiagramDisplayMode::default(),
            centered: false,
            mermaid_epoch: 0,
            mermaid_aspect_bucket: None,
            show_agentgrep_output: true,
            show_bash_output: true,
            tool_call_details: true,
            latex_rendering: LatexRenderingMode::Image,
            show_link_urls: false,
        }
    }

    #[test]
    fn lru_hit_keeps_hot_entry_from_eviction() {
        let mut cache = MessageCacheState::default();
        for hash in 0..MESSAGE_CACHE_LIMIT as u64 {
            cache.insert(cache_key(hash), vec![Line::from("x")]);
        }
        assert!(cache.get_arc(&cache_key(0)).is_some());
        cache.insert(cache_key(MESSAGE_CACHE_LIMIT as u64), vec![Line::from("x")]);
        assert!(
            cache.get_arc(&cache_key(0)).is_some(),
            "recently used entry must survive eviction"
        );
        assert!(
            cache.get_arc(&cache_key(1)).is_none(),
            "least recently used entry must be evicted first"
        );
    }

    #[test]
    fn byte_budget_evicts_least_recently_used_entry() {
        let lines = || vec![Line::from("x".repeat(100))];
        let entry_bytes = estimate_lines_bytes(&lines());
        assert!(entry_bytes > 100);
        let mut cache = MessageCacheState::default();
        cache.max_bytes = entry_bytes * 2;
        cache.insert(cache_key(1), lines());
        cache.insert(cache_key(2), lines());
        assert!(cache.get_arc(&cache_key(1)).is_some());
        cache.insert(cache_key(3), lines());
        assert!(cache.get_arc(&cache_key(1)).is_some());
        assert!(cache.get_arc(&cache_key(2)).is_none());
        assert!(cache.get_arc(&cache_key(3)).is_some());
        assert!(cache.total_bytes <= cache.max_bytes);
    }

    #[test]
    fn non_mermaid_message_survives_mermaid_epoch_change() {
        let msg = DisplayMessage::assistant("plain answer without diagrams");
        let base = context();
        let key_at_epoch = |epoch| {
            message_cache_key(
                &msg,
                80,
                DiffDisplayMode::Off,
                MessageCacheContext {
                    mermaid_epoch: epoch,
                    ..base
                },
            )
        };
        assert_eq!(key_at_epoch(0), key_at_epoch(42));
        let mut cache = MessageCacheState::default();
        cache.insert(key_at_epoch(0), vec![Line::from("cached")]);
        assert!(cache.get_arc(&key_at_epoch(42)).is_some());
    }

    #[test]
    fn mermaid_message_key_tracks_mermaid_epoch() {
        let msg = DisplayMessage::assistant("```mermaid\nflowchart LR\nA --> B\n```");
        let base = context();
        let key_at_epoch = |epoch| {
            message_cache_key(
                &msg,
                80,
                DiffDisplayMode::Off,
                MessageCacheContext {
                    mermaid_epoch: epoch,
                    ..base
                },
            )
        };
        assert_ne!(key_at_epoch(0), key_at_epoch(1));
        let mut cache = MessageCacheState::default();
        cache.insert(key_at_epoch(0), vec![Line::from("small")]);
        assert!(cache.get_arc(&key_at_epoch(1)).is_none());
        assert!(cache.get_arc(&key_at_epoch(0)).is_some());
    }

    #[test]
    fn left_pad_lines_aligns_to_centered_block() {
        let mut lines = vec![Line::from("abc")];
        left_pad_lines_for_centered_mode(&mut lines, 9);
        assert_eq!(lines[0].to_string(), "   abc");
        assert_eq!(lines[0].alignment, Some(Alignment::Left));
    }
}
