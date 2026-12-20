//! Backend-neutral width measurement and line wrapping.
//!
//! Wrapping needs to know how "wide" text is, but width is backend-specific:
//! the terminal measures in monospace columns, the desktop measures in pixels
//! via font metrics. We abstract that behind [`WidthMeasure`] so the wrapping
//! algorithm itself is shared.

use crate::model::{StyledLine, StyledSpan};

/// Measures the display width of text in a backend's units.
pub trait WidthMeasure {
    /// Width of a whole string in this backend's units.
    fn measure(&self, text: &str) -> usize;

    /// Width of a single `char`. Defaults to measuring a one-char string, but
    /// backends can override for speed.
    fn measure_char(&self, ch: char) -> usize {
        let mut buf = [0u8; 4];
        self.measure(ch.encode_utf8(&mut buf))
    }
}

/// Terminal-style measurer: Unicode display columns (what ratatui uses).
#[derive(Debug, Clone, Copy, Default)]
pub struct ColumnWidth;

impl WidthMeasure for ColumnWidth {
    fn measure(&self, text: &str) -> usize {
        use unicode_width::UnicodeWidthStr;
        text.width()
    }

    fn measure_char(&self, ch: char) -> usize {
        use unicode_width::UnicodeWidthChar;
        ch.width().unwrap_or(0)
    }
}

/// Wrap a single styled line to `max_width` (in the measurer's units),
/// preserving span styling across the wrap boundary. Wrapping prefers to break
/// at whitespace; words longer than `max_width` are hard-split.
///
/// Alignment is carried onto every produced line.
pub fn wrap_line<M: WidthMeasure>(
    line: &StyledLine,
    max_width: usize,
    measure: &M,
) -> Vec<StyledLine> {
    if max_width == 0 {
        return vec![line.clone()];
    }
    if measure.measure(&line.plain_text()) <= max_width {
        return vec![line.clone()];
    }

    let mut out: Vec<StyledLine> = Vec::new();
    let mut cur: Vec<StyledSpan> = Vec::new();
    let mut cur_width = 0usize;

    let push_line = |out: &mut Vec<StyledLine>, spans: Vec<StyledSpan>| {
        out.push(StyledLine {
            spans,
            alignment: line.alignment,
        });
    };

    // Collect tokens across all spans first so Kinsoku look-ahead/behind
    // can see neighbouring units even across a span (styling) boundary.
    let mut tokens: Vec<(&StyledSpan, &str)> = Vec::new();
    for span in &line.spans {
        for token in tokenize(&span.text) {
            tokens.push((span, token));
        }
    }
    // Last non-whitespace token already placed, for judging ASCII
    // punctuation that immediately follows a CJK unit (no-start set).
    let mut prev_non_ws: Option<&str> = None;
    for idx in 0..tokens.len() {
        let (span, token) = tokens[idx];
        let tok_width = measure.measure(token);
        let is_ws = token.chars().all(char::is_whitespace);
        let no_start = !is_ws && is_no_start_token(token, prev_non_ws);
        let no_end = !is_ws && is_no_end_token(token);
        if cur_width + tok_width <= max_width {
            // Kinsoku no-end: an opening bracket that would be stranded at
            // this line's end moves down with the next unit, unless that
            // unit is no-start punctuation or this line is still empty.
            if no_end && !cur_effectively_empty(&cur) {
                if let Some(next) = next_non_ws_token(&tokens, idx + 1) {
                    let next_width = measure.measure(next);
                    if !is_no_start_token(next, Some(token))
                        && cur_width + tok_width + next_width > max_width
                    {
                        push_line(&mut out, std::mem::take(&mut cur));
                        cur_width = 0;
                    }
                }
            }
            push_token(&mut cur, span, token);
            cur_width += tok_width;
            if !is_ws {
                prev_non_ws = Some(token);
            }
            continue;
        }
        // Token doesn't fit on the current line.
        if is_ws {
            if !cur.is_empty() {
                push_line(&mut out, std::mem::take(&mut cur));
                cur_width = 0;
            }
            continue;
        }
        // Kinsoku no-start: keep it bound to the previous unit even if that
        // overflows by this one unit, then break. Empty line falls through.
        if no_start && !cur.is_empty() {
            push_token(&mut cur, span, token);
            push_line(&mut out, std::mem::take(&mut cur));
            cur_width = 0;
            prev_non_ws = Some(token);
            continue;
        }
        if !cur.is_empty() {
            push_line(&mut out, std::mem::take(&mut cur));
            cur_width = 0;
        }
        if tok_width <= max_width {
            push_token(&mut cur, span, token);
            cur_width += tok_width;
        } else {
            // Hard-split an over-long word by char width.
            let mut chunk = String::new();
            let mut chunk_w = 0usize;
            for ch in token.chars() {
                let cw = measure.measure_char(ch);
                if chunk_w + cw > max_width && !chunk.is_empty() {
                    push_token(&mut cur, span, &chunk);
                    push_line(&mut out, std::mem::take(&mut cur));
                    chunk.clear();
                    chunk_w = 0;
                }
                chunk.push(ch);
                chunk_w += cw;
            }
            if !chunk.is_empty() {
                push_token(&mut cur, span, &chunk);
                cur_width = chunk_w;
            }
        }
        prev_non_ws = Some(token);
    }

    if !cur.is_empty() {
        push_line(&mut out, cur);
    }
    if out.is_empty() {
        out.push(StyledLine {
            spans: vec![],
            alignment: line.alignment,
        });
    }
    out
}

/// Wrap many lines.
pub fn wrap_lines<M: WidthMeasure>(
    lines: &[StyledLine],
    max_width: usize,
    measure: &M,
) -> Vec<StyledLine> {
    lines
        .iter()
        .flat_map(|l| wrap_line(l, max_width, measure))
        .collect()
}

fn push_token(cur: &mut Vec<StyledSpan>, src: &StyledSpan, text: &str) {
    // Merge into the previous span when it shares styling, to avoid span
    // fragmentation across token boundaries.
    if let Some(last) = cur.last_mut()
        && last.role == src.role
        && last.fill == src.fill
        && last.attrs == src.attrs
        && last.latex == src.latex
    {
        last.text.push_str(text);
        return;
    }
    cur.push(StyledSpan {
        text: text.to_string(),
        latex: src.latex.clone(),
        role: src.role,
        fill: src.fill,
        attrs: src.attrs,
    });
}

/// Whether a char belongs to a CJK / fullwidth natural unit: Han, kana,
/// Hangul, fullwidth forms and CJK compatibility blocks. Each such char is
/// a wrapping unit of its own, unlike an ASCII word which stays whole.
fn is_cjk_char(ch: char) -> bool {
    matches!(ch,
        '\u{1100}'..='\u{11FF}'
        | '\u{2E80}'..='\u{A4CF}'
        | '\u{AC00}'..='\u{D7AF}'
        | '\u{F900}'..='\u{FAFF}'
        | '\u{FE30}'..='\u{FE6F}'
        | '\u{FF00}'..='\u{FF60}'
        | '\u{FFE0}'..='\u{FFE6}'
        | '\u{20000}'..='\u{2FA1F}'
        | '\u{30000}'..='\u{3134F}')
}

/// Kinsoku no-start: this token must not head a line. Fullwidth punctuation
/// always qualifies; ASCII punctuation only when it follows a CJK unit.
fn is_no_start_token(token: &str, prev_non_ws: Option<&str>) -> bool {
    let Some(first) = token.chars().next() else {
        return false;
    };
    if matches!(
        first,
        '\u{3001}'
            | '\u{3002}'
            | '\u{FF0C}'
            | '\u{FF0E}'
            | '\u{FF1B}'
            | '\u{FF1A}'
            | '\u{FF1F}'
            | '\u{FF01}'
            | '\u{FF09}'
            | '\u{300B}'
            | '\u{300D}'
            | '\u{300F}'
            | '\u{3011}'
            | '\u{3015}'
            | '\u{3009}'
            | '\u{201D}'
            | '\u{2019}'
            | '\u{2026}'
            | '\u{2014}'
            | '\u{00B7}'
            | '\u{30FB}'
    ) {
        return true;
    }
    if matches!(first, ',' | '.' | ';' | ':' | '?' | '!' | ')' | ']' | '}') {
        return prev_non_ws
            .and_then(|prev| prev.chars().last())
            .is_some_and(is_cjk_char);
    }
    false
}

/// Kinsoku no-end: opening punctuation that must not be stranded at line end.
fn is_no_end_token(token: &str) -> bool {
    token.chars().last().is_some_and(|ch| {
        matches!(
            ch,
            '\u{FF08}'
                | '\u{300A}'
                | '\u{300C}'
                | '\u{300E}'
                | '\u{3010}'
                | '\u{3014}'
                | '\u{3008}'
                | '\u{201C}'
                | '\u{2018}'
        )
    })
}

fn cur_effectively_empty(cur: &[StyledSpan]) -> bool {
    cur.iter().all(|span| span.text.trim().is_empty())
}

fn next_non_ws_token<'a>(tokens: &[(&'a StyledSpan, &'a str)], from: usize) -> Option<&'a str> {
    tokens[from..]
        .iter()
        .map(|(_, token)| *token)
        .find(|token| !token.chars().all(char::is_whitespace))
}

/// Split text into wrapping units: whitespace runs, whole ASCII words
/// (alphanumerics and ASCII punctuation stay glued to their word run), and
/// one unit per CJK/fullwidth char so a long spaceless Chinese run wraps
/// at natural character boundaries instead of as one over-long word.
fn tokenize(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut prev: Option<char> = None;
    for (idx, ch) in text.char_indices() {
        if let Some(p) = prev {
            let boundary =
                p.is_whitespace() != ch.is_whitespace() || is_cjk_char(ch) || is_cjk_char(p);
            if boundary {
                out.push(&text[start..idx]);
                start = idx;
            }
        }
        prev = Some(ch);
    }
    if start < text.len() {
        out.push(&text[start..]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::StyledSpan;

    fn plain(text: &str) -> StyledLine {
        StyledLine::from_spans(vec![StyledSpan::plain(text)])
    }

    fn texts(lines: &[StyledLine]) -> Vec<String> {
        lines.iter().map(|l| l.plain_text()).collect()
    }

    #[test]
    fn pure_chinese_long_sentence_wraps_naturally() {
        let src = "\u{8fd9}\u{662f}\u{4e00}\u{4e2a}\u{5f88}\u{957f}\u{7684}\u{4e2d}\u{6587}\u{53e5}\u{5b50}";
        let wrapped = wrap_line(&plain(src), 10, &ColumnWidth);
        assert!(wrapped.len() > 1, "{:?}", texts(&wrapped));
        // First line is fully used (5 wide chars), no big blank gap.
        assert_eq!(wrapped[0].plain_text(), &src[..15]);
        for line in &wrapped {
            assert!(ColumnWidth.measure(&line.plain_text()) <= 10);
        }
        let joined: String = wrapped.iter().map(|l| l.plain_text()).collect();
        assert_eq!(joined, src);
    }

    #[test]
    fn mixed_chinese_english_wraps_without_splitting_words() {
        let src = "hello\u{4e16}\u{754c}world\u{4e2d}\u{6587}test\u{6d4b}\u{8bd5}end";
        let wrapped = wrap_line(&plain(src), 8, &ColumnWidth);
        assert!(wrapped.len() > 1, "{:?}", texts(&wrapped));
        for line in &wrapped {
            assert!(ColumnWidth.measure(&line.plain_text()) <= 8, "{line:?}");
        }
        let joined: String = wrapped.iter().map(|l| l.plain_text()).collect();
        assert_eq!(joined, src);
        // ASCII words are never split across lines.
        for word in ["hello", "world", "test"] {
            assert!(
                wrapped.iter().any(|l| l.plain_text().contains(word)),
                "{word} split across lines: {:?}",
                texts(&wrapped)
            );
        }
    }

    #[test]
    fn no_start_punctuation_never_heads_a_line() {
        let src = "\u{4f60}\u{597d}\u{4e16}\u{754c}\u{ff0c}\u{518d}\u{89c1}";
        let wrapped = wrap_line(&plain(src), 4, &ColumnWidth);
        assert!(wrapped.len() > 1, "{:?}", texts(&wrapped));
        for line in &wrapped {
            assert!(
                !line.plain_text().starts_with('\u{ff0c}'),
                "comma headed a line: {:?}",
                texts(&wrapped)
            );
        }
        let joined: String = wrapped.iter().map(|l| l.plain_text()).collect();
        assert_eq!(joined, src);
        // ASCII comma right after CJK obeys the same rule.
        let src2 = "\u{4f60}\u{597d}\u{4e16}\u{754c},\u{518d}\u{89c1}";
        let wrapped2 = wrap_line(&plain(src2), 5, &ColumnWidth);
        for line in &wrapped2 {
            assert!(
                !line.plain_text().starts_with(','),
                "ascii comma headed a line: {:?}",
                texts(&wrapped2)
            );
        }
        let joined2: String = wrapped2.iter().map(|l| l.plain_text()).collect();
        assert_eq!(joined2, src2);
    }

    #[test]
    fn no_end_opening_punctuation_not_stranded_at_line_end() {
        let src = "\u{4f60}\u{597d}\u{ff08}\u{4e16}\u{754c}\u{4f60}\u{597d}\u{ff09}";
        let wrapped = wrap_line(&plain(src), 6, &ColumnWidth);
        assert!(wrapped.len() > 1, "{:?}", texts(&wrapped));
        for line in &wrapped {
            assert!(
                !line.plain_text().ends_with('\u{ff08}'),
                "opening bracket stranded at line end: {:?}",
                texts(&wrapped)
            );
        }
        let joined: String = wrapped.iter().map(|l| l.plain_text()).collect();
        assert_eq!(joined, src);
    }

    #[test]
    fn extremely_narrow_width_still_terminates() {
        let src = "\u{4f60}\u{597d}ab\u{ff0c}\u{4e16}";
        let wrapped = wrap_line(&plain(src), 1, &ColumnWidth);
        assert!(!wrapped.is_empty());
        let joined: String = wrapped.iter().map(|l| l.plain_text()).collect();
        assert_eq!(joined, src);
    }
}
