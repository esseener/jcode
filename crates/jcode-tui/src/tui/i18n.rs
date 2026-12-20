//! Lightweight TUI language selection for high-frequency status text.
//!
//! Priority: explicit `JCODE_LANG` (`zh*` / `en*`) wins; otherwise (outside
//! tests) the `always_reply_zh` feature flag, then `LC_ALL`, then `LANG`.
//! Under `#[cfg(test)]` the default is English so every existing English
//! TUI assertion keeps passing regardless of the developer's locale.

/// Parse an explicit `JCODE_LANG` value: `zh*` -> `Some(true)`,
/// `en*` -> `Some(false)`, anything else (or empty) -> `None`.
fn parse_jcode_lang(value: Option<&str>) -> Option<bool> {
    let value = value?.trim().to_ascii_lowercase();
    if value.starts_with("zh") {
        Some(true)
    } else if value.starts_with("en") {
        Some(false)
    } else {
        None
    }
}

fn contains_zh(value: Option<&str>) -> bool {
    value
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .is_some_and(|value| value.to_ascii_lowercase().contains("zh"))
}

/// Pure language decision, split out for unit tests.
///
/// 1. `JCODE_LANG` = `zh*` -> Chinese, `en*` -> English (overrides all).
/// 2. `always_reply_zh` -> Chinese.
/// 3. `LC_ALL` containing `zh` if set, else `LANG` containing `zh`.
pub(crate) fn is_zh_from(
    jcode_lang: Option<&str>,
    lc_all: Option<&str>,
    lang: Option<&str>,
    always_reply_zh: bool,
) -> bool {
    if let Some(zh) = parse_jcode_lang(jcode_lang) {
        return zh;
    }
    if always_reply_zh {
        return true;
    }
    let lc_all = lc_all.map(str::trim).filter(|value| !value.is_empty());
    match lc_all {
        Some(lc_all) => lc_all.to_ascii_lowercase().contains("zh"),
        None => contains_zh(lang),
    }
}

fn env_var(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .filter(|value| !value.trim().is_empty())
}

/// Whether the TUI should render high-frequency status text in Chinese.
pub(crate) fn is_zh() -> bool {
    let jcode_lang = env_var("JCODE_LANG");
    #[cfg(test)]
    {
        // Protect the whole repo's English assertions: an explicit
        // JCODE_LANG still wins, everything else defaults to English.
        parse_jcode_lang(jcode_lang.as_deref()).unwrap_or(false)
    }
    #[cfg(not(test))]
    {
        is_zh_from(
            jcode_lang.as_deref(),
            env_var("LC_ALL").as_deref(),
            env_var("LANG").as_deref(),
            crate::config::config().features.always_reply_zh,
        )
    }
}

/// Pick the Chinese string when [`is_zh`], otherwise the English one.
pub(crate) fn t<'a>(en: &'a str, zh: &'a str) -> &'a str {
    if is_zh() { zh } else { en }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jcode_lang_overrides_everything() {
        assert!(is_zh_from(
            Some("zh_CN.UTF-8"),
            Some("en_US"),
            Some("en_US"),
            false
        ));
        assert!(is_zh_from(Some("ZH"), None, None, false));
        assert!(!is_zh_from(
            Some("en_US"),
            Some("zh_CN"),
            Some("zh_CN"),
            true
        ));
        assert!(!is_zh_from(Some("en"), None, None, true));
    }

    #[test]
    fn always_reply_zh_applies_when_jcode_lang_unset_or_unknown() {
        assert!(is_zh_from(None, Some("en_US"), Some("en_US"), true));
        assert!(is_zh_from(Some("fr_FR"), None, None, true));
        assert!(is_zh_from(Some(""), None, None, true));
    }

    #[test]
    fn locale_fallback_uses_lc_all_then_lang() {
        assert!(is_zh_from(None, Some("zh_CN.UTF-8"), Some("en_US"), false));
        assert!(!is_zh_from(None, Some("en_US.UTF-8"), Some("zh_CN"), false));
        assert!(is_zh_from(None, Some(""), Some("zh_CN"), false));
        assert!(is_zh_from(None, None, Some("zh_TW.UTF-8"), false));
        assert!(!is_zh_from(None, None, Some("en_US.UTF-8"), false));
        assert!(!is_zh_from(None, None, None, false));
    }

    #[test]
    fn test_build_defaults_to_english_and_t_picks_english() {
        // No (valid) JCODE_LANG in the test environment => English, which is
        // what keeps existing English TUI assertions stable.
        if parse_jcode_lang(env_var("JCODE_LANG").as_deref()).is_none() {
            assert!(!is_zh());
            assert_eq!(t("queued", "\u{5df2}\u{6392}\u{961f}"), "queued");
        }
    }
}
