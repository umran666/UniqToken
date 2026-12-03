//! Deterministic UTF-8/ASCII pre-tokenizer scanner (issue #154).
//!
//! Replaces the monolithic alternating regex on hot paths while preserving
//! left-to-right alternation order, $O(n)$ worst-case execution, and zero
//! false emoji triggers on SentencePiece metaspace (`U+2581`, UTF-8 `E2 96 81`).

#![cfg_attr(test, allow(dead_code))]

use regex::Regex;
use std::sync::OnceLock;
use unicode_general_category::{GeneralCategory, get_general_category};

const METASPACE_UTF8: [u8; 3] = [0xE2, 0x96, 0x81];

const FLAG_ALPHA: u8 = 1 << 0;
const FLAG_DIGIT: u8 = 1 << 1;
const FLAG_HEX: u8 = 1 << 2;
const FLAG_WS: u8 = 1 << 3;
const FLAG_EMAIL_LOCAL: u8 = 1 << 4;
const FLAG_ALNUM_UNDERSCORE: u8 = 1 << 5;

const ASCII_FLAGS: [u8; 128] = {
    let mut table = [0u8; 128];
    let mut i = 0usize;
    while i < 128 {
        let b = i as u8;
        let mut flags = 0u8;
        if b.is_ascii_alphabetic() {
            flags |= FLAG_ALPHA | FLAG_EMAIL_LOCAL | FLAG_ALNUM_UNDERSCORE;
        }
        if b.is_ascii_digit() {
            flags |= FLAG_DIGIT | FLAG_HEX | FLAG_EMAIL_LOCAL | FLAG_ALNUM_UNDERSCORE;
        }
        if matches!(b, b'a'..=b'f' | b'A'..=b'F') {
            flags |= FLAG_HEX;
        }
        if matches!(b, b' ' | b'\t'..=b'\r' | 0x1C..=0x1F) {
            flags |= FLAG_WS;
        }
        if matches!(b, b'_' | b'.' | b'+' | b'-') {
            flags |= FLAG_EMAIL_LOCAL;
        }
        if b == b'_' {
            flags |= FLAG_ALNUM_UNDERSCORE;
        }
        table[i] = flags;
        i += 1;
    }
    table
};

static SPECIAL_RE: OnceLock<Regex> = OnceLock::new();
static URL_HOST_RE: OnceLock<Regex> = OnceLock::new();
static EMAIL_DOMAIN_RE: OnceLock<Regex> = OnceLock::new();
static EMOJI_RE: OnceLock<Regex> = OnceLock::new();

#[inline]
fn special_re() -> &'static Regex {
    SPECIAL_RE.get_or_init(|| Regex::new(r"\A<\|[^\s|]+\|>").unwrap())
}

#[inline]
fn url_end(text: &str) -> Option<usize> {
    // Python re defines a word character as a Unicode letter, number, or '_'.
    // Capture the last host character so we can inspect the next character
    // without consuming it as part of the URL.
    let host = URL_HOST_RE.get_or_init(|| {
        Regex::new(concat!(
            r"\Ahttps?://[a-zA-Z0-9][-a-zA-Z0-9@:%._+~#=]{1,256}\.[a-zA-Z0-9()]{0,5}",
            r"(?:([a-zA-Z0-9])(?:[^\p{L}\p{N}_]|\z)|([()])[\p{L}\p{N}_])",
        ))
        .unwrap()
    });
    let matched = host.captures(text)?;
    let mut end = matched.get(1).or_else(|| matched.get(2))?.end();
    for &b in &text.as_bytes()[end..] {
        if !(b.is_ascii_alphanumeric() || b"-()@:%_+.~#?&/=".contains(&b)) {
            break;
        }
        end += 1;
    }
    Some(end)
}

#[inline]
fn email_domain_re() -> &'static Regex {
    EMAIL_DOMAIN_RE.get_or_init(|| Regex::new(r"\A@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+").unwrap())
}

#[inline]
fn emoji_re() -> &'static Regex {
    EMOJI_RE.get_or_init(|| {
        Regex::new(
            r"\A(?:[\U0001F300-\U0001FAFF]|[\u2600-\u26FF]|[\u2700-\u27BF])(?:[\uFE0E\uFE0F])?(?:[\U0001F3FB-\U0001F3FF])?(?:\u200D(?:[\U0001F300-\U0001FAFF]|[\u2600-\u26FF]|[\u2700-\u27BF])(?:[\uFE0E\uFE0F])?(?:[\U0001F3FB-\U0001F3FF])?)*",
        )
        .unwrap()
    })
}

#[cfg(any(test, all(feature = "python", feature = "allocation-profile")))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ScanTriggerStats {
    pub tokens_emitted: usize,
    pub special_candidates: usize,
    pub special_matched: usize,
    pub url_candidates: usize,
    pub url_matched: usize,
    pub email_candidates: usize,
    pub email_domain_checks: usize,
    pub email_matched: usize,
    pub emoji_candidates: usize,
    pub emoji_matched: usize,
    pub unicode_word_scans: usize,
    pub ascii_fast_tokens: usize,
}

trait ScanObserver {
    fn on_special_candidate(&mut self);
    fn on_special_matched(&mut self);
    fn on_url_candidate(&mut self);
    fn on_url_matched(&mut self);
    fn on_email_candidate(&mut self);
    fn on_email_domain_check(&mut self);
    fn on_email_matched(&mut self);
    fn on_emoji_candidate(&mut self);
    fn on_emoji_matched(&mut self);
    fn on_unicode_word_scan(&mut self);
    fn on_ascii_fast_token(&mut self);
    fn on_token_emitted(&mut self);
}

struct NoopObserver;

impl ScanObserver for NoopObserver {
    #[inline(always)]
    fn on_special_candidate(&mut self) {}
    #[inline(always)]
    fn on_special_matched(&mut self) {}
    #[inline(always)]
    fn on_url_candidate(&mut self) {}
    #[inline(always)]
    fn on_url_matched(&mut self) {}
    #[inline(always)]
    fn on_email_candidate(&mut self) {}
    #[inline(always)]
    fn on_email_domain_check(&mut self) {}
    #[inline(always)]
    fn on_email_matched(&mut self) {}
    #[inline(always)]
    fn on_emoji_candidate(&mut self) {}
    #[inline(always)]
    fn on_emoji_matched(&mut self) {}
    #[inline(always)]
    fn on_unicode_word_scan(&mut self) {}
    #[inline(always)]
    fn on_ascii_fast_token(&mut self) {}
    #[inline(always)]
    fn on_token_emitted(&mut self) {}
}

#[cfg(any(test, all(feature = "python", feature = "allocation-profile")))]
struct CountingObserver<'a>(&'a mut ScanTriggerStats);

#[cfg(any(test, all(feature = "python", feature = "allocation-profile")))]
impl ScanObserver for CountingObserver<'_> {
    #[inline(always)]
    fn on_special_candidate(&mut self) {
        self.0.special_candidates += 1;
    }
    #[inline(always)]
    fn on_special_matched(&mut self) {
        self.0.special_matched += 1;
    }
    #[inline(always)]
    fn on_url_candidate(&mut self) {
        self.0.url_candidates += 1;
    }
    #[inline(always)]
    fn on_url_matched(&mut self) {
        self.0.url_matched += 1;
    }
    #[inline(always)]
    fn on_email_candidate(&mut self) {
        self.0.email_candidates += 1;
    }
    #[inline(always)]
    fn on_email_domain_check(&mut self) {
        self.0.email_domain_checks += 1;
    }
    #[inline(always)]
    fn on_email_matched(&mut self) {
        self.0.email_matched += 1;
    }
    #[inline(always)]
    fn on_emoji_candidate(&mut self) {
        self.0.emoji_candidates += 1;
    }
    #[inline(always)]
    fn on_emoji_matched(&mut self) {
        self.0.emoji_matched += 1;
    }
    #[inline(always)]
    fn on_unicode_word_scan(&mut self) {
        self.0.unicode_word_scans += 1;
    }
    #[inline(always)]
    fn on_ascii_fast_token(&mut self) {
        self.0.ascii_fast_tokens += 1;
    }
    #[inline(always)]
    fn on_token_emitted(&mut self) {
        self.0.tokens_emitted += 1;
    }
}

#[inline]
fn ascii_has(b: u8, flag: u8) -> bool {
    b < 0x80 && (ASCII_FLAGS[b as usize] & flag) != 0
}

#[inline]
fn is_metaspace_at(bytes: &[u8], pos: usize) -> bool {
    pos + 2 < bytes.len()
        && bytes[pos] == METASPACE_UTF8[0]
        && bytes[pos + 1] == METASPACE_UTF8[1]
        && bytes[pos + 2] == METASPACE_UTF8[2]
}

/// Exact UTF-8 candidate check for `[\u{2600}-\u{27BF}]` and `[\u{1F300}-\u{1FAFF}]`.
///
/// U+2581 (`▁`) encodes as `E2 96 81` (`b1 == 0x96`), which is strictly below
/// `0x98` so SentencePiece markers never enter the emoji matcher.
#[inline]
pub(crate) fn is_emoji_candidate_at(bytes: &[u8], pos: usize) -> bool {
    matches!(
        bytes.get(pos..),
        Some([0xE2, 0x98..=0x9E, _, ..]) | Some([0xF0, 0x9F, 0x8C..=0xAB, _, ..])
    )
}

#[inline]
fn is_cjk_char(ch: char) -> bool {
    matches!(
        ch as u32,
        0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0x3040..=0x30FF | 0xAC00..=0xD7AF
    )
}

#[inline]
fn is_word_char(ch: char) -> bool {
    if ch.is_ascii() {
        return ch.is_ascii_alphabetic();
    }
    matches!(
        get_general_category(ch),
        GeneralCategory::UppercaseLetter
            | GeneralCategory::LowercaseLetter
            | GeneralCategory::TitlecaseLetter
            | GeneralCategory::ModifierLetter
            | GeneralCategory::OtherLetter
            | GeneralCategory::LetterNumber
            | GeneralCategory::OtherNumber
    )
}

#[inline]
fn is_alnum_or_underscore_char(ch: char) -> bool {
    if ch.is_ascii() {
        return ascii_has(ch as u8, FLAG_ALNUM_UNDERSCORE);
    }
    matches!(
        get_general_category(ch),
        GeneralCategory::UppercaseLetter
            | GeneralCategory::LowercaseLetter
            | GeneralCategory::TitlecaseLetter
            | GeneralCategory::ModifierLetter
            | GeneralCategory::OtherLetter
            | GeneralCategory::DecimalNumber
            | GeneralCategory::LetterNumber
            | GeneralCategory::OtherNumber
    )
}

#[inline]
fn is_decimal_digit_char(ch: char) -> bool {
    if ch.is_ascii() {
        return ch.is_ascii_digit();
    }
    get_general_category(ch) == GeneralCategory::DecimalNumber
}

#[inline]
fn is_regex_whitespace_char(ch: char) -> bool {
    if ch.is_ascii() {
        return ascii_has(ch as u8, FLAG_WS);
    }
    ch.is_whitespace()
}

#[inline]
fn find_at_from(bytes: &[u8], start: usize) -> Option<usize> {
    if start >= bytes.len() {
        return None;
    }
    // Safe byte scan for ASCII '@' (`0x40` cannot appear as a UTF-8 continuation byte).
    bytes[start..]
        .iter()
        .position(|&b| b == b'@')
        .map(|rel| start + rel)
}

#[inline]
fn consume_alnum_or_underscore_run(text: &str, bytes: &[u8], mut end: usize) -> usize {
    let len = bytes.len();
    loop {
        while end < len && ascii_has(bytes[end], FLAG_ALNUM_UNDERSCORE) {
            end += 1;
        }
        if end < len && bytes[end] >= 0x80 {
            let ch = text[end..].chars().next().unwrap();
            if is_alnum_or_underscore_char(ch) {
                end += ch.len_utf8();
                continue;
            }
        }
        break;
    }
    end
}

#[inline]
fn consume_cjk_run(text: &str, bytes: &[u8], mut end: usize) -> usize {
    let len = bytes.len();
    while end < len && bytes[end] >= 0x80 {
        let ch = text[end..].chars().next().unwrap();
        if is_cjk_char(ch) {
            end += ch.len_utf8();
        } else {
            break;
        }
    }
    end
}

#[inline]
fn consume_word_tail(text: &str, bytes: &[u8], mut end: usize) -> usize {
    let len = bytes.len();
    loop {
        while end < len && ascii_has(bytes[end], FLAG_ALPHA) {
            end += 1;
        }
        if end >= len {
            break;
        }
        let b = bytes[end];
        if b == b'\'' {
            if let Some(next_ch) = text[end + 1..].chars().next() {
                if is_word_char(next_ch) {
                    end += 1 + next_ch.len_utf8();
                    continue;
                }
            }
            break;
        }
        if b == 0xE2 && end + 2 < len && bytes[end + 1] == 0x80 && bytes[end + 2] == 0x99 {
            if let Some(next_ch) = text[end + 3..].chars().next() {
                if is_word_char(next_ch) {
                    end += 3 + next_ch.len_utf8();
                    continue;
                }
            }
            break;
        }
        if b >= 0x80 {
            let ch = text[end..].chars().next().unwrap();
            if is_word_char(ch) {
                end += ch.len_utf8();
                continue;
            }
        }
        break;
    }
    end
}

#[inline]
fn try_hex_after(bytes: &[u8], start: usize) -> Option<usize> {
    if start + 2 < bytes.len() && bytes[start] == b'0' {
        match bytes[start + 1] {
            b'x' | b'X' if ascii_has(bytes[start + 2], FLAG_HEX) => {
                let mut end = start + 3;
                while end < bytes.len() && ascii_has(bytes[end], FLAG_HEX) {
                    end += 1;
                }
                return Some(end);
            }
            b'b' | b'B' if matches!(bytes[start + 2], b'0' | b'1') => {
                let mut end = start + 3;
                while end < bytes.len() && matches!(bytes[end], b'0' | b'1') {
                    end += 1;
                }
                return Some(end);
            }
            _ => {}
        }
    }
    None
}

#[inline]
fn consume_number_up_to_3(text: &str, bytes: &[u8], mut end: usize) -> usize {
    let len = bytes.len();
    let mut count = 0usize;
    while count < 3 && end < len {
        let b = bytes[end];
        if b.is_ascii_digit() {
            end += 1;
            count += 1;
        } else if b >= 0x80 {
            let ch = text[end..].chars().next().unwrap();
            if is_decimal_digit_char(ch) {
                end += ch.len_utf8();
                count += 1;
            } else {
                break;
            }
        } else {
            break;
        }
    }
    end
}

#[inline]
fn consume_whitespace_run(text: &str, bytes: &[u8], mut end: usize) -> usize {
    let len = bytes.len();
    loop {
        while end < len && ascii_has(bytes[end], FLAG_WS) {
            end += 1;
        }
        if end < len && bytes[end] >= 0x80 {
            let ch = text[end..].chars().next().unwrap();
            if ch.is_whitespace() {
                end += ch.len_utf8();
                continue;
            }
        }
        break;
    }
    end
}

fn try_for_each_pretoken_span_observed<O: ScanObserver, E>(
    text: &str,
    obs: &mut O,
    mut emit: impl FnMut(usize, usize) -> Result<(), E>,
) -> Result<(), E> {
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut pos = 0usize;
    let mut next_at = find_at_from(bytes, 0);
    let mut email_fail_until = 0usize;

    while pos < len {
        while let Some(at) = next_at {
            if at > pos {
                break;
            }
            next_at = find_at_from(bytes, pos + 1);
        }

        // Metaspace prefix ('▁', E2 96 81) cannot begin special_token, url, email, or emoji.
        if is_metaspace_at(bytes, pos) {
            let after = pos + 3;
            if after < len {
                let b_next = bytes[after];
                if matches!(b_next, b'#' | b'@') {
                    let tail = consume_alnum_or_underscore_run(text, bytes, after + 1);
                    if tail > after + 1 {
                        obs.on_token_emitted();
                        emit(pos, tail)?;
                        pos = tail;
                        continue;
                    }
                } else if ascii_has(b_next, FLAG_ALPHA) {
                    let end = consume_word_tail(text, bytes, after + 1);
                    obs.on_ascii_fast_token();
                    obs.on_token_emitted();
                    emit(pos, end)?;
                    pos = end;
                    continue;
                } else if b_next == b'0' {
                    if let Some(end) = try_hex_after(bytes, after) {
                        obs.on_ascii_fast_token();
                        obs.on_token_emitted();
                        emit(pos, end)?;
                        pos = end;
                        continue;
                    }
                    let end = consume_number_up_to_3(text, bytes, after);
                    obs.on_ascii_fast_token();
                    obs.on_token_emitted();
                    emit(pos, end)?;
                    pos = end;
                    continue;
                } else if b_next.is_ascii_digit() {
                    let end = consume_number_up_to_3(text, bytes, after);
                    obs.on_ascii_fast_token();
                    obs.on_token_emitted();
                    emit(pos, end)?;
                    pos = end;
                    continue;
                } else if b_next >= 0x80 {
                    let ch = text[after..].chars().next().unwrap();
                    let ch_end = after + ch.len_utf8();
                    if is_cjk_char(ch) {
                        let end = consume_cjk_run(text, bytes, ch_end);
                        obs.on_token_emitted();
                        emit(pos, end)?;
                        pos = end;
                        continue;
                    }
                    if is_word_char(ch) {
                        obs.on_unicode_word_scan();
                        let end = consume_word_tail(text, bytes, ch_end);
                        obs.on_token_emitted();
                        emit(pos, end)?;
                        pos = end;
                        continue;
                    }
                    if is_decimal_digit_char(ch) {
                        let end = consume_number_up_to_3(text, bytes, after);
                        obs.on_token_emitted();
                        emit(pos, end)?;
                        pos = end;
                        continue;
                    }
                }
            }

            let mut end = after;
            while is_metaspace_at(bytes, end) {
                end += 3;
            }
            obs.on_token_emitted();
            emit(pos, end)?;
            pos = end;
            continue;
        }

        let b = bytes[pos];

        // 1. special_token: <|[^\s|]+|>
        if b == b'<' && pos + 1 < len && bytes[pos + 1] == b'|' {
            obs.on_special_candidate();
            if let Some(m) = special_re().find(&text[pos..]) {
                obs.on_special_matched();
                let end = pos + m.end();
                obs.on_token_emitted();
                emit(pos, end)?;
                pos = end;
                continue;
            }
        }

        // 2. url: checked at 'h' before email or word commitment.
        if b == b'h' && (bytes[pos..].starts_with(b"http://") || bytes[pos..].starts_with(b"https://")) {
            obs.on_url_candidate();
            if let Some(url_len) = url_end(&text[pos..]) {
                obs.on_url_matched();
                let end = pos + url_len;
                obs.on_token_emitted();
                emit(pos, end)?;
                pos = end;
                continue;
            }
        }

        // 3. email: deferred candidate check up to next_at; monotonic email_fail_until enforces O(n).
        if let Some(at) = next_at {
            if pos >= email_fail_until && ascii_has(b, FLAG_EMAIL_LOCAL) {
                obs.on_email_candidate();
                let mut k = pos + 1;
                while k < at && ascii_has(bytes[k], FLAG_EMAIL_LOCAL) {
                    k += 1;
                }
                if k < at {
                    email_fail_until = k + 1;
                } else {
                    obs.on_email_domain_check();
                    if let Some(m) = email_domain_re().find(&text[at..]) {
                        obs.on_email_matched();
                        let end = at + m.end();
                        obs.on_token_emitted();
                        emit(pos, end)?;
                        pos = end;
                        continue;
                    }
                    email_fail_until = at + 1;
                    next_at = find_at_from(bytes, at + 1);
                }
            }
        }

        if b < 0x80 {
            if ascii_has(b, FLAG_ALPHA) {
                let end = consume_word_tail(text, bytes, pos + 1);
                obs.on_ascii_fast_token();
                obs.on_token_emitted();
                emit(pos, end)?;
                pos = end;
            } else if b == b'0' {
                let end = try_hex_after(bytes, pos).unwrap_or_else(|| consume_number_up_to_3(text, bytes, pos));
                obs.on_ascii_fast_token();
                obs.on_token_emitted();
                emit(pos, end)?;
                pos = end;
            } else if b.is_ascii_digit() {
                let end = consume_number_up_to_3(text, bytes, pos);
                obs.on_ascii_fast_token();
                obs.on_token_emitted();
                emit(pos, end)?;
                pos = end;
            } else if ascii_has(b, FLAG_WS) {
                let end = consume_whitespace_run(text, bytes, pos + 1);
                obs.on_ascii_fast_token();
                obs.on_token_emitted();
                emit(pos, end)?;
                pos = end;
            } else if b == b'#' || b == b'@' {
                let tail = consume_alnum_or_underscore_run(text, bytes, pos + 1);
                let end = if tail > pos + 1 { tail } else { pos + 1 };
                obs.on_token_emitted();
                emit(pos, end)?;
                pos = end;
            } else {
                obs.on_ascii_fast_token();
                obs.on_token_emitted();
                emit(pos, pos + 1)?;
                pos += 1;
            }
        } else {
            if is_emoji_candidate_at(bytes, pos) {
                obs.on_emoji_candidate();
                if let Some(m) = emoji_re().find(&text[pos..]) {
                    obs.on_emoji_matched();
                    let end = pos + m.end();
                    obs.on_token_emitted();
                    emit(pos, end)?;
                    pos = end;
                    continue;
                }
            }
            let ch = text[pos..].chars().next().unwrap();
            let ch_end = pos + ch.len_utf8();
            if is_cjk_char(ch) {
                let end = consume_cjk_run(text, bytes, ch_end);
                obs.on_token_emitted();
                emit(pos, end)?;
                pos = end;
            } else if is_word_char(ch) {
                obs.on_unicode_word_scan();
                let end = consume_word_tail(text, bytes, ch_end);
                obs.on_token_emitted();
                emit(pos, end)?;
                pos = end;
            } else if is_decimal_digit_char(ch) {
                let end = consume_number_up_to_3(text, bytes, pos);
                obs.on_token_emitted();
                emit(pos, end)?;
                pos = end;
            } else if is_regex_whitespace_char(ch) {
                let end = consume_whitespace_run(text, bytes, ch_end);
                obs.on_token_emitted();
                emit(pos, end)?;
                pos = end;
            } else {
                obs.on_token_emitted();
                emit(pos, ch_end)?;
                pos = ch_end;
            }
        }
    }
    Ok(())
}

pub(crate) fn try_for_each_pretoken_span<E>(
    text: &str,
    emit: impl FnMut(usize, usize) -> Result<(), E>,
) -> Result<(), E> {
    let mut obs = NoopObserver;
    try_for_each_pretoken_span_observed(text, &mut obs, emit)
}

#[cfg(any(test, feature = "python"))]
pub(crate) fn for_each_pretoken_span(text: &str, mut emit: impl FnMut(usize, usize)) {
    let _ = try_for_each_pretoken_span(text, |s, e| {
        emit(s, e);
        Ok::<(), std::convert::Infallible>(())
    });
}

#[cfg(any(test, feature = "python"))]
pub(crate) fn scan_pretoken_spans(text: &str) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    for_each_pretoken_span(text, |s, e| spans.push((s, e)));
    spans
}

#[cfg(any(test, all(feature = "python", feature = "allocation-profile")))]
pub(crate) fn count_pretoken_trigger_stats_for(text: &str, stats: &mut ScanTriggerStats) {
    let mut obs = CountingObserver(stats);
    let _ = try_for_each_pretoken_span_observed(text, &mut obs, |_, _| Ok::<(), std::convert::Infallible>(()));
}

#[cfg(test)]
pub(crate) fn scan_pretoken_spans_with_stats(text: &str) -> (Vec<(usize, usize)>, ScanTriggerStats) {
    let mut spans = Vec::new();
    let mut stats = ScanTriggerStats::default();
    let mut obs = CountingObserver(&mut stats);
    let _ = try_for_each_pretoken_span_observed(text, &mut obs, |s, e| {
        spans.push((s, e));
        Ok::<(), std::convert::Infallible>(())
    });
    (spans, stats)
}

#[cfg(test)]
pub(crate) fn get_full_pretok_regex() -> &'static Regex {
    static PRETOK_FULL_REGEX: OnceLock<Regex> = OnceLock::new();
    PRETOK_FULL_REGEX.get_or_init(|| {
        let escaped_space = regex::escape("\u{2581}");
        let special_token = r"<\|[^\s|]+\|>";
        let url = r"https?://[a-zA-Z0-9][-a-zA-Z0-9@:%._\+~#=]{1,256}\.[a-zA-Z0-9()]{1,6}\b(?:[-a-zA-Z0-9()@:%_\+.~#?&/=]*)";
        let email = r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+";
        let hashtag = format!(r"{}?#[\p{{L}}\p{{N}}_]+", escaped_space);
        let mention = format!(r"{}?@[\p{{L}}\p{{N}}_]+", escaped_space);
        let emoji = r"(?:[\U0001F300-\U0001FAFF]|[\u2600-\u26FF]|[\u2700-\u27BF])(?:[\uFE0E\uFE0F])?(?:[\U0001F3FB-\U0001F3FF])?(?:\u200D(?:[\U0001F300-\U0001FAFF]|[\u2600-\u26FF]|[\u2700-\u27BF])(?:[\uFE0E\uFE0F])?(?:[\U0001F3FB-\U0001F3FF])?)*";
        let cjk = format!(r"{}?[\u4e00-\u9fff\u3400-\u4dbf\u3040-\u30ff\uac00-\ud7af]+", escaped_space);
        let word = format!(r"{}?[\p{{L}}\p{{Nl}}\p{{No}}]+(?:['’][\p{{L}}\p{{Nl}}\p{{No}}]+)*", escaped_space);
        let hex_number = format!(r"{}?0[xX][0-9a-fA-F]+|{}?0[bB][01]+", escaped_space, escaped_space);
        let number = format!(r"{}?\d{{1,3}}", escaped_space);
        let space_marker = format!(r"{}+", escaped_space);
        let whitespace = r"[\s\x1c-\x1f]+";
        let punctuation = format!(r"{}?[^\p{{L}}\p{{N}}_\s\x1c-\x1f{}]|{}?_", escaped_space, escaped_space, escaped_space);
        let patterns = [
            special_token,
            url,
            email,
            &hashtag,
            &mention,
            emoji,
            &cjk,
            &word,
            &hex_number,
            &number,
            &space_marker,
            whitespace,
            &punctuation,
        ];
        let combined = patterns
            .into_iter()
            .map(|p| format!("(?:{})", p))
            .collect::<Vec<_>>()
            .join("|");
        Regex::new(&combined).unwrap()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn oracle_spans(text: &str) -> Vec<(usize, usize)> {
        get_full_pretok_regex()
            .find_iter(text)
            .map(|m| (m.start(), m.end()))
            .collect()
    }

    fn fuzz_oracle_spans(text: &str, python_word: &Regex) -> Vec<(usize, usize)> {
        let oracle = get_full_pretok_regex();
        let mut spans = Vec::new();
        let mut pos = 0;
        while pos < text.len() {
            let suffix = &text[pos..];
            let mut len = oracle.find(suffix).unwrap().end();
            if suffix.starts_with("http://") || suffix.starts_with("https://") {
                if let Some(boundary) = suffix.find(|ch: char| !ch.is_ascii()) {
                    // The URL grammar is ASCII. At the first non-ASCII scalar,
                    // give the original regex the Python word-boundary context:
                    // EOF acts as a nonword, and '_' is a word but cannot finish
                    // a TLD. The sentinel itself cannot belong to the real URL.
                    let mut ascii = suffix[..boundary].to_owned();
                    if python_word.is_match(&suffix[boundary..]) {
                        ascii.push('_');
                    }
                    len = oracle.find(&ascii).unwrap().end().min(boundary);
                }
            }
            spans.push((pos, pos + len));
            pos += len;
        }
        spans
    }

    #[test]
    fn test_emoji_candidate_excludes_metaspace_and_triggers_only_emoji() {
        assert!(!is_emoji_candidate_at("\u{2581}".as_bytes(), 0));
        assert!(!is_emoji_candidate_at("\u{2581}hello".as_bytes(), 0));
        assert!(!is_emoji_candidate_at("\u{2019}".as_bytes(), 0));
        assert!(!is_emoji_candidate_at("→".as_bytes(), 0));
        assert!(!is_emoji_candidate_at("नमस्ते".as_bytes(), 0));
        assert!(!is_emoji_candidate_at("中文".as_bytes(), 0));

        assert!(is_emoji_candidate_at("☀".as_bytes(), 0));
        assert!(is_emoji_candidate_at("✂".as_bytes(), 0));
        assert!(is_emoji_candidate_at("➿".as_bytes(), 0));
        assert!(is_emoji_candidate_at("🚀".as_bytes(), 0));
        assert!(is_emoji_candidate_at("👩\u{200d}💻".as_bytes(), 0));
        assert!(is_emoji_candidate_at("🫥".as_bytes(), 0));

        // Bounds-safe access at and past slice end, and truncated multi-byte prefixes.
        assert!(!is_emoji_candidate_at(&[], 0));
        let sun = "☀".as_bytes();
        assert!(!is_emoji_candidate_at(sun, sun.len()));
        assert!(!is_emoji_candidate_at(sun, sun.len() + 1));
        assert!(!is_emoji_candidate_at(&[0xE2], 0));
        assert!(!is_emoji_candidate_at(&[0xE2, 0x98], 0));
        assert!(!is_emoji_candidate_at(&[0xF0, 0x9F, 0x8C], 0));
    }

    #[test]
    fn span_capacity_tracks_emitted_spans_for_long_words() {
        let word = "a".repeat(1 << 20);
        let spans = scan_pretoken_spans(&word);
        assert_eq!(spans, [(0, word.len())]);
        assert_eq!(spans.capacity(), scan_pretoken_spans("a").capacity());
    }

    #[test]
    fn url_host_uses_python_word_boundaries() {
        for (text, expected) in [
            ("http://ab.co", Some("http://ab.co")),
            ("http://ab.co\u{203f}", Some("http://ab.co")),
            ("http://ab.co\u{0301}", Some("http://ab.co")),
            ("http://ab.co\u{200c}", Some("http://ab.co")),
            ("http://ab.co²", None),
            ("http://ab.co漢", None),
            ("http://ab.co_", None),
            ("http://ab.()\u{203f}", None),
            ("http://ab.()²", Some("http://ab.()")),
            ("http://ab.()_x", Some("http://ab.()_x")),
            ("https://ab.co/a_1?x=y&z=2#n漢", Some("https://ab.co/a_1?x=y&z=2#n")),
            ("http://ab.cd.ef\u{203f}", Some("http://ab.cd.ef")),
        ] {
            assert_eq!(url_end(text).map(|end| &text[..end]), expected, "{text}");
        }

        // The old Rust regex treated UNDERTIE as a word character. This URL
        // boundary intentionally follows the Python reference instead.
        let text = "http://ab.co\u{203f}";
        let chunks = |spans: Vec<(usize, usize)>| {
            spans.into_iter().map(|(s, e)| &text[s..e]).collect::<Vec<_>>()
        };
        assert_eq!(chunks(oracle_spans(text)), ["http", ":", "/", "/", "ab", ".", "co", "\u{203f}"]);
        assert_eq!(chunks(scan_pretoken_spans(text)), ["http://ab.co", "\u{203f}"]);
    }

    #[test]
    fn test_try_for_each_pretoken_span_short_circuits_on_error() {
        let mut seen = Vec::new();
        let res: Result<(), &str> = try_for_each_pretoken_span("first second third", |s, e| {
            seen.push(&"first second third"[s..e]);
            Err("stop after first")
        });
        assert_eq!(res, Err("stop after first"));
        assert_eq!(seen, vec!["first"]);

        let mut seen_later = Vec::new();
        let res2: Result<(), &str> = try_for_each_pretoken_span("\u{2581}hello \u{2581}world!", |s, e| {
            seen_later.push(s..e);
            if seen_later.len() == 2 {
                return Err("stop on second");
            }
            Ok(())
        });
        assert_eq!(res2, Err("stop on second"));
        assert_eq!(seen_later.len(), 2);
    }

    #[test]
    fn test_differential_parity_regression_cases() {
        let cases = [
            "",
            " ",
            "\t\n\r\x1c\x1d\x1e\x1f ",
            "\u{2581}",
            "\u{2581}\u{2581}",
            "\u{2581}hello",
            "\u{2581}\u{2581}word",
            "\u{2581}\u{2581}#tag",
            "\u{2581}#tag",
            "\u{2581}#.",
            "\u{2581}@user",
            "\u{2581}@!",
            "\u{2581}.",
            "\u{2581}_",
            "\u{2581}<|user|>",
            "\u{2581}🚀",
            "\u{2581}0x1A",
            "\u{2581}0b1010",
            "\u{2581}0b2",
            "\u{2581}0xG",
            "\u{2581}1234",
            "0xdeadBEEF+0b10110+0b2+0x+1234567",
            "foo+bar@baz.com",
            "\u{2581}foo+bar@baz.com",
            "dev@apple.com",
            "\u{2581}dev@apple.com",
            "_a@b.com",
            "+@b.com",
            "123@b.com",
            "0x1A@b.com",
            "a+b@nodot+c@ok.com",
            "dev@apple.com@other.com",
            "foo.bar@baz",
            "https://apple.com",
            "https://ab.com/x?y=1#z",
            "https://a.com/x?y=1#z",
            "\u{2581}https://apple.com",
            "ahttp://ab.com",
            "(https://apple.com)",
            "http://foo@bar.com",
            "http://foo.1234567@b.com",
            "http://localhost/foo@bar.com",
            "<|endoftext|> <|user|> <|> a<|b <|unclosed <|a\x1cb|> <|a b|>",
            "👩\u{200d}💻👨\u{200d}👩\u{200d}👧\u{200d}👦👍🏽✌🏻☀\u{fe0f}☀\u{fe0e}🚀\u{200d}a",
            "a中b",
            "中a",
            "\u{2581}a中",
            "\u{2581}中a",
            "中'a",
            "a中'b",
            "foo'bar foo’bar foo' foo''bar don't've",
            "ⅡⅢ① 12٣٤ ١٢٣٤ a\u{0301}b नमस्ते श्रीशైలం العربية ಕನ್ನಡ",
            "foo_bar \u{2581}foo_bar _foo_",
        ];
        for sample in cases {
            assert_eq!(
                scan_pretoken_spans(sample),
                oracle_spans(sample),
                "parity mismatch on sample {sample:?}"
            );
        }
    }

    #[test]
    fn test_exhaustive_all_unicode_scalar_parity() {
        let templates = [
            ("\u{2581}", ""),
            (" ", ""),
            ("#", ""),
            ("@", ""),
            ("a", "b"),
            ("a'", ""),
            ("12", ""),
            ("", ""),
        ];
        let mut buf = String::with_capacity(16);
        let oracle = get_full_pretok_regex();
        let mut got = Vec::with_capacity(4);
        let mut expected = Vec::with_capacity(4);
        for cp in 0u32..=0x10_FFFF {
            let Some(ch) = char::from_u32(cp) else {
                continue;
            };
            for &(prefix, suffix) in &templates {
                buf.clear();
                buf.push_str(prefix);
                buf.push(ch);
                buf.push_str(suffix);
                got.clear();
                for_each_pretoken_span(&buf, |s, e| got.push((s, e)));
                expected.clear();
                expected.extend(oracle.find_iter(&buf).map(|m| (m.start(), m.end())));
                assert_eq!(
                    got,
                    expected,
                    "Unicode parity mismatch for U+{cp:04X} ({ch:?}) in template ({prefix:?}, {suffix:?})"
                );
            }
        }
    }

    #[test]
    fn test_differential_fuzz_against_regex_oracle() {
        let python_word = Regex::new(r"\A[\p{L}\p{N}_]").unwrap();
        let fragments = [
            "a", "Z", "h", "http://", "https://", "ab.com/x?a=1", "a.com", "@", ".com",
            "+", "-", ".", "_", "'", "’", "<", "|", ">", "<|", "|>", "<|end|>",
            "\u{2581}", " ", "\t", "\n", "\r", "\x1c", "\x1f", "#", "0", "0x", "0b",
            "12", "F", "中", "あ", "한", "・", "न", "\u{094d}", "\u{0301}", "٣",
            "Ⅱ", "①", "🚀", "☀", "\u{fe0f}", "\u{1f3fd}", "\u{200d}", "👨",
        ];
        let mut state: u64 = 0x5eed_cafe_1540_0001;
        let next_u64 = |s: &mut u64| -> u64 {
            *s ^= *s << 13;
            *s ^= *s >> 7;
            *s ^= *s << 17;
            *s
        };
        let mut text = String::new();
        for case_idx in 0..2_500 {
            text.clear();
            let count = (next_u64(&mut state) % 36) as usize;
            for _ in 0..count {
                if (next_u64(&mut state) % 8) == 0 {
                    loop {
                        let raw = (next_u64(&mut state) % 0x11_0000) as u32;
                        if let Some(ch) = char::from_u32(raw) {
                            text.push(ch);
                            break;
                        }
                    }
                } else {
                    let idx = (next_u64(&mut state) as usize) % fragments.len();
                    text.push_str(fragments[idx]);
                }
            }
            assert_eq!(
                scan_pretoken_spans(&text),
                fuzz_oracle_spans(&text, &python_word),
                "fuzz parity mismatch on case #{case_idx}: {text:?}"
            );
        }
    }

    #[test]
    fn test_linear_time_adversarial_inputs_and_zero_false_emoji_stats() {
        let email_adv = format!("{}@nodot", "a+b.c_1-".repeat(2_000));
        assert_eq!(scan_pretoken_spans(&email_adv), oracle_spans(&email_adv));

        let url_adv = "http://aaaaaaaa".repeat(1_000);
        assert_eq!(scan_pretoken_spans(&url_adv), oracle_spans(&url_adv));

        let special_adv = "<|unclosed".repeat(1_000);
        assert_eq!(scan_pretoken_spans(&special_adv), oracle_spans(&special_adv));

        let metaspace_text = "\u{2581}Tokenizer \u{2581}throughput ".repeat(200);
        let (spans, stats) = scan_pretoken_spans_with_stats(&metaspace_text);
        assert_eq!(spans, oracle_spans(&metaspace_text));
        assert_eq!(stats.emoji_candidates, 0);
        assert_eq!(stats.url_candidates, 0);
        assert_eq!(stats.email_candidates, 0);
        assert_eq!(stats.special_candidates, 0);
        assert!(stats.ascii_fast_tokens > 0);
    }
}
