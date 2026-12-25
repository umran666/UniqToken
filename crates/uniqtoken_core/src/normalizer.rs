use crate::error::{core_error, CoreResult};
#[cfg(feature = "python")]
use pyo3::prelude::*;
use std::borrow::Cow;
use unicode_normalization::UnicodeNormalization;

const ESCAPE_PREFIX: char = '\u{E000}';
const ESCAPED_METASPACE: char = '\u{E001}';

/// ASCII is already NFKC: no decomposition, reordering or composition applies.
/// Borrow only that proven subset; every non-ASCII input retains the full path.
/// All subsequent normalization and security steps must still run.
pub(crate) fn nfkc_cow(text: &str) -> Cow<'_, str> {
    if text.is_ascii() {
        Cow::Borrowed(text)
    } else {
        Cow::Owned(text.nfkc().collect())
    }
}

fn punct_map(c: char) -> Option<&'static str> {
    match c {
        '\u{201C}' | '\u{201D}' | '\u{201E}' => Some("\""),
        '\u{2018}' | '\u{2019}' | '\u{201A}' => Some("'"),
        '\u{2014}' | '\u{2013}' | '\u{2212}' => Some("-"),
        '\u{2026}' => Some("..."),
        _ => None,
    }
}

fn is_unicode_space(c: char) -> bool {
    matches!(c,
        '\u{00A0}' | '\u{1680}' | '\u{2000}'..='\u{200A}' | '\u{202F}' | '\u{205F}' | '\u{3000}'
    )
}

#[inline]
pub(crate) fn is_python_whitespace(ch: char) -> bool {
    ch.is_whitespace() || matches!(ch as u32, 0x1C..=0x1F | 0x85)
}

#[cfg(feature = "python")]
#[inline]
fn is_safe_nfkc_boundary(ch: char) -> bool {
    if ch.is_ascii() {
        return true;
    }
    let mut first = None;
    unicode_normalization::char::decompose_compatible(ch, |d| {
        if first.is_none() {
            first = Some(d);
        }
    });
    let Some(d0) = first else {
        return false;
    };
    if d0.is_ascii() {
        return true;
    }
    // Hangul V/T jamo compose backward with a preceding L / LV syllable even though NFKC_QC=Y.
    if ('\u{1161}'..='\u{1175}').contains(&d0) || ('\u{11A8}'..='\u{11C2}').contains(&d0) {
        return false;
    }
    unicode_normalization::char::canonical_combining_class(d0) == 0
        && unicode_normalization::is_nfkc_quick(std::iter::once(d0))
            == unicode_normalization::IsNormalized::Yes
}

#[cfg(feature = "python")]
pub(crate) enum NormAlignment {
    /// Every normalized char `i` maps 1:1 to `(i, i + 1)` in raw text.
    Identity(usize),
    /// Explicit `(raw_start, raw_end)` char span per normalized char.
    Spans(Vec<(usize, usize)>),
}

#[cfg(feature = "python")]
impl NormAlignment {
    fn into_vec(self) -> Vec<(usize, usize)> {
        match self {
            Self::Identity(n) => (0..n).map(|i| (i, i + 1)).collect(),
            Self::Spans(v) => v,
        }
    }
}

fn validate_space_char(space_char: char) -> CoreResult<()> {
    if space_char == ESCAPE_PREFIX || space_char == ESCAPED_METASPACE {
        return core_error("space_char conflicts with reserved metaspace escape characters");
    }
    Ok(())
}

#[cfg(feature = "python")]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (text, space_char='\u{2581}', normalize_unicode=true, normalize_unicode_spaces=true, normalize_punctuation=false, lowercase=false, collapse_whitespaces=false, strip_whitespace=false))]
pub fn rust_normalize(
    text: &str,
    space_char: char,
    normalize_unicode: bool,
    normalize_unicode_spaces: bool,
    normalize_punctuation: bool,
    lowercase: bool,
    collapse_whitespaces: bool,
    strip_whitespace: bool,
) -> CoreResult<String> {
    normalize_inner(
        text,
        space_char,
        normalize_unicode,
        normalize_unicode_spaces,
        normalize_punctuation,
        lowercase,
        collapse_whitespaces,
        strip_whitespace,
    )
}

/// Shared normalization core behind the Python binding and the WebAssembly
/// playground engine (which always uses these exact default flags).
#[allow(clippy::too_many_arguments)]
pub(crate) fn normalize_inner(
    text: &str,
    space_char: char,
    normalize_unicode: bool,
    normalize_unicode_spaces: bool,
    normalize_punctuation: bool,
    lowercase: bool,
    collapse_whitespaces: bool,
    strip_whitespace: bool,
) -> CoreResult<String> {
    validate_space_char(space_char)?;
    // token-only path — no alignment, ~1.33× faster than with_alignment for ASCII
    let mut s = if normalize_unicode {
        nfkc_cow(text).into_owned()
    } else {
        text.to_string()
    };
    if normalize_unicode_spaces {
        s = s.chars().map(|c| if is_unicode_space(c) { ' ' } else { c }).collect();
    }
    if normalize_punctuation {
        let mut t = String::with_capacity(s.len() + 4);
        for ch in s.chars() {
            if let Some(m) = punct_map(ch) {
                t.push_str(m);
            } else {
                t.push(ch);
            }
        }
        s = t;
    }
    if lowercase {
        s = s.to_lowercase();
    }
    if collapse_whitespaces {
        let mut out = String::with_capacity(s.len());
        let mut chars = s.chars().peekable();
        while let Some(ch) = chars.next() {
            if ch == ' ' || ch == '\t' {
                out.push(' ');
                while matches!(chars.peek(), Some(' ') | Some('\t')) {
                    chars.next();
                }
            } else {
                out.push(ch);
            }
        }
        s = out;
    }

    if strip_whitespace {
        s = s.trim_matches(is_python_whitespace).to_string();
    }
    // metaspace escape
    let mut out = String::with_capacity(s.len() + 4);
    for ch in s.chars() {
        if ch == ESCAPE_PREFIX {
            out.push(ESCAPE_PREFIX);
            out.push(ESCAPE_PREFIX);
        } else if ch == space_char {
            out.push(ESCAPE_PREFIX);
            out.push(ESCAPED_METASPACE);
        } else if ch == ' ' {
            out.push(space_char);
        } else {
            out.push(ch);
        }
    }
    Ok(out)
}

#[cfg(feature = "python")]
fn normalize_ascii_with_alignment(
    text: &str,
    space_char: char,
    lowercase: bool,
    collapse_whitespaces: bool,
    strip_whitespace: bool,
) -> (Cow<'_, str>, NormAlignment) {
    let bytes = text.as_bytes();
    let n = bytes.len();
    if !collapse_whitespaces && !strip_whitespace && (space_char as u32) >= 0x80 {
        if !lowercase && !bytes.contains(&b' ') {
            return (Cow::Borrowed(text), NormAlignment::Identity(n));
        }
        let mut out = String::with_capacity(n + 8);
        for &b in bytes {
            let b = if lowercase { b.to_ascii_lowercase() } else { b };
            if b == b' ' {
                out.push(space_char);
            } else {
                out.push(b as char);
            }
        }
        return (Cow::Owned(out), NormAlignment::Identity(n));
    }

    let mut units: Vec<(u8, (usize, usize))> = Vec::with_capacity(n);
    if collapse_whitespaces {
        let mut i = 0usize;
        while i < n {
            let b = if lowercase {
                bytes[i].to_ascii_lowercase()
            } else {
                bytes[i]
            };
            if b != b' ' && b != b'\t' {
                units.push((b, (i, i + 1)));
                i += 1;
                continue;
            }
            let mut end = i + 1;
            while end < n && (bytes[end] == b' ' || bytes[end] == b'\t') {
                end += 1;
            }
            units.push((b' ', (i, end)));
            i = end;
        }
    } else {
        for (i, &raw_b) in bytes.iter().enumerate() {
            let b = if lowercase {
                raw_b.to_ascii_lowercase()
            } else {
                raw_b
            };
            units.push((b, (i, i + 1)));
        }
    }

    let slice = if strip_whitespace {
        let mut start = 0usize;
        let mut end = units.len();
        while start < end && is_python_whitespace(units[start].0 as char) {
            start += 1;
        }
        while end > start && is_python_whitespace(units[end - 1].0 as char) {
            end -= 1;
        }
        &units[start..end]
    } else {
        &units[..]
    };

    let mut out = String::with_capacity(slice.len() + 4);
    let mut align = Vec::with_capacity(slice.len() + 4);
    for &(b, span) in slice {
        let ch = b as char;
        if ch == space_char {
            out.push(ESCAPE_PREFIX);
            out.push(ESCAPED_METASPACE);
            align.push(span);
            align.push(span);
        } else if ch == ' ' {
            out.push(space_char);
            align.push(span);
        } else {
            out.push(ch);
            align.push(span);
        }
    }
    (Cow::Owned(out), NormAlignment::Spans(align))
}

#[cfg(feature = "python")]
fn nfkc_units_linear(text: &str) -> Vec<(char, (usize, usize))> {
    let normalized = nfkc_cow(text);
    if normalized == text {
        return text
            .chars()
            .enumerate()
            .map(|(i, ch)| (ch, (i, i + 1)))
            .collect();
    }

    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut units: Vec<(char, (usize, usize))> = Vec::with_capacity(normalized.chars().count() + 8);
    let mut prefix_lengths: Vec<usize> = Vec::new();
    let mut seg_start = 0usize;

    while seg_start < n {
        let mut seg_end = seg_start + 1;
        while seg_end < n && !is_safe_nfkc_boundary(chars[seg_end]) {
            seg_end += 1;
        }
        let seg = &chars[seg_start..seg_end];
        if seg.len() == 1 {
            for out_ch in std::iter::once(seg[0]).nfkc() {
                units.push((out_ch, (seg_start, seg_start + 1)));
            }
        } else {
            let seg_len = seg.len();
            let seg_norm: Vec<char> = seg.iter().copied().nfkc().collect();
            prefix_lengths.clear();
            prefix_lengths.push(0usize);
            for j in 0..seg_len {
                prefix_lengths.push(seg[..=j].iter().copied().nfkc().count());
            }
            let mut seg_spans = vec![(0usize, 0usize); seg_norm.len()];
            for j in 0..seg_len {
                let start = prefix_lengths[j];
                let end = prefix_lengths[j + 1];
                let global_i = seg_start + j;
                if end > start {
                    for span in seg_spans.iter_mut().take(end).skip(start) {
                        *span = (global_i, global_i + 1);
                    }
                } else if start > 0 {
                    for span in seg_spans.iter_mut().take(start) {
                        if span.1 == global_i {
                            span.1 = global_i + 1;
                        }
                    }
                }
            }
            for span in seg_spans.iter_mut() {
                if span.0 == span.1 {
                    *span = if n == 0 { (0, 0) } else { (0, n) };
                }
            }
            units.extend(seg_norm.into_iter().zip(seg_spans));
        }
        seg_start = seg_end;
    }

    units
}

#[cfg(feature = "python")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn normalize_with_alignment_inner(
    text: &str,
    space_char: char,
    normalize_unicode: bool,
    normalize_unicode_spaces: bool,
    normalize_punctuation: bool,
    lowercase: bool,
    collapse_whitespaces: bool,
    strip_whitespace: bool,
) -> CoreResult<(Cow<'_, str>, NormAlignment)> {
    validate_space_char(space_char)?;
    if text.is_ascii() {
        return Ok(normalize_ascii_with_alignment(
            text,
            space_char,
            lowercase,
            collapse_whitespaces,
            strip_whitespace,
        ));
    }

    let mut units: Vec<(char, (usize, usize))> = if normalize_unicode {
        nfkc_units_linear(text)
    } else {
        text.chars()
            .enumerate()
            .map(|(i, ch)| (ch, (i, i + 1)))
            .collect()
    };

    if normalize_unicode_spaces {
        for (ch, _) in units.iter_mut() {
            if is_unicode_space(*ch) {
                *ch = ' ';
            }
        }
    }

    if normalize_punctuation {
        let mut translated: Vec<(char, (usize, usize))> = Vec::with_capacity(units.len() + 4);
        for (ch, span) in units {
            if let Some(mapped) = punct_map(ch) {
                for c in mapped.chars() {
                    translated.push((c, span));
                }
            } else {
                translated.push((ch, span));
            }
        }
        units = translated;
    }

    if lowercase {
        let mut lowered: Vec<(char, (usize, usize))> = Vec::with_capacity(units.len() + 4);
        for (ch, span) in units {
            for c in ch.to_lowercase() {
                lowered.push((c, span));
            }
        }
        units = lowered;
    }

    if collapse_whitespaces {
        let mut collapsed: Vec<(char, (usize, usize))> = Vec::with_capacity(units.len());
        let mut i = 0usize;
        while i < units.len() {
            let (ch, span) = units[i];
            if ch != ' ' && ch != '\t' {
                collapsed.push((ch, span));
                i += 1;
                continue;
            }
            let mut end = i + 1;
            while end < units.len() && (units[end].0 == ' ' || units[end].0 == '\t') {
                end += 1;
            }
            let last_span = units[end - 1].1;
            collapsed.push((' ', (span.0, last_span.1)));
            i = end;
        }
        units = collapsed;
    }

    let unit_slice = if strip_whitespace {
        let mut start = 0usize;
        let mut end = units.len();
        while start < end && is_python_whitespace(units[start].0) {
            start += 1;
        }
        while end > start && is_python_whitespace(units[end - 1].0) {
            end -= 1;
        }
        &units[start..end]
    } else {
        &units[..]
    };

    let mut out = String::with_capacity(text.len() + 8);
    let mut align: Vec<(usize, usize)> = Vec::with_capacity(unit_slice.len() + 4);
    for &(ch, span) in unit_slice {
        if ch == ESCAPE_PREFIX {
            out.push(ESCAPE_PREFIX);
            out.push(ESCAPE_PREFIX);
            align.push(span);
            align.push(span);
        } else if ch == space_char {
            out.push(ESCAPE_PREFIX);
            out.push(ESCAPED_METASPACE);
            align.push(span);
            align.push(span);
        } else if ch == ' ' {
            out.push(space_char);
            align.push(span);
        } else {
            out.push(ch);
            align.push(span);
        }
    }

    Ok((Cow::Owned(out), NormAlignment::Spans(align)))
}

#[cfg(feature = "python")]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (text, space_char='\u{2581}', normalize_unicode=true, normalize_unicode_spaces=true, normalize_punctuation=false, lowercase=false, collapse_whitespaces=false, strip_whitespace=false))]
pub fn rust_normalize_with_alignment(
    text: &str,
    space_char: char,
    normalize_unicode: bool,
    normalize_unicode_spaces: bool,
    normalize_punctuation: bool,
    lowercase: bool,
    collapse_whitespaces: bool,
    strip_whitespace: bool,
) -> CoreResult<(String, Vec<(usize, usize)>)> {
    let (normalized, align) = normalize_with_alignment_inner(
        text,
        space_char,
        normalize_unicode,
        normalize_unicode_spaces,
        normalize_punctuation,
        lowercase,
        collapse_whitespaces,
        strip_whitespace,
    )?;
    Ok((normalized.into_owned(), align.into_vec()))
}

#[cfg(all(test, feature = "python"))]
mod tests {
    use super::*;

    #[test]
    fn nfkc_ascii_domain() {
        let check = |text: &str| {
            let actual = nfkc_cow(text);
            assert!(matches!(actual, Cow::Borrowed(_)));
            assert_eq!(actual, text.nfkc().collect::<String>());
        };
        check("");
        for first in 0..=127u8 {
            check(std::str::from_utf8(&[first]).unwrap());
            for second in 0..=127u8 {
                check(std::str::from_utf8(&[first, second]).unwrap());
            }
        }
    }

    #[test]
    fn nfkc_all_scalar_contexts() {
        let mut count = 0;
        for ch in (0..=0x10ffff).filter_map(char::from_u32) {
            for text in [
                ch.to_string(),
                format!("A{ch}\u{030a}"),
                format!("<{ch}|"),
                format!("{ch}\r\n"),
                format!("\u{1f469}\u{200d}{ch}"),
            ] {
                let actual = nfkc_cow(&text);
                assert_eq!(actual, text.nfkc().collect::<String>(), "input: {text:?}");
                assert_eq!(matches!(actual, Cow::Borrowed(_)), text.is_ascii());
                count += 1;
            }
        }
        assert_eq!(count, 5_560_320);
    }

    #[test]
    fn nfkc_ligature() {
        let (s, a) = rust_normalize_with_alignment("ﬁ", '\u{2581}', true, true, false, false, false, false).unwrap();
        assert_eq!(s, "fi");
        assert_eq!(a, vec![(0,1),(0,1)]);
    }
    #[test]
    fn combining() {
        let (s, a) = rust_normalize_with_alignment("A\u{030A}", '\u{2581}', true, true, false, false, false, false).unwrap();
        assert_eq!(s, "\u{00C5}");
        assert_eq!(a, vec![(0,2)]);
    }

    fn brute_force_nfkc_units(text: &str) -> Vec<(char, (usize, usize))> {
        let chars: Vec<char> = text.chars().collect();
        let n = chars.len();
        let normalized = nfkc_cow(text);
        if normalized == text {
            return chars.iter().enumerate().map(|(i, &ch)| (ch, (i, i + 1))).collect();
        }
        let mut prefix_lengths = Vec::with_capacity(n + 1);
        prefix_lengths.push(0usize);
        for i in 0..n {
            let prefix: String = chars[..=i].iter().collect();
            prefix_lengths.push(prefix.nfkc().count());
        }
        let normalized_chars: Vec<char> = normalized.chars().collect();
        let mut spans = vec![(0usize, 0usize); normalized_chars.len()];
        for i in 0..n {
            let start = prefix_lengths[i];
            let end = prefix_lengths[i + 1];
            if end > start {
                for span in spans.iter_mut().take(end).skip(start) {
                    *span = (i, i + 1);
                }
            } else if start > 0 {
                for span in spans.iter_mut().take(start) {
                    if span.1 == i {
                        span.1 = i + 1;
                    }
                }
            }
        }
        for span in spans.iter_mut() {
            if span.0 == span.1 {
                *span = if n == 0 { (0, 0) } else { (0, n) };
            }
        }
        normalized_chars.into_iter().zip(spans).collect()
    }

    #[test]
    fn nfkc_linear_matches_bruteforce_tricky_cases() {
        let samples = [
            "",
            "hello world",
            "  \t foo \n bar  ",
            "ﬁ ﬂ ﬃ ² ³ ½",
            "A\u{030A}",
            "A\u{030A}\u{0323}",
            "\u{030A}A\u{0301}",
            "Cafe\u{0301} \u{0928}\u{092e}\u{0938}\u{094d}\u{0924}\u{0947} \u{4e16}\u{754c} \u{d55c}\u{ad6d}\u{c5b4} \u{1f469}\u{200d}\u{1f4bb}",
            "\u{1100}\u{1161}\u{11A8}",
            "hello \u{1100}\u{1161}\u{11A8} \u{09C7}\u{09BE} \u{0FB7}",
            "\u{FF1C}\u{FF5C}unk\u{FF5C}\u{FF1E}",
            "e\u{0301}ﬁ\u{201C}hi\u{201D}\u{2026}\u{00A0} \u{2581}\u{E000}",
            "Straße ß \u{0130} \u{1E9B}",
        ];
        for text in samples {
            assert_eq!(nfkc_units_linear(text), brute_force_nfkc_units(text), "sample: {text:?}");
        }
    }

    #[test]
    fn nfkc_linear_handles_backward_reordering_and_mixed_expansions() {
        let edge_cases = [
            // Hangul L+V+T and LV+T jamo composition
            "\u{1100}\u{1161}\u{11A8}",
            "\u{AC00}\u{11A8}",
            "X\u{1100}\u{1161}\u{11A8}Y\u{AC00}\u{11A8}Z",
            // ASCII starter + combining marks
            "a\u{0301}",
            "A\u{030A}\u{0323}B\u{0327}\u{0301}",
            // Compatibility chars whose NFKD starts with non-starters / reordering marks
            "a\u{0344}",
            "a\u{0F73}",
            "\u{0F40}\u{0F73}",
            "a\u{037A}b",
            "\u{037A}\u{0301}",
            // Mixing NFKC ligature expansions + combining marks
            "\u{FB01}\u{0301}",
            "e\u{FB01}\u{0301}\u{FB03}\u{0323}",
            "\u{212B}\u{0323}",
        ];
        for text in edge_cases {
            assert_eq!(nfkc_units_linear(text), brute_force_nfkc_units(text), "edge case: {text:?}");
        }
    }

    #[test]
    fn nfkc_linear_matches_bruteforce_all_scalars() {
        for ch in (0..=0x10ffff).filter_map(char::from_u32) {
            for sample in [
                format!("A{ch}B"),
                format!("\u{030A}{ch}\u{0323}"),
                format!("\u{1100}{ch}\u{1161}{ch}\u{11A8}"),
                format!("\u{09C7}{ch}"),
            ] {
                assert_eq!(
                    nfkc_units_linear(&sample),
                    brute_force_nfkc_units(&sample),
                    "scalar U+{:04X} sample {sample:?}",
                    ch as u32
                );
            }
        }
    }
}
