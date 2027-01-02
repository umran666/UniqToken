//! High-performance native end-to-end normalization, pre-tokenization, and batch encoding pipeline.

#[cfg(feature = "python")]
use crate::error::{core_error, CoreError, CoreResult};
#[cfg(feature = "python")]
use crate::merge_engine::{self, RustMergeTable};
#[cfg(feature = "python")]
use crate::normalizer::{
    nfkc_cow, normalize_inner, normalize_with_alignment_inner, NormAlignment,
};
#[cfg(feature = "python")]
use crate::trie::{CachedSegmentation, RustPrefixTrie};
#[cfg(feature = "python")]
use crate::viterbi::{decode_cached, viterbi_count};
#[cfg(feature = "python")]
use ahash::AHashMap;
#[cfg(feature = "python")]
use std::borrow::Cow;
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::pybacked::PyBackedStr;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyList, PySequence, PyString, PyTuple};
#[cfg(feature = "python")]
use rayon::prelude::*;
#[cfg(feature = "python")]
use regex::Regex;
#[cfg(feature = "python")]
use std::collections::HashSet;
#[cfg(feature = "python")]
use std::sync::{Arc, OnceLock};
#[cfg(feature = "python")]
use std::time::Instant;
#[cfg(feature = "python")]
use unicode_segmentation::UnicodeSegmentation;

/// Zero-copy PyBuffer borrowing: extracts borrowed `PyBackedStr` slices from incoming Python string collections
/// (PyList, PyTuple, PySequence, and arbitrary Python iterables) referencing CPython's internal UTF-8 string byte buffers,
/// eliminating intermediate `String` or `Vec<String>` heap allocations while retaining safe reference lifetime across threads.
#[cfg(feature = "python")]
pub fn extract_borrowed_strings<'py>(obj: &Bound<'py, PyAny>) -> CoreResult<Vec<PyBackedStr>> {
    if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBytes>() {
        return core_error("batch input must be a list or sequence of strings, not a single string/bytes object");
    }

    if let Ok(py_list) = obj.cast::<PyList>() {
        let mut out = Vec::with_capacity(py_list.len());
        for item in py_list.iter() {
            let py_backed = item
                .extract::<PyBackedStr>()
                .map_err(|e| CoreError(format!("batch elements must be strings: {}", e)))?;
            out.push(py_backed);
        }
        Ok(out)
    } else if let Ok(py_tuple) = obj.cast::<PyTuple>() {
        let mut out = Vec::with_capacity(py_tuple.len());
        for item in py_tuple.iter() {
            let py_backed = item
                .extract::<PyBackedStr>()
                .map_err(|e| CoreError(format!("batch elements must be strings: {}", e)))?;
            out.push(py_backed);
        }
        Ok(out)
    } else if let Ok(py_seq) = obj.cast::<PySequence>() {
        let len = py_seq.len().map_err(|e| CoreError(e.to_string()))?;
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            let item = py_seq.get_item(i).map_err(|e| CoreError(e.to_string()))?;
            let py_backed = item
                .extract::<PyBackedStr>()
                .map_err(|e| CoreError(format!("batch elements must be strings: {}", e)))?;
            out.push(py_backed);
        }
        Ok(out)
    } else if let Ok(iter) = obj.try_iter() {
        let mut out = Vec::new();
        for item in iter {
            let item = item.map_err(|e| CoreError(e.to_string()))?;
            let py_backed = item
                .extract::<PyBackedStr>()
                .map_err(|e| CoreError(format!("batch elements must be strings: {}", e)))?;
            out.push(py_backed);
        }
        Ok(out)
    } else {
        core_error("batch input must be a list, tuple, or sequence of strings")
    }
}

#[cfg(feature = "python")]
static PRETOK_REGEX: OnceLock<Regex> = OnceLock::new();

#[cfg(feature = "python")]
fn get_pretok_regex() -> &'static Regex {
    PRETOK_REGEX.get_or_init(|| {
        // High-speed unicode-aware word/punctuation/whitespace splitting regex
        // Issue #43: keep the fast pre-tokenizer consistent with the full one
        // (1-3 digit number chunks instead of unbounded runs).
        Regex::new(r"<\|[^\s|]+\|>|\p{L}+(?:['’]\p{L}+)*|\p{N}{1,3}|[^\s\p{L}\p{N}\u{2581}]+|\u{2581}+|\s+").unwrap()
    })
}

#[cfg(feature = "python")]
#[pyfunction]
pub fn rust_pre_tokenize(text: &str) -> Vec<String> {
    snapped_pretokens(text)
}

/// Issue #41: UAX #29 extended grapheme cluster snapping.
///
/// The pre-tokenizer regex matches on raw codepoints, so a boundary can fall
/// inside a grapheme (e.g. before a Devanagari virama U+094D or a Thai vowel
/// sign). Such a split emits orphan combining marks. Snap every match end
/// forward to the next grapheme boundary and merge overlapped matches so no
/// emitted chunk starts inside a cluster.
#[cfg(feature = "python")]
pub(crate) fn is_combining_mark(ch: char) -> bool {
    use unicode_general_category::{GeneralCategory, get_general_category};
    matches!(
        get_general_category(ch),
        GeneralCategory::NonspacingMark
            | GeneralCategory::SpacingMark
            | GeneralCategory::EnclosingMark
    )
}

/// True for codepoints that can belong to a multi-codepoint grapheme cluster
/// (UAX #29): combining/spacing/enclosing marks, format controls (covers ZWJ,
/// ZWNJ and Prepend controls), unassigned codepoints (conservative: newer
/// Unicode tables may assign them cluster-joining behavior), emoji modifiers,
/// regional indicators, tag characters, halfwidth voicing marks, conjoining
/// Hangul jamo (modern + archaic ranges) and Lo-category Prepend signs.
///
/// Proven-exhaustive: falsified over all 1,114,112 codepoints x
/// attach-contexts against UAX #29 ground truth with zero misses. Re-run that
/// harness when upgrading `unicode-segmentation` / `unicode-general-category`.
#[cfg(feature = "python")]
fn cluster_capable(ch: char) -> bool {
    let o = ch as u32;
    if o < 0x80 {
        // ASCII forms singleton clusters (CR/LF(IO) pairs are handled by the
        // span-edge check in `snap_needs_full_pass`).
        return false;
    }
    match o {
        0x200C | 0x200D | 0xFF9E | 0xFF9F | 0x0D4E | 0x0E33 | 0x0EB3 | 0x1193F | 0x11941 | 0x11D46 => true,
        0x1100..=0x115F
        | 0x1160..=0x11A7
        | 0x11A8..=0x11FF
        | 0xA960..=0xA97C
        | 0xD7B0..=0xD7FB
        | 0x1F3FB..=0x1F3FF
        | 0x1F1E6..=0x1F1FF
        | 0xE0000..=0xE007F
        | 0x111C2..=0x111C3
        | 0x11A84..=0x11A89 => true,
        _ => {
            use unicode_general_category::{GeneralCategory, get_general_category};
            matches!(
                get_general_category(ch),
                GeneralCategory::NonspacingMark
                    | GeneralCategory::SpacingMark
                    | GeneralCategory::EnclosingMark
                    | GeneralCategory::Format
                    | GeneralCategory::Unassigned
            )
        }
    }
}

/// True when UAX #29 snapping can move a span edge and the full
/// grapheme-boundary pass is required.
///
/// Fast path (false): no cluster-capable char (one cheap scan, memchr-fast
/// for ASCII) and no span edge strictly inside a CR/LF pair — the only
/// multi-codepoint cluster formable without one. Then every span edge is
/// already a grapheme boundary and only regex-overlap merging remains.
#[cfg(feature = "python")]
fn snap_needs_full_pass(text: &str, spans: &[(usize, usize)]) -> bool {
    if !text.is_ascii() && text.chars().any(cluster_capable) {
        return true;
    }
    let bytes = text.as_bytes();
    for &(start, end) in spans {
        if start > 0 && start < bytes.len() && bytes[start - 1] == b'\r' && bytes[start] == b'\n' {
            return true;
        }
        if end > 0 && end < bytes.len() && bytes[end - 1] == b'\r' && bytes[end] == b'\n' {
            return true;
        }
    }
    false
}

/// Overlap-merging half of [`snap_spans_to_graphemes`], used when
/// [`snap_needs_full_pass`] is false: every span edge is already a grapheme
/// boundary, so all boundary lookups and mark-orphan handling of the full
/// loop are provable no-ops and only overlap merging remains. Output is
/// identical to the full loop on such inputs by construction.
#[cfg(feature = "python")]
fn merge_overlapping_spans(spans: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(spans.len());
    let mut i = 0;
    while i < spans.len() {
        let (start, mut end) = spans[i];
        while i + 1 < spans.len() && spans[i + 1].0 < end {
            i += 1;
            if spans[i].1 > end {
                end = spans[i].1;
            }
        }
        out.push((start, end));
        i += 1;
    }
    out
}

#[cfg(feature = "python")]
fn snap_spans_to_graphemes(text: &str, spans: &[(usize, usize)]) -> Vec<(usize, usize)> {
    if spans.is_empty() {
        return Vec::new();
    }
    if !snap_needs_full_pass(text, spans) {
        return merge_overlapping_spans(spans);
    }
    let mut boundaries: HashSet<usize> = HashSet::with_capacity(text.len() / 4 + 2);
    for (idx, _) in text.grapheme_indices(true) {
        boundaries.insert(idx);
    }
    boundaries.insert(text.len());
    let advance = |off: usize| -> usize {
        text[off..].chars().next().map_or(1, |c| c.len_utf8())
    };
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(spans.len());
    let mut i = 0;
    while i < spans.len() {
        let (s, mut e) = spans[i];
        if !boundaries.contains(&s) {
            if let Some(last) = out.last_mut() {
                if e > last.1 {
                    last.1 = e;
                }
                while !boundaries.contains(&last.1) && last.1 < text.len() {
                    last.1 += advance(last.1);
                }
                while i + 1 < spans.len() && spans[i + 1].0 < last.1 {
                    i += 1;
                    if spans[i].1 > last.1 {
                        last.1 = spans[i].1;
                        while !boundaries.contains(&last.1) && last.1 < text.len() {
                            last.1 += advance(last.1);
                        }
                    }
                }
                i += 1;
                continue;
            }
        }
        while !boundaries.contains(&e) && e < text.len() {
            e += advance(e);
        }
        while i + 1 < spans.len() && spans[i + 1].0 < e {
            i += 1;
            if spans[i].1 > e {
                e = spans[i].1;
                while !boundaries.contains(&e) && e < text.len() {
                    e += advance(e);
                }
            }
        }
        // Degenerate leading orphan (text starts with \p{M}): fuse forward.
        if out.is_empty() && s < e {
            if let Some(first) = text[s..e].chars().next() {
                if is_combining_mark(first) && i + 1 < spans.len() {
                    e = spans[i + 1].1;
                    while !boundaries.contains(&e) && e < text.len() {
                        e += advance(e);
                    }
                    // Consume any further spans overlapped by the fusion.
                    let mut j = i + 1;
                    while j + 1 < spans.len() && spans[j + 1].0 < e {
                        j += 1;
                        if spans[j].1 > e {
                            e = spans[j].1;
                            while !boundaries.contains(&e) && e < text.len() {
                                e += advance(e);
                            }
                        }
                    }
                    i = j + 1;
                    out.push((s, e));
                    continue;
                }
            }
        }
        out.push((s, e));
        i += 1;
    }
    out
}

#[cfg(feature = "python")]
pub(crate) fn for_each_snapped_pretoken_with_spans(
    text: &str,
    mut f: impl FnMut(usize, usize, &str) -> CoreResult<()>,
) -> CoreResult<()> {
    let spans = crate::pretokenizer::scan_pretoken_spans(text);
    for (s, e) in snap_spans_to_graphemes(text, &spans) {
        f(s, e, &text[s..e])?;
    }
    Ok(())
}

#[cfg(feature = "python")]
pub(crate) fn for_each_snapped_pretoken(
    text: &str,
    mut f: impl FnMut(&str) -> CoreResult<()>,
) -> CoreResult<()> {
    for_each_snapped_pretoken_with_spans(text, |_, _, chunk| f(chunk))
}

#[cfg(feature = "python")]
pub(crate) fn snapped_pretokens(text: &str) -> Vec<String> {
    let spans = crate::pretokenizer::scan_pretoken_spans(text);
    snap_spans_to_graphemes(text, &spans)
        .into_iter()
        .map(|(s, e)| text[s..e].to_string())
        .collect()
}

/// Characters Python's `Normalizer` maps to whitespace replacements.
///
/// Mirrors `Normalizer.UNICODE_SPACES` plus the ASCII space; tabs, newlines,
/// and carriage returns are deliberately NOT mapped here so the pre-tokenizer
/// regex handles them exactly like the Python single-encode path.
#[cfg(feature = "python")]
fn is_python_unicode_space(ch: char) -> bool {
    matches!(
        ch,
        '\u{00A0}' | '\u{1680}' | '\u{2000}'..='\u{200A}' | '\u{202F}' | '\u{205F}' | '\u{3000}'
    )
}

/// Normalizes a single string directly in native Rust.
///
/// Semantics mirror Python's `Normalizer.normalize` + metaspace substitution:
/// NFKC first, then only the configured unicode-space set (and plain space)
/// become the metaspace character. Other whitespace is left for the
/// pre-tokenizer's `\s` handling to keep Rust/Python parity on tabs/newlines.
#[cfg(feature = "python")]
pub fn normalize_string_native(text: &str, space_char: char) -> String {
    let mut normalized = String::with_capacity(text.len() + 8);
    let nfkc = nfkc_cow(text);
    for ch in nfkc.chars() {
        if ch == ' ' || is_python_unicode_space(ch) {
            normalized.push(space_char);
        } else {
            normalized.push(ch);
        }
    }
    normalized
}

/// Normalizes and pre-tokenizes a string into discrete subword chunks natively in Rust.
#[cfg(feature = "python")]
pub fn pre_tokenize_native(text: &str, space_char: char) -> Vec<String> {
    let normalized = normalize_string_native(text, space_char);
    let re = get_pretok_regex();
    let spans: Vec<(usize, usize)> = re.find_iter(&normalized).map(|m| (m.start(), m.end())).collect();
    snap_spans_to_graphemes(&normalized, &spans)
        .into_iter()
        .map(|(s, e)| normalized[s..e].to_string())
        .collect()
}

/// Native end-to-end pipeline: raw texts -> normalize -> regex pre-tokenize -> Viterbi DAG -> token IDs.
/// Executes completely in parallel across all CPU cores with the Python GIL released.
#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (texts, trie, byte_fallback=true, space_char=' '))]
pub fn rust_encode_text_batch<'py>(
    py: Python<'py>,
    texts: &Bound<'py, PyAny>,
    trie: &RustPrefixTrie,
    byte_fallback: bool,
    space_char: char,
) -> CoreResult<Vec<Vec<u32>>> {
    if matches!(space_char, '\u{E000}' | '\u{E001}') {
        return core_error("space_char conflicts with reserved metaspace escape characters");
    }
    let borrowed = extract_borrowed_strings(texts)?;
    py.detach(|| {
        borrowed
            .par_iter()
            .enumerate()
            .map(|(idx, raw_text)| {
                let chunks = pre_tokenize_native(raw_text.as_ref(), space_char);
                let mut sentence_ids: Vec<u32> = Vec::with_capacity(chunks.len() * 2);

                for chunk in chunks {
                    match decode_cached(&chunk, trie, byte_fallback) {
                        Ok(seg) => {
                            for (token, token_id, ..) in seg.iter() {
                                let id = token_id.ok_or_else(|| {
                                    CoreError(format!(
                                        "rust_encode_text_batch: decoded token {:?} has no integer ID",
                                        token
                                    ))
                                })?;
                                sentence_ids.push(id);
                            }
                        }
                        // Never silently turn a disconnected lattice into an
                        // empty or partial sequence — propagate with context.
                        Err(err) => {
                            return Err(CoreError(format!(
                                "rust_encode_text_batch: Viterbi decode failed for input #{} (chunk {:?}): {}",
                                idx, chunk, err
                            )));
                        }
                    }
                }
                Ok(sentence_ids)
            })
            .collect()
    })
}

/// Security gate for the fused native pipeline.
///
/// The Python pipeline runs `SecurityShield.sanitize` (NFKC + control-token
/// policy) before normalization. `sanitize` always checks the NFKC-canonical
/// form, independent of the Normalizer's `normalize_unicode` flag, so this
/// gate must do the same: when the canonicalized text cannot contain
/// control-token syntax, sanitize is provably the identity and the native
/// pipeline is exactly equivalent; otherwise bail out so Python handles
/// escaping/raising. Checking only the raw text would let
/// fullwidth-obfuscated syntax (e.g. U+FF1C/U+FF5C, issue #16) slip through
/// whenever normalization is disabled. Private-use metaspace escape characters
/// also belong to the Python Normalizer's escape dance.
#[cfg(feature = "python")]
fn native_security_gate(text: &str) -> CoreResult<()> {
    if text.contains('\u{E000}') || text.contains('\u{E001}') {
        return core_error("text contains private-use metaspace escape characters; use the Python pipeline");
    }
    // NFKC can synthesize '<' or '|' from fullwidth/compatibility chars
    // (e.g. '＜' U+FF1C -> '<', '｜' U+FF5C -> '|'), so the check must run
    // on the canonical form, even when normalizer.normalize_unicode is false.
    // The ASCII fast path returns that identical canonical text.
    let canonical = nfkc_cow(text);
    if canonical.contains("<|") {
        return core_error("text contains control-token syntax after NFKC; use the Python pipeline");
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[cfg(feature = "python")]
fn normalize_cow_fast<'a>(
    text: &'a str,
    space_char: char,
    normalize_unicode: bool,
    normalize_unicode_spaces: bool,
    normalize_punctuation: bool,
    lowercase: bool,
    collapse_whitespaces: bool,
    strip_whitespace: bool,
) -> CoreResult<Cow<'a, str>> {
    if text.is_ascii()
        && !normalize_punctuation
        && !lowercase
        && !collapse_whitespaces
        && !strip_whitespace
        && (space_char as u32) >= 0x80
        && !matches!(space_char, '\u{E000}' | '\u{E001}')
    {
        if !text.as_bytes().contains(&b' ') {
            return Ok(Cow::Borrowed(text));
        }
        let mut out = String::with_capacity(text.len() + 8);
        for &b in text.as_bytes() {
            if b == b' ' {
                out.push(space_char);
            } else {
                out.push(b as char);
            }
        }
        return Ok(Cow::Owned(out));
    }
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
    .map(Cow::Owned)
}

#[allow(clippy::too_many_arguments)]
#[cfg(feature = "python")]
fn encode_text_native_inner(
    text: &str,
    trie: &RustPrefixTrie,
    byte_fallback: bool,
    space_char: char,
    normalize_unicode: bool,
    normalize_unicode_spaces: bool,
    normalize_punctuation: bool,
    lowercase: bool,
    collapse_whitespaces: bool,
    strip_whitespace: bool,
) -> CoreResult<Vec<String>> {
    Ok(encode_text_native_segments(
        text, trie, byte_fallback, space_char, normalize_unicode,
        normalize_unicode_spaces, normalize_punctuation, lowercase,
        collapse_whitespaces, strip_whitespace,
    )?.iter().map(str::to_owned).collect())
}

/// Own the segmentation Arcs until PyO3 finishes constructing Python strings.
/// No reference into a cache entry or Python input escapes this owner.
#[cfg(feature = "python")]
pub(crate) struct NativeTokens(pub(crate) Vec<CachedSegmentation>);

#[cfg(feature = "python")]
struct ExactTokens<I> {
    inner: I,
    remaining: usize,
}

#[cfg(feature = "python")]
impl<'a, I: Iterator<Item = &'a str>> Iterator for ExactTokens<I> {
    type Item = &'a str;
    fn next(&mut self) -> Option<Self::Item> {
        let value = self.inner.next()?;
        self.remaining -= 1;
        Some(value)
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

#[cfg(feature = "python")]
impl<'a, I: Iterator<Item = &'a str>> ExactSizeIterator for ExactTokens<I> {}

#[cfg(feature = "python")]
impl NativeTokens {
    pub(crate) fn iter(&self) -> impl ExactSizeIterator<Item = &str> {
        ExactTokens {
            inner: self.0.iter().flat_map(|seg| seg.iter().map(|(token, ..)| token.as_str())),
            remaining: self.0.iter().map(|seg| seg.len()).sum(),
        }
    }
}

#[cfg(feature = "python")]
impl<'py> IntoPyObject<'py> for NativeTokens {
    type Target = PyList;
    type Output = Bound<'py, PyList>;
    type Error = PyErr;
    fn into_pyobject(self, py: Python<'py>) -> PyResult<Self::Output> {
        PyList::new(py, self.iter())
    }
}

/// Zero-overhead output wrapper: base Unigram keeps borrowed segmentation Arcs
/// via `Segments`, while SuperBPE merged output owns merged piece strings.
#[cfg(feature = "python")]
pub(crate) enum NativeEncodedTokens {
    Segments(NativeTokens),
    Owned(Vec<String>),
}

#[cfg(feature = "python")]
impl<'py> IntoPyObject<'py> for NativeEncodedTokens {
    type Target = PyList;
    type Output = Bound<'py, PyList>;
    type Error = PyErr;
    fn into_pyobject(self, py: Python<'py>) -> PyResult<Self::Output> {
        match self {
            NativeEncodedTokens::Segments(s) => s.into_pyobject(py),
            NativeEncodedTokens::Owned(v) => PyList::new(py, v.iter().map(String::as_str)),
        }
    }
}

#[cfg(feature = "python")]
fn non_empty_merge_table(t: Option<&RustMergeTable>) -> Option<Arc<AHashMap<String, u32>>> {
    t.filter(|table| !table.is_empty())
        .map(RustMergeTable::clone_inner)
}

#[cfg(feature = "python")]
fn apply_merge_table(
    pieces: &[String],
    table: &AHashMap<String, u32>,
) -> CoreResult<merge_engine::Plan> {
    merge_engine::apply(pieces, table, &[], None).map_err(|failure| {
        CoreError(format!(
            "merge_engine failed: {} (decisions_consumed={})",
            failure.kind, failure.decisions_consumed
        ))
    })
}

#[cfg(feature = "python")]
fn resolve_group_id(merged_id: Option<u64>, fallback_id: u32) -> CoreResult<u32> {
    match merged_id {
        Some(m) => u32::try_from(m)
            .map_err(|_| CoreError(format!("merge_engine returned out-of-range token id: {m}"))),
        None => Ok(fallback_id),
    }
}

#[cfg(feature = "python")]
fn map_batch_strs<T: AsRef<str> + Sync, R: Send>(
    texts: &[T],
    parallel: bool,
    op: impl Fn(&str) -> CoreResult<R> + Sync,
) -> CoreResult<Vec<R>> {
    if !parallel {
        return texts.iter().map(|text| op(text.as_ref())).collect();
    }
    texts.par_iter().map(|text| op(text.as_ref())).collect()
}

#[cfg(feature = "python")]
fn run_batch<T: AsRef<str> + Sync, R: Send>(
    py: Python<'_>,
    borrowed: &[T],
    parallel: bool,
    op: impl Fn(&str) -> CoreResult<R> + Sync + Send,
) -> CoreResult<Vec<R>> {
    if !parallel {
        return map_batch_strs(borrowed, false, op);
    }
    py.detach(|| map_batch_strs(borrowed, true, op))
}

#[allow(clippy::too_many_arguments)]
#[cfg(feature = "python")]
fn encode_text_native_encoded(
    text: &str,
    trie: &RustPrefixTrie,
    byte_fallback: bool,
    space_char: char,
    normalize_unicode: bool,
    normalize_unicode_spaces: bool,
    normalize_punctuation: bool,
    lowercase: bool,
    collapse_whitespaces: bool,
    strip_whitespace: bool,
    merge_table: Option<&AHashMap<String, u32>>,
) -> CoreResult<NativeEncodedTokens> {
    let Some(table) = merge_table.filter(|t| !t.is_empty()) else {
        return encode_text_native_segments(
            text,
            trie,
            byte_fallback,
            space_char,
            normalize_unicode,
            normalize_unicode_spaces,
            normalize_punctuation,
            lowercase,
            collapse_whitespaces,
            strip_whitespace,
        )
        .map(NativeEncodedTokens::Segments);
    };
    native_security_gate(text)?;
    let normalized = normalize_inner(
        text,
        space_char,
        normalize_unicode,
        normalize_unicode_spaces,
        normalize_punctuation,
        lowercase,
        collapse_whitespaces,
        strip_whitespace,
    )?;
    let mut pieces = Vec::new();
    for_each_snapped_pretoken(&normalized, |chunk| {
        let seg = decode_cached(chunk, trie, byte_fallback).map_err(CoreError)?;
        pieces.extend(seg.iter().map(|(token, ..)| token.clone()));
        Ok(())
    })?;
    if pieces.len() < 2 {
        return Ok(NativeEncodedTokens::Owned(pieces));
    }
    let plan = apply_merge_table(&pieces, table)?;
    Ok(NativeEncodedTokens::Owned(
        plan.groups.into_iter().map(|(_, _, piece, _)| piece).collect(),
    ))
}

#[allow(clippy::too_many_arguments)]
#[cfg(feature = "python")]
pub(crate) fn encode_text_native_segments(
    text: &str, trie: &RustPrefixTrie, byte_fallback: bool, space_char: char,
    normalize_unicode: bool, normalize_unicode_spaces: bool,
    normalize_punctuation: bool, lowercase: bool,
    collapse_whitespaces: bool, strip_whitespace: bool,
) -> CoreResult<NativeTokens> {
    native_security_gate(text)?;
    let normalized = normalize_inner(
        text,
        space_char,
        normalize_unicode,
        normalize_unicode_spaces,
        normalize_punctuation,
        lowercase,
        collapse_whitespaces,
        strip_whitespace,
    )?;
    let mut segments = Vec::new();
    for_each_snapped_pretoken(&normalized, |chunk| {
        let seg = decode_cached(chunk, trie, byte_fallback).map_err(CoreError)?;
        segments.push(seg);
        Ok(())
    })?;
    Ok(NativeTokens(segments))
}

/// Fused single-text encode: normalize + full pre-tokenizer regex + Viterbi in
/// ONE FFI crossing. Only equivalent to the Python pipeline when the caller
/// gates on the same config the Python path would use (see
/// `CustomTokenizer._native_pipeline_kwargs`); this function additionally
/// refuses texts that would need security-shield escaping.
#[cfg(feature = "python")]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (text, trie, byte_fallback=true, space_char='\u{2581}', normalize_unicode=true, normalize_unicode_spaces=true, normalize_punctuation=false, lowercase=false, collapse_whitespaces=false, strip_whitespace=false))]
pub fn rust_encode_text_native(
    text: &str,
    trie: &RustPrefixTrie,
    byte_fallback: bool,
    space_char: char,
    normalize_unicode: bool,
    normalize_unicode_spaces: bool,
    normalize_punctuation: bool,
    lowercase: bool,
    collapse_whitespaces: bool,
    strip_whitespace: bool,
) -> CoreResult<Vec<String>> {
    encode_text_native_inner(
        text,
        trie,
        byte_fallback,
        space_char,
        normalize_unicode,
        normalize_unicode_spaces,
        normalize_punctuation,
        lowercase,
        collapse_whitespaces,
        strip_whitespace,
    )
}

/// Python-only adapter; the existing Vec<String> Rust API remains available.
#[cfg(feature = "python")]
#[pyfunction(name = "rust_encode_text_native")]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (text, trie, byte_fallback=true, space_char='\u{2581}', normalize_unicode=true, normalize_unicode_spaces=true, normalize_punctuation=false, lowercase=false, collapse_whitespaces=false, strip_whitespace=false, merge_table=None))]
pub(crate) fn python_encode_text_native(
    text: &str, trie: &RustPrefixTrie, byte_fallback: bool, space_char: char,
    normalize_unicode: bool, normalize_unicode_spaces: bool,
    normalize_punctuation: bool, lowercase: bool,
    collapse_whitespaces: bool, strip_whitespace: bool,
    merge_table: Option<&RustMergeTable>,
) -> CoreResult<NativeEncodedTokens> {
    let merge_arc = non_empty_merge_table(merge_table);
    encode_text_native_encoded(
        text, trie, byte_fallback, space_char, normalize_unicode,
        normalize_unicode_spaces, normalize_punctuation, lowercase,
        collapse_whitespaces, strip_whitespace, merge_arc.as_deref(),
    )
}

#[cfg(feature = "python")]
#[pyfunction(name = "rust_encode_text_native_batch")]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (texts, trie, byte_fallback=true, space_char='\u{2581}', normalize_unicode=true, normalize_unicode_spaces=true, normalize_punctuation=false, lowercase=false, collapse_whitespaces=false, strip_whitespace=false, merge_table=None))]
pub(crate) fn python_encode_text_native_batch<'py>(
    py: Python<'py>, texts: &Bound<'py, PyAny>, trie: &RustPrefixTrie,
    byte_fallback: bool, space_char: char, normalize_unicode: bool,
    normalize_unicode_spaces: bool, normalize_punctuation: bool,
    lowercase: bool, collapse_whitespaces: bool, strip_whitespace: bool,
    merge_table: Option<&RustMergeTable>,
) -> CoreResult<Vec<NativeEncodedTokens>> {
    let borrowed = extract_borrowed_strings(texts)?;
    let merge_arc = non_empty_merge_table(merge_table);
    let Some(table_arc) = merge_arc else {
        return encode_native_segments_batch(
            py, &borrowed, trie, byte_fallback, space_char, normalize_unicode,
            normalize_unicode_spaces, normalize_punctuation, lowercase,
            collapse_whitespaces, strip_whitespace,
        )
        .map(|rows| rows.into_iter().map(NativeEncodedTokens::Segments).collect());
    };
    let parallel = borrowed.len() >= 32;
    run_batch(py, &borrowed, parallel, |text| {
        encode_text_native_encoded(
            text, trie, byte_fallback, space_char, normalize_unicode,
            normalize_unicode_spaces, normalize_punctuation, lowercase,
            collapse_whitespaces, strip_whitespace, Some(table_arc.as_ref()),
        )
    })
}

#[cfg(feature = "python")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_native_segments_batch(
    py: Python<'_>, borrowed: &[PyBackedStr], trie: &RustPrefixTrie,
    byte_fallback: bool, space_char: char, normalize_unicode: bool,
    normalize_unicode_spaces: bool, normalize_punctuation: bool,
    lowercase: bool, collapse_whitespaces: bool, strip_whitespace: bool,
) -> CoreResult<Vec<NativeTokens>> {
    let run = |text: &PyBackedStr| encode_text_native_segments(
        text.as_ref(), trie, byte_fallback, space_char, normalize_unicode,
        normalize_unicode_spaces, normalize_punctuation, lowercase,
        collapse_whitespaces, strip_whitespace,
    );
    if borrowed.len() < 32 {
        return borrowed.iter().map(run).collect();
    }
    py.detach(|| borrowed.par_iter().map(run).collect())
}

/// Fused batch encode: one FFI + Rayon across texts. On any per-text rejection
/// (e.g. control-token syntax) the whole batch errors so the caller can fall
/// back to the Python pipeline wholesale.
#[cfg(feature = "python")]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (texts, trie, byte_fallback=true, space_char='\u{2581}', normalize_unicode=true, normalize_unicode_spaces=true, normalize_punctuation=false, lowercase=false, collapse_whitespaces=false, strip_whitespace=false))]
pub fn rust_encode_text_native_batch<'py>(
    py: Python<'py>,
    texts: &Bound<'py, PyAny>,
    trie: &RustPrefixTrie,
    byte_fallback: bool,
    space_char: char,
    normalize_unicode: bool,
    normalize_unicode_spaces: bool,
    normalize_punctuation: bool,
    lowercase: bool,
    collapse_whitespaces: bool,
    strip_whitespace: bool,
) -> CoreResult<Vec<Vec<String>>> {
    let borrowed = extract_borrowed_strings(texts)?;
    // ponytail: same sequential-below-32 rule as the raw batch functions.
    if borrowed.len() < 32 {
        return borrowed
            .iter()
            .map(|text| {
                encode_text_native_inner(
                    text.as_ref(),
                    trie,
                    byte_fallback,
                    space_char,
                    normalize_unicode,
                    normalize_unicode_spaces,
                    normalize_punctuation,
                    lowercase,
                    collapse_whitespaces,
                    strip_whitespace,
                )
            })
            .collect();
    }
    py.detach(|| {
        borrowed
            .par_iter()
            .map(|text| {
                encode_text_native_inner(
                    text.as_ref(),
                    trie,
                    byte_fallback,
                    space_char,
                    normalize_unicode,
                    normalize_unicode_spaces,
                    normalize_punctuation,
                    lowercase,
                    collapse_whitespaces,
                    strip_whitespace,
                )
            })
            .collect()
    })
}

#[allow(clippy::too_many_arguments)]
#[cfg(feature = "python")]
fn encode_text_native_ids_inner(
    text: &str,
    trie: &RustPrefixTrie,
    byte_fallback: bool,
    space_char: char,
    normalize_unicode: bool,
    normalize_unicode_spaces: bool,
    normalize_punctuation: bool,
    lowercase: bool,
    collapse_whitespaces: bool,
    strip_whitespace: bool,
    merge_table: Option<&AHashMap<String, u32>>,
) -> CoreResult<Vec<u32>> {
    native_security_gate(text)?;
    let normalized = normalize_inner(
        text,
        space_char,
        normalize_unicode,
        normalize_unicode_spaces,
        normalize_punctuation,
        lowercase,
        collapse_whitespaces,
        strip_whitespace,
    )?;
    let Some(table) = merge_table.filter(|t| !t.is_empty()) else {
        let mut ids: Vec<u32> = Vec::new();
        for_each_snapped_pretoken(&normalized, |chunk| {
            let seg = decode_cached(chunk, trie, byte_fallback).map_err(CoreError)?;
            for (token, token_id, ..) in seg.iter() {
                let id = token_id.ok_or_else(|| {
                    CoreError(format!("rust_encode_text_native_ids: decoded token {:?} has no integer ID", token))
                })?;
                ids.push(id);
            }
            Ok(())
        })?;
        return Ok(ids);
    };
    let mut pieces: Vec<String> = Vec::new();
    let mut leaf_ids: Vec<u32> = Vec::new();
    for_each_snapped_pretoken(&normalized, |chunk| {
        let seg = decode_cached(chunk, trie, byte_fallback).map_err(CoreError)?;
        for (token, token_id, ..) in seg.iter() {
            let id = token_id.ok_or_else(|| {
                CoreError(format!("rust_encode_text_native_ids: decoded token {:?} has no integer ID", token))
            })?;
            pieces.push(token.clone());
            leaf_ids.push(id);
        }
        Ok(())
    })?;
    if pieces.len() < 2 {
        return Ok(leaf_ids);
    }
    let plan = apply_merge_table(&pieces, table)?;
    let mut out = Vec::with_capacity(plan.groups.len());
    for (start, _end, _piece, merged_id) in plan.groups {
        out.push(resolve_group_id(merged_id, leaf_ids[start])?);
    }
    Ok(out)
}

/// Fused single-text encode to token IDs: normalize + full pre-tokenizer regex + Viterbi -> u32 IDs in ONE FFI call.
#[cfg(feature = "python")]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (text, trie, byte_fallback=true, space_char='\u{2581}', normalize_unicode=true, normalize_unicode_spaces=true, normalize_punctuation=false, lowercase=false, collapse_whitespaces=false, strip_whitespace=false, merge_table=None))]
pub fn rust_encode_text_native_ids(
    text: &str,
    trie: &RustPrefixTrie,
    byte_fallback: bool,
    space_char: char,
    normalize_unicode: bool,
    normalize_unicode_spaces: bool,
    normalize_punctuation: bool,
    lowercase: bool,
    collapse_whitespaces: bool,
    strip_whitespace: bool,
    merge_table: Option<&RustMergeTable>,
) -> CoreResult<Vec<u32>> {
    let merge_arc = non_empty_merge_table(merge_table);
    encode_text_native_ids_inner(
        text,
        trie,
        byte_fallback,
        space_char,
        normalize_unicode,
        normalize_unicode_spaces,
        normalize_punctuation,
        lowercase,
        collapse_whitespaces,
        strip_whitespace,
        merge_arc.as_deref(),
    )
}

/// Fused batch encode to token IDs: one FFI + Rayon across texts directly returning Vec<Vec<u32>>.
#[cfg(feature = "python")]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (texts, trie, byte_fallback=true, space_char='\u{2581}', normalize_unicode=true, normalize_unicode_spaces=true, normalize_punctuation=false, lowercase=false, collapse_whitespaces=false, strip_whitespace=false, merge_table=None))]
pub fn rust_encode_text_native_ids_batch<'py>(
    py: Python<'py>,
    texts: &Bound<'py, PyAny>,
    trie: &RustPrefixTrie,
    byte_fallback: bool,
    space_char: char,
    normalize_unicode: bool,
    normalize_unicode_spaces: bool,
    normalize_punctuation: bool,
    lowercase: bool,
    collapse_whitespaces: bool,
    strip_whitespace: bool,
    merge_table: Option<&RustMergeTable>,
) -> CoreResult<Vec<Vec<u32>>> {
    let borrowed = extract_borrowed_strings(texts)?;
    let merge_arc = non_empty_merge_table(merge_table);
    let parallel = borrowed.len() >= 32;
    run_batch(py, &borrowed, parallel, |text| {
        encode_text_native_ids_inner(
            text,
            trie,
            byte_fallback,
            space_char,
            normalize_unicode,
            normalize_unicode_spaces,
            normalize_punctuation,
            lowercase,
            collapse_whitespaces,
            strip_whitespace,
            merge_arc.as_deref(),
        )
    })
}

/// Diagnostic replay of the fused token path. Timers surround the same
/// operations as `encode_text_native_inner`; no timers run in production.
#[cfg(feature = "python")]
type NativeProfileRow = (Vec<String>, Vec<u32>, [u64; 6]);

#[cfg(all(feature = "python", feature = "allocation-profile"))]
type AllocationProfileRow = (Option<Vec<Vec<String>>>, Option<Vec<Vec<u32>>>, crate::allocation_profile::Counts);

/// Count Rust input/computation requests in an isolated process. Token output
/// conversion is outside this counter; use rust_profile_boundary to isolate it.
#[cfg(all(feature = "python", feature = "allocation-profile"))]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (texts, trie, output_ids=false, byte_fallback=true, space_char='\u{2581}', normalize_unicode=true, normalize_unicode_spaces=true, normalize_punctuation=false, lowercase=false, collapse_whitespaces=false, strip_whitespace=false))]
pub fn rust_allocation_profile_native_batch<'py>(
    py: Python<'py>, texts: &Bound<'py, PyAny>, trie: &RustPrefixTrie,
    output_ids: bool, byte_fallback: bool, space_char: char,
    normalize_unicode: bool, normalize_unicode_spaces: bool,
    normalize_punctuation: bool, lowercase: bool,
    collapse_whitespaces: bool, strip_whitespace: bool,
) -> CoreResult<AllocationProfileRow> {
    if output_ids {
        let (result, counts) = crate::allocation_profile::measure(|| rust_encode_text_native_ids_batch(
            py, texts, trie, byte_fallback, space_char, normalize_unicode,
            normalize_unicode_spaces, normalize_punctuation, lowercase,
            collapse_whitespaces, strip_whitespace, None,
        ))?;
        Ok((None, Some(result?), counts))
    } else {
        let (result, counts) = crate::allocation_profile::measure(|| python_encode_text_native_batch(
            py, texts, trie, byte_fallback, space_char, normalize_unicode,
            normalize_unicode_spaces, normalize_punctuation, lowercase,
            collapse_whitespaces, strip_whitespace, None,
        ))?;
        let strings = result?
            .into_iter()
            .map(|row| match row {
                NativeEncodedTokens::Segments(s) => s.iter().map(str::to_owned).collect(),
                NativeEncodedTokens::Owned(v) => v,
            })
            .collect();
        Ok((Some(strings), None, counts))
    }
}

/// Measure pre-tokenizer scanner cold-path and fast-path trigger frequencies
/// on normalized texts under the opt-in `allocation-profile` feature.
#[cfg(all(feature = "python", feature = "allocation-profile"))]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (texts, space_char='\u{2581}', normalize_unicode=true, normalize_unicode_spaces=true, normalize_punctuation=false, lowercase=false, collapse_whitespaces=false, strip_whitespace=false))]
pub fn rust_pretok_trigger_stats<'py>(
    texts: &Bound<'py, PyAny>,
    space_char: char,
    normalize_unicode: bool,
    normalize_unicode_spaces: bool,
    normalize_punctuation: bool,
    lowercase: bool,
    collapse_whitespaces: bool,
    strip_whitespace: bool,
) -> CoreResult<std::collections::HashMap<String, usize>> {
    let borrowed = extract_borrowed_strings(texts)?;
    let mut stats = crate::pretokenizer::ScanTriggerStats::default();
    for text in &borrowed {
        let normalized = normalize_inner(
            text.as_ref(),
            space_char,
            normalize_unicode,
            normalize_unicode_spaces,
            normalize_punctuation,
            lowercase,
            collapse_whitespaces,
            strip_whitespace,
        )?;
        crate::pretokenizer::count_pretoken_trigger_stats_for(&normalized, &mut stats);
    }
    let mut out = std::collections::HashMap::with_capacity(12);
    out.insert("tokens_emitted".to_string(), stats.tokens_emitted);
    out.insert("special_candidates".to_string(), stats.special_candidates);
    out.insert("special_matched".to_string(), stats.special_matched);
    out.insert("url_candidates".to_string(), stats.url_candidates);
    out.insert("url_matched".to_string(), stats.url_matched);
    out.insert("email_candidates".to_string(), stats.email_candidates);
    out.insert("email_domain_checks".to_string(), stats.email_domain_checks);
    out.insert("email_matched".to_string(), stats.email_matched);
    out.insert("emoji_candidates".to_string(), stats.emoji_candidates);
    out.insert("emoji_matched".to_string(), stats.emoji_matched);
    out.insert("unicode_word_scans".to_string(), stats.unicode_word_scans);
    out.insert("ascii_fast_tokens".to_string(), stats.ascii_fast_tokens);
    Ok(out)
}

#[cfg(feature = "python")]
#[allow(clippy::too_many_arguments)]
fn profile_text_native(
    text: &str,
    trie: &RustPrefixTrie,
    byte_fallback: bool,
    space_char: char,
    normalize_unicode: bool,
    normalize_unicode_spaces: bool,
    normalize_punctuation: bool,
    lowercase: bool,
    collapse_whitespaces: bool,
    strip_whitespace: bool,
) -> CoreResult<NativeProfileRow> {
    let mut ns = [0_u64; 6];
    let start = Instant::now();
    native_security_gate(text)?;
    ns[0] = start.elapsed().as_nanos() as u64;
    let start = Instant::now();
    let normalized = normalize_inner(
        text, space_char, normalize_unicode, normalize_unicode_spaces,
        normalize_punctuation, lowercase, collapse_whitespaces, strip_whitespace,
    )?;
    ns[1] = start.elapsed().as_nanos() as u64;
    let start = Instant::now();
    let spans = crate::pretokenizer::scan_pretoken_spans(&normalized);
    ns[2] = start.elapsed().as_nanos() as u64;
    let start = Instant::now();
    let spans = snap_spans_to_graphemes(&normalized, &spans);
    ns[3] = start.elapsed().as_nanos() as u64;
    let mut tokens = Vec::new();
    let mut ids = Vec::new();
    for (s, e) in spans {
        let start = Instant::now();
        let seg = decode_cached(&normalized[s..e], trie, byte_fallback).map_err(CoreError)?;
        ns[4] += start.elapsed().as_nanos() as u64;
        let start = Instant::now();
        for (token, token_id, ..) in seg.iter() {
            ids.push(token_id.ok_or_else(|| CoreError(format!("decoded token {:?} has no integer ID", token)))?);
            tokens.push(token.clone());
        }
        ns[5] += start.elapsed().as_nanos() as u64;
    }
    Ok((tokens, ids, ns))
}

/// Per-row elapsed timing in nanoseconds for the security gate, normalization,
/// pre-tokenization, grapheme snapping, cached segmentation, and output copies.
#[cfg(feature = "python")]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (texts, trie, byte_fallback=true, space_char='\u{2581}', normalize_unicode=true, normalize_unicode_spaces=true, normalize_punctuation=false, lowercase=false, collapse_whitespaces=false, strip_whitespace=false))]
pub fn rust_profile_native_batch<'py>(
    py: Python<'py>,
    texts: &Bound<'py, PyAny>,
    trie: &RustPrefixTrie,
    byte_fallback: bool,
    space_char: char,
    normalize_unicode: bool,
    normalize_unicode_spaces: bool,
    normalize_punctuation: bool,
    lowercase: bool,
    collapse_whitespaces: bool,
    strip_whitespace: bool,
) -> CoreResult<Vec<NativeProfileRow>> {
    let borrowed = extract_borrowed_strings(texts)?;
    let run = |text: &PyBackedStr| profile_text_native(
        text.as_ref(), trie, byte_fallback, space_char, normalize_unicode,
        normalize_unicode_spaces, normalize_punctuation, lowercase,
        collapse_whitespaces, strip_whitespace,
    );
    if borrowed.len() < 32 {
        return borrowed.iter().map(run).collect();
    }
    py.detach(|| borrowed.par_iter().map(run).collect())
}

#[allow(clippy::too_many_arguments)]
#[cfg(feature = "python")]
fn count_text_native_inner(
    text: &str,
    trie: &RustPrefixTrie,
    byte_fallback: bool,
    space_char: char,
    normalize_unicode: bool,
    normalize_unicode_spaces: bool,
    normalize_punctuation: bool,
    lowercase: bool,
    collapse_whitespaces: bool,
    strip_whitespace: bool,
    merge_table: Option<&AHashMap<String, u32>>,
) -> CoreResult<usize> {
    if text.is_empty() {
        return Ok(0);
    }
    native_security_gate(text)?;
    let normalized = normalize_cow_fast(
        text,
        space_char,
        normalize_unicode,
        normalize_unicode_spaces,
        normalize_punctuation,
        lowercase,
        collapse_whitespaces,
        strip_whitespace,
    )?;
    if let Some(table) = merge_table.filter(|t| !t.is_empty()) {
        let mut pieces = Vec::new();
        for_each_snapped_pretoken(normalized.as_ref(), |chunk| {
            let seg = decode_cached(chunk, trie, byte_fallback).map_err(CoreError)?;
            pieces.extend(seg.iter().map(|(token, ..)| token.clone()));
            Ok(())
        })?;
        if pieces.len() < 2 {
            return Ok(pieces.len());
        }
        let plan = apply_merge_table(&pieces, table)?;
        return Ok(plan.groups.len());
    }
    let mut total_tokens: usize = 0;
    for_each_snapped_pretoken(normalized.as_ref(), |chunk| {
        total_tokens += viterbi_count(chunk, trie, byte_fallback).map_err(CoreError)?;
        Ok(())
    })?;
    Ok(total_tokens)
}

/// Fused single-text token count: normalize + pre-tokenize + allocation-free Viterbi count in ONE FFI call.
#[cfg(feature = "python")]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (text, trie, byte_fallback=true, space_char='\u{2581}', normalize_unicode=true, normalize_unicode_spaces=true, normalize_punctuation=false, lowercase=false, collapse_whitespaces=false, strip_whitespace=false, merge_table=None))]
pub fn rust_count_tokens(
    text: &str,
    trie: &RustPrefixTrie,
    byte_fallback: bool,
    space_char: char,
    normalize_unicode: bool,
    normalize_unicode_spaces: bool,
    normalize_punctuation: bool,
    lowercase: bool,
    collapse_whitespaces: bool,
    strip_whitespace: bool,
    merge_table: Option<&RustMergeTable>,
) -> CoreResult<usize> {
    let merge_arc = non_empty_merge_table(merge_table);
    count_text_native_inner(
        text,
        trie,
        byte_fallback,
        space_char,
        normalize_unicode,
        normalize_unicode_spaces,
        normalize_punctuation,
        lowercase,
        collapse_whitespaces,
        strip_whitespace,
        merge_arc.as_deref(),
    )
}

/// Fused batch token count: zero-copy PyBackedStr borrow + Rayon across texts when len >= 2 and (len >= 32 or total_bytes >= 16384).
#[cfg(feature = "python")]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (texts, trie, byte_fallback=true, space_char='\u{2581}', normalize_unicode=true, normalize_unicode_spaces=true, normalize_punctuation=false, lowercase=false, collapse_whitespaces=false, strip_whitespace=false, merge_table=None))]
pub fn rust_count_tokens_batch<'py>(
    py: Python<'py>,
    texts: &Bound<'py, PyAny>,
    trie: &RustPrefixTrie,
    byte_fallback: bool,
    space_char: char,
    normalize_unicode: bool,
    normalize_unicode_spaces: bool,
    normalize_punctuation: bool,
    lowercase: bool,
    collapse_whitespaces: bool,
    strip_whitespace: bool,
    merge_table: Option<&RustMergeTable>,
) -> CoreResult<Vec<usize>> {
    let borrowed = extract_borrowed_strings(texts)?;
    let merge_arc = non_empty_merge_table(merge_table);
    let total_bytes: usize = borrowed.iter().map(|s| s.len()).sum();
    let parallel = borrowed.len() >= 2 && (borrowed.len() >= 32 || total_bytes >= 16_384);
    run_batch(py, &borrowed, parallel, |text| {
        count_text_native_inner(
            text,
            trie,
            byte_fallback,
            space_char,
            normalize_unicode,
            normalize_unicode_spaces,
            normalize_punctuation,
            lowercase,
            collapse_whitespaces,
            strip_whitespace,
            merge_arc.as_deref(),
        )
    })
}

/// Compact raw-offset token entry: `(token_text, token_id, raw_char_start, raw_char_end)`.
#[cfg(feature = "python")]
pub(crate) type NativeOffsetToken = (String, u32, usize, usize);

#[allow(clippy::too_many_arguments)]
#[cfg(feature = "python")]
fn encode_text_native_with_offsets_inner(
    text: &str,
    trie: &RustPrefixTrie,
    byte_fallback: bool,
    space_char: char,
    normalize_unicode: bool,
    normalize_unicode_spaces: bool,
    normalize_punctuation: bool,
    lowercase: bool,
    collapse_whitespaces: bool,
    strip_whitespace: bool,
    merge_table: Option<&AHashMap<String, u32>>,
) -> CoreResult<Vec<NativeOffsetToken>> {
    native_security_gate(text)?;
    let (normalized_cow, alignment) = normalize_with_alignment_inner(
        text,
        space_char,
        normalize_unicode,
        normalize_unicode_spaces,
        normalize_punctuation,
        lowercase,
        collapse_whitespaces,
        strip_whitespace,
    )?;
    if normalized_cow.is_empty() {
        return Ok(Vec::new());
    }
    let normalized = normalized_cow.as_ref();
    let is_ascii_norm = normalized.is_ascii();
    let mut out: Vec<NativeOffsetToken> = Vec::new();
    let mut cursor_byte: usize = 0;
    let mut cursor_char: usize = 0;

    for_each_snapped_pretoken_with_spans(normalized, |byte_start, _byte_end, chunk| {
        let chunk_norm_start = if is_ascii_norm {
            byte_start
        } else {
            if byte_start > cursor_byte {
                cursor_char += normalized[cursor_byte..byte_start].chars().count();
                cursor_byte = byte_start;
            } else if byte_start < cursor_byte {
                cursor_char = normalized[..byte_start].chars().count();
                cursor_byte = byte_start;
            }
            cursor_char
        };
        let seg = decode_cached(chunk, trie, byte_fallback).map_err(CoreError)?;
        for (token, token_id, local_start, local_end) in seg.iter() {
            let id = token_id.ok_or_else(|| {
                CoreError(format!(
                    "rust_encode_text_native_with_offsets: decoded token {:?} has no integer ID",
                    token
                ))
            })?;
            let norm_start = chunk_norm_start + *local_start;
            let norm_end = chunk_norm_start + *local_end;
            let (raw_start, raw_end) = match &alignment {
                NormAlignment::Identity(_) => (norm_start, norm_end),
                NormAlignment::Spans(spans) => {
                    let slice = spans.get(norm_start..norm_end).ok_or_else(|| {
                        CoreError(format!(
                            "rust_encode_text_native_with_offsets: normalized span {}..{} out of bounds (len {})",
                            norm_start,
                            norm_end,
                            spans.len()
                        ))
                    })?;
                    let first = slice.first().ok_or_else(|| {
                        CoreError(format!(
                            "rust_encode_text_native_with_offsets: empty span {}..{} for token {:?}",
                            norm_start, norm_end, token
                        ))
                    })?;
                    let mut r_start = first.0;
                    let mut r_end = first.1;
                    for &(s, e) in &slice[1..] {
                        if s < r_start {
                            r_start = s;
                        }
                        if e > r_end {
                            r_end = e;
                        }
                    }
                    (r_start, r_end)
                }
            };
            out.push((token.clone(), id, raw_start, raw_end));
        }
        Ok(())
    })?;
    let Some(table) = merge_table.filter(|t| !t.is_empty()) else {
        return Ok(out);
    };
    if out.len() < 2 {
        return Ok(out);
    }
    let pieces: Vec<String> = out.iter_mut().map(|(tok, ..)| std::mem::take(tok)).collect();
    let plan = apply_merge_table(&pieces, table)?;
    let mut merged = Vec::with_capacity(plan.groups.len());
    for (start, end, piece, merged_id) in plan.groups {
        let id = resolve_group_id(merged_id, out[start].1)?;
        merged.push((piece, id, out[start].2, out[end - 1].3));
    }
    Ok(merged)
}

/// Fused single-text encode with raw-text character offsets in ONE FFI call.
#[cfg(feature = "python")]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (text, trie, byte_fallback=true, space_char='\u{2581}', normalize_unicode=true, normalize_unicode_spaces=true, normalize_punctuation=false, lowercase=false, collapse_whitespaces=false, strip_whitespace=false, merge_table=None))]
pub fn rust_encode_text_native_with_offsets(
    text: &str,
    trie: &RustPrefixTrie,
    byte_fallback: bool,
    space_char: char,
    normalize_unicode: bool,
    normalize_unicode_spaces: bool,
    normalize_punctuation: bool,
    lowercase: bool,
    collapse_whitespaces: bool,
    strip_whitespace: bool,
    merge_table: Option<&RustMergeTable>,
) -> CoreResult<Vec<NativeOffsetToken>> {
    let merge_arc = non_empty_merge_table(merge_table);
    encode_text_native_with_offsets_inner(
        text,
        trie,
        byte_fallback,
        space_char,
        normalize_unicode,
        normalize_unicode_spaces,
        normalize_punctuation,
        lowercase,
        collapse_whitespaces,
        strip_whitespace,
        merge_arc.as_deref(),
    )
}

/// Fused batch encode with raw-text character offsets: zero-copy PyBackedStr borrow + Rayon
/// across texts when len >= 2 and (len >= 32 or total_bytes >= 16_384).
#[cfg(feature = "python")]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (texts, trie, byte_fallback=true, space_char='\u{2581}', normalize_unicode=true, normalize_unicode_spaces=true, normalize_punctuation=false, lowercase=false, collapse_whitespaces=false, strip_whitespace=false, merge_table=None))]
pub fn rust_encode_text_native_with_offsets_batch<'py>(
    py: Python<'py>,
    texts: &Bound<'py, PyAny>,
    trie: &RustPrefixTrie,
    byte_fallback: bool,
    space_char: char,
    normalize_unicode: bool,
    normalize_unicode_spaces: bool,
    normalize_punctuation: bool,
    lowercase: bool,
    collapse_whitespaces: bool,
    strip_whitespace: bool,
    merge_table: Option<&RustMergeTable>,
) -> CoreResult<Vec<Vec<NativeOffsetToken>>> {
    let borrowed = extract_borrowed_strings(texts)?;
    let merge_arc = non_empty_merge_table(merge_table);
    let total_bytes: usize = borrowed.iter().map(|s| s.len()).sum();
    let parallel = borrowed.len() >= 2 && (borrowed.len() >= 32 || total_bytes >= 16_384);
    run_batch(py, &borrowed, parallel, |text| {
        encode_text_native_with_offsets_inner(
            text,
            trie,
            byte_fallback,
            space_char,
            normalize_unicode,
            normalize_unicode_spaces,
            normalize_punctuation,
            lowercase,
            collapse_whitespaces,
            strip_whitespace,
            merge_arc.as_deref(),
        )
    })
}

#[cfg(all(test, feature = "python"))]
mod tests {
    use super::*;

    #[test]
    fn token_iterator_has_exact_size_across_empty_and_retained_segments() {
        let segment = Arc::new(vec![("hello".to_owned(), Some(1), 0, 5), ("!".to_owned(), Some(2), 5, 6)]);
        let tokens = NativeTokens(vec![Arc::new(Vec::new()), segment.clone(), Arc::new(Vec::new()), segment]);
        let mut iter = tokens.iter();
        assert_eq!(iter.len(), 4);
        assert_eq!(iter.next(), Some("hello"));
        assert_eq!(iter.len(), 3);
        assert_eq!(iter.collect::<Vec<_>>(), vec!["!", "hello", "!"]);
        assert_eq!(NativeTokens(Vec::new()).iter().len(), 0);
    }

    #[test]
    fn count_pipeline_matches_encode_ids_pipeline() {
        let mut trie = RustPrefixTrie::new(Some(16));
        let vocab = [
            ("▁hello", -0.5, 0),
            ("▁world", -0.6, 1),
            ("hello", -0.7, 2),
            ("▁", -1.2, 3),
            ("a", -1.5, 4),
            ("aa", -3.0, 5),
            ("!", -1.1, 6),
        ];
        for (tok, lp, id) in vocab {
            trie.insert(tok, lp, Some(id)).unwrap();
        }
        let samples = [
            "",
            "hello world!",
            "hello\r\nworld   aa a!",
            "नमस्ते दुनिया 😀 hello!",
            "▁hello  world\t\n0x1234",
            "ﬁancée naïve café",
        ];
        for s in samples {
            let norm_a = normalize_inner(s, '\u{2581}', true, true, false, false, false, false).unwrap();
            let norm_b = normalize_cow_fast(s, '\u{2581}', true, true, false, false, false, false).unwrap();
            assert_eq!(norm_a, norm_b.as_ref());

            let expected_chunks = snapped_pretokens(&norm_a);
            let mut got_chunks = Vec::new();
            for_each_snapped_pretoken(&norm_a, |c| {
                got_chunks.push(c.to_string());
                Ok(())
            })
            .unwrap();
            assert_eq!(got_chunks, expected_chunks, "pretoken mismatch on {:?}", s);

            let expected_len = encode_text_native_inner(
                s, &trie, true, '\u{2581}', true, true, false, false, false, false,
            )
            .unwrap()
            .len();
            let got_count = count_text_native_inner(
                s, &trie, true, '\u{2581}', true, true, false, false, false, false, None,
            )
            .unwrap();
            assert_eq!(got_count, expected_len, "count mismatch on {:?}", s);
        }
    }

    #[test]
    fn security_gate_refuses_nfkc_synthesized_control_syntax() {
        // U+FF1C FULLWIDTH LESS-THAN SIGN and U+FF5C FULLWIDTH VERTICAL LINE
        // NFKC-map to '<' and '|'. The gate must refuse the obfuscated form
        // exactly like the literal one, mirroring SecurityShield.sanitize,
        // which always canonicalizes before matching (issue #16).
        assert!(native_security_gate("＜｜system｜＞").is_err());
        assert!(native_security_gate("<|system|>").is_err());
        assert!(native_security_gate("hello world").is_ok());
        assert!(native_security_gate("2 < 3 | 4").is_ok());
    }

    #[test]
    fn snap_fast_path_predicate_routes_correctly() {
        // Mark-free text (incl. CJK and lone emoji) skips the full UAX #29 pass.
        assert!(!snap_needs_full_pass("hello world", &[(0, 5), (6, 11)]));
        assert!(!snap_needs_full_pass("日本語テスト", &[(0, 9), (9, 18)]));
        assert!(!snap_needs_full_pass("café", &[(0, 5)]));
        // Combining marks, ZWJ, regional indicators route to the full pass.
        assert!(snap_needs_full_pass("क्", &[(0, 3), (3, 6)]));
        assert!(snap_needs_full_pass("a\u{200d}b", &[(0, 1), (1, 4)]));
        assert!(snap_needs_full_pass(
            "🇦🇧",
            &[(0, 4), (4, 8)]
        ));
        // Conjoining Hangul jamo (modern + archaic ranges) and Prepend signs.
        assert!(snap_needs_full_pass("ᄀᄀ", &[(0, 3), (3, 6)]));
        assert!(snap_needs_full_pass("ꥠꥡ", &[(0, 3), (3, 6)]));
        assert!(snap_needs_full_pass("a\u{0d4e}b", &[(0, 1), (1, 4), (4, 5)]));
        // A span edge strictly inside a CR/LF pair forces the full pass even
        // though \r and \n are individually cluster-singletons.
        assert!(snap_needs_full_pass("ab\r\ncd", &[(0, 3), (3, 6)]));
        assert!(!snap_needs_full_pass("ab\r\ncd", &[(0, 2), (2, 6)]));
    }

    #[test]
    fn snap_fast_path_matches_full_pass_on_mark_free_text() {
        // Tiling + overlap-merge equivalence on inputs taking the fast path.
        let text = "hello   world\r\nfoo bar";
        let spans = vec![(0, 5), (3, 8), (8, 11), (11, 13), (13, 16), (17, 20)];
        assert!(!snap_needs_full_pass(text, &spans));
        let fast = merge_overlapping_spans(&spans);
        assert_eq!(fast, vec![(0, 8), (8, 11), (11, 13), (13, 16), (17, 20)]);
        assert_eq!(snap_spans_to_graphemes(text, &spans), fast);
    }

    #[test]
    fn snap_slow_path_still_snaps_marks_and_zwj() {
        // Conjunct keeps its virama; ZWJ family stays one chunk downstream.
        let text = "क्";
        let spans = vec![(0, 3), (3, 6)];
        assert_eq!(snap_spans_to_graphemes(text, &spans), vec![(0, 6)]);
        let fam = "👨‍👩";
        let fam_spans = vec![(0, 4), (4, 7), (7, 11)];
        assert_eq!(snap_spans_to_graphemes(fam, &fam_spans), vec![(0, 11)]);
    }

    #[test]
    fn offsets_pipeline_matches_normalization_and_byte_fallback() {
        let mut trie = RustPrefixTrie::new(Some(16));
        for b in 0..=255u8 {
            trie.insert(&format!("<0x{b:02X}>"), -10.0, Some(b as u32)).unwrap();
        }
        let vocab = [
            ("Caf", -0.5, 256),
            ("\u{00E9}", -0.5, 257),
            ("\u{2581}", -0.5, 258),
            ("fi", -0.5, 259),
            ("hello", -0.5, 260),
            ("\u{2581}world", -0.5, 261),
        ];
        for (tok, lp, id) in vocab {
            trie.insert(tok, lp, Some(id)).unwrap();
        }

        // ASCII identity spans
        let ascii = encode_text_native_with_offsets_inner(
            "hello world", &trie, true, '\u{2581}', true, true, false, false, false, false, None,
        )
        .unwrap();
        assert_eq!(
            ascii,
            vec![("hello".to_owned(), 260, 0, 5), ("\u{2581}world".to_owned(), 261, 5, 11)]
        );

        // Combining mark composition + multi-byte emoji falling back to 4 UTF-8 bytes
        let text = "Cafe\u{0301} 😀";
        let offsets = encode_text_native_with_offsets_inner(
            text, &trie, true, '\u{2581}', true, true, false, false, false, false, None,
        )
        .unwrap();
        assert_eq!(
            offsets,
            vec![
                ("Caf".to_owned(), 256, 0, 3),
                ("\u{00E9}".to_owned(), 257, 3, 5),
                ("\u{2581}".to_owned(), 258, 5, 6),
                ("<0xF0>".to_owned(), 0xF0, 6, 7),
                ("<0x9F>".to_owned(), 0x9F, 6, 7),
                ("<0x98>".to_owned(), 0x98, 6, 7),
                ("<0x80>".to_owned(), 0x80, 6, 7),
            ]
        );

        // Ligature expansion: "ﬁ" -> "fi" spanning raw (0, 1).
        let lig = encode_text_native_with_offsets_inner(
            "\u{FB01}", &trie, true, '\u{2581}', true, true, false, false, false, false, None,
        )
        .unwrap();
        assert_eq!(lig, vec![("fi".to_owned(), 259, 0, 1)]);

        // Security gate rejects control-token syntax even after NFKC
        assert!(encode_text_native_with_offsets_inner(
            "＜｜unk｜＞", &trie, true, '\u{2581}', true, true, false, false, false, false, None,
        )
        .is_err());
    }

    fn encoded_to_strings(tokens: NativeEncodedTokens) -> Vec<String> {
        match tokens {
            NativeEncodedTokens::Segments(s) => s.iter().map(str::to_owned).collect(),
            NativeEncodedTokens::Owned(v) => v,
        }
    }

    fn build_superbpe_test_trie() -> RustPrefixTrie {
        let mut trie = RustPrefixTrie::new(Some(16));
        for b in 0..=255u8 {
            trie.insert(&format!("<0x{b:02X}>"), -10.0, Some(b as u32)).unwrap();
        }
        let vocab = [
            ("the", -0.5, 256),
            ("\u{2581}quick", -0.5, 257),
            ("\u{2581}", -0.8, 258),
            ("quick", -0.8, 259),
            ("a", -0.5, 260),
            ("\u{2581}b", -0.5, 261),
            ("\u{2581}c", -0.5, 262),
            ("Caf", -0.5, 263),
            ("\u{00E9}", -0.5, 264),
            ("!", -0.5, 265),
        ];
        for (tok, lp, id) in vocab {
            trie.insert(tok, lp, Some(id)).unwrap();
        }
        trie
    }

    #[test]
    fn pipeline_merges_across_pretoken_chunks_in_all_four_modes() {
        let trie = build_superbpe_test_trie();
        let chunks = snapped_pretokens("the\u{2581}quick");
        assert!(chunks.len() >= 2, "expected cross-chunk pretokens, got {:?}", chunks);

        let mut table = AHashMap::new();
        table.insert("the\u{2581}".to_owned(), 899u32);
        table.insert("the\u{2581}quick".to_owned(), 900u32);

        let encoded = encode_text_native_encoded(
            "the quick", &trie, true, '\u{2581}', true, true, false, false, false, false,
            Some(&table),
        )
        .unwrap();
        assert_eq!(encoded_to_strings(encoded), vec!["the\u{2581}quick".to_owned()]);

        let ids = encode_text_native_ids_inner(
            "the quick", &trie, true, '\u{2581}', true, true, false, false, false, false,
            Some(&table),
        )
        .unwrap();
        assert_eq!(ids, vec![900u32]);

        let count = count_text_native_inner(
            "the quick", &trie, true, '\u{2581}', true, true, false, false, false, false,
            Some(&table),
        )
        .unwrap();
        assert_eq!(count, 1);

        let offsets = encode_text_native_with_offsets_inner(
            "the quick", &trie, true, '\u{2581}', true, true, false, false, false, false,
            Some(&table),
        )
        .unwrap();
        assert_eq!(offsets, vec![("the\u{2581}quick".to_owned(), 900u32, 0, 9)]);
    }

    #[test]
    fn pipeline_none_and_empty_table_preserve_base_path() {
        let trie = build_superbpe_test_trie();
        let empty = AHashMap::new();
        let samples = ["", "the quick", "a b c", "Cafe\u{0301} 😀!"];

        for s in samples {
            let enc_none = encode_text_native_encoded(
                s, &trie, true, '\u{2581}', true, true, false, false, false, false, None,
            )
            .unwrap();
            let enc_empty = encode_text_native_encoded(
                s, &trie, true, '\u{2581}', true, true, false, false, false, false, Some(&empty),
            )
            .unwrap();
            assert!(matches!(enc_none, NativeEncodedTokens::Segments(_)));
            assert!(matches!(enc_empty, NativeEncodedTokens::Segments(_)));
            assert_eq!(encoded_to_strings(enc_none), encoded_to_strings(enc_empty));

            let ids_none = encode_text_native_ids_inner(
                s, &trie, true, '\u{2581}', true, true, false, false, false, false, None,
            )
            .unwrap();
            let ids_empty = encode_text_native_ids_inner(
                s, &trie, true, '\u{2581}', true, true, false, false, false, false, Some(&empty),
            )
            .unwrap();
            assert_eq!(ids_none, ids_empty);

            let cnt_none = count_text_native_inner(
                s, &trie, true, '\u{2581}', true, true, false, false, false, false, None,
            )
            .unwrap();
            let cnt_empty = count_text_native_inner(
                s, &trie, true, '\u{2581}', true, true, false, false, false, false, Some(&empty),
            )
            .unwrap();
            let norm = normalize_inner(s, '\u{2581}', true, true, false, false, false, false).unwrap();
            let mut base_viterbi = 0usize;
            for_each_snapped_pretoken(&norm, |chunk| {
                base_viterbi += viterbi_count(chunk, &trie, true).map_err(CoreError)?;
                Ok(())
            })
            .unwrap();
            assert_eq!(cnt_none, base_viterbi);
            assert_eq!(cnt_empty, base_viterbi);

            let off_none = encode_text_native_with_offsets_inner(
                s, &trie, true, '\u{2581}', true, true, false, false, false, false, None,
            )
            .unwrap();
            let off_empty = encode_text_native_with_offsets_inner(
                s, &trie, true, '\u{2581}', true, true, false, false, false, false, Some(&empty),
            )
            .unwrap();
            assert_eq!(off_none, off_empty);
        }
    }

    #[test]
    fn pipeline_preserves_unmerged_leaf_ids_and_rejects_none_leaf_pre_merge() {
        let trie = build_superbpe_test_trie();
        let mut table = AHashMap::new();
        table.insert("a\u{2581}b".to_owned(), 500u32);

        let ids = encode_text_native_ids_inner(
            "a b c", &trie, true, '\u{2581}', true, true, false, false, false, false, Some(&table),
        )
        .unwrap();
        assert_eq!(ids, vec![500u32, 262u32]);

        let offsets = encode_text_native_with_offsets_inner(
            "a b c", &trie, true, '\u{2581}', true, true, false, false, false, false, Some(&table),
        )
        .unwrap();
        assert_eq!(
            offsets,
            vec![
                ("a\u{2581}b".to_owned(), 500u32, 0, 3),
                ("\u{2581}c".to_owned(), 262u32, 3, 5),
            ]
        );

        let mut none_id_trie = RustPrefixTrie::new(Some(16));
        none_id_trie.insert("x", -0.5, None).unwrap();
        none_id_trie.insert("y", -0.5, Some(10)).unwrap();
        none_id_trie.insert("z", -0.5, Some(11)).unwrap();

        let mut xy_table = AHashMap::new();
        xy_table.insert("xy".to_owned(), 777u32);

        let err_ids = encode_text_native_ids_inner(
            "xyz", &none_id_trie, false, '\u{2581}', true, true, false, false, false, false,
            Some(&xy_table),
        )
        .unwrap_err();
        assert!(err_ids.0.contains("has no integer ID"), "unexpected error: {}", err_ids.0);
        assert!(!err_ids.0.contains("merge_engine failed"), "unexpected error: {}", err_ids.0);

        let err_off = encode_text_native_with_offsets_inner(
            "xyz", &none_id_trie, false, '\u{2581}', true, true, false, false, false, false,
            Some(&xy_table),
        )
        .unwrap_err();
        assert!(err_off.0.contains("has no integer ID"), "unexpected error: {}", err_off.0);
        assert!(!err_off.0.contains("merge_engine failed"), "unexpected error: {}", err_off.0);

        let enc = encode_text_native_encoded(
            "xyz", &none_id_trie, false, '\u{2581}', true, true, false, false, false, false,
            Some(&xy_table),
        )
        .unwrap();
        assert_eq!(encoded_to_strings(enc), vec!["xy".to_owned(), "z".to_owned()]);

        let cnt = count_text_native_inner(
            "xyz", &none_id_trie, false, '\u{2581}', true, true, false, false, false, false,
            Some(&xy_table),
        )
        .unwrap();
        assert_eq!(cnt, 2);
    }

    #[test]
    fn pipeline_offset_rule_uses_first_start_last_end_and_handles_byte_fallback() {
        let trie = build_superbpe_test_trie();
        let text = "Cafe\u{0301} 😀!";
        let base_leaves = encode_text_native_with_offsets_inner(
            text, &trie, true, '\u{2581}', true, true, false, false, false, false, None,
        )
        .unwrap();
        assert_eq!(
            base_leaves,
            vec![
                ("Caf".to_owned(), 263, 0, 3),
                ("\u{00E9}".to_owned(), 264, 3, 5),
                ("\u{2581}".to_owned(), 258, 5, 6),
                ("<0xF0>".to_owned(), 0xF0, 6, 7),
                ("<0x9F>".to_owned(), 0x9F, 6, 7),
                ("<0x98>".to_owned(), 0x98, 6, 7),
                ("<0x80>".to_owned(), 0x80, 6, 7),
                ("!".to_owned(), 265, 7, 8),
            ]
        );

        let mut table = AHashMap::new();
        table.insert("Caf\u{00E9}".to_owned(), 901u32);
        table.insert("\u{2581}<0xF0>".to_owned(), 902u32);
        table.insert("\u{2581}<0xF0><0x9F>".to_owned(), 903u32);
        table.insert("<0x98><0x80>".to_owned(), 904u32);
        table.insert("<0x98><0x80>!".to_owned(), 905u32);

        let merged = encode_text_native_with_offsets_inner(
            text, &trie, true, '\u{2581}', true, true, false, false, false, false, Some(&table),
        )
        .unwrap();
        assert_eq!(
            merged,
            vec![
                ("Caf\u{00E9}".to_owned(), 901, base_leaves[0].2, base_leaves[1].3),
                ("\u{2581}<0xF0><0x9F>".to_owned(), 903, base_leaves[2].2, base_leaves[4].3),
                ("<0x98><0x80>!".to_owned(), 905, base_leaves[5].2, base_leaves[7].3),
            ]
        );
    }

    #[test]
    fn batch_error_fails_wholesale_without_partial_output() {
        let trie = build_superbpe_test_trie();
        let mut table = AHashMap::new();
        table.insert("the\u{2581}".to_owned(), 899u32);
        table.insert("the\u{2581}quick".to_owned(), 900u32);
        table.insert("a\u{2581}b".to_owned(), 500u32);

        let good_texts: Vec<&str> = (0..36)
            .map(|i| if i % 2 == 0 { "the quick" } else { "a b c" })
            .collect();
        let mut bad_texts = good_texts.clone();
        bad_texts[17] = "safe <|bad|>";

        assert!(map_batch_strs(&bad_texts, bad_texts.len() >= 32, |t| {
            encode_text_native_encoded(
                t, &trie, true, '\u{2581}', true, true, false, false, false, false, Some(&table),
            )
        })
        .is_err());
        assert!(map_batch_strs(&bad_texts, bad_texts.len() >= 32, |t| {
            encode_text_native_ids_inner(
                t, &trie, true, '\u{2581}', true, true, false, false, false, false, Some(&table),
            )
        })
        .is_err());
        assert!(map_batch_strs(&bad_texts, bad_texts.len() >= 32, |t| {
            count_text_native_inner(
                t, &trie, true, '\u{2581}', true, true, false, false, false, false, Some(&table),
            )
        })
        .is_err());
        assert!(map_batch_strs(&bad_texts, bad_texts.len() >= 32, |t| {
            encode_text_native_with_offsets_inner(
                t, &trie, true, '\u{2581}', true, true, false, false, false, false, Some(&table),
            )
        })
        .is_err());

        for opt_table in [None, Some(&table)] {
            let batch_enc = map_batch_strs(&good_texts, good_texts.len() >= 32, |t| {
                encode_text_native_encoded(
                    t, &trie, true, '\u{2581}', true, true, false, false, false, false, opt_table,
                )
            })
            .unwrap();
            let batch_ids = map_batch_strs(&good_texts, good_texts.len() >= 32, |t| {
                encode_text_native_ids_inner(
                    t, &trie, true, '\u{2581}', true, true, false, false, false, false, opt_table,
                )
            })
            .unwrap();
            let batch_cnt = map_batch_strs(&good_texts, good_texts.len() >= 32, |t| {
                count_text_native_inner(
                    t, &trie, true, '\u{2581}', true, true, false, false, false, false, opt_table,
                )
            })
            .unwrap();
            let batch_off = map_batch_strs(&good_texts, good_texts.len() >= 32, |t| {
                encode_text_native_with_offsets_inner(
                    t, &trie, true, '\u{2581}', true, true, false, false, false, false, opt_table,
                )
            })
            .unwrap();

            assert_eq!(batch_enc.len(), good_texts.len());
            for (i, (t, b_enc)) in good_texts.iter().zip(batch_enc).enumerate() {
                let s_enc = encode_text_native_encoded(
                    t, &trie, true, '\u{2581}', true, true, false, false, false, false, opt_table,
                )
                .unwrap();
                let s_ids = encode_text_native_ids_inner(
                    t, &trie, true, '\u{2581}', true, true, false, false, false, false, opt_table,
                )
                .unwrap();
                let s_cnt = count_text_native_inner(
                    t, &trie, true, '\u{2581}', true, true, false, false, false, false, opt_table,
                )
                .unwrap();
                let s_off = encode_text_native_with_offsets_inner(
                    t, &trie, true, '\u{2581}', true, true, false, false, false, false, opt_table,
                )
                .unwrap();
                assert_eq!(encoded_to_strings(b_enc), encoded_to_strings(s_enc));
                assert_eq!(batch_ids[i], s_ids);
                assert_eq!(batch_cnt[i], s_cnt);
                assert_eq!(batch_off[i], s_off);
            }
        }
    }
}
