//! Native Viterbi decoding and forward-backward expectation algorithms.

use crate::trie::{CachedSegmentation, RustPrefixTrie};
#[cfg(feature = "python")]
use crate::error::{core_error, CoreError, CoreResult};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use std::collections::HashMap;
use std::sync::Arc;

#[cfg(feature = "python")]
use rayon::prelude::*;

const DEFAULT_BYTE_LOG_P: f64 = -10.0;

/// Chunks longer than this skip the segmentation cache: long chunks dominate
/// cache memory while repeating far less often than short words.
const SEG_CACHE_MAX_CHUNK_BYTES: usize = 1024;

/// Word-level memoization wrapper around `viterbi_decode_chars`.
///
/// Real corpora are Zipfian — a handful of distinct words make up most chunks —
/// so a cache hit (hash lookup + Arc clone) replaces the whole trie walk + DP.
/// `max_edges_per_node` pruning is NOT cacheable; callers pass `None` here.
#[cfg(any(test, feature = "fuzzing"))]
pub fn decode_cached(
    text: &str,
    trie: &RustPrefixTrie,
    byte_fallback: bool,
) -> Result<CachedSegmentation, String> {
    decode_cached_inner(text, trie, byte_fallback)
}

#[cfg(not(any(test, feature = "fuzzing")))]
pub(crate) fn decode_cached(
    text: &str,
    trie: &RustPrefixTrie,
    byte_fallback: bool,
) -> Result<CachedSegmentation, String> {
    decode_cached_inner(text, trie, byte_fallback)
}

fn decode_cached_inner(
    text: &str,
    trie: &RustPrefixTrie,
    byte_fallback: bool,
) -> Result<CachedSegmentation, String> {
    if text.is_empty() {
        return Ok(Arc::new(Vec::new()));
    }
    if text.len() > SEG_CACHE_MAX_CHUNK_BYTES {
        // ASCII fast-path: skip Vec<char> allocation entirely.
        let spans = if text.is_ascii() {
            viterbi_decode_ascii(text.as_bytes(), trie, byte_fallback, None)?
        } else {
            let chars: Vec<char> = text.chars().collect();
            viterbi_decode_chars(&chars, trie, byte_fallback, None)?
        };
        return Ok(Arc::new(
            spans
                .into_iter()
                .map(|s| (s.token, s.token_id, s.start, s.end))
                .collect(),
        ));
    }
    if let Some(hit) = trie.seg_cache_get(byte_fallback, text) {
        return Ok(hit);
    }
    // ASCII fast-path: skip Vec<char> allocation entirely.
    let spans = if text.is_ascii() {
        viterbi_decode_ascii(text.as_bytes(), trie, byte_fallback, None)?
    } else {
        let chars: Vec<char> = text.chars().collect();
        viterbi_decode_chars(&chars, trie, byte_fallback, None)?
    };
    let seg: CachedSegmentation = Arc::new(
        spans
            .into_iter()
            .map(|s| (s.token, s.token_id, s.start, s.end))
            .collect(),
    );
    trie.seg_cache_put(byte_fallback, text, seg.clone());
    Ok(seg)
}

#[cfg(feature = "python")]
fn spans_from_cached(seg: &CachedSegmentation) -> Vec<ViterbiSpan> {
    seg.iter()
        .map(|(token, token_id, start, end)| ViterbiSpan {
            token: token.clone(),
            token_id: *token_id,
            start: *start,
            end: *end,
        })
        .collect()
}

#[cfg(feature = "python")]
fn tokens_from_cached(seg: &CachedSegmentation) -> Vec<String> {
    seg.iter().map(|(token, ..)| token.clone()).collect()
}

#[cfg(feature = "python")]
fn ids_from_cached(seg: &CachedSegmentation) -> Result<Vec<u32>, String> {
    seg.iter()
        .map(|(token, token_id, ..)| {
            token_id
                .ok_or_else(|| format!("decoded token {token:?} has no integer ID"))
        })
        .collect()
}

#[derive(Clone, Debug)]
struct TokenPiece {
    token: String,
    token_id: Option<u32>,
}

#[derive(Clone, Debug)]
struct Edge {
    prev_node: usize,
    pieces: Vec<TokenPiece>,
    log_p: f64,
    // Consumed by the Python-gated forward-backward path; retained (not read)
    // on WebAssembly builds.
    #[cfg_attr(not(feature = "python"), allow(dead_code))]
    length: usize,
}

#[derive(Clone, Debug)]
struct Node {
    best_score: f64,
    best_edge: Option<Edge>,
}

#[cfg(feature = "python")]
#[pyclass(skip_from_py_object)]
#[derive(Clone, Debug)]
pub struct ViterbiSpan {
    #[pyo3(get)]
    pub token: String,
    #[pyo3(get)]
    pub token_id: Option<u32>,
    #[pyo3(get)]
    pub start: usize,
    #[pyo3(get)]
    pub end: usize,
}

#[cfg(not(feature = "python"))]
#[derive(Clone, Debug)]
pub struct ViterbiSpan {
    pub token: String,
    pub token_id: Option<u32>,
    pub start: usize,
    pub end: usize,
}

#[cfg(feature = "python")]
pub(crate) fn diagnostic_viterbi_inner(
    chars: &[char],
    trie: &RustPrefixTrie,
    byte_fallback: bool,
) -> (f64, f64, usize, usize) {
    use std::time::Instant;
    let n = chars.len();
    let mut t_trie = 0.0;
    let mut edges = 0usize;
    let mut incoming: Vec<Vec<Edge>> = vec![Vec::new(); n + 1];
    for i in 0..n {
        let t = Instant::now();
        let matches = trie.common_prefix_search_chars(chars, i);
        t_trie += t.elapsed().as_secs_f64();
        if matches.is_empty() && byte_fallback {
            let mut pieces = Vec::new();
            let mut edge_log_p = 0.0;
            let mut encoded_buf = [0_u8; 4];
            for byte in chars[i].encode_utf8(&mut encoded_buf).as_bytes() {
                let token = format!("<0x{byte:02X}>");
                let (token_id, log_p) = trie.exact_metadata(&token).unwrap_or((None, DEFAULT_BYTE_LOG_P));
                pieces.push(TokenPiece { token, token_id });
                edge_log_p += log_p;
            }
            incoming[i + 1].push(Edge { prev_node: i, pieces, log_p: edge_log_p, length: 1 });
            edges += 1;
        } else {
            for (token, token_id, log_p, char_len) in matches {
                let end = i + char_len;
                if end <= n {
                    incoming[end].push(Edge { prev_node: i, pieces: vec![TokenPiece { token, token_id }], log_p, length: char_len });
                    edges += 1;
                }
            }
        }
    }
    let mut nodes: Vec<Node> = (0..=n).map(|_| Node { best_score: f64::NEG_INFINITY, best_edge: None }).collect();
    nodes[0].best_score = 0.0;
    let t = Instant::now();
    for end in 1..=n {
        for edge in &incoming[end] {
            let prev = nodes[edge.prev_node].best_score;
            if prev == f64::NEG_INFINITY { continue; }
            let score = prev + edge.log_p;
            if score > nodes[end].best_score {
                nodes[end].best_score = score;
                nodes[end].best_edge = Some(edge.clone());
            }
        }
    }
    let t_dp = t.elapsed().as_secs_f64();
    (t_trie, t_dp, edges, n + 1)
}

#[cfg(feature = "python")]
#[pyfunction]
pub fn rust_diagnostic_viterbi(
    text: &str,
    trie: &RustPrefixTrie,
    byte_fallback: bool,
) -> CoreResult<(f64, f64, usize, usize)> {
    let chars: Vec<char> = text.chars().collect();
    let (t_trie, t_dp, edges, states) = diagnostic_viterbi_inner(&chars, trie, byte_fallback);
    Ok((t_trie, t_dp, edges, states))
}

#[cfg(all(feature = "python", feature = "allocation-profile"))]
#[pyfunction]
pub fn rust_allocation_profile_viterbi(
    text: &str,
    trie: &RustPrefixTrie,
    byte_fallback: bool,
) -> CoreResult<(Vec<ViterbiSpan>, crate::allocation_profile::Counts)> {
    let (result, counts) = crate::allocation_profile::measure(|| {
        if text.is_ascii() {
            viterbi_decode_ascii(text.as_bytes(), trie, byte_fallback, None)
        } else {
            let chars: Vec<char> = text.chars().collect();
            viterbi_decode_chars(&chars, trie, byte_fallback, None)
        }
    })?;
    Ok((result.map_err(CoreError)?, counts))
}

#[cfg(any(test, feature = "fuzzing"))]
pub fn viterbi_decode_chars(
    chars: &[char],
    trie: &RustPrefixTrie,
    byte_fallback: bool,
    max_edges_per_node: Option<usize>,
) -> Result<Vec<ViterbiSpan>, String> {
    viterbi_decode_chars_inner(chars, trie, byte_fallback, max_edges_per_node)
}

#[cfg(not(any(test, feature = "fuzzing")))]
pub(crate) fn viterbi_decode_chars(
    chars: &[char],
    trie: &RustPrefixTrie,
    byte_fallback: bool,
    max_edges_per_node: Option<usize>,
) -> Result<Vec<ViterbiSpan>, String> {
    viterbi_decode_chars_inner(chars, trie, byte_fallback, max_edges_per_node)
}

fn viterbi_decode_chars_inner(
    chars: &[char],
    trie: &RustPrefixTrie,
    byte_fallback: bool,
    max_edges_per_node: Option<usize>,
) -> Result<Vec<ViterbiSpan>, String> {
    let n = chars.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    if max_edges_per_node.is_none() {
        return decode_compact(DecodeInput::Chars(chars), trie, byte_fallback);
    }

    let mut incoming: Vec<Vec<Edge>> = vec![Vec::new(); n + 1];
    for i in 0..n {
        let matches = trie.visit_prefix_chars(chars, i, |token, token_id, log_p, char_len| {
            let end = i + char_len;
            if end <= n {
                incoming[end].push(Edge {
                    prev_node: i,
                    pieces: vec![TokenPiece { token: token.to_owned(), token_id }],
                    log_p,
                    length: char_len,
                });
            }
        });
        if matches == 0 && byte_fallback {
            let mut pieces = Vec::new();
            let mut edge_log_p = 0.0;
            let mut encoded_buf = [0_u8; 4];
            for byte in chars[i].encode_utf8(&mut encoded_buf).as_bytes() {
                let token = format!("<0x{byte:02X}>");
                let (token_id, log_p) = trie
                    .exact_metadata(&token)
                    .unwrap_or((None, DEFAULT_BYTE_LOG_P));
                pieces.push(TokenPiece { token, token_id });
                edge_log_p += log_p;
            }
            incoming[i + 1].push(Edge {
                prev_node: i,
                pieces,
                log_p: edge_log_p,
                length: 1,
            });
        }
    }

    if let Some(limit) = max_edges_per_node {
        for edges in incoming.iter_mut().skip(1) {
            if edges.len() > limit {
                edges.sort_by(|left, right| right.log_p.total_cmp(&left.log_p));
                edges.truncate(limit);
            }
        }
    }

    let mut nodes: Vec<Node> = (0..=n)
        .map(|_| Node {
            best_score: f64::NEG_INFINITY,
            best_edge: None,
        })
        .collect();
    nodes[0].best_score = 0.0;

    for end in 1..=n {
        for edge in &incoming[end] {
            let previous_score = nodes[edge.prev_node].best_score;
            if previous_score == f64::NEG_INFINITY {
                continue;
            }
            let score = previous_score + edge.log_p;
            if score > nodes[end].best_score {
                nodes[end].best_score = score;
                nodes[end].best_edge = Some(edge.clone());
            }
        }
    }

    if nodes[n].best_edge.is_none() {
        return Err(format!(
            "lattice disconnected at character index {n}; enable byte fallback or provide complete vocabulary coverage"
        ));
    }

    let mut spans = Vec::new();
    let mut end = n;
    while end > 0 {
        let edge = nodes[end].best_edge.as_ref().ok_or_else(|| {
            format!("lattice backpointer missing at character index {end}")
        })?;
        for piece in edge.pieces.iter().rev() {
            spans.push(ViterbiSpan {
                token: piece.token.clone(),
                token_id: piece.token_id,
                start: edge.prev_node,
                end,
            });
        }
        end = edge.prev_node;
    }

    spans.reverse();
    Ok(spans)
}

/// ASCII-specialized Viterbi decode operating on raw `&[u8]` byte slices.
///
/// For pure-ASCII text (`str::is_ascii()`), `byte_offset == char_offset`,
/// so the span positions produced by this function are **identical** to those
/// from [`viterbi_decode_chars`].  The key advantage is that we skip the
/// `Vec<char>` heap allocation (4 bytes per codepoint) and all UTF-8
/// boundary checks.
///
/// Callers must ensure every byte in `bytes` satisfies `b < 0x80`.
pub(crate) fn viterbi_decode_ascii(
    bytes: &[u8],
    trie: &RustPrefixTrie,
    byte_fallback: bool,
    max_edges_per_node: Option<usize>,
) -> Result<Vec<ViterbiSpan>, String> {
    let n = bytes.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    if max_edges_per_node.is_none() {
        return decode_compact(DecodeInput::Ascii(bytes), trie, byte_fallback);
    }

    let mut incoming: Vec<Vec<Edge>> = vec![Vec::new(); n + 1];
    for i in 0..n {
        let matches = trie.visit_prefix_ascii(bytes, i, |token, token_id, log_p, char_len| {
            let end = i + char_len;
            if end <= n {
                incoming[end].push(Edge {
                    prev_node: i,
                    pieces: vec![TokenPiece { token: token.to_owned(), token_id }],
                    log_p,
                    length: char_len,
                });
            }
        });
        if matches == 0 && byte_fallback {
            // ASCII byte fallback: single byte, single <0xHH> token.
            let b = bytes[i];
            let token = format!("<0x{b:02X}>");
            let (token_id, log_p) = trie
                .exact_metadata(&token)
                .unwrap_or((None, DEFAULT_BYTE_LOG_P));
            incoming[i + 1].push(Edge {
                prev_node: i,
                pieces: vec![TokenPiece { token, token_id }],
                log_p,
                length: 1,
            });
        }
    }

    if let Some(limit) = max_edges_per_node {
        for edges in incoming.iter_mut().skip(1) {
            if edges.len() > limit {
                edges.sort_by(|left, right| right.log_p.total_cmp(&left.log_p));
                edges.truncate(limit);
            }
        }
    }

    let mut nodes: Vec<Node> = (0..=n)
        .map(|_| Node {
            best_score: f64::NEG_INFINITY,
            best_edge: None,
        })
        .collect();
    nodes[0].best_score = 0.0;

    for end in 1..=n {
        for edge in &incoming[end] {
            let previous_score = nodes[edge.prev_node].best_score;
            if previous_score == f64::NEG_INFINITY {
                continue;
            }
            let score = previous_score + edge.log_p;
            if score > nodes[end].best_score {
                nodes[end].best_score = score;
                nodes[end].best_edge = Some(edge.clone());
            }
        }
    }

    if nodes[n].best_edge.is_none() {
        return Err(format!(
            "lattice disconnected at character index {n}; enable byte fallback or provide complete vocabulary coverage"
        ));
    }

    let mut spans = Vec::new();
    let mut end = n;
    while end > 0 {
        let edge = nodes[end].best_edge.as_ref().ok_or_else(|| {
            format!("lattice backpointer missing at character index {end}")
        })?;
        for piece in edge.pieces.iter().rev() {
            spans.push(ViterbiSpan {
                token: piece.token.clone(),
                token_id: piece.token_id,
                start: edge.prev_node,
                end,
            });
        }
        end = edge.prev_node;
    }

    spans.reverse();
    Ok(spans)
}

#[derive(Clone, Copy)]
enum DecodeInput<'a> {
    Ascii(&'a [u8]),
    Chars(&'a [char]),
}

impl DecodeInput<'_> {
    fn len(self) -> usize {
        match self {
            Self::Ascii(bytes) => bytes.len(),
            Self::Chars(chars) => chars.len(),
        }
    }

    fn character(self, index: usize) -> char {
        match self {
            Self::Ascii(bytes) => bytes[index] as char,
            Self::Chars(chars) => chars[index],
        }
    }

    fn visit<'a>(
        self,
        trie: &'a RustPrefixTrie,
        start: usize,
        visitor: impl FnMut(&'a str, Option<u32>, f64, usize),
    ) -> usize {
        match self {
            Self::Ascii(bytes) => trie.visit_prefix_ascii(bytes, start, visitor),
            Self::Chars(chars) => trie.visit_prefix_chars(chars, start, visitor),
        }
    }
}

#[derive(Clone, Copy)]
enum ChosenPiece<'a> {
    Token(&'a str, Option<u32>),
    Fallback(char),
}

#[derive(Clone, Copy)]
struct Backpointer<'a> {
    previous: usize,
    piece: ChosenPiece<'a>,
}

fn byte_token(byte: u8) -> [u8; 6] {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    [b'<', b'0', b'x', HEX[(byte >> 4) as usize], HEX[(byte & 15) as usize], b'>']
}

fn decode_compact(
    input: DecodeInput<'_>,
    trie: &RustPrefixTrie,
    byte_fallback: bool,
) -> Result<Vec<ViterbiSpan>, String> {
    let n = input.len();
    let mut scores = vec![f64::NEG_INFINITY; n + 1];
    let mut backpointers: Vec<Option<Backpointer<'_>>> = vec![None; n + 1];
    scores[0] = 0.0;
    // Visiting source positions in ascending order preserves the old incoming
    // edge order at every destination. Strict comparison keeps its first tie.
    for start in 0..n {
        let previous_score = scores[start];
        if previous_score == f64::NEG_INFINITY {
            continue;
        }
        let matches = input.visit(trie, start, |token, token_id, log_p, length| {
            let end = start + length;
            let score = previous_score + log_p;
            if score > scores[end] {
                scores[end] = score;
                backpointers[end] = Some(Backpointer {
                    previous: start,
                    piece: ChosenPiece::Token(token, token_id),
                });
            }
        });
        if matches == 0 && byte_fallback {
            let character = input.character(start);
            let mut encoded = [0_u8; 4];
            let mut edge_score = 0.0;
            for &byte in character.encode_utf8(&mut encoded).as_bytes() {
                let token = byte_token(byte);
                let token = std::str::from_utf8(&token).expect("byte token is ASCII");
                edge_score += trie.exact_metadata(token).map_or(DEFAULT_BYTE_LOG_P, |(_, score)| score);
            }
            let end = start + 1;
            let score = previous_score + edge_score;
            if score > scores[end] {
                scores[end] = score;
                backpointers[end] = Some(Backpointer {
                    previous: start,
                    piece: ChosenPiece::Fallback(character),
                });
            }
        }
    }
    if backpointers[n].is_none() {
        return Err(format!(
            "lattice disconnected at character index {n}; enable byte fallback or provide complete vocabulary coverage"
        ));
    }
    let mut count = 0;
    let mut end = n;
    while end > 0 {
        let chosen = backpointers[end].ok_or_else(|| format!("lattice backpointer missing at character index {end}"))?;
        count += match chosen.piece {
            ChosenPiece::Token(..) => 1,
            ChosenPiece::Fallback(character) => character.len_utf8(),
        };
        end = chosen.previous;
    }
    let mut spans = Vec::with_capacity(count);
    end = n;
    while end > 0 {
        let chosen = backpointers[end].expect("backtrace was validated when sizing output");
        match chosen.piece {
            ChosenPiece::Token(token, token_id) => spans.push(ViterbiSpan {
                token: token.to_owned(), token_id, start: chosen.previous, end,
            }),
            ChosenPiece::Fallback(character) => {
                let mut encoded = [0_u8; 4];
                for &byte in character.encode_utf8(&mut encoded).as_bytes().iter().rev() {
                    let token = byte_token(byte);
                    let token = std::str::from_utf8(&token).expect("byte token is ASCII");
                    let token_id = trie.exact_metadata(token).and_then(|(id, _)| id);
                    spans.push(ViterbiSpan { token: token.to_owned(), token_id, start: chosen.previous, end });
                }
            }
        }
        end = chosen.previous;
    }
    spans.reverse();
    Ok(spans)
}

#[cfg(feature = "python")]
#[inline]
fn viterbi_count_ascii_with_bufs(
    bytes: &[u8],
    trie: &RustPrefixTrie,
    byte_fallback: bool,
    best_score: &mut [f64],
    best_count: &mut [usize],
) -> Result<usize, String> {
    let n = bytes.len();
    best_score[0] = 0.0;
    best_count[0] = 0;

    for i in 0..n {
        let prev_score = best_score[i];
        if prev_score == f64::NEG_INFINITY {
            continue;
        }
        let prev_count = best_count[i];
        let matches = trie.visit_prefix_ascii(bytes, i, |_token, _token_id, log_p, char_len| {
            let end = i + char_len;
            if end <= n {
                let score = prev_score + log_p;
                if score > best_score[end] {
                    best_score[end] = score;
                    best_count[end] = prev_count + 1;
                }
            }
        });
        if matches == 0 && byte_fallback {
            let log_p = trie.byte_fallback_log_p(bytes[i]);
            let score = prev_score + log_p;
            let end = i + 1;
            if score > best_score[end] {
                best_score[end] = score;
                best_count[end] = prev_count + 1;
            }
        }
    }

    if best_score[n] == f64::NEG_INFINITY {
        return Err(format!(
            "lattice disconnected at character index {n}; enable byte fallback or provide complete vocabulary coverage"
        ));
    }
    Ok(best_count[n])
}

#[cfg(feature = "python")]
#[inline]
fn viterbi_count_chars_with_bufs(
    chars: &[char],
    trie: &RustPrefixTrie,
    byte_fallback: bool,
    best_score: &mut [f64],
    best_count: &mut [usize],
) -> Result<usize, String> {
    let n = chars.len();
    best_score[0] = 0.0;
    best_count[0] = 0;

    for i in 0..n {
        let prev_score = best_score[i];
        if prev_score == f64::NEG_INFINITY {
            continue;
        }
        let prev_count = best_count[i];
        let matches = trie.visit_prefix_chars(chars, i, |_token, _token_id, log_p, char_len| {
            let end = i + char_len;
            if end <= n {
                let score = prev_score + log_p;
                if score > best_score[end] {
                    best_score[end] = score;
                    best_count[end] = prev_count + 1;
                }
            }
        });
        if matches == 0 && byte_fallback {
            let mut encoded_buf = [0_u8; 4];
            let utf8 = chars[i].encode_utf8(&mut encoded_buf).as_bytes();
            let mut edge_log_p = 0.0;
            for &b in utf8 {
                edge_log_p += trie.byte_fallback_log_p(b);
            }
            let score = prev_score + edge_log_p;
            let end = i + 1;
            if score > best_score[end] {
                best_score[end] = score;
                best_count[end] = prev_count + utf8.len();
            }
        }
    }

    if best_score[n] == f64::NEG_INFINITY {
        return Err(format!(
            "lattice disconnected at character index {n}; enable byte fallback or provide complete vocabulary coverage"
        ));
    }
    Ok(best_count[n])
}

/// Allocation-free (for chunks <= 128 bytes) count-only Viterbi on ASCII bytes.
#[cfg(feature = "python")]
pub(crate) fn viterbi_count_ascii(
    bytes: &[u8],
    trie: &RustPrefixTrie,
    byte_fallback: bool,
) -> Result<usize, String> {
    let n = bytes.len();
    if n == 0 {
        return Ok(0);
    }
    if n <= 128 {
        let mut score_buf = [f64::NEG_INFINITY; 129];
        let mut count_buf = [0usize; 129];
        return viterbi_count_ascii_with_bufs(
            bytes,
            trie,
            byte_fallback,
            &mut score_buf[..=n],
            &mut count_buf[..=n],
        );
    }
    let mut best_score = vec![f64::NEG_INFINITY; n + 1];
    let mut best_count = vec![0usize; n + 1];
    viterbi_count_ascii_with_bufs(bytes, trie, byte_fallback, &mut best_score, &mut best_count)
}

/// Allocation-free (for chunks <= 128 chars) count-only Viterbi on Unicode chars.
#[cfg(feature = "python")]
pub(crate) fn viterbi_count_chars(
    chars: &[char],
    trie: &RustPrefixTrie,
    byte_fallback: bool,
) -> Result<usize, String> {
    let n = chars.len();
    if n == 0 {
        return Ok(0);
    }
    if n <= 128 {
        let mut score_buf = [f64::NEG_INFINITY; 129];
        let mut count_buf = [0usize; 129];
        return viterbi_count_chars_with_bufs(
            chars,
            trie,
            byte_fallback,
            &mut score_buf[..=n],
            &mut count_buf[..=n],
        );
    }
    let mut best_score = vec![f64::NEG_INFINITY; n + 1];
    let mut best_count = vec![0usize; n + 1];
    viterbi_count_chars_with_bufs(chars, trie, byte_fallback, &mut best_score, &mut best_count)
}

/// Count-only Viterbi wrapper dispatching between ASCII fast path and Unicode chars.
#[cfg(feature = "python")]
pub(crate) fn viterbi_count(
    text: &str,
    trie: &RustPrefixTrie,
    byte_fallback: bool,
) -> Result<usize, String> {
    if text.is_empty() {
        return Ok(0);
    }
    if text.is_ascii() {
        return viterbi_count_ascii(text.as_bytes(), trie, byte_fallback);
    }
    if text.len() <= 128 {
        let mut char_buf = ['\0'; 128];
        let mut len = 0usize;
        for ch in text.chars() {
            char_buf[len] = ch;
            len += 1;
        }
        return viterbi_count_chars(&char_buf[..len], trie, byte_fallback);
    }
    let chars: Vec<char> = text.chars().collect();
    viterbi_count_chars(&chars, trie, byte_fallback)
}

#[cfg(feature = "python")]
fn viterbi_ids_chars(
    chars: &[char],
    trie: &RustPrefixTrie,
    byte_fallback: bool,
    max_edges_per_node: Option<usize>,
) -> Result<Vec<u32>, String> {
    let spans = viterbi_decode_chars(chars, trie, byte_fallback, max_edges_per_node)?;
    let mut ids = Vec::with_capacity(spans.len());
    for s in spans {
        let id = s
            .token_id
            .ok_or_else(|| format!("decoded token {:?} has no integer ID", s.token))?;
        ids.push(id);
    }
    Ok(ids)
}

/// Computes the most probable segmentation using Python character offsets.
#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (text, trie, byte_fallback, max_edges_per_node=None))]
pub fn rust_viterbi_decode(
    text: &str,
    trie: &RustPrefixTrie,
    byte_fallback: bool,
    max_edges_per_node: Option<usize>,
) -> CoreResult<Vec<ViterbiSpan>> {
    if matches!(max_edges_per_node, Some(0)) {
        return core_error("max_edges_per_node must be greater than zero");
    }
    if max_edges_per_node.is_none() {
        let seg = decode_cached(text, trie, byte_fallback).map_err(CoreError)?;
        return Ok(spans_from_cached(&seg));
    }
    // ASCII fast-path: skip Vec<char> allocation when possible.
    if text.is_ascii() {
        return viterbi_decode_ascii(text.as_bytes(), trie, byte_fallback, max_edges_per_node)
            .map_err(CoreError);
    }
    let chars: Vec<char> = text.chars().collect();
    viterbi_decode_chars(&chars, trie, byte_fallback, max_edges_per_node).map_err(CoreError)
}

/// Computes most probable segmentations for a batch of strings concurrently using Rayon (releases GIL).
#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (texts, trie, byte_fallback, max_edges_per_node=None))]
pub fn rust_viterbi_decode_batch<'py>(
    py: Python<'py>,
    texts: &Bound<'py, PyAny>,
    trie: &RustPrefixTrie,
    byte_fallback: bool,
    max_edges_per_node: Option<usize>,
) -> CoreResult<Vec<Vec<ViterbiSpan>>> {
    if matches!(max_edges_per_node, Some(0)) {
        return core_error("max_edges_per_node must be greater than zero");
    }
    let borrowed = crate::pipeline::extract_borrowed_strings(texts)?;
    let decode_item = |text: &str| -> Result<Vec<ViterbiSpan>, String> {
        if max_edges_per_node.is_none() {
            decode_cached(text, trie, byte_fallback).map(|seg| spans_from_cached(&seg))
        } else if text.is_ascii() {
            viterbi_decode_ascii(text.as_bytes(), trie, byte_fallback, max_edges_per_node)
        } else {
            let chars: Vec<char> = text.chars().collect();
            viterbi_decode_chars(&chars, trie, byte_fallback, max_edges_per_node)
        }
    };
    // ponytail: rayon par_iter costs ~200us/call on Windows thread-pool wakeup;
    // below ~32 items sequential beats it ~4x. Upgrade path: work-estimate
    // (total bytes) instead of item count.
    if borrowed.len() < 32 {
        return borrowed
            .iter()
            .map(|text| decode_item(text.as_ref()).map_err(CoreError))
            .collect();
    }
    py.detach(|| {
        borrowed
            .par_iter()
            .map(|text| decode_item(text.as_ref()).map_err(CoreError))
            .collect()
    })
}

/// Batch encodes strings to token strings (no ViterbiSpan wrapper) — single FFI, minimal conversion.
#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (texts, trie, byte_fallback, max_edges_per_node=None))]
pub fn rust_encode_tokens_batch<'py>(
    py: Python<'py>,
    texts: &Bound<'py, PyAny>,
    trie: &RustPrefixTrie,
    byte_fallback: bool,
    max_edges_per_node: Option<usize>,
) -> CoreResult<Vec<Vec<String>>> {
    if matches!(max_edges_per_node, Some(0)) {
        return core_error("max_edges_per_node must be greater than zero");
    }
    let borrowed = crate::pipeline::extract_borrowed_strings(texts)?;
    let decode_item = |text: &str| -> Result<Vec<String>, String> {
        if max_edges_per_node.is_none() {
            decode_cached(text, trie, byte_fallback).map(|seg| tokens_from_cached(&seg))
        } else if text.is_ascii() {
            viterbi_decode_ascii(text.as_bytes(), trie, byte_fallback, max_edges_per_node)
                .map(|spans| spans.into_iter().map(|s| s.token).collect())
        } else {
            let chars: Vec<char> = text.chars().collect();
            viterbi_decode_chars(&chars, trie, byte_fallback, max_edges_per_node)
                .map(|spans| spans.into_iter().map(|s| s.token).collect())
        }
    };
    // ponytail: rayon par_iter costs ~200us/call on Windows thread-pool wakeup;
    // below ~32 items sequential beats it ~4x. Upgrade path: work-estimate
    // (total bytes) instead of item count.
    if borrowed.len() < 32 {
        return borrowed
            .iter()
            .map(|text| decode_item(text.as_ref()).map_err(CoreError))
            .collect();
    }
    py.detach(|| {
        borrowed
            .par_iter()
            .map(|text| decode_item(text.as_ref()).map_err(CoreError))
            .collect()
    })
}

/// Batch encodes strings directly to token integer IDs using parallel Rayon workers (releases GIL).
#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (texts, trie, byte_fallback, max_edges_per_node=None))]
pub fn rust_encode_ids_batch<'py>(
    py: Python<'py>,
    texts: &Bound<'py, PyAny>,
    trie: &RustPrefixTrie,
    byte_fallback: bool,
    max_edges_per_node: Option<usize>,
) -> CoreResult<Vec<Vec<u32>>> {
    if matches!(max_edges_per_node, Some(0)) {
        return core_error("max_edges_per_node must be greater than zero");
    }
    let borrowed = crate::pipeline::extract_borrowed_strings(texts)?;
    let decode_item = |text: &str| -> Result<Vec<u32>, String> {
        if max_edges_per_node.is_none() {
            decode_cached(text, trie, byte_fallback).and_then(|seg| ids_from_cached(&seg))
        } else if text.is_ascii() {
            let spans = viterbi_decode_ascii(text.as_bytes(), trie, byte_fallback, max_edges_per_node)?;
            spans.into_iter()
                .map(|s| s.token_id.ok_or_else(|| format!("decoded token {:?} has no integer ID", s.token)))
                .collect()
        } else {
            let chars: Vec<char> = text.chars().collect();
            viterbi_ids_chars(&chars, trie, byte_fallback, max_edges_per_node)
        }
    };
    // ponytail: rayon par_iter costs ~200us/call on Windows thread-pool wakeup;
    // below ~32 items sequential beats it ~4x. Upgrade path: work-estimate
    // (total bytes) instead of item count.
    if borrowed.len() < 32 {
        return borrowed
            .iter()
            .map(|text| decode_item(text.as_ref()).map_err(CoreError))
            .collect();
    }
    py.detach(|| {
        borrowed
            .par_iter()
            .map(|text| decode_item(text.as_ref()).map_err(CoreError))
            .collect()
    })
}


/// Forward-backward statistics for text fully covered by the supplied trie.
#[cfg(feature = "python")]
#[pyfunction]
pub fn rust_forward_backward_expectations(
    text: &str,
    trie: &RustPrefixTrie,
    freq: f64,
) -> CoreResult<(HashMap<String, f64>, f64)> {
    if !freq.is_finite() || freq < 0.0 {
        return core_error("freq must be finite and non-negative");
    }

    let is_ascii = text.is_ascii();
    let n = if is_ascii { text.len() } else { text.chars().count() };
    if n == 0 || freq == 0.0 {
        return Ok((HashMap::new(), 0.0));
    }

    let mut all_edges: Vec<Edge> = Vec::new();
    if is_ascii {
        let bytes = text.as_bytes();
        for i in 0..n {
            for (token, token_id, log_p, char_len) in trie.common_prefix_search_ascii(bytes, i) {
                if i + char_len <= n {
                    all_edges.push(Edge {
                        prev_node: i,
                        pieces: vec![TokenPiece { token, token_id }],
                        log_p,
                        length: char_len,
                    });
                }
            }
        }
    } else {
        let chars: Vec<char> = text.chars().collect();
        for i in 0..n {
            for (token, token_id, log_p, char_len) in trie.common_prefix_search_chars(&chars, i) {
                if i + char_len <= n {
                    all_edges.push(Edge {
                        prev_node: i,
                        pieces: vec![TokenPiece { token, token_id }],
                        log_p,
                        length: char_len,
                    });
                }
            }
        }
    }

    let mut alpha = vec![f64::NEG_INFINITY; n + 1];
    alpha[0] = 0.0;
    for edge in &all_edges {
        let previous = alpha[edge.prev_node];
        if previous != f64::NEG_INFINITY {
            let end = edge.prev_node + edge.length;
            alpha[end] = log_add(alpha[end], previous + edge.log_p);
        }
    }

    let total_log_z = alpha[n];
    if total_log_z == f64::NEG_INFINITY {
        return core_error("lattice is disconnected; forward-backward requires complete trie coverage");
    }

    let mut beta = vec![f64::NEG_INFINITY; n + 1];
    beta[n] = 0.0;
    for edge in all_edges.iter().rev() {
        let end = edge.prev_node + edge.length;
        if beta[end] != f64::NEG_INFINITY {
            beta[edge.prev_node] = log_add(beta[edge.prev_node], beta[end] + edge.log_p);
        }
    }

    let mut expected_counts = HashMap::new();
    for edge in &all_edges {
        let end = edge.prev_node + edge.length;
        if alpha[edge.prev_node] == f64::NEG_INFINITY || beta[end] == f64::NEG_INFINITY {
            continue;
        }
        let posterior = (alpha[edge.prev_node] + edge.log_p + beta[end] - total_log_z).exp();
        let token = &edge.pieces[0].token;
        *expected_counts.entry(token.clone()).or_insert(0.0) += posterior * freq;
    }

    Ok((expected_counts, total_log_z * freq))
}

#[inline]
#[cfg(feature = "python")]
fn log_add(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        b
    } else if b == f64::NEG_INFINITY {
        a
    } else if a == f64::INFINITY || b == f64::INFINITY {
        f64::INFINITY
    } else if a > b {
        a + (b - a).exp().ln_1p()
    } else {
        b + (a - b).exp().ln_1p()
    }
}

#[cfg(all(test, feature = "python"))]
mod tests {
    use super::*;

    type SpanStream = Vec<(String, Option<u32>, usize, usize)>;

    fn stream(result: Result<Vec<ViterbiSpan>, String>) -> Result<SpanStream, String> {
        result.map(|spans| spans.into_iter().map(|s| (s.token, s.token_id, s.start, s.end)).collect())
    }

    #[test]
    fn compact_matches_unpruned_incoming_edges_on_ties_fallback_limits_and_overflow() {
        for maximum in [None, Some(0), Some(1), Some(2), Some(16)] {
            for magnitude in [0.0, -1.0, 1.0, -f64::MAX, f64::MAX] {
                let mut trie = RustPrefixTrie::new(maximum);
                for (id, token) in ["a", "aa", "aaa", "ab", "b", "é", "éa", "\u{1f9ec}"].iter().enumerate() {
                    trie.insert(token, magnitude, if id % 2 == 0 { Some(id as u32) } else { None }).unwrap();
                }
                trie.insert("<0xC3>", magnitude, Some(20)).unwrap();
                trie.insert("<0xA9>", -magnitude, None).unwrap();
                for text in ["", "aaaaaa", "aba", "éaé", "a\u{1f9ec}b", "z\u{1f9ec}é", "a"].iter() {
                    let chars: Vec<char> = text.chars().collect();
                    for fallback in [false, true] {
                        let expected = stream(viterbi_decode_chars(&chars, &trie, fallback, Some(usize::MAX)));
                        assert_eq!(stream(viterbi_decode_chars(&chars, &trie, fallback, None)), expected,
                            "text={text:?} max={maximum:?} score={magnitude} fallback={fallback}");
                        if text.is_ascii() {
                            assert_eq!(stream(viterbi_decode_ascii(text.as_bytes(), &trie, fallback, None)), expected);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn compact_matches_legacy_for_exhaustive_short_inputs_and_dense_long_runs() {
        let mut trie = RustPrefixTrie::new(Some(16));
        for length in 1..=16 {
            trie.insert(&"a".repeat(length), -(length as f64), Some(length as u32)).unwrap();
        }
        for (id, token, score) in [(20, "b", -0.25), (21, "ab", -0.75), (22, "ba", -0.75), (23, "éa", -1.5)] {
            trie.insert(token, score, Some(id)).unwrap();
        }
        let alphabet = ['a', 'b', 'é'];
        for code in 0..3_usize.pow(7) {
            let mut remaining = code;
            let chars: Vec<char> = (0..7).map(|_| {
                let ch = alphabet[remaining % 3];
                remaining /= 3;
                ch
            }).collect();
            for fallback in [false, true] {
                assert_eq!(
                    stream(viterbi_decode_chars(&chars, &trie, fallback, None)),
                    stream(viterbi_decode_chars(&chars, &trie, fallback, Some(usize::MAX))),
                    "input={chars:?} fallback={fallback}"
                );
            }
        }
        for length in [32, 256, 4096, 16384] {
            let text = "a".repeat(length);
            assert_eq!(
                stream(viterbi_decode_ascii(text.as_bytes(), &trie, false, None)),
                stream(viterbi_decode_ascii(text.as_bytes(), &trie, false, Some(usize::MAX)))
            );
        }
    }

    #[test]
    fn log_add_handles_infinities() {
        assert_eq!(log_add(f64::NEG_INFINITY, -2.0), -2.0);
        assert_eq!(log_add(f64::INFINITY, f64::INFINITY), f64::INFINITY);
    }

    #[test]
    fn multibyte_fallback_emits_every_byte_with_one_character_span() {
        let trie = RustPrefixTrie::new(None);
        let spans = rust_viterbi_decode("éa", &trie, true, None).unwrap();
        let tokens: Vec<&str> = spans.iter().map(|span| span.token.as_str()).collect();
        assert_eq!(tokens, vec!["<0xC3>", "<0xA9>", "<0x61>"]);
        assert_eq!((spans[0].start, spans[0].end), (0, 1));
        assert_eq!((spans[1].start, spans[1].end), (0, 1));
        assert_eq!((spans[2].start, spans[2].end), (1, 2));
    }

    #[test]
    fn pruning_keeps_stable_backpointers() {
        let mut trie = RustPrefixTrie::new(None);
        trie.insert("a", -1.0, Some(1)).unwrap();
        trie.insert("ba", -0.1, Some(2)).unwrap();
        trie.insert("ab", -0.2, Some(3)).unwrap();
        trie.insert("b", -1.0, Some(4)).unwrap();
        let spans = rust_viterbi_decode("aba", &trie, false, Some(1)).unwrap();
        assert!(!spans.is_empty());
        assert_eq!(spans.last().unwrap().end, 3);
    }

    #[test]
    fn rejects_zero_beam_size() {
        let trie = RustPrefixTrie::new(None);
        assert!(rust_viterbi_decode("a", &trie, true, Some(0)).is_err());
    }

    #[test]
    fn ascii_fast_path_matches_char_decode_exactly() {
        let mut trie = RustPrefixTrie::new(None);
        trie.insert("the", -0.5, Some(1)).unwrap();
        trie.insert("quick", -1.2, Some(2)).unwrap();
        trie.insert("brown", -1.5, Some(3)).unwrap();
        trie.insert("fox", -0.8, Some(4)).unwrap();
        trie.insert(" ", -0.1, Some(5)).unwrap();
        trie.insert("o", -2.0, Some(6)).unwrap();
        trie.insert("x", -2.0, Some(7)).unwrap();

        let text = "the quick brown fox";
        let chars: Vec<char> = text.chars().collect();
        let spans_chars = viterbi_decode_chars(&chars, &trie, true, None).unwrap();
        let spans_ascii = viterbi_decode_ascii(text.as_bytes(), &trie, true, None).unwrap();

        assert_eq!(spans_chars.len(), spans_ascii.len());
        for (c, a) in spans_chars.iter().zip(spans_ascii.iter()) {
            assert_eq!(c.token, a.token);
            assert_eq!(c.token_id, a.token_id);
            assert_eq!(c.start, a.start);
            assert_eq!(c.end, a.end);
        }
    }

    #[test]
    fn ascii_fast_path_byte_fallback_matches_char_decode() {
        let trie = RustPrefixTrie::new(None);
        let text = "xyz123";
        let chars: Vec<char> = text.chars().collect();
        let spans_chars = viterbi_decode_chars(&chars, &trie, true, None).unwrap();
        let spans_ascii = viterbi_decode_ascii(text.as_bytes(), &trie, true, None).unwrap();

        assert_eq!(spans_chars.len(), spans_ascii.len());
        for (c, a) in spans_chars.iter().zip(spans_ascii.iter()) {
            assert_eq!(c.token, a.token);
            assert_eq!(c.token_id, a.token_id);
            assert_eq!(c.start, a.start);
            assert_eq!(c.end, a.end);
        }
    }

    #[test]
    fn ascii_fast_path_pruning_matches_char_decode() {
        // "aaa" over {a, aa, aaa} gives node 3 three incoming edges, so a
        // beam of 1 exercises the duplicated truncation logic in both paths.
        let mut trie = RustPrefixTrie::new(None);
        trie.insert("a", -0.5, Some(1)).unwrap();
        trie.insert("aa", -0.4, Some(2)).unwrap();
        trie.insert("aaa", -0.3, Some(3)).unwrap();
        let text = "aaa";
        let chars: Vec<char> = text.chars().collect();
        for limit in [Some(1), Some(2), None] {
            let spans_chars = viterbi_decode_chars(&chars, &trie, true, limit).unwrap();
            let spans_ascii = viterbi_decode_ascii(text.as_bytes(), &trie, true, limit).unwrap();
            assert_eq!(spans_chars.len(), spans_ascii.len(), "span count diverged at {:?}", limit);
            for (c, a) in spans_chars.iter().zip(spans_ascii.iter()) {
                assert_eq!(
                    (&c.token, c.token_id, c.start, c.end),
                    (&a.token, a.token_id, a.start, a.end),
                    "span diverged at {:?}",
                    limit
                );
            }
        }
    }

    #[test]
    fn viterbi_count_matches_decode_across_edge_cases() {
        let mut trie = RustPrefixTrie::new(None);
        trie.insert("a", -1.0, Some(1)).unwrap();
        trie.insert("aa", -2.0, Some(2)).unwrap(); // exact tie with "a"+"a" (-1 + -1 = -2); longest wins!
        trie.insert("b", -1.0, Some(3)).unwrap();
        trie.insert("▁", -0.5, Some(4)).unwrap();
        trie.insert("<0xF0>", -3.5, Some(5)).unwrap();
        trie.insert("<0x9F>", -3.5, Some(6)).unwrap();

        let cases = [
            "",
            "a",
            "aa",
            "aaa",
            "ababa",
            "▁aa",
            "▁a😀b",
            "नमस्ते",
            &"a".repeat(200),
            &"▁😀".repeat(80),
        ];

        for text in cases {
            let expected = decode_cached(text, &trie, true).unwrap().len();
            let got = viterbi_count(text, &trie, true).unwrap();
            assert_eq!(got, expected, "count mismatch for {:?}", text);
            if text.is_ascii() {
                assert_eq!(viterbi_count_ascii(text.as_bytes(), &trie, true).unwrap(), expected);
            } else {
                let chars: Vec<char> = text.chars().collect();
                assert_eq!(viterbi_count_chars(&chars, &trie, true).unwrap(), expected);
            }
        }

        // Disconnected lattice when byte_fallback is disabled
        assert!(viterbi_count("z", &trie, false).is_err());
        assert!(decode_cached("z", &trie, false).is_err());
    }
}
