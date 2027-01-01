//! UniqToken Core: High-performance native Rust acceleration module for UniqToken.

#[cfg(feature = "c_abi")]
pub mod c_abi;
pub mod error;
pub mod normalizer;
pub mod pipeline;
pub(crate) mod pretokenizer;
pub mod rust_tokenizer;
pub mod seed;
pub mod trie;
pub mod viterbi;
#[cfg(any(feature = "python", test))]
mod merge_engine;
#[cfg(feature = "allocation-profile")]
mod allocation_profile;
#[cfg(all(feature = "python", feature = "allocation-profile"))]
mod boundary_profile;
#[cfg(feature = "wasm")]
pub mod wasm;

#[cfg(feature = "python")]
use normalizer::{rust_normalize, rust_normalize_with_alignment};
#[cfg(feature = "python")]
use pipeline::{
    rust_count_tokens, rust_count_tokens_batch, rust_encode_text_batch, python_encode_text_native,
    python_encode_text_native_batch, rust_encode_text_native_ids, rust_encode_text_native_ids_batch,
    rust_encode_text_native_with_offsets, rust_encode_text_native_with_offsets_batch,
    rust_pre_tokenize, rust_profile_native_batch,
};
#[cfg(feature = "python")]
use rust_tokenizer::{rust_diagnostic_batch, RustTokenizer};
#[cfg(feature = "python")]
use seed::rust_mine_ngrams;
#[cfg(feature = "python")]
use trie::RustPrefixTrie;
#[cfg(feature = "python")]
use viterbi::{
    rust_diagnostic_viterbi, rust_encode_ids_batch, rust_encode_tokens_batch, rust_forward_backward_expectations,
    rust_viterbi_decode, rust_viterbi_decode_batch, ViterbiSpan,
};
#[cfg(feature = "python")]
use pyo3::prelude::*;

/// Native UniqToken Core Python Module
#[cfg(feature = "python")]
#[pymodule]
fn uniqtoken_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Keep the research binding out of PyO3's public __all__ and package exports.
    m.setattr("_experimental_merge_plan", wrap_pyfunction!(merge_engine::_experimental_merge_plan, m)?)?;
    m.add_class::<RustPrefixTrie>()?;
    m.add_class::<RustTokenizer>()?;
    m.add_class::<ViterbiSpan>()?;
    m.add_class::<merge_engine::RustMergeTable>()?;
    m.add_function(wrap_pyfunction!(rust_viterbi_decode, m)?)?;
    m.add_function(wrap_pyfunction!(rust_diagnostic_viterbi, m)?)?;
    m.add_function(wrap_pyfunction!(rust_viterbi_decode_batch, m)?)?;
    m.add_function(wrap_pyfunction!(rust_encode_tokens_batch, m)?)?;
    m.add_function(wrap_pyfunction!(rust_encode_ids_batch, m)?)?;
    m.add_function(wrap_pyfunction!(rust_encode_text_batch, m)?)?;
    m.add_function(wrap_pyfunction!(python_encode_text_native, m)?)?;
    m.add_function(wrap_pyfunction!(python_encode_text_native_batch, m)?)?;
    m.add_function(wrap_pyfunction!(rust_encode_text_native_ids, m)?)?;
    m.add_function(wrap_pyfunction!(rust_encode_text_native_ids_batch, m)?)?;
    m.add_function(wrap_pyfunction!(rust_encode_text_native_with_offsets, m)?)?;
    m.add_function(wrap_pyfunction!(rust_encode_text_native_with_offsets_batch, m)?)?;
    m.add_function(wrap_pyfunction!(rust_count_tokens, m)?)?;
    m.add_function(wrap_pyfunction!(rust_count_tokens_batch, m)?)?;
    m.add_function(wrap_pyfunction!(rust_profile_native_batch, m)?)?;
    #[cfg(feature = "allocation-profile")]
    m.add_function(wrap_pyfunction!(pipeline::rust_allocation_profile_native_batch, m)?)?;
    #[cfg(feature = "allocation-profile")]
    m.add_function(wrap_pyfunction!(pipeline::rust_pretok_trigger_stats, m)?)?;
    #[cfg(feature = "allocation-profile")]
    m.add_function(wrap_pyfunction!(viterbi::rust_allocation_profile_viterbi, m)?)?;
    #[cfg(feature = "allocation-profile")]
    m.add_function(wrap_pyfunction!(boundary_profile::rust_profile_boundary, m)?)?;
    m.add_function(wrap_pyfunction!(rust_forward_backward_expectations, m)?)?;
    m.add_function(wrap_pyfunction!(rust_normalize, m)?)?;
    m.add_function(wrap_pyfunction!(rust_normalize_with_alignment, m)?)?;
    m.add_function(wrap_pyfunction!(rust_mine_ngrams, m)?)?;
    m.add_function(wrap_pyfunction!(rust_pre_tokenize, m)?)?;
    m.add_function(wrap_pyfunction!(rust_diagnostic_batch, m)?)?;
    Ok(())
}
