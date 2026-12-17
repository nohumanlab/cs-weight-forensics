//! Typed JSON report schemas for Thai BPE reachability and confusion matrices (`CS-WeightForensics Spec` Wave `p5b`).

use serde::Serialize;

/// Disjoint reachability classification of a Thai `U+0E00..=U+0E7F` token.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TokenReachabilityStatus {
    /// Exact normalization + pre-tokenization + greedy BPE on surface string produces `[token_id]`.
    DirectlyReachable,
    /// Multi-symbol token has no valid merge derivation chain in `model.merges`.
    UnreachableNoMergeRule,
    /// Valid merge derivation exists, but lower-rank BPE merges preempt and emit different IDs.
    UnreachableMergeShadowed,
    /// Pre-tokenizer splits the token surface string into multiple chunks before BPE runs.
    UnreachablePreTokenizerSplit,
    /// `ByteLevel` token bytes form an incomplete/invalid UTF-8 sequence (impossible as standalone UTF-8 input).
    UnreachableIncompleteUtf8,
}

/// Token ID + decoded representation emitted by greedy BPE simulation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct EmittedTokenRef {
    pub token_id: usize,
    pub token: Box<str>,
}

/// Concrete diagnostic record for a classified Thai token.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ThaiReachabilityExample {
    pub token_id: usize,
    pub token: Box<str>,
    pub status: TokenReachabilityStatus,
    pub pre_tokenizer_chunks: Vec<Box<str>>,
    pub emitted_tokens: Vec<EmittedTokenRef>,
    pub raw_bpe_without_pretokenizer_reaches_self: bool,
    pub shadow_winning_rank: Option<usize>,
    pub shadow_winning_merge: Option<Box<str>>,
}

/// Exact trace of encoding a Thai input string through the parsed tokenizer pipeline.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ThaiTextTrace {
    pub input: Box<str>,
    pub normalized: Box<str>,
    pub pre_tokenizer_chunks: Vec<Box<str>>,
    pub emitted_tokens: Vec<EmittedTokenRef>,
    pub exact_vocab_token_id: Option<usize>,
}

/// `2x2` matrix combining embedding-weight liveness (`active`/`dead`) with tokenizer reachability.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct ReachabilityConfusionMatrix {
    pub active_reachable: usize,
    pub active_unreachable: usize,
    pub dead_reachable: usize,
    pub dead_unreachable: usize,
}

/// Aggregated Thai token reachability report for a `tokenizer.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ThaiReachabilitySummary {
    pub tokenizer_sha256: Box<str>,
    pub model_vocab_sha256: Box<str>,
    pub model_merges_sha256: Box<str>,
    pub pipeline_sha256: Box<str>,
    pub model_type: Box<str>,
    pub merge_format: &'static str,
    pub vocab_size: usize,
    pub merge_count: usize,
    pub byte_level_decoder: bool,
    pub metaspace_replacement: Option<char>,
    pub thai_token_count: usize,
    pub directly_reachable_count: usize,
    pub unreachable_no_merge_rule_count: usize,
    pub unreachable_merge_shadowed_count: usize,
    pub unreachable_pre_tokenizer_split_count: usize,
    pub unreachable_incomplete_utf8_count: usize,
    pub total_unreachable_count: usize,
    pub raw_bpe_reaches_self_count: usize,
    pub id_lt_123828_total: usize,
    pub id_lt_123828_reachable: usize,
    pub id_ge_123828_total: usize,
    pub id_ge_123828_reachable: usize,
    pub sample_reachable: Vec<ThaiReachabilityExample>,
    pub sample_unreachable_pre_tokenizer_split: Vec<ThaiReachabilityExample>,
    pub sample_unreachable_merge_shadowed: Vec<ThaiReachabilityExample>,
    pub sample_unreachable_no_merge_rule: Vec<ThaiReachabilityExample>,
    pub sample_unreachable_incomplete_utf8: Vec<ThaiReachabilityExample>,
    pub canonical_word_traces: Vec<ThaiTextTrace>,
}

/// Standalone tokenizer-only audit output (`thai-xray --tokenizer-only`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ThaiTokenizerOnlyReport {
    pub reachability: ThaiReachabilitySummary,
    pub custom_traces: Vec<ThaiTextTrace>,
}
