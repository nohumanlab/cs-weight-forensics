//! Pure-Rust BPE merge-rank & pre-tokenizer reachability engine (`CS-WeightForensics Spec` Waves `p5b` & `p6`).
//!
//! Parses HuggingFace `tokenizer.json` (`model.type`, `model.vocab`, legacy `"a b"` and newer
//! `["a", "b"]` `model.merges`, `ignore_merges`, `added_tokens`, `normalizer`, `pre_tokenizer`,
//! and `decoder`), simulates exact normalization -> pre-tokenization -> greedy BPE merge ranks,
//! and classifies vocabulary tokens into disjoint reachability buckets.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use serde_json::Value;
use sha2::{Digest, Sha256};

use cs_wf_core::error::WfError;
use cs_wf_core::fs_safe::read_bounded_bytes_nofollow;
use cs_wf_core::limits::MAX_AUX_JSON_BYTES;

use crate::tokenizer_codec::{
    contains_thai_unicode, decode_gpt2_bytes, decode_tokenizer_token,
    decode_tokenizer_token_for_scripts, detect_decoder_kind, gpt2_byte_to_unicode,
    hash_canonical_value, hex_lower, is_control_or_byte_token, is_reserved_or_special_label,
    is_valid_byte_fallback_hex, parse_merge_pair, parse_normalizer_node,
    parse_pre_tokenizer_node, sha256_canonical_json, NormalizerPipeline, PreTokenizerPipeline,
};
use crate::tokenizer_report::{
    EmittedTokenRef, ThaiReachabilityExample, ThaiReachabilitySummary, ThaiTextTrace,
    ThaiTokenizerOnlyReport, TokenReachabilityStatus,
};
use crate::unicode_nfc::normalize_nfc;

const QWEN_ID_BOUNDARY: usize = 123_828;
const MAX_SAMPLE_EXAMPLES: usize = 16;

const CANONICAL_THAI_TRACE_WORDS: &[&str] = &[
    "ที่",
    "เป็น",
    "ว่า",
    "มี",
    "ไม่",
    "ได้",
    "การ",
    "ประเทศไทย",
    " ที่",
    " เป็น",
    " ว่า",
    " มี",
    " ไม่",
    " ได้",
    " การ",
    " ประเทศไทย",
];

pub(crate) struct TokenReachEval {
    pub(crate) status: TokenReachabilityStatus,
    pub(crate) chunks: Vec<String>,
    pub(crate) emitted_ids: Vec<usize>,
    pub(crate) raw_reaches_self: bool,
    pub(crate) shadow_winning_rank: Option<usize>,
    pub(crate) shadow_winning_merge: Option<Box<str>>,
}

pub(crate) struct ParsedTokenizer {
    pub(crate) thai_tokens: BTreeMap<usize, Box<str>>,
    pub(crate) special_ids: HashSet<usize>,
    pub(crate) added_token_ids: HashSet<usize>,
    pub(crate) reserved_ids: Vec<usize>,
    pub(crate) mapped_ids: HashSet<usize>,
    pub(crate) raw_id_to_token: BTreeMap<usize, Box<str>>,
    vocab: HashMap<Box<str>, usize>,
    merge_rules: HashMap<(usize, usize), (usize, usize)>,
    pub(crate) merge_pairs_ordered: Vec<(usize, usize, usize)>,
    pub(crate) byte_fallback: bool,
    pub(crate) ignore_merges: bool,
    pub(crate) byte_level_decoder: bool,
    pub(crate) metaspace_replacement: Option<char>,
    pub(crate) normalizer: NormalizerPipeline,
    pub(crate) pre_tokenizer: PreTokenizerPipeline,
    pub(crate) model_type: Box<str>,
    pub(crate) merge_format: &'static str,
    pub(crate) tokenizer_sha256: Box<str>,
    pub(crate) model_vocab_sha256: Box<str>,
    pub(crate) model_merges_sha256: Box<str>,
    pub(crate) pipeline_sha256: Box<str>,
}

impl ParsedTokenizer {
    /// Parses a HuggingFace `tokenizer.json` cleanly through `read_bounded_bytes_nofollow`.
    pub(crate) fn from_file(path: &Path) -> Result<Self, WfError> {
        let raw = read_bounded_bytes_nofollow(path, MAX_AUX_JSON_BYTES)?;
        let tokenizer_sha256 = hex_lower(&Sha256::digest(&raw));
        let val: Value = serde_json::from_slice(&raw).map_err(|err| {
            WfError::InvalidArgs(format!("malformed tokenizer.json: {err}").into_boxed_str())
        })?;

        let model = val.get("model");
        let model_type: Box<str> = model
            .and_then(|m| m.get("type"))
            .and_then(Value::as_str)
            .unwrap_or("BPE")
            .into();
        let byte_fallback = model
            .and_then(|m| m.get("byte_fallback"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let ignore_merges = model
            .and_then(|m| m.get("ignore_merges"))
            .and_then(Value::as_bool)
            .unwrap_or(false);

        let mut raw_id_to_token: BTreeMap<usize, Box<str>> = BTreeMap::new();
        let mut vocab: HashMap<Box<str>, usize> = HashMap::new();
        let mut special_ids: HashSet<usize> = HashSet::new();
        let mut added_token_ids: HashSet<usize> = HashSet::new();
        let mut reserved_ids: Vec<usize> = Vec::new();

        if let Some(vocab_obj) = model.and_then(|m| m.get("vocab")).and_then(Value::as_object) {
            vocab.reserve(vocab_obj.len());
            for (tok, id_val) in vocab_obj {
                if let Some(id_u64) = id_val.as_u64()
                    && let Ok(id) = usize::try_from(id_u64)
                {
                    let boxed: Box<str> = Box::from(tok.as_str());
                    raw_id_to_token.insert(id, boxed.clone());
                    vocab.insert(boxed, id);
                }
            }
        } else if let Some(vocab_arr) = model.and_then(|m| m.get("vocab")).and_then(Value::as_array)
        {
            vocab.reserve(vocab_arr.len());
            for (idx, item) in vocab_arr.iter().enumerate() {
                if let Some(tok) = item
                    .as_array()
                    .and_then(|pair| pair.first())
                    .and_then(Value::as_str)
                {
                    let boxed: Box<str> = Box::from(tok);
                    raw_id_to_token.insert(idx, boxed.clone());
                    vocab.insert(boxed, idx);
                }
            }
        }

        if let Some(added) = val.get("added_tokens").and_then(Value::as_array) {
            for item in added {
                let Some(id_u64) = item.get("id").and_then(Value::as_u64) else {
                    continue;
                };
                let Ok(id) = usize::try_from(id_u64) else {
                    continue;
                };
                added_token_ids.insert(id);
                if let Some(content) = item.get("content").and_then(Value::as_str) {
                    let boxed: Box<str> = Box::from(content);
                    raw_id_to_token.insert(id, boxed.clone());
                    vocab.entry(boxed).or_insert(id);
                }
                if item.get("special").and_then(Value::as_bool) == Some(true) {
                    special_ids.insert(id);
                }
            }
        }

        if raw_id_to_token.is_empty() {
            return Err(WfError::InvalidArgs(
                "tokenizer.json contains no parseable model.vocab or added_tokens".into(),
            ));
        }

        let mut mapped_ids: HashSet<usize> = HashSet::with_capacity(raw_id_to_token.len());
        let mut thai_tokens: BTreeMap<usize, Box<str>> = BTreeMap::new();
        for (&id, raw_tok) in &raw_id_to_token {
            mapped_ids.insert(id);
            if is_reserved_or_special_label(raw_tok) {
                special_ids.insert(id);
                reserved_ids.push(id);
            }
            let decoded = decode_tokenizer_token(raw_tok);
            if contains_thai_unicode(&decoded) {
                thai_tokens.insert(id, decoded.into_boxed_str());
            }
        }
        reserved_ids.sort_unstable();
        reserved_ids.dedup();

        let mut normalizer = NormalizerPipeline::default();
        if let Some(norm_val) = val.get("normalizer") {
            parse_normalizer_node(norm_val, &mut normalizer);
        }
        let mut pre_tokenizer = PreTokenizerPipeline::default();
        if let Some(pre_val) = val.get("pre_tokenizer") {
            parse_pre_tokenizer_node(pre_val, &mut pre_tokenizer);
        }
        let (byte_level_decoder, metaspace_replacement) = detect_decoder_kind(
            val.get("decoder"),
            &normalizer,
            &pre_tokenizer,
            byte_fallback,
            &raw_id_to_token,
        );

        let mut merge_rules: HashMap<(usize, usize), (usize, usize)> = HashMap::new();
        let mut merge_pairs_ordered: Vec<(usize, usize, usize)> = Vec::new();
        let mut saw_str = false;
        let mut saw_arr = false;
        let mut merges_hasher = Sha256::new();

        if let Some(merges_arr) = model.and_then(|m| m.get("merges")).and_then(Value::as_array) {
            merge_rules.reserve(merges_arr.len());
            merge_pairs_ordered.reserve(merges_arr.len());
            merges_hasher.update((merges_arr.len() as u64).to_le_bytes());

            let mut merged_buf = String::with_capacity(64);
            for (rank, item) in merges_arr.iter().enumerate() {
                let Some((left_s, right_s)) =
                    parse_merge_pair(item, &vocab, &mut saw_str, &mut saw_arr)
                else {
                    continue;
                };
                merges_hasher.update((left_s.len() as u64).to_le_bytes());
                merges_hasher.update(left_s.as_bytes());
                merges_hasher.update((right_s.len() as u64).to_le_bytes());
                merges_hasher.update(right_s.as_bytes());

                merged_buf.clear();
                merged_buf.push_str(left_s);
                merged_buf.push_str(right_s);
                if let (Some(&l_id), Some(&r_id), Some(&m_id)) = (
                    vocab.get(left_s),
                    vocab.get(right_s),
                    vocab.get(merged_buf.as_str()),
                ) {
                    merge_rules.entry((l_id, r_id)).or_insert((rank, m_id));
                    merge_pairs_ordered.push((l_id, r_id, m_id));
                }
            }
        }
        let merge_format = match (saw_str, saw_arr) {
            (true, false) => "legacy_string",
            (false, true) => "pair_array",
            (true, true) => "mixed",
            (false, false) => "none",
        };
        let model_vocab_sha256 = model
            .and_then(|m| m.get("vocab"))
            .map_or_else(|| hex_lower(&Sha256::digest(b"none")), sha256_canonical_json);
        let model_merges_sha256 = hex_lower(&merges_hasher.finalize());

        let mut pipe_hasher = Sha256::new();
        for key in ["normalizer", "pre_tokenizer", "decoder"] {
            pipe_hasher.update(key.as_bytes());
            if let Some(sub) = val.get(key) {
                hash_canonical_value(&mut pipe_hasher, sub);
            } else {
                pipe_hasher.update(b"null");
            }
        }
        let pipeline_sha256 = hex_lower(&pipe_hasher.finalize());

        Ok(Self {
            thai_tokens,
            special_ids,
            added_token_ids,
            reserved_ids,
            mapped_ids,
            raw_id_to_token,
            vocab,
            merge_rules,
            merge_pairs_ordered,
            byte_fallback,
            ignore_merges,
            byte_level_decoder,
            metaspace_replacement,
            normalizer,
            pre_tokenizer,
            model_type,
            merge_format,
            tokenizer_sha256,
            model_vocab_sha256,
            model_merges_sha256,
            pipeline_sha256,
        })
    }

    pub(crate) fn is_non_script_control_token(&self, id: usize) -> bool {
        let raw_tok = self.raw_id_to_token.get(&id).map_or("", Box::as_ref);
        is_control_or_byte_token(
            raw_tok,
            self.special_ids.contains(&id),
            self.added_token_ids.contains(&id),
            self.byte_fallback,
        )
    }

    pub(crate) fn decode_token_utf8(&self, raw_tok: &str) -> String {
        decode_tokenizer_token_for_scripts(
            raw_tok,
            self.byte_level_decoder,
            self.metaspace_replacement,
        )
    }

    pub(crate) fn normalize_text(&self, input: &str) -> String {
        let mut s = if self.normalizer.nfc {
            normalize_nfc(input)
        } else {
            input.to_owned()
        };
        for (pat, rep) in &self.normalizer.replacements {
            s = s.replace(pat.as_ref(), rep.as_ref());
        }
        if let Some(ref prefix) = self.normalizer.prepend
            && !s.is_empty()
            && !s.starts_with(prefix.as_ref())
        {
            let mut prefixed = String::with_capacity(prefix.len() + s.len());
            prefixed.push_str(prefix.as_ref());
            prefixed.push_str(&s);
            s = prefixed;
        }
        s
    }

    pub(crate) fn pre_tokenize(&self, normalized: &str, pm_fix: bool) -> Vec<String> {
        self.pre_tokenizer.apply(normalized, pm_fix)
    }

    fn lookup_chunk_direct_vocab(&self, chunk: &str) -> Option<usize> {
        if self.byte_level_decoder {
            let mut encoded = String::with_capacity(chunk.len() * 2);
            for &b in chunk.as_bytes() {
                encoded.push(gpt2_byte_to_unicode(b));
            }
            return self.vocab.get(encoded.as_str()).copied();
        }
        self.vocab.get(chunk).copied()
    }

    fn chunk_to_initial_ids(&self, chunk: &str) -> Option<Vec<usize>> {
        let mut ids = Vec::with_capacity(chunk.len());
        let mut utf8_buf = [0_u8; 4];
        if self.byte_level_decoder {
            for &b in chunk.as_bytes() {
                let ch = gpt2_byte_to_unicode(b);
                let sym = ch.encode_utf8(&mut utf8_buf);
                let &id = self.vocab.get(sym)?;
                ids.push(id);
            }
            return Some(ids);
        }
        for ch in chunk.chars() {
            let sym = ch.encode_utf8(&mut utf8_buf);
            if let Some(&id) = self.vocab.get(sym) {
                ids.push(id);
            } else if self.byte_fallback {
                for &b in sym.as_bytes() {
                    let key = format!("<0x{b:02X}>");
                    let &id = self.vocab.get(key.as_str())?;
                    ids.push(id);
                }
            } else {
                return None;
            }
        }
        Some(ids)
    }

    fn raw_bytes_to_initial_ids(&self, raw_bytes: &[u8]) -> Option<Vec<usize>> {
        let mut ids = Vec::with_capacity(raw_bytes.len());
        let mut utf8_buf = [0_u8; 4];
        for &b in raw_bytes {
            let ch = gpt2_byte_to_unicode(b);
            let sym = ch.encode_utf8(&mut utf8_buf);
            let &id = self.vocab.get(sym)?;
            ids.push(id);
        }
        Some(ids)
    }

    /// Runs exact greedy lowest-rank BPE merge simulation on an initial symbol ID sequence,
    /// returning `(final_ids, first_winning_merge)`.
    fn run_greedy_bpe(&self, mut ids: Vec<usize>) -> (Vec<usize>, Option<(usize, usize, usize)>) {
        let mut first_merge: Option<(usize, usize, usize)> = None;
        let mut next_ids = Vec::with_capacity(ids.len());

        while ids.len() > 1 {
            let mut best: Option<(usize, usize, usize, usize)> = None;
            for pair in ids.windows(2) {
                if let Some(&(rank, merged)) = self.merge_rules.get(&(pair[0], pair[1]))
                    && best.is_none_or(|(b_rank, _, _, _)| rank < b_rank)
                {
                    best = Some((rank, pair[0], pair[1], merged));
                }
            }
            let Some((best_rank, b_left, b_right, b_merged)) = best else {
                break;
            };
            if first_merge.is_none() {
                first_merge = Some((best_rank, b_left, b_right));
            }
            next_ids.clear();
            let mut idx = 0_usize;
            while idx < ids.len() {
                if idx + 1 < ids.len() && ids[idx] == b_left && ids[idx + 1] == b_right {
                    next_ids.push(b_merged);
                    idx += 2;
                } else {
                    next_ids.push(ids[idx]);
                    idx += 1;
                }
            }
            std::mem::swap(&mut ids, &mut next_ids);
        }
        (ids, first_merge)
    }

    pub(crate) fn encode_chunk_ids(&self, chunk: &str) -> (Vec<usize>, Option<(usize, usize, usize)>) {
        if self.ignore_merges
            && let Some(direct_id) = self.lookup_chunk_direct_vocab(chunk)
        {
            return (vec![direct_id], None);
        }
        if let Some(init) = self.chunk_to_initial_ids(chunk) {
            self.run_greedy_bpe(init)
        } else {
            (Vec::new(), None)
        }
    }

    pub(crate) fn format_emitted(&self, ids: &[usize]) -> Vec<EmittedTokenRef> {
        ids.iter()
            .map(|&id| {
                let raw = self.raw_id_to_token.get(&id).map_or("", Box::as_ref);
                let dec = self.decode_token_utf8(raw);
                EmittedTokenRef {
                    token_id: id,
                    token: dec.into_boxed_str(),
                }
            })
            .collect()
    }

    fn is_atomic_symbol_token(&self, raw_tok: &str) -> bool {
        if raw_tok.chars().count() == 1 {
            return true;
        }
        self.byte_fallback && is_valid_byte_fallback_hex(raw_tok)
    }

    pub(crate) fn build_derivation_parents(&self) -> HashMap<usize, Vec<(usize, usize)>> {
        let mut parents: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
        for &(l, r, m) in &self.merge_pairs_ordered {
            parents.entry(m).or_default().push((l, r));
        }
        parents
    }

    fn has_merge_derivation(
        &self,
        target_id: usize,
        parents: &HashMap<usize, Vec<(usize, usize)>>,
        memo: &mut HashMap<usize, bool>,
        visiting: &mut HashSet<usize>,
    ) -> bool {
        if let Some(&cached) = memo.get(&target_id) {
            return cached;
        }
        if !visiting.insert(target_id) {
            return false;
        }
        let derivable = if let Some(raw_tok) = self.raw_id_to_token.get(&target_id)
            && self.is_atomic_symbol_token(raw_tok)
        {
            true
        } else if let Some(cands) = parents.get(&target_id) {
            cands.iter().any(|&(l, r)| {
                self.has_merge_derivation(l, parents, memo, visiting)
                    && self.has_merge_derivation(r, parents, memo, visiting)
            })
        } else {
            false
        };
        visiting.remove(&target_id);
        memo.insert(target_id, derivable);
        derivable
    }

    fn decode_surface_for_token(&self, raw_tok: &str) -> Result<String, ()> {
        if self.byte_level_decoder {
            let bytes = decode_gpt2_bytes(raw_tok).ok_or(())?;
            let s = std::str::from_utf8(&bytes).map_err(|_| ())?;
            return Ok(s.to_owned());
        }
        if let Some(rep) = self.metaspace_replacement {
            return Ok(raw_tok.replace(rep, " "));
        }
        Ok(raw_tok.to_owned())
    }

    /// Traces a UTF-8 input string through normalization, pre-tokenization, and greedy BPE.
    pub(crate) fn trace_text(&self, input: &str) -> ThaiTextTrace {
        self.trace_text_with_mode(input, false)
    }

    pub(crate) fn trace_text_with_mode(&self, input: &str, pm_fix: bool) -> ThaiTextTrace {
        let normalized = self.normalize_text(input);
        let chunks = self.pre_tokenize(&normalized, pm_fix);
        let mut emitted_ids = Vec::new();
        for chunk in &chunks {
            let (merged, _) = self.encode_chunk_ids(chunk);
            emitted_ids.extend(merged);
        }
        let exact_vocab_token_id = self.lookup_vocab_id_for_surface(input);
        ThaiTextTrace {
            input: Box::from(input),
            normalized: normalized.into_boxed_str(),
            pre_tokenizer_chunks: chunks.into_iter().map(String::into_boxed_str).collect(),
            emitted_tokens: self.format_emitted(&emitted_ids),
            exact_vocab_token_id,
        }
    }

    fn lookup_vocab_id_for_surface(&self, surface: &str) -> Option<usize> {
        if self.byte_level_decoder {
            let mut encoded = String::with_capacity(surface.len() * 2);
            for &b in surface.as_bytes() {
                encoded.push(gpt2_byte_to_unicode(b));
            }
            return self.vocab.get(encoded.as_str()).copied();
        }
        let norm = self.normalize_text(surface);
        self.vocab.get(norm.as_str()).copied()
    }

    pub(crate) fn evaluate_token_reachability(
        &self,
        id: usize,
        pm_fix: bool,
        parents_cache: &mut Option<HashMap<usize, Vec<(usize, usize)>>>,
        deriv_memo: &mut HashMap<usize, bool>,
    ) -> TokenReachEval {
        let raw_tok = self.raw_id_to_token.get(&id).map_or("", Box::as_ref);

        let (raw_bpe_ids, raw_first_merge) = if self.byte_level_decoder {
            if let Some(raw_bytes) = decode_gpt2_bytes(raw_tok)
                && let Some(init) = self.raw_bytes_to_initial_ids(&raw_bytes)
            {
                self.run_greedy_bpe(init)
            } else {
                (Vec::new(), None)
            }
        } else if let Some(init) = self.chunk_to_initial_ids(raw_tok) {
            self.run_greedy_bpe(init)
        } else {
            (Vec::new(), None)
        };
        let raw_reaches_self = raw_bpe_ids.len() == 1 && raw_bpe_ids[0] == id;

        let Ok(surface) = self.decode_surface_for_token(raw_tok) else {
            return TokenReachEval {
                status: TokenReachabilityStatus::UnreachableIncompleteUtf8,
                chunks: Vec::new(),
                emitted_ids: raw_bpe_ids,
                raw_reaches_self,
                shadow_winning_rank: None,
                shadow_winning_merge: None,
            };
        };

        let normalized = self.normalize_text(&surface);
        let chunks = self.pre_tokenize(&normalized, pm_fix);
        let mut emitted_ids = Vec::new();
        let mut first_win_merge: Option<(usize, usize, usize)> = None;
        for chunk in &chunks {
            let (merged, win) = self.encode_chunk_ids(chunk);
            if first_win_merge.is_none() {
                first_win_merge = win;
            }
            emitted_ids.extend(merged);
        }

        let metaspace_midword_reachable = self.pre_tokenizer.metaspace.is_some()
            && chunks.len() <= 1
            && emitted_ids != [id]
            && raw_reaches_self
            && !raw_tok.starts_with(self.metaspace_replacement.unwrap_or('▁'));

        let status = if emitted_ids == [id] || metaspace_midword_reachable {
            TokenReachabilityStatus::DirectlyReachable
        } else if chunks.len() > 1 {
            TokenReachabilityStatus::UnreachablePreTokenizerSplit
        } else if self.special_ids.contains(&id) {
            TokenReachabilityStatus::UnreachableNoMergeRule
        } else {
            let parents = parents_cache.get_or_insert_with(|| self.build_derivation_parents());
            let mut visiting = HashSet::new();
            if self.has_merge_derivation(id, parents, deriv_memo, &mut visiting) {
                TokenReachabilityStatus::UnreachableMergeShadowed
            } else {
                TokenReachabilityStatus::UnreachableNoMergeRule
            }
        };

        let (shadow_winning_rank, shadow_winning_merge) =
            if status == TokenReachabilityStatus::UnreachableMergeShadowed {
                match first_win_merge.or(raw_first_merge) {
                    Some((rank, l, r)) => {
                        let l_s = self
                            .raw_id_to_token
                            .get(&l)
                            .map(|t| self.decode_token_utf8(t))
                            .unwrap_or_default();
                        let r_s = self
                            .raw_id_to_token
                            .get(&r)
                            .map(|t| self.decode_token_utf8(t))
                            .unwrap_or_default();
                        (Some(rank), Some(format!("{l_s} + {r_s}").into_boxed_str()))
                    }
                    None => (None, None),
                }
            } else {
                (None, None)
            };

        TokenReachEval {
            status,
            chunks,
            emitted_ids,
            raw_reaches_self,
            shadow_winning_rank,
            shadow_winning_merge,
        }
    }

    /// Evaluates reachability for every Thai `U+0E00..=U+0E7F` token in the vocabulary.
    pub(crate) fn analyze_thai_reachability(
        &self,
        extra_traces: &[String],
    ) -> (ThaiReachabilitySummary, BTreeMap<usize, TokenReachabilityStatus>, Vec<ThaiTextTrace>) {
        let mut status_by_id: BTreeMap<usize, TokenReachabilityStatus> = BTreeMap::new();
        let mut parents_cache: Option<HashMap<usize, Vec<(usize, usize)>>> = None;
        let mut deriv_memo: HashMap<usize, bool> = HashMap::new();

        let mut directly_reachable_count = 0_usize;
        let mut unreachable_no_merge_rule_count = 0_usize;
        let mut unreachable_merge_shadowed_count = 0_usize;
        let mut unreachable_pre_tokenizer_split_count = 0_usize;
        let mut unreachable_incomplete_utf8_count = 0_usize;
        let mut raw_bpe_reaches_self_count = 0_usize;

        let mut id_lt_123828_total = 0_usize;
        let mut id_lt_123828_reachable = 0_usize;
        let mut id_ge_123828_total = 0_usize;
        let mut id_ge_123828_reachable = 0_usize;

        let mut sample_reachable = Vec::new();
        let mut sample_split = Vec::new();
        let mut sample_shadowed = Vec::new();
        let mut sample_no_merge = Vec::new();
        let mut sample_utf8 = Vec::new();

        for (&id, decoded_tok) in &self.thai_tokens {
            if id < QWEN_ID_BOUNDARY {
                id_lt_123828_total += 1;
            } else {
                id_ge_123828_total += 1;
            }
            let eval = self.evaluate_token_reachability(
                id,
                false,
                &mut parents_cache,
                &mut deriv_memo,
            );
            if eval.raw_reaches_self {
                raw_bpe_reaches_self_count += 1;
            }
            status_by_id.insert(id, eval.status);

            match eval.status {
                TokenReachabilityStatus::DirectlyReachable => {
                    directly_reachable_count += 1;
                    if id < QWEN_ID_BOUNDARY {
                        id_lt_123828_reachable += 1;
                    } else {
                        id_ge_123828_reachable += 1;
                    }
                }
                TokenReachabilityStatus::UnreachablePreTokenizerSplit => {
                    unreachable_pre_tokenizer_split_count += 1;
                }
                TokenReachabilityStatus::UnreachableMergeShadowed => {
                    unreachable_merge_shadowed_count += 1;
                }
                TokenReachabilityStatus::UnreachableNoMergeRule => {
                    unreachable_no_merge_rule_count += 1;
                }
                TokenReachabilityStatus::UnreachableIncompleteUtf8 => {
                    unreachable_incomplete_utf8_count += 1;
                }
            }

            let target_bucket = match eval.status {
                TokenReachabilityStatus::DirectlyReachable => &mut sample_reachable,
                TokenReachabilityStatus::UnreachablePreTokenizerSplit => &mut sample_split,
                TokenReachabilityStatus::UnreachableMergeShadowed => &mut sample_shadowed,
                TokenReachabilityStatus::UnreachableNoMergeRule => &mut sample_no_merge,
                TokenReachabilityStatus::UnreachableIncompleteUtf8 => &mut sample_utf8,
            };
            if target_bucket.len() < MAX_SAMPLE_EXAMPLES {
                target_bucket.push(ThaiReachabilityExample {
                    token_id: id,
                    token: decoded_tok.clone(),
                    status: eval.status,
                    pre_tokenizer_chunks: eval.chunks.into_iter().map(String::into_boxed_str).collect(),
                    emitted_tokens: self.format_emitted(&eval.emitted_ids),
                    raw_bpe_without_pretokenizer_reaches_self: eval.raw_reaches_self,
                    shadow_winning_rank: eval.shadow_winning_rank,
                    shadow_winning_merge: eval.shadow_winning_merge,
                });
            }
        }

        let total_unreachable_count = unreachable_no_merge_rule_count
            + unreachable_merge_shadowed_count
            + unreachable_pre_tokenizer_split_count
            + unreachable_incomplete_utf8_count;

        let canonical_word_traces: Vec<ThaiTextTrace> = CANONICAL_THAI_TRACE_WORDS
            .iter()
            .map(|w| self.trace_text(w))
            .collect();
        let custom_traces: Vec<ThaiTextTrace> =
            extra_traces.iter().map(|t| self.trace_text(t)).collect();

        let summary = ThaiReachabilitySummary {
            tokenizer_sha256: self.tokenizer_sha256.clone(),
            model_vocab_sha256: self.model_vocab_sha256.clone(),
            model_merges_sha256: self.model_merges_sha256.clone(),
            pipeline_sha256: self.pipeline_sha256.clone(),
            model_type: self.model_type.clone(),
            merge_format: self.merge_format,
            vocab_size: self.raw_id_to_token.len(),
            merge_count: self.merge_pairs_ordered.len(),
            byte_level_decoder: self.byte_level_decoder,
            metaspace_replacement: self.metaspace_replacement,
            thai_token_count: self.thai_tokens.len(),
            directly_reachable_count,
            unreachable_no_merge_rule_count,
            unreachable_merge_shadowed_count,
            unreachable_pre_tokenizer_split_count,
            unreachable_incomplete_utf8_count,
            total_unreachable_count,
            raw_bpe_reaches_self_count,
            id_lt_123828_total,
            id_lt_123828_reachable,
            id_ge_123828_total,
            id_ge_123828_reachable,
            sample_reachable,
            sample_unreachable_pre_tokenizer_split: sample_split,
            sample_unreachable_merge_shadowed: sample_shadowed,
            sample_unreachable_no_merge_rule: sample_no_merge,
            sample_unreachable_incomplete_utf8: sample_utf8,
            canonical_word_traces,
        };

        (summary, status_by_id, custom_traces)
    }
}

/// Runs standalone Thai reachability & word-trace analysis on a `tokenizer.json` without weights.
pub fn run_thai_reachability(
    tokenizer_path: &Path,
    extra_traces: &[String],
) -> Result<ThaiTokenizerOnlyReport, WfError> {
    let parsed = ParsedTokenizer::from_file(tokenizer_path)?;
    let (reachability, _, custom_traces) = parsed.analyze_thai_reachability(extra_traces);
    Ok(ThaiTokenizerOnlyReport {
        reachability,
        custom_traces,
    })
}
