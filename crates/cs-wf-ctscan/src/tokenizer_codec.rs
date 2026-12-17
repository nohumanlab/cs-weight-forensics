//! Codec, canonical JSON hashing, and normalizer/pre-tokenizer step pipelines for
//! HuggingFace `tokenizer.json` (`CS-WeightForensics Spec` Waves `p5b` & `p6`).

use std::collections::{BTreeMap, HashMap};

use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::pretok_regex::{
    split_deepseek_v3_punct_words, split_gpt2_bytelevel, split_gpt4_cl100k,
    split_isolated_pattern, split_o200k, RegexSplitKind,
};
use crate::unicode_tables::is_unicode_number;

const fn build_gpt2_byte_to_char() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut extra = 256_u32;
    let mut b = 0_usize;
    while b < 256 {
        let direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        let cp = if direct {
            b as u32
        } else {
            let v = extra;
            extra += 1;
            v
        };
        if let Some(ch) = char::from_u32(cp) {
            table[b] = ch;
        }
        b += 1;
    }
    table
}

const fn build_gpt2_char_to_byte() -> [Option<u8>; 324] {
    let mut rev = [None; 324];
    let fwd = build_gpt2_byte_to_char();
    let mut b = 0_usize;
    while b < 256 {
        let cp = fwd[b] as usize;
        if cp < 324 {
            rev[cp] = Some(b as u8);
        }
        b += 1;
    }
    rev
}

const GPT2_BYTE_TO_CHAR: [char; 256] = build_gpt2_byte_to_char();
const GPT2_CHAR_TO_BYTE: [Option<u8>; 324] = build_gpt2_char_to_byte();

/// Returns `true` if `s` contains any Thai script codepoint (`U+0E00..=U+0E7F`).
#[must_use]
pub(crate) fn contains_thai_unicode(s: &str) -> bool {
    s.chars().any(|c| ('\u{0E00}'..='\u{0E7F}').contains(&c))
}

/// Maps a single raw byte (`0..=255`) to its GPT-2 `ByteLevel` Unicode character.
#[must_use]
pub(crate) fn gpt2_byte_to_unicode(b: u8) -> char {
    GPT2_BYTE_TO_CHAR[usize::from(b)]
}

/// Maps a GPT-2 `ByteLevel` Unicode character back to its raw byte if valid.
#[must_use]
pub(crate) fn gpt2_unicode_to_byte(ch: char) -> Option<u8> {
    let cp = ch as usize;
    if cp < GPT2_CHAR_TO_BYTE.len() {
        GPT2_CHAR_TO_BYTE[cp]
    } else {
        None
    }
}

/// Decodes a GPT-2 `ByteLevel` token string into raw UTF-8 bytes when every character
/// belongs to the 256-entry GPT-2 byte alphabet.
#[must_use]
pub(crate) fn decode_gpt2_bytes(raw: &str) -> Option<Vec<u8>> {
    let mut bytes = Vec::with_capacity(raw.len());
    for ch in raw.chars() {
        bytes.push(gpt2_unicode_to_byte(ch)?);
    }
    Some(bytes)
}

/// Decodes a vocabulary token string for Thai detection (`ByteLevel` lossy UTF-8 fallback).
#[must_use]
pub(crate) fn decode_tokenizer_token(raw: &str) -> String {
    if contains_thai_unicode(raw) {
        return raw.to_owned();
    }
    let Some(bytes) = decode_gpt2_bytes(raw) else {
        return raw.to_owned();
    };
    let decoded = String::from_utf8_lossy(&bytes);
    if contains_thai_unicode(&decoded) {
        decoded.into_owned()
    } else {
        raw.to_owned()
    }
}

/// Decodes a vocabulary token across any Unicode script using the tokenizer's decoder kind.
#[must_use]
pub(crate) fn decode_tokenizer_token_for_scripts(
    raw: &str,
    byte_level_decoder: bool,
    metaspace_replacement: Option<char>,
) -> String {
    if byte_level_decoder
        && let Some(bytes) = decode_gpt2_bytes(raw)
    {
        return String::from_utf8_lossy(&bytes).into_owned();
    }
    if let Some(rep) = metaspace_replacement {
        return raw.replace(rep, " ");
    }
    raw.to_owned()
}

pub(crate) fn is_reserved_or_special_label(tok: &str) -> bool {
    let low = tok.to_ascii_lowercase();
    low.contains("reserved")
        || low.contains("unused")
        || low.contains("extra_id")
        || low == "<pad>"
        || low == "[pad]"
        || low == "<unk>"
        || low == "<|endoftext|>"
}

pub(crate) fn is_valid_byte_fallback_hex(raw_tok: &str) -> bool {
    let bytes = raw_tok.as_bytes();
    bytes.len() == 6
        && raw_tok.starts_with("<0x")
        && raw_tok.ends_with('>')
        && bytes[3..5].iter().all(u8::is_ascii_hexdigit)
}

pub(crate) fn is_control_or_byte_token(
    raw_tok: &str,
    is_special: bool,
    is_added: bool,
    byte_fallback: bool,
) -> bool {
    if is_special || is_reserved_or_special_label(raw_tok) {
        return true;
    }
    if byte_fallback && is_valid_byte_fallback_hex(raw_tok) {
        return true;
    }
    is_added && raw_tok.chars().any(|c| matches!(c, '<' | '>' | '[' | ']' | '|'))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SplitBehavior {
    Isolated,
    MergedWithPrevious,
    MergedWithNext,
    Removed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MetaspacePrepend {
    Always,
    First,
    Never,
}

#[derive(Debug, Default)]
pub(crate) struct NormalizerPipeline {
    pub(crate) nfc: bool,
    pub(crate) replacements: Vec<(Box<str>, Box<str>)>,
    pub(crate) prepend: Option<Box<str>>,
}

#[derive(Debug, Clone)]
pub(crate) enum PreTokenizerStep {
    RegexSplit { kind: RegexSplitKind },
    StringSplit { pat: Box<str>, behavior: SplitBehavior },
    Digits { individual_digits: bool },
    ByteLevel { add_prefix_space: bool, use_regex: bool },
    Metaspace { replacement: char, prepend: MetaspacePrepend, split: bool },
}

#[derive(Debug, Default)]
pub(crate) struct PreTokenizerPipeline {
    pub(crate) steps: Vec<PreTokenizerStep>,
    pub(crate) byte_level: bool,
    pub(crate) metaspace: Option<(char, MetaspacePrepend, bool)>,
}

impl PreTokenizerPipeline {
    /// Returns `(taxonomy_slug, pm_aware_native)` describing this tokenizer's pre-tokenization regime.
    #[must_use]
    pub(crate) fn classify_taxonomy(&self) -> (&'static str, bool) {
        let mut saw_cl100k = false;
        let mut saw_gpt2 = false;
        let mut saw_o200k = false;
        let mut saw_ds3 = false;
        let mut saw_metaspace_or_sp = false;

        for step in &self.steps {
            match step {
                PreTokenizerStep::RegexSplit { kind } => match kind {
                    RegexSplitKind::Gpt4Cl100k { .. } => saw_cl100k = true,
                    RegexSplitKind::O200k { .. } => saw_o200k = true,
                    RegexSplitKind::DeepSeekV3PunctWords => saw_ds3 = true,
                    RegexSplitKind::NumberRun { .. } | RegexSplitKind::CjkBlock => {}
                },
                PreTokenizerStep::ByteLevel { use_regex: true, .. } => saw_gpt2 = true,
                PreTokenizerStep::StringSplit { .. } | PreTokenizerStep::Metaspace { .. } => {
                    saw_metaspace_or_sp = true;
                }
                PreTokenizerStep::Digits { .. } | PreTokenizerStep::ByteLevel { use_regex: false, .. } => {}
            }
        }
        if saw_o200k {
            ("o200k_pm_aware", true)
        } else if saw_ds3 {
            ("deepseek_v3_pm_aware", true)
        } else if saw_cl100k {
            ("cl100k_blind", false)
        } else if saw_gpt2 {
            ("gpt2_bytelevel_blind", false)
        } else if saw_metaspace_or_sp {
            ("sentencepiece_metaspace", true)
        } else {
            ("other", true)
        }
    }

    #[must_use]
    pub(crate) fn has_pm_blind_regex(&self) -> bool {
        self.steps.iter().any(|s| match s {
            PreTokenizerStep::RegexSplit { kind } => kind.is_pm_blind(),
            PreTokenizerStep::ByteLevel { use_regex: true, .. } => true,
            _ => false,
        })
    }

    /// Executes all pre-tokenizer steps in sequence (`pm_fix=true` simulates `\p{L}` -> `[\p{L}\p{M}]`).
    pub(crate) fn apply(&self, normalized: &str, pm_fix: bool) -> Vec<String> {
        if normalized.is_empty() {
            return Vec::new();
        }
        let mut chunks = vec![normalized.to_owned()];
        for step in &self.steps {
            chunks = apply_single_step(step, chunks, pm_fix);
        }
        chunks
    }
}

fn apply_single_step(step: &PreTokenizerStep, inputs: Vec<String>, pm_fix: bool) -> Vec<String> {
    let mut out = Vec::with_capacity(inputs.len());
    match step {
        PreTokenizerStep::RegexSplit { kind } => {
            for s in inputs {
                if s.is_empty() {
                    continue;
                }
                let pieces = match *kind {
                    RegexSplitKind::Gpt4Cl100k { max_num_digits } => {
                        split_gpt4_cl100k(&s, max_num_digits, pm_fix)
                    }
                    RegexSplitKind::O200k { contractions, max_num_digits } => {
                        split_o200k(&s, contractions, max_num_digits)
                    }
                    RegexSplitKind::DeepSeekV3PunctWords => split_deepseek_v3_punct_words(&s),
                    RegexSplitKind::NumberRun { .. } | RegexSplitKind::CjkBlock => {
                        split_isolated_pattern(&s, *kind)
                    }
                };
                out.extend(pieces);
            }
        }
        PreTokenizerStep::StringSplit { pat, behavior } => {
            for s in inputs {
                out.extend(split_string_behavior(&s, pat.as_ref(), *behavior));
            }
        }
        PreTokenizerStep::Digits { individual_digits } => {
            for s in inputs {
                out.extend(split_digits(&s, *individual_digits));
            }
        }
        PreTokenizerStep::ByteLevel {
            add_prefix_space,
            use_regex,
        } => {
            for (idx, mut s) in inputs.into_iter().enumerate() {
                if *add_prefix_space && idx == 0 && !s.starts_with(' ') {
                    s.insert(0, ' ');
                }
                if *use_regex {
                    out.extend(split_gpt2_bytelevel(&s, pm_fix));
                } else {
                    out.push(s);
                }
            }
        }
        PreTokenizerStep::Metaspace {
            replacement,
            prepend,
            split,
        } => {
            let mut rep_buf = [0_u8; 4];
            let rep_s = replacement.encode_utf8(&mut rep_buf);
            for (idx, c) in inputs.into_iter().enumerate() {
                let mut replaced = c.replace(' ', rep_s);
                let should_prepend = match prepend {
                    MetaspacePrepend::Always => !replaced.starts_with(*replacement),
                    MetaspacePrepend::First => idx == 0 && !replaced.starts_with(*replacement),
                    MetaspacePrepend::Never => false,
                };
                if should_prepend {
                    replaced.insert(0, *replacement);
                }
                if *split {
                    split_metaspace_merged_next(&replaced, *replacement, &mut out);
                } else {
                    out.push(replaced);
                }
            }
        }
    }
    out
}

fn split_digits(input: &str, individual_digits: bool) -> Vec<String> {
    if input.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut start = 0_usize;
    let mut i = 0_usize;
    while i < input.len() {
        let Some(ch) = input[i..].chars().next() else {
            break;
        };
        if is_unicode_number(ch) {
            if i > start {
                out.push(input[start..i].to_owned());
            }
            let mut end = i + ch.len_utf8();
            if !individual_digits {
                while end < input.len() {
                    let Some(nx) = input[end..].chars().next() else {
                        break;
                    };
                    if !is_unicode_number(nx) {
                        break;
                    }
                    end += nx.len_utf8();
                }
            }
            out.push(input[i..end].to_owned());
            start = end;
            i = end;
        } else {
            i += ch.len_utf8();
        }
    }
    if start < input.len() {
        out.push(input[start..].to_owned());
    }
    out
}

pub(crate) fn hex_lower(bytes: &[u8]) -> Box<str> {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(char::from(HEX[usize::from(b >> 4)]));
        out.push(char::from(HEX[usize::from(b & 0x0f)]));
    }
    out.into_boxed_str()
}

pub(crate) fn sha256_canonical_json(val: &Value) -> Box<str> {
    let mut hasher = Sha256::new();
    hash_canonical_value(&mut hasher, val);
    hex_lower(&hasher.finalize())
}

pub(crate) fn hash_canonical_value(hasher: &mut Sha256, val: &Value) {
    match val {
        Value::Null => hasher.update(b"null"),
        Value::Bool(b) => hasher.update(if *b { b"true".as_slice() } else { b"false".as_slice() }),
        Value::Number(n) => {
            hasher.update(b"n:");
            hasher.update(n.to_string().as_bytes());
        }
        Value::String(s) => {
            hasher.update(b"s:");
            hasher.update((s.len() as u64).to_le_bytes());
            hasher.update(s.as_bytes());
        }
        Value::Array(arr) => {
            hasher.update(b"[");
            hasher.update((arr.len() as u64).to_le_bytes());
            for item in arr {
                hash_canonical_value(hasher, item);
            }
            hasher.update(b"]");
        }
        Value::Object(obj) => {
            let mut keys: Vec<&str> = obj.keys().map(String::as_str).collect();
            keys.sort_unstable();
            hasher.update(b"{");
            hasher.update((keys.len() as u64).to_le_bytes());
            for k in keys {
                hasher.update((k.len() as u64).to_le_bytes());
                hasher.update(k.as_bytes());
                if let Some(v) = obj.get(k) {
                    hash_canonical_value(hasher, v);
                }
            }
            hasher.update(b"}");
        }
    }
}

fn parse_split_behavior(val: Option<&Value>) -> SplitBehavior {
    match val.and_then(Value::as_str) {
        Some("MergedWithPrevious") => SplitBehavior::MergedWithPrevious,
        Some("MergedWithNext") => SplitBehavior::MergedWithNext,
        Some("Removed") => SplitBehavior::Removed,
        _ => SplitBehavior::Isolated,
    }
}

pub(crate) fn parse_normalizer_node(node: &Value, out: &mut NormalizerPipeline) {
    let Some(kind) = node.get("type").and_then(Value::as_str) else {
        return;
    };
    match kind {
        "NFC" => out.nfc = true,
        "Sequence" => {
            if let Some(arr) = node.get("normalizers").and_then(Value::as_array) {
                for item in arr {
                    parse_normalizer_node(item, out);
                }
            }
        }
        "Replace" => {
            if let Some(pat) = node
                .get("pattern")
                .and_then(|p| p.get("String"))
                .and_then(Value::as_str)
                && let Some(content) = node.get("content").and_then(Value::as_str)
                && !pat.is_empty()
            {
                out.replacements.push((Box::from(pat), Box::from(content)));
            }
        }
        "Prepend" => {
            if let Some(p) = node.get("prepend").and_then(Value::as_str) {
                out.prepend = Some(Box::from(p));
            }
        }
        _ => {}
    }
}

fn parse_metaspace_prepend(node: &Value) -> MetaspacePrepend {
    if let Some(scheme) = node.get("prepend_scheme").and_then(Value::as_str) {
        return match scheme {
            "always" => MetaspacePrepend::Always,
            "first" => MetaspacePrepend::First,
            _ => MetaspacePrepend::Never,
        };
    }
    if node.get("add_prefix_space").and_then(Value::as_bool) == Some(true) {
        MetaspacePrepend::Always
    } else {
        MetaspacePrepend::Never
    }
}

fn classify_split_regex(pat: &str) -> RegexSplitKind {
    if pat == r"\p{N}{1,3}" {
        return RegexSplitKind::NumberRun { max_digits: 3 };
    }
    if pat.contains('一') && pat.contains('ゟ') {
        return RegexSplitKind::CjkBlock;
    }
    if pat.contains(r"[\p{L}\p{M}]+") && pat.contains(r"\p{P}\p{S}") {
        return RegexSplitKind::DeepSeekV3PunctWords;
    }
    if pat.contains(r"\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}") {
        let contractions = pat.contains("'re") || pat.contains("'ve");
        let max_num_digits = if pat.contains(r"\p{N}{1,3}") { 3 } else { 1 };
        return RegexSplitKind::O200k {
            contractions,
            max_num_digits,
        };
    }
    let max_num_digits = if pat.contains(r"\p{N}{1,3}") { 3 } else { 1 };
    RegexSplitKind::Gpt4Cl100k { max_num_digits }
}

pub(crate) fn parse_pre_tokenizer_node(node: &Value, out: &mut PreTokenizerPipeline) {
    let Some(kind) = node.get("type").and_then(Value::as_str) else {
        return;
    };
    match kind {
        "Sequence" => {
            if let Some(arr) = node.get("pretokenizers").and_then(Value::as_array) {
                for item in arr {
                    parse_pre_tokenizer_node(item, out);
                }
            }
        }
        "Split" => {
            if let Some(pat_regex) = node
                .get("pattern")
                .and_then(|p| p.get("Regex"))
                .and_then(Value::as_str)
            {
                let rk = classify_split_regex(pat_regex);
                out.steps.push(PreTokenizerStep::RegexSplit { kind: rk });
            } else if let Some(pat_str) = node
                .get("pattern")
                .and_then(|p| p.get("String"))
                .and_then(Value::as_str)
                && !pat_str.is_empty()
            {
                out.steps.push(PreTokenizerStep::StringSplit {
                    pat: Box::from(pat_str),
                    behavior: parse_split_behavior(node.get("behavior")),
                });
            }
        }
        "Digits" => {
            let individual = node
                .get("individual_digits")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            out.steps.push(PreTokenizerStep::Digits {
                individual_digits: individual,
            });
        }
        "ByteLevel" => {
            out.byte_level = true;
            let add_prefix_space = node
                .get("add_prefix_space")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let use_regex = node
                .get("use_regex")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            out.steps.push(PreTokenizerStep::ByteLevel {
                add_prefix_space,
                use_regex,
            });
        }
        "Metaspace" => {
            let rep = node
                .get("replacement")
                .and_then(Value::as_str)
                .and_then(|s| s.chars().next())
                .unwrap_or('▁');
            let prepend = parse_metaspace_prepend(node);
            let split = node.get("split").and_then(Value::as_bool).unwrap_or(true);
            out.metaspace = Some((rep, prepend, split));
            out.steps.push(PreTokenizerStep::Metaspace {
                replacement: rep,
                prepend,
                split,
            });
        }
        _ => {}
    }
}

pub(crate) fn split_metaspace_merged_next(text: &str, rep: char, out: &mut Vec<String>) {
    if text.is_empty() {
        return;
    }
    let mut start = 0_usize;
    for (idx, ch) in text.char_indices() {
        if idx > start && ch == rep {
            out.push(text[start..idx].to_owned());
            start = idx;
        }
    }
    out.push(text[start..].to_owned());
}

pub(crate) fn detect_decoder_kind(
    decoder_val: Option<&Value>,
    normalizer: &NormalizerPipeline,
    pre_tokenizer: &PreTokenizerPipeline,
    byte_fallback: bool,
    raw_tokens: &BTreeMap<usize, Box<str>>,
) -> (bool, Option<char>) {
    if let Some(dec) = decoder_val {
        let mut is_byte_level = false;
        let mut metaspace_rep: Option<char> = None;
        inspect_decoder_node(dec, &mut is_byte_level, &mut metaspace_rep);
        if is_byte_level || metaspace_rep.is_some() {
            return (is_byte_level, metaspace_rep);
        }
    }
    if let Some((rep, _, _)) = pre_tokenizer.metaspace {
        return (false, Some(rep));
    }
    for (pat, cont) in &normalizer.replacements {
        if pat.as_ref() == " " && cont.chars().count() == 1 {
            return (false, cont.chars().next());
        }
    }
    if pre_tokenizer.byte_level {
        return (true, None);
    }
    if !byte_fallback {
        let has_gpt2_markers = raw_tokens.values().any(|tok| {
            tok.chars()
                .any(|c| ('\u{0100}'..='\u{0143}').contains(&c))
        });
        if has_gpt2_markers {
            return (true, None);
        }
    }
    (false, None)
}

fn inspect_decoder_node(node: &Value, byte_level: &mut bool, metaspace_rep: &mut Option<char>) {
    let Some(kind) = node.get("type").and_then(Value::as_str) else {
        return;
    };
    match kind {
        "Sequence" => {
            if let Some(arr) = node.get("decoders").and_then(Value::as_array) {
                for item in arr {
                    inspect_decoder_node(item, byte_level, metaspace_rep);
                }
            }
        }
        "ByteLevel" => *byte_level = true,
        "Metaspace" => {
            let rep = node
                .get("replacement")
                .and_then(Value::as_str)
                .and_then(|s| s.chars().next())
                .unwrap_or('▁');
            *metaspace_rep = Some(rep);
        }
        "Replace" => {
            if let Some(pat) = node
                .get("pattern")
                .and_then(|p| p.get("String"))
                .and_then(Value::as_str)
                && let Some(content) = node.get("content").and_then(Value::as_str)
                && content == " "
                && pat.chars().count() == 1
            {
                *metaspace_rep = pat.chars().next();
            }
        }
        _ => {}
    }
}

pub(crate) fn parse_merge_pair<'a>(
    item: &'a Value,
    vocab: &HashMap<Box<str>, usize>,
    saw_str: &mut bool,
    saw_arr: &mut bool,
) -> Option<(&'a str, &'a str)> {
    match item {
        Value::String(s) => {
            *saw_str = true;
            if let Some((l, r)) = s.split_once(' ')
                && !l.is_empty()
                && !r.is_empty()
                && vocab.contains_key(l)
                && vocab.contains_key(r)
            {
                return Some((l, r));
            }
            for (idx, ch) in s.char_indices() {
                if ch == ' ' {
                    let l = &s[..idx];
                    let r = &s[idx + 1..];
                    if vocab.contains_key(l) && vocab.contains_key(r) {
                        return Some((l, r));
                    }
                }
            }
            None
        }
        Value::Array(pair) if pair.len() == 2 => {
            *saw_arr = true;
            let l = pair[0].as_str()?;
            let r = pair[1].as_str()?;
            Some((l, r))
        }
        _ => None,
    }
}

pub(crate) fn split_string_behavior(input: &str, pat: &str, behavior: SplitBehavior) -> Vec<String> {
    if input.is_empty() || pat.is_empty() {
        return if input.is_empty() {
            Vec::new()
        } else {
            vec![input.to_owned()]
        };
    }
    let mut chunks = Vec::new();
    let mut start = 0_usize;
    let mut search_from = 0_usize;
    while let Some(rel) = input[search_from..].find(pat) {
        let match_start = search_from + rel;
        let match_end = match_start + pat.len();
        match behavior {
            SplitBehavior::Isolated => {
                if match_start > start {
                    chunks.push(input[start..match_start].to_owned());
                }
                chunks.push(pat.to_owned());
                start = match_end;
            }
            SplitBehavior::MergedWithPrevious => {
                chunks.push(input[start..match_end].to_owned());
                start = match_end;
            }
            SplitBehavior::MergedWithNext => {
                if match_start > start {
                    chunks.push(input[start..match_start].to_owned());
                }
                start = match_start;
            }
            SplitBehavior::Removed => {
                if match_start > start {
                    chunks.push(input[start..match_start].to_owned());
                }
                start = match_end;
            }
        }
        search_from = match_end;
    }
    if start < input.len() {
        chunks.push(input[start..].to_owned());
    }
    chunks
}
