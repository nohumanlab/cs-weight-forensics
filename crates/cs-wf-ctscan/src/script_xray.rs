//! Cross-script Unicode `\p{M}` reachability audit, counterfactual patch simulation
//! (`--simulate-pm-fix`), and deterministic fertility measurement (`CS-WeightForensics Spec` Wave `p6`).

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use serde::Serialize;

use cs_wf_core::error::WfError;

use crate::script_registry::{
    contains_unicode_mark, ScriptCategory, ScriptId, SCRIPT_BENCHMARK_CORPUS,
};
use crate::tokenizer_reachability::{ParsedTokenizer, TokenReachEval};
use crate::tokenizer_report::{
    ThaiReachabilityExample, ThaiTextTrace, TokenReachabilityStatus,
};

const MAX_SCRIPT_SPLIT_SAMPLES: usize = 4;
pub const MAX_TRACE_INPUT_BYTES: usize = 64 * 1024;

pub const PM_HOTPATCH_SAFETY_WARNING: &str = "UNSAFE_TO_HOTPATCH_TRAINED_WEIGHTS: Patching \\p{M} into pre_tokenizer.Split on an already-trained checkpoint without retraining unlocks untrained dead-sink rows (cos >= 0.985). Use script-xray as a pre-training tokenizer audit gate; for shipped checkpoints, run WeightSeal Tier A1 before release.";

/// Per-script token reachability census and counterfactual `\p{M}` recovery delta.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ScriptReachabilityRow {
    pub script: ScriptId,
    pub display_name: &'static str,
    pub unicode_block: &'static str,
    pub category: ScriptCategory,
    pub token_count: usize,
    pub tokens_with_pm_count: usize,
    pub directly_reachable_count: usize,
    pub unreachable_pre_tokenizer_split_count: usize,
    pub unreachable_merge_shadowed_count: usize,
    pub unreachable_no_merge_rule_count: usize,
    pub unreachable_incomplete_utf8_count: usize,
    pub total_unreachable_count: usize,
    pub unreachable_pct: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pm_fixed_directly_reachable_count: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pm_fixed_recovered_count: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pm_fixed_unreachable_count: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pm_fixed_unreachable_pct: Option<f64>,
    pub sample_unreachable_split: Vec<ThaiReachabilityExample>,
}

/// Tokenization fertility row before and after counterfactual `\p{M}` pre-tokenizer fix.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ScriptFertilityRow {
    pub bench_id: &'static str,
    pub script: ScriptId,
    pub variant: &'static str,
    pub input: &'static str,
    pub char_count: usize,
    pub word_count: usize,
    pub baseline_tokens: usize,
    pub baseline_chunks: usize,
    pub baseline_tokens_per_char: f64,
    pub baseline_tokens_per_word: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pm_fixed_tokens: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pm_fixed_chunks: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pm_fixed_tokens_per_char: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pm_fixed_tokens_per_word: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub token_reduction_pct: Option<f64>,
}

/// Full `script-xray` audit report for a `tokenizer.json`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ScriptXrayReport {
    pub tokenizer_sha256: Box<str>,
    pub model_vocab_sha256: Box<str>,
    pub model_merges_sha256: Box<str>,
    pub pipeline_sha256: Box<str>,
    pub model_type: Box<str>,
    pub merge_format: &'static str,
    pub vocab_size: usize,
    pub merge_count: usize,
    pub ignore_merges: bool,
    pub has_nfc_normalizer: bool,
    pub byte_level_decoder: bool,
    pub metaspace_replacement: Option<char>,
    pub pretokenizer_taxonomy: &'static str,
    pub pm_aware_native: bool,
    pub pm_fix_simulated: bool,
    pub safety_warning: &'static str,
    pub scripts: Vec<ScriptReachabilityRow>,
    pub fertility: Vec<ScriptFertilityRow>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub custom_traces: Vec<ThaiTextTrace>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub pm_fixed_custom_traces: Vec<ThaiTextTrace>,
}

fn pct(part: usize, total: usize) -> f64 {
    if total == 0 {
        0.0
    } else {
        (part as f64) * 100.0 / (total as f64)
    }
}

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

fn evaluate_cached<'a>(
    tok: &ParsedTokenizer,
    id: usize,
    pm_fix: bool,
    cache: &'a mut HashMap<(usize, bool), TokenReachEval>,
    parents_cache: &mut Option<HashMap<usize, Vec<(usize, usize)>>>,
    deriv_memo: &mut HashMap<usize, bool>,
) -> &'a TokenReachEval {
    cache
        .entry((id, pm_fix))
        .or_insert_with(|| tok.evaluate_token_reachability(id, pm_fix, parents_cache, deriv_memo))
}

/// Runs cross-script reachability and optional counterfactual `--simulate-pm-fix` audit
/// directly on a HuggingFace `tokenizer.json` (weights-free, `$0.00`).
pub fn run_script_xray(
    tokenizer_path: &Path,
    scripts: &[ScriptId],
    simulate_pm_fix: bool,
    extra_traces: &[String],
) -> Result<ScriptXrayReport, WfError> {
    if scripts.is_empty() {
        return Err(WfError::InvalidArgs(
            "script-xray requires at least 1 target script".into(),
        ));
    }
    for tr in extra_traces {
        if tr.is_empty() || tr.len() > MAX_TRACE_INPUT_BYTES {
            return Err(WfError::InvalidArgs(
                format!(
                    "--trace text must be non-empty and <= {MAX_TRACE_INPUT_BYTES} bytes (got {})",
                    tr.len()
                )
                .into_boxed_str(),
            ));
        }
    }
    let parsed = ParsedTokenizer::from_file(tokenizer_path)?;
    let (pretokenizer_taxonomy, pm_aware_native) = parsed.pre_tokenizer.classify_taxonomy();
    let can_simulate_delta = simulate_pm_fix && parsed.pre_tokenizer.has_pm_blind_regex();

    let mut script_tokens: BTreeMap<ScriptId, Vec<(usize, Box<str>, bool)>> = BTreeMap::new();
    for &s in scripts {
        script_tokens.insert(s, Vec::new());
    }

    for (&id, raw_tok) in &parsed.raw_id_to_token {
        if parsed.is_non_script_control_token(id) {
            continue;
        }
        let decoded = parsed.decode_token_utf8(raw_tok);
        let has_pm = contains_unicode_mark(&decoded);
        let boxed: Box<str> = decoded.into_boxed_str();
        for &s in scripts {
            if s.matches_decoded_token(&boxed)
                && let Some(bucket) = script_tokens.get_mut(&s)
            {
                bucket.push((id, boxed.clone(), has_pm));
            }
        }
    }

    let mut eval_cache: HashMap<(usize, bool), TokenReachEval> = HashMap::new();
    let mut parents_cache: Option<HashMap<usize, Vec<(usize, usize)>>> = None;
    let mut deriv_memo: HashMap<usize, bool> = HashMap::new();

    let mut script_rows = Vec::with_capacity(scripts.len());
    for &s in scripts {
        let entries = script_tokens.get(&s).map_or(&[][..], Vec::as_slice);
        let token_count = entries.len();
        let mut tokens_with_pm_count = 0_usize;
        let mut directly_reachable_count = 0_usize;
        let mut unreachable_pre_tokenizer_split_count = 0_usize;
        let mut unreachable_merge_shadowed_count = 0_usize;
        let mut unreachable_no_merge_rule_count = 0_usize;
        let mut unreachable_incomplete_utf8_count = 0_usize;
        let mut pm_fixed_reachable = 0_usize;
        let mut sample_split = Vec::new();

        for (id, dec_tok, has_pm) in entries {
            if *has_pm {
                tokens_with_pm_count += 1;
            }
            let (status, chunks, emitted_ids, raw_reaches_self, shadow_rank, shadow_merge) = {
                let ev = evaluate_cached(
                    &parsed,
                    *id,
                    false,
                    &mut eval_cache,
                    &mut parents_cache,
                    &mut deriv_memo,
                );
                (
                    ev.status,
                    ev.chunks.clone(),
                    ev.emitted_ids.clone(),
                    ev.raw_reaches_self,
                    ev.shadow_winning_rank,
                    ev.shadow_winning_merge.clone(),
                )
            };

            match status {
                TokenReachabilityStatus::DirectlyReachable => directly_reachable_count += 1,
                TokenReachabilityStatus::UnreachablePreTokenizerSplit => {
                    unreachable_pre_tokenizer_split_count += 1;
                    if sample_split.len() < MAX_SCRIPT_SPLIT_SAMPLES {
                        sample_split.push(ThaiReachabilityExample {
                            token_id: *id,
                            token: dec_tok.clone(),
                            status,
                            pre_tokenizer_chunks: chunks.into_iter().map(String::into_boxed_str).collect(),
                            emitted_tokens: parsed.format_emitted(&emitted_ids),
                            raw_bpe_without_pretokenizer_reaches_self: raw_reaches_self,
                            shadow_winning_rank: shadow_rank,
                            shadow_winning_merge: shadow_merge,
                        });
                    }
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

            if simulate_pm_fix {
                let fixed_status = if can_simulate_delta {
                    evaluate_cached(
                        &parsed,
                        *id,
                        true,
                        &mut eval_cache,
                        &mut parents_cache,
                        &mut deriv_memo,
                    )
                    .status
                } else {
                    status
                };
                if fixed_status == TokenReachabilityStatus::DirectlyReachable {
                    pm_fixed_reachable += 1;
                }
            }
        }

        let total_unreachable_count = unreachable_pre_tokenizer_split_count
            + unreachable_merge_shadowed_count
            + unreachable_no_merge_rule_count
            + unreachable_incomplete_utf8_count;
        let unreachable_pct = round4(pct(total_unreachable_count, token_count));

        let (
            pm_fixed_directly_reachable_count,
            pm_fixed_recovered_count,
            pm_fixed_unreachable_count,
            pm_fixed_unreachable_pct,
        ) = if simulate_pm_fix {
            let unreach = token_count.saturating_sub(pm_fixed_reachable);
            let recovered = pm_fixed_reachable.saturating_sub(directly_reachable_count);
            (
                Some(pm_fixed_reachable),
                Some(recovered),
                Some(unreach),
                Some(round4(pct(unreach, token_count))),
            )
        } else {
            (None, None, None, None)
        };

        script_rows.push(ScriptReachabilityRow {
            script: s,
            display_name: s.display_name(),
            unicode_block: s.unicode_block(),
            category: s.category(),
            token_count,
            tokens_with_pm_count,
            directly_reachable_count,
            unreachable_pre_tokenizer_split_count,
            unreachable_merge_shadowed_count,
            unreachable_no_merge_rule_count,
            unreachable_incomplete_utf8_count,
            total_unreachable_count,
            unreachable_pct,
            pm_fixed_directly_reachable_count,
            pm_fixed_recovered_count,
            pm_fixed_unreachable_count,
            pm_fixed_unreachable_pct,
            sample_unreachable_split: sample_split,
        });
    }

    let mut fertility = Vec::new();
    for item in SCRIPT_BENCHMARK_CORPUS {
        if !scripts.contains(&item.script) {
            continue;
        }
        let char_count = item.text.chars().count();
        let base_tr = parsed.trace_text_with_mode(item.text, false);
        let base_toks = base_tr.emitted_tokens.len();
        let base_chunks = base_tr.pre_tokenizer_chunks.len();
        let base_tpc = round4(base_toks as f64 / (char_count.max(1) as f64));
        let base_tpw = round4(base_toks as f64 / (item.word_count.max(1) as f64));

        let (pm_fixed_tokens, pm_fixed_chunks, pm_fixed_tokens_per_char, pm_fixed_tokens_per_word, token_reduction_pct) =
            if simulate_pm_fix {
                let fx_tr = parsed.trace_text_with_mode(item.text, can_simulate_delta);
                let fx_toks = fx_tr.emitted_tokens.len();
                let fx_chunks = fx_tr.pre_tokenizer_chunks.len();
                let fx_tpc = round4(fx_toks as f64 / (char_count.max(1) as f64));
                let fx_tpw = round4(fx_toks as f64 / (item.word_count.max(1) as f64));
                let red = if base_toks > 0 {
                    round4((base_toks as f64 - fx_toks as f64) * 100.0 / (base_toks as f64))
                } else {
                    0.0
                };
                (
                    Some(fx_toks),
                    Some(fx_chunks),
                    Some(fx_tpc),
                    Some(fx_tpw),
                    Some(red),
                )
            } else {
                (None, None, None, None, None)
            };

        fertility.push(ScriptFertilityRow {
            bench_id: item.bench_id,
            script: item.script,
            variant: item.variant,
            input: item.text,
            char_count,
            word_count: item.word_count,
            baseline_tokens: base_toks,
            baseline_chunks: base_chunks,
            baseline_tokens_per_char: base_tpc,
            baseline_tokens_per_word: base_tpw,
            pm_fixed_tokens,
            pm_fixed_chunks,
            pm_fixed_tokens_per_char,
            pm_fixed_tokens_per_word,
            token_reduction_pct,
        });
    }

    let custom_traces: Vec<ThaiTextTrace> = extra_traces
        .iter()
        .map(|t| parsed.trace_text_with_mode(t, false))
        .collect();
    let pm_fixed_custom_traces: Vec<ThaiTextTrace> = if simulate_pm_fix {
        extra_traces
            .iter()
            .map(|t| parsed.trace_text_with_mode(t, can_simulate_delta))
            .collect()
    } else {
        Vec::new()
    };

    Ok(ScriptXrayReport {
        tokenizer_sha256: parsed.tokenizer_sha256,
        model_vocab_sha256: parsed.model_vocab_sha256,
        model_merges_sha256: parsed.model_merges_sha256,
        pipeline_sha256: parsed.pipeline_sha256,
        model_type: parsed.model_type,
        merge_format: parsed.merge_format,
        vocab_size: parsed.raw_id_to_token.len(),
        merge_count: parsed.merge_pairs_ordered.len(),
        ignore_merges: parsed.ignore_merges,
        has_nfc_normalizer: parsed.normalizer.nfc,
        byte_level_decoder: parsed.byte_level_decoder,
        metaspace_replacement: parsed.metaspace_replacement,
        pretokenizer_taxonomy,
        pm_aware_native,
        pm_fix_simulated: simulate_pm_fix,
        safety_warning: PM_HOTPATCH_SAFETY_WARNING,
        scripts: script_rows,
        fertility,
        custom_traces,
        pm_fixed_custom_traces,
    })
}
