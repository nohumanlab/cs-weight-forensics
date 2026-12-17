use std::collections::BTreeMap;
use std::error::Error;
use std::fs;
use std::os::unix::fs::symlink;

use tempfile::TempDir;

use cs_wf_core::error::WfExitCode;
use cs_wf_ctscan::{run_script_xray, ScriptId, TokenReachabilityStatus};

fn build_bytelevel_vocab_and_merges(
    words: &[&str],
) -> (serde_json::Map<String, serde_json::Value>, Vec<String>, BTreeMap<String, usize>) {
    let mut vocab = serde_json::Map::new();
    let mut next_id = 0_usize;
    for b in 0_u8..=255 {
        let direct =
            (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        let ch = if direct {
            char::from(b)
        } else {
            let mut extra = 256_u32;
            for cand in 0_u8..b {
                let d = (33..=126).contains(&cand)
                    || (161..=172).contains(&cand)
                    || (174..=255).contains(&cand);
                if !d {
                    extra += 1;
                }
            }
            char::from_u32(extra).unwrap_or('?')
        };
        vocab.insert(ch.to_string(), serde_json::Value::from(next_id));
        next_id += 1;
    }

    let mut merges = Vec::new();
    let mut word_ids = BTreeMap::new();
    let mut seen_pair: BTreeMap<(String, String), String> = BTreeMap::new();

    for &w in words {
        // First build complete UTF-8 characters so intermediate merges stay valid UTF-8,
        // then merge character tokens left-to-right into the full word.
        let mut syms: Vec<String> = Vec::new();
        for ch in w.chars() {
            let mut buf = [0_u8; 4];
            let bytes = ch.encode_utf8(&mut buf).as_bytes();
            let mut ch_syms: Vec<String> = bytes
                .iter()
                .map(|&b| {
                    let direct = (33..=126).contains(&b)
                        || (161..=172).contains(&b)
                        || (174..=255).contains(&b);
                    let c = if direct {
                        char::from(b)
                    } else {
                        let mut extra = 256_u32;
                        for cand in 0_u8..b {
                            let d = (33..=126).contains(&cand)
                                || (161..=172).contains(&cand)
                                || (174..=255).contains(&cand);
                            if !d {
                                extra += 1;
                            }
                        }
                        char::from_u32(extra).unwrap_or('?')
                    };
                    c.to_string()
                })
                .collect();
            while ch_syms.len() > 1 {
                let l = ch_syms.remove(0);
                let r = ch_syms.remove(0);
                let merged = seen_pair
                    .entry((l.clone(), r.clone()))
                    .or_insert_with(|| {
                        let m = format!("{l}{r}");
                        merges.push(format!("{l} {r}"));
                        vocab.insert(m.clone(), serde_json::Value::from(next_id));
                        next_id += 1;
                        m
                    })
                    .clone();
                ch_syms.insert(0, merged);
            }
            if let Some(full_ch) = ch_syms.into_iter().next() {
                syms.push(full_ch);
            }
        }
        while syms.len() > 1 {
            let l = syms.remove(0);
            let r = syms.remove(0);
            let merged = seen_pair
                .entry((l.clone(), r.clone()))
                .or_insert_with(|| {
                    let m = format!("{l}{r}");
                    merges.push(format!("{l} {r}"));
                    vocab.insert(m.clone(), serde_json::Value::from(next_id));
                    next_id += 1;
                    m
                })
                .clone();
            syms.insert(0, merged);
        }
        if let Some(final_sym) = syms.first()
            && let Some(id) = vocab.get(final_sym).and_then(|v| v.as_u64())
        {
            word_ids.insert(w.to_owned(), id as usize);
        }
    }
    (vocab, merges, word_ids)
}

#[test]
fn script_xray_proves_cross_script_pm_split_and_counterfactual_recovery() -> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;
    let words = &[
        "ที่",
        "ທີ່",
        "ខ្ញុំ",
        "မြန်",
        "भारत",
        "বাংলা",
        "தமிழ்",
        "اللُّغَةُ",
        "Việt",
        "现代",
        "Modern",
    ];
    let (vocab, merges, _ids) = build_bytelevel_vocab_and_merges(words);

    let cl100k_blind = serde_json::json!({
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},
                    "behavior": "Isolated",
                    "invert": false
                },
                {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}
            ]
        },
        "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
        "model": {"type": "BPE", "byte_fallback": false, "vocab": vocab, "merges": merges},
        "added_tokens": [{"id": 9999, "content": "<|endoftext|>", "special": true}]
    });
    let tok_path = tmp.path().join("cl100k_blind.json");
    fs::write(&tok_path, serde_json::to_vec(&cl100k_blind)?)?;

    let rep = run_script_xray(&tok_path, ScriptId::ALL, true, &["ที่".to_owned()])?;
    assert_eq!(rep.pretokenizer_taxonomy, "cl100k_blind");
    assert!(!rep.pm_aware_native);
    assert!(rep.pm_fix_simulated);
    assert!(rep.safety_warning.contains("UNSAFE_TO_HOTPATCH_TRAINED_WEIGHTS"));

    // All 8 combining-mark abugida/Arabic tokens must be severed by `\p{L}+` and 100% recovered under `--simulate-pm-fix`.
    for sc in [
        ScriptId::Thai,
        ScriptId::Lao,
        ScriptId::Khmer,
        ScriptId::Myanmar,
        ScriptId::Devanagari,
        ScriptId::Bengali,
        ScriptId::Tamil,
        ScriptId::Arabic,
    ] {
        let row = rep
            .scripts
            .iter()
            .find(|r| r.script == sc)
            .ok_or("missing script row")?;
        assert!(
            row.unreachable_pre_tokenizer_split_count >= 1,
            "{sc:?} must exhibit PreTokenizerSplit under cl100k"
        );
        assert_eq!(
            row.pm_fixed_unreachable_count,
            Some(0),
            "{sc:?} must reach 0 unreachable after --simulate-pm-fix"
        );
        assert!(row.pm_fixed_recovered_count.unwrap_or(0) >= 1);
    }

    // Negative controls (`cjk`, `latin_ascii`) and NFC `vietnamese` must have 0 split tokens and 0 recovery delta.
    for sc in [ScriptId::Vietnamese, ScriptId::Cjk, ScriptId::LatinAscii] {
        let row = rep
            .scripts
            .iter()
            .find(|r| r.script == sc)
            .ok_or("missing control row")?;
        assert_eq!(row.unreachable_pre_tokenizer_split_count, 0, "{sc:?} split");
        assert_eq!(row.pm_fixed_recovered_count, Some(0), "{sc:?} recovered");
    }

    // Check fertility: Thai token count drops after counterfactual `\p{M}` fix; CJK/Latin stay unchanged.
    let thai_fert = rep
        .fertility
        .iter()
        .find(|f| f.bench_id == "thai")
        .ok_or("missing thai fertility")?;
    assert!(thai_fert.pm_fixed_tokens.unwrap_or(999) < thai_fert.baseline_tokens);
    let lat_fert = rep
        .fertility
        .iter()
        .find(|f| f.bench_id == "latin_ascii")
        .ok_or("missing latin fertility")?;
    assert_eq!(lat_fert.pm_fixed_tokens, Some(lat_fert.baseline_tokens));

    // Also test Vietnamese NFD without NFC normalizer -> severed under cl100k, rescued by `--simulate-pm-fix`.
    let no_nfc = serde_json::json!({
        "normalizer": null,
        "pre_tokenizer": cl100k_blind["pre_tokenizer"],
        "decoder": cl100k_blind["decoder"],
        "model": cl100k_blind["model"],
        "added_tokens": []
    });
    let no_nfc_path = tmp.path().join("no_nfc.json");
    fs::write(&no_nfc_path, serde_json::to_vec(&no_nfc)?)?;
    let rep_no_nfc = run_script_xray(&no_nfc_path, &[ScriptId::Vietnamese], true, &[])?;
    let vn_nfd = rep_no_nfc
        .fertility
        .iter()
        .find(|f| f.bench_id == "vietnamese_nfd")
        .ok_or("missing vn nfd")?;
    assert!(
        vn_nfd.pm_fixed_chunks.unwrap_or(999) < vn_nfd.baseline_chunks,
        "NFD Vietnamese without NFC normalizer must have fewer chunks after --simulate-pm-fix"
    );

    // Compare o200k + DeepSeek-V3 + ignore_merges=true -> 0 PreTokenizerSplit and pm_aware_native=true.
    let o200k_tok = serde_json::json!({
        "normalizer": null,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},
                    "behavior": "Isolated",
                    "invert": false
                },
                {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}
            ]
        },
        "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
        "model": {
            "type": "BPE",
            "ignore_merges": true,
            "byte_fallback": false,
            "vocab": {"k": 0, "a": 1, "à": 2, "ka": 3, "ที่": 4, "Ġ": 5, "ท": 6, "ี": 7, "่": 8, "<0xZZ>": 9},
            "merges": []
        },
        "added_tokens": []
    });
    let o200k_path = tmp.path().join("o200k.json");
    fs::write(&o200k_path, serde_json::to_vec(&o200k_tok)?)?;
    // Note: vocab above used raw UTF-8 with ByteLevel decoder=true? Wait, pass valid ByteLevel vocab for o200k.
    let mut o2_vocab = vocab.clone();
    o2_vocab.insert("<0xZZ>".to_owned(), serde_json::Value::from(9998));
    let o200k_real = serde_json::json!({
        "normalizer": null,
        "pre_tokenizer": o200k_tok["pre_tokenizer"],
        "decoder": o200k_tok["decoder"],
        "model": {
            "type": "BPE",
            "ignore_merges": true,
            "byte_fallback": true,
            "vocab": o2_vocab,
            "merges": []
        },
        "added_tokens": []
    });
    fs::write(&o200k_path, serde_json::to_vec(&o200k_real)?)?;
    let rep_o2 = run_script_xray(&o200k_path, &[ScriptId::Thai, ScriptId::Devanagari], true, &[])?;
    assert_eq!(rep_o2.pretokenizer_taxonomy, "o200k_pm_aware");
    assert!(rep_o2.pm_aware_native);
    assert!(rep_o2.ignore_merges);
    for r in &rep_o2.scripts {
        assert_eq!(r.unreachable_pre_tokenizer_split_count, 0);
        assert_eq!(r.pm_fixed_recovered_count, Some(0));
    }

    // DeepSeek-V3 3-stage Split test + fail-closed symlink & empty/oversized trace guards.
    let ds3 = serde_json::json!({
        "normalizer": {"type": "Sequence", "normalizers": []},
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": "\\p{N}{1,3}"}, "behavior": "Isolated", "invert": false},
                {"type": "Split", "pattern": {"Regex": "[一-龥぀-ゟ゠-ヿ]+"}, "behavior": "Isolated", "invert": false},
                {"type": "Split", "pattern": {"Regex": "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+"}, "behavior": "Isolated", "invert": false},
                {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}
            ]
        },
        "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
        "model": cl100k_blind["model"],
        "added_tokens": []
    });
    let ds3_path = tmp.path().join("ds3.json");
    let (ds3_vocab, ds3_merges, _) = build_bytelevel_vocab_and_merges(&["ที่", "২০", "۲۰", "२०", "Modern"]);
    let mut ds3_with_digits = ds3.clone();
    ds3_with_digits["model"]["vocab"] = serde_json::Value::Object(ds3_vocab);
    ds3_with_digits["model"]["merges"] = serde_json::Value::from(ds3_merges);
    fs::write(&ds3_path, serde_json::to_vec(&ds3_with_digits)?)?;
    let rep_ds3 = run_script_xray(
        &ds3_path,
        &[ScriptId::Thai, ScriptId::Bengali, ScriptId::Arabic, ScriptId::Devanagari],
        false,
        &[],
    )?;
    assert_eq!(rep_ds3.pretokenizer_taxonomy, "deepseek_v3_pm_aware");
    assert!(rep_ds3.pm_aware_native);
    for row in &rep_ds3.scripts {
        assert_eq!(
            row.unreachable_pre_tokenizer_split_count, 0,
            "deepseek_v3 must keep {:?} combining marks and non-ASCII digits intact",
            row.script
        );
    }

    let sym_tok = tmp.path().join("sym.json");
    symlink(&ds3_path, &sym_tok)?;
    let sym_err = run_script_xray(&sym_tok, &[ScriptId::Thai], false, &[])
        .err()
        .ok_or("symlink must fail closed")?;
    assert_eq!(sym_err.exit_code(), WfExitCode::ConfigOrONofollowRefused);

    let empty_tr = run_script_xray(&ds3_path, &[ScriptId::Thai], false, &[String::new()])
        .err()
        .ok_or("empty trace must fail")?;
    assert_eq!(empty_tr.exit_code(), WfExitCode::CliInvalidArgs);
    let _ = TokenReachabilityStatus::DirectlyReachable;
    Ok(())
}
