use std::collections::BTreeMap;
use std::error::Error;
use std::fs;

use tempfile::TempDir;

use cs_wf_core::safetensors::write_safetensors_fixture;
use cs_wf_core::safetensors_decode::{encode_bf16_rne, encode_f16, Dtype};
use cs_wf_ctscan::{
    run_ct_scan, run_lineage_diff, run_rsi_watch, run_thai_reachability, run_thai_xray,
    run_thai_xray_with_traces, LineageVerdict, RsiEarlyWarningVerdict, RsiWatchOptions,
    SpectralHealth, TokenReachabilityStatus,
};

fn build_heavy_tail_matrix(rows: usize, cols: usize) -> Vec<u8> {
    let k = rows.min(cols);
    let mut w = vec![0.0_f64; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let mut acc = 0.0_f64;
            for m in 0..k {
                let sv = 10.0 / ((m as f64) + 1.0).powf(0.8);
                let u = ((r as f64 + 0.5) * (m as f64 + 0.5) * std::f64::consts::PI / (rows as f64)).sin();
                let v = ((c as f64 + 0.5) * (m as f64 + 0.5) * std::f64::consts::PI / (cols as f64)).cos();
                acc += sv * u * v * (4.0 / ((rows * cols) as f64).sqrt());
            }
            w[r * cols + c] = acc;
        }
    }
    w.into_iter()
        .flat_map(|x| (x as f32).to_le_bytes())
        .collect()
}

#[test]
fn ct_scan_detects_healthy_htsr_and_rank_collapse() -> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;
    let model_path = tmp.path().join("ct.safetensors");
    let healthy = build_heavy_tail_matrix(32, 32);
    let mut collapsed = Vec::with_capacity(32 * 32 * 4);
    for _r in 0..32 {
        for c in 0..32 {
            collapsed.extend_from_slice(&((c as f32 + 1.0) * 0.1).to_le_bytes());
        }
    }
    write_safetensors_fixture(
        &model_path,
        &[
            ("healthy.weight", Dtype::F32, &[32, 32], &healthy),
            ("collapsed.weight", Dtype::F32, &[32, 32], &collapsed),
            ("norm.weight", Dtype::F32, &[32], &[1_u8; 128]),
        ],
        &BTreeMap::new(),
    )?;

    let rep = run_ct_scan(&model_path, 4)?;
    assert_eq!(rep.layers_scanned, 3);
    assert_eq!(rep.non_finite_layers, 0);
    let Some(c_layer) = rep.layers.iter().find(|l| l.name.as_ref() == "collapsed.weight") else {
        return Err("missing collapsed.weight".into());
    };
    assert_eq!(c_layer.spectral_health, SpectralHealth::RankCollapsed);
    let Some(h_layer) = rep.layers.iter().find(|l| l.name.as_ref() == "healthy.weight") else {
        return Err("missing healthy.weight".into());
    };
    assert!(h_layer.htsr_alpha_x1000 >= 1500 && h_layer.htsr_alpha_x1000 <= 5000);
    Ok(())
}

#[test]
fn thai_xray_across_bf16_f16_f32_and_io_skip_ratio() -> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;
    let tok_json = r#"{
        "model": {
            "vocab": {
                "hello": 0, "world": 1, "สวัสดี": 2, "ขอบคุณ": 3, "ไทย": 4,
                "en5": 5, "en6": 6, "en7": 7, "en8": 8, "en9": 9,
                "en10": 10, "en11": 11, "en12": 12, "en13": 13, "en14": 14, "en15": 15
            }
        },
        "added_tokens": [
            {"id": 16, "content": "<|reserved_special_0|>", "special": true},
            {"id": 17, "content": "à¸\u0123", "special": false}
        ]
    }"#;
    let tok_path = tmp.path().join("tokenizer.json");
    fs::write(&tok_path, tok_json)?;

    let vocab_rows = 20_usize;
    let hidden = 32_usize;
    let mut vals = vec![0.0_f32; vocab_rows * hidden];
    for r in 0..vocab_rows {
        for c in 0..hidden {
            vals[r * hidden + c] = (((r * 13 + c * 7) % 19) as f32 - 9.0) * 0.25;
        }
    }
    for &dead_id in &[3_usize, 4, 17] {
        for c in 0..hidden {
            vals[dead_id * hidden + c] = 0.0;
        }
    }

    let decoy = vec![0_u8; 64 * 1024];

    for (tag, dtype) in [("f32", Dtype::F32), ("bf16", Dtype::BF16), ("f16", Dtype::F16)] {
        let m_path = tmp.path().join(format!("model_{tag}.safetensors"));
        let emb_bytes: Vec<u8> = match dtype {
            Dtype::F32 => vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
            Dtype::BF16 => vals.iter().flat_map(|&v| encode_bf16_rne(v).to_le_bytes()).collect(),
            Dtype::F16 => vals.iter().flat_map(|&v| encode_f16(v).to_le_bytes()).collect(),
            _ => Vec::new(),
        };
        write_safetensors_fixture(
            &m_path,
            &[
                ("model.embed_tokens.weight", dtype, &[vocab_rows, hidden], &emb_bytes),
                ("model.layers.0.mlp.weight", Dtype::U8, &[64, 1024], &decoy),
            ],
            &BTreeMap::new(),
        )?;

        let rep = run_thai_xray(&m_path, &tok_path)?;
        assert_eq!(rep.dtype, dtype.as_str());
        assert_eq!(rep.thai_token_count, 4, "3 raw + 1 ByteLevel Thai token");
        assert_eq!(rep.active_thai_count, 1);
        assert_eq!(rep.dead_thai_count, 3);
        assert_eq!(rep.dead_thai_bps, 7_500);
        assert_eq!(rep.reachability_matrix.active_reachable, 0);
        assert_eq!(rep.reachability_matrix.active_unreachable, 1);
        assert_eq!(rep.reachability_matrix.dead_reachable, 0);
        assert_eq!(rep.reachability_matrix.dead_unreachable, 3);
        assert!(rep.io_skip_ratio > 0.75, "io_skip_ratio={}", rep.io_skip_ratio);
    }
    Ok(())
}

#[test]
fn thai_xray_detects_lossy_bytelevel_merges_and_collinear_dead_sink_cluster() -> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;
    // Token 10 = ByteLevel valid Thai "โต" + trailing partial UTF-8 byte 0xe0 (à¹\u{0122}à¸\u{0095}à¹ -> GPT-2 unicode)
    // Bytes for "โต" + 0xe0: e0 b9 82 e0 b8 95 e0
    // In GPT-2 bytes_to_unicode: 0xe0->'à' (224), 0xb9->'¹' (185), 0x82->'\u{0106}'? Wait:
    // Let's use exact GPT-2 unicode chars for UTF-8 bytes of "โต" + trailing 0xe0 (0xe0, 0xb9, 0x82, 0xe0, 0xb8, 0x95, 0xe0):
    // 0xe0=224('à'), 0xb9=185('¹'), 0x82=130(non-direct -> 256+33+3 = 292 '\u{0124}'),
    // 0xb8=184('¸'), 0x95=149(non-direct -> 256+33+22 = 311 '\u{0137}')
    let lossy_bpe_tok = "à¹\u{0124}à¸\u{0137}à";
    let mut vocab = serde_json::Map::new();
    for id in 0..10_usize {
        vocab.insert(format!("en{id}"), serde_json::Value::from(id));
    }
    vocab.insert(lossy_bpe_tok.to_owned(), serde_json::Value::from(10));
    vocab.insert("ไทย".to_owned(), serde_json::Value::from(11));
    vocab.insert("สวัสดี".to_owned(), serde_json::Value::from(12));
    vocab.insert("ขอบคุณ".to_owned(), serde_json::Value::from(13));
    let tok_val = serde_json::json!({ "model": { "vocab": vocab } });
    let tok_path = tmp.path().join("tokenizer.json");
    fs::write(&tok_path, serde_json::to_vec(&tok_val)?)?;

    // 20 rows (rows 14..20 are unmapped tail padding collapsed onto a common sink direction)
    let rows = 20_usize;
    let cols = 32_usize;
    let mut w = vec![0.0_f32; rows * cols];
    let mut sink = vec![0.0_f32; cols];
    for (c, s) in sink.iter_mut().enumerate() {
        *s = if c % 2 == 0 { 0.1 } else { -0.05 };
    }
    // Active non-Thai rows (0..10) + active Thai rows (10='โต', 11='ไทย') have orthogonal/diverse norms ~0.65
    for r in 0..12_usize {
        for c in 0..cols {
            w[r * cols + c] = (((r * 17 + c * 11) % 13) as f32 - 6.0) * 0.04;
        }
    }
    // Dead Thai tokens (12, 13) + unmapped tail rows (14..20) share the collinear sink vector (norm ~0.48 > 0.25*ref)
    for r in 12..rows {
        for c in 0..cols {
            w[r * cols + c] = sink[c] * (1.0 + 0.0001 * (r as f32));
        }
    }
    let emb_bytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
    let m_path = tmp.path().join("sink.safetensors");
    write_safetensors_fixture(
        &m_path,
        &[("model.embed_tokens.weight", Dtype::F32, &[rows, cols], &emb_bytes)],
        &BTreeMap::new(),
    )?;

    let rep = run_thai_xray(&m_path, &tok_path)?;
    assert_eq!(rep.thai_token_count, 4, "must include lossy BPE Thai token id=10");
    assert_eq!(rep.active_thai_count, 2);
    assert_eq!(rep.dead_thai_count, 2);
    assert_eq!(rep.collinear_sink_dead_count, 2);
    assert_eq!(rep.dead_thai_bps, 5_000);
    assert_eq!(rep.reachability_matrix.active_reachable, 0);
    assert_eq!(rep.reachability_matrix.active_unreachable, 2);
    assert_eq!(rep.reachability_matrix.dead_reachable, 0);
    assert_eq!(rep.reachability_matrix.dead_unreachable, 2);
    Ok(())
}

#[test]
fn lineage_diff_identical_finetune_and_independent() -> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;
    let mut base_vals = Vec::with_capacity(16 * 16);
    let mut ft_vals = Vec::with_capacity(16 * 16);
    let mut orth_vals = Vec::with_capacity(16 * 16);
    for r in 0..16 {
        for c in 0..16 {
            let b = ((r * 11 + c * 5) as f32 * 0.1).sin();
            base_vals.push(b);
            ft_vals.push(b + 0.01 * ((r + c) as f32).cos());
            orth_vals.push(-((r * 31 + c * 17) as f32 * 0.7).cos());
        }
    }
    let to_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };

    let p_base = tmp.path().join("base.safetensors");
    let p_clone = tmp.path().join("clone.safetensors");
    let p_ft = tmp.path().join("ft.safetensors");
    let p_indep = tmp.path().join("indep.safetensors");

    write_safetensors_fixture(&p_base, &[("w", Dtype::F32, &[16, 16], &to_bytes(&base_vals))], &BTreeMap::new())?;
    write_safetensors_fixture(&p_clone, &[("w", Dtype::F32, &[16, 16], &to_bytes(&base_vals))], &BTreeMap::new())?;
    write_safetensors_fixture(&p_ft, &[("w", Dtype::F32, &[16, 16], &to_bytes(&ft_vals))], &BTreeMap::new())?;
    write_safetensors_fixture(&p_indep, &[("other", Dtype::F32, &[16, 16], &to_bytes(&orth_vals))], &BTreeMap::new())?;

    let r_clone = run_lineage_diff(&p_base, &p_clone)?;
    assert_eq!(r_clone.verdict, LineageVerdict::IdenticalClone);
    assert!((r_clone.mean_cosine_similarity - 1.0).abs() < 1e-6);

    let r_ft = run_lineage_diff(&p_base, &p_ft)?;
    assert_eq!(r_ft.verdict, LineageVerdict::LightFineTune);

    let r_indep = run_lineage_diff(&p_base, &p_indep)?;
    assert_eq!(r_indep.verdict, LineageVerdict::IndependentModel);
    Ok(())
}

#[test]
fn rsi_watch_distinguishes_healthy_progression_from_collapse_nan_explosion_and_dead_drift() -> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;
    let to_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };

    let prev_mat = build_heavy_tail_matrix(32, 32);
    let mut next_healthy = Vec::with_capacity(32 * 32);
    for r in 0..32 {
        for c in 0..32 {
            let b = f32::from_le_bytes(prev_mat[(r * 32 + c) * 4..(r * 32 + c + 1) * 4].try_into()?);
            next_healthy.push(b + 0.005 * ((r + c) as f32).sin());
        }
    }
    let mut emb_prev = vec![0.0_f32; 16 * 16];
    for r in 0..8 {
        for c in 0..16 {
            emb_prev[r * 16 + c] = if c == r { 1.0 } else { 0.05 };
        }
    }
    let emb_curr_ok = emb_prev.clone();

    let p_prev = tmp.path().join("ckpt_prev.safetensors");
    let p_ok = tmp.path().join("ckpt_ok.safetensors");
    write_safetensors_fixture(
        &p_prev,
        &[
            ("layers.0.proj.weight", Dtype::F32, &[32, 32], &prev_mat),
            ("model.embed_tokens.weight", Dtype::F32, &[16, 16], &to_bytes(&emb_prev)),
        ],
        &BTreeMap::new(),
    )?;
    write_safetensors_fixture(
        &p_ok,
        &[
            ("layers.0.proj.weight", Dtype::F32, &[32, 32], &to_bytes(&next_healthy)),
            ("model.embed_tokens.weight", Dtype::F32, &[16, 16], &to_bytes(&emb_curr_ok)),
        ],
        &BTreeMap::new(),
    )?;

    let rep_ok = run_rsi_watch(&p_prev, &p_ok, &RsiWatchOptions::default())?;
    assert_eq!(rep_ok.verdict, RsiEarlyWarningVerdict::Healthy);
    assert!(rep_ok.policy_passed);
    assert_eq!(rep_ok.new_non_finite_layers, 0);
    assert_eq!(rep_ok.dead_row_drift_count, 0);

    // 1. Rank-1 collapsed checkpoint -> AbortCollapse
    let mut rank1_bytes = Vec::with_capacity(32 * 32 * 4);
    for _r in 0..32 {
        for c in 0..32 {
            rank1_bytes.extend_from_slice(&((c as f32 + 1.0) * 0.25).to_le_bytes());
        }
    }
    let p_collapse = tmp.path().join("ckpt_collapse.safetensors");
    write_safetensors_fixture(
        &p_collapse,
        &[
            ("layers.0.proj.weight", Dtype::F32, &[32, 32], &rank1_bytes),
            ("model.embed_tokens.weight", Dtype::F32, &[16, 16], &to_bytes(&emb_curr_ok)),
        ],
        &BTreeMap::new(),
    )?;
    let rep_col = run_rsi_watch(&p_prev, &p_collapse, &RsiWatchOptions::default())?;
    assert_eq!(rep_col.verdict, RsiEarlyWarningVerdict::AbortCollapse);
    assert!(!rep_col.policy_passed);
    assert!(rep_col.max_rank_collapse_bps >= 5_000);

    // 2. NaN-injected checkpoint -> AbortCollapse
    let mut nan_mat = next_healthy.clone();
    nan_mat[0] = f32::NAN;
    let p_nan = tmp.path().join("ckpt_nan.safetensors");
    write_safetensors_fixture(
        &p_nan,
        &[
            ("layers.0.proj.weight", Dtype::F32, &[32, 32], &to_bytes(&nan_mat)),
            ("model.embed_tokens.weight", Dtype::F32, &[16, 16], &to_bytes(&emb_curr_ok)),
        ],
        &BTreeMap::new(),
    )?;
    let rep_nan = run_rsi_watch(&p_prev, &p_nan, &RsiWatchOptions::default())?;
    assert_eq!(rep_nan.verdict, RsiEarlyWarningVerdict::AbortCollapse);
    assert_eq!(rep_nan.new_non_finite_layers, 1);

    // 3. Exploding Frobenius norm + dead-row hygiene drift -> AbortCollapse
    let exploded: Vec<f32> = next_healthy.iter().map(|v| v * 8.0).collect();
    let mut emb_drift = emb_prev;
    for r in 8..13 {
        emb_drift[r * 16] = 0.75;
    }
    let p_boom = tmp.path().join("ckpt_boom.safetensors");
    write_safetensors_fixture(
        &p_boom,
        &[
            ("layers.0.proj.weight", Dtype::F32, &[32, 32], &to_bytes(&exploded)),
            ("model.embed_tokens.weight", Dtype::F32, &[16, 16], &to_bytes(&emb_drift)),
        ],
        &BTreeMap::new(),
    )?;
    let rep_boom = run_rsi_watch(&p_prev, &p_boom, &RsiWatchOptions::default())?;
    assert_eq!(rep_boom.verdict, RsiEarlyWarningVerdict::AbortCollapse);
    assert!(rep_boom.max_norm_explosion_bps >= 20_000);
    assert_eq!(rep_boom.dead_row_drift_count, 5);
    Ok(())
}

fn to_gpt2_bytelevel(s: &str) -> String {
    let mut out = String::new();
    for &b in s.as_bytes() {
        let direct =
            (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        if direct {
            out.push(char::from(b));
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
            if let Some(ch) = char::from_u32(extra) {
                out.push(ch);
            }
        }
    }
    out
}

#[test]
fn reachability_classifies_direct_nomerge_shadowed_and_split_across_merge_formats_and_bytelevel_vs_metaspace()
-> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;

    // 1. ByteLevel + Qwen-style Split regex + legacy `"a b"` string merges:
    // - "การ" (3 \p{L} chars, valid merge chain) -> DirectlyReachable
    // - "ที่" (ท \p{L} + ี่ \p{M}\p{M}, valid merge ท + ี่) -> UnreachablePreTokenizerSplit
    // - "กขค" (3 \p{L} chars, merge (กข, ค) rank 6 shadowed by (ข, ค) rank 0!) -> UnreachableMergeShadowed
    // - "ไทย" (3 \p{L} chars, no merge producing ไทย) -> UnreachableNoMergeRule
    // - "โต" + trailing 0xE0 0xB9 (incomplete UTF-8) -> UnreachableIncompleteUtf8
    let mut q_vocab = serde_json::Map::new();
    let mut next_id = 0_usize;
    for b in 0_u8..=255 {
        let key = to_gpt2_bytelevel_byte(b).to_string();
        q_vocab.insert(key, serde_json::Value::from(next_id));
        next_id += 1;
    }

    let mut q_merges: Vec<String> = Vec::new();
    let mut add_merge = |l: &str, r: &str, vocab: &mut serde_json::Map<String, serde_json::Value>| -> usize {
        let id = next_id;
        next_id += 1;
        q_merges.push(format!("{l} {r}"));
        vocab.insert(format!("{l}{r}"), serde_json::Value::from(id));
        id
    };

    // Build single Thai characters from their 3 UTF-8 bytes.
    let mut char_sym = BTreeMap::new();
    for ch in ['ก', 'ข', 'ค', 'า', 'ร', 'ท', 'ี', '่', 'ไ', 'ท', 'ย', 'โ', 'ต'] {
        if char_sym.contains_key(&ch) {
            continue;
        }
        let mut s = [0_u8; 4];
        let bs = ch.encode_utf8(&mut s).as_bytes();
        let s0 = to_gpt2_bytelevel_byte(bs[0]).to_string();
        let s1 = to_gpt2_bytelevel_byte(bs[1]).to_string();
        let s2 = to_gpt2_bytelevel_byte(bs[2]).to_string();
        add_merge(&s0, &s1, &mut q_vocab);
        add_merge(&format!("{s0}{s1}"), &s2, &mut q_vocab);
        char_sym.insert(ch, format!("{s0}{s1}{s2}"));
    }

    let g_k = char_sym.get(&'ก').ok_or("missing ก")?.clone();
    let g_kh = char_sym.get(&'ข').ok_or("missing ข")?.clone();
    let g_kw = char_sym.get(&'ค').ok_or("missing ค")?.clone();
    let g_aa = char_sym.get(&'า').ok_or("missing า")?.clone();
    let g_r = char_sym.get(&'ร').ok_or("missing ร")?.clone();
    let g_t = char_sym.get(&'ท').ok_or("missing ท")?.clone();
    let g_ii = char_sym.get(&'ี').ok_or("missing ี")?.clone();
    let g_mk = char_sym.get(&'่').ok_or("missing ่")?.clone();
    let g_o = char_sym.get(&'โ').ok_or("missing โ")?.clone();
    let g_to = char_sym.get(&'ต').ok_or("missing ต")?.clone();

    // Preempting merge (ข + ค -> ขค) gets lower rank than (ก + ข -> กข)!
    let kh_kw_id = add_merge(&g_kh, &g_kw, &mut q_vocab);
    let _ = add_merge(&g_k, &g_kh, &mut q_vocab);
    let g_k_kh = format!("{g_k}{g_kh}");
    let shadowed_id = add_merge(&g_k_kh, &g_kw, &mut q_vocab);
    let _ = kh_kw_id;

    // "การ" (ก + า -> กา, กา + ร -> การ) => DirectlyReachable
    add_merge(&g_k, &g_aa, &mut q_vocab);
    let kar_id = add_merge(&format!("{g_k}{g_aa}"), &g_r, &mut q_vocab);

    // "ี่" + "ที่" => valid merges, yet pre_tokenizer splits "ท" and "ี่"!
    add_merge(&g_ii, &g_mk, &mut q_vocab);
    let g_iii = format!("{g_ii}{g_mk}");
    let thi_id = add_merge(&g_t, &g_iii, &mut q_vocab);

    // Incomplete UTF-8: "โต" + 0xE0 0xB9
    add_merge(&g_o, &g_to, &mut q_vocab);
    let b_e0 = to_gpt2_bytelevel_byte(0xE0).to_string();
    let b_b9 = to_gpt2_bytelevel_byte(0xB9).to_string();
    add_merge(&b_e0, &b_b9, &mut q_vocab);
    let partial_utf8_id = add_merge(&format!("{g_o}{g_to}"), &format!("{b_e0}{b_b9}"), &mut q_vocab);

    // "ไทย" in vocab with NO merge rule!
    let g_ai = char_sym.get(&'ไ').ok_or("missing ไ")?.clone();
    let g_y = char_sym.get(&'ย').ok_or("missing ย")?.clone();
    let no_merge_id = next_id;
    next_id += 1;
    q_vocab.insert(format!("{g_ai}{g_t}{g_y}"), serde_json::Value::from(no_merge_id));

    // Also test non-merge added_token multi-symbol Thai token -> UnreachableNoMergeRule
    let added_no_merge_id = next_id;

    let qwen_like = serde_json::json!({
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
        "model": {
            "type": "BPE",
            "byte_fallback": false,
            "vocab": q_vocab,
            "merges": q_merges
        },
        "added_tokens": [
            {"id": added_no_merge_id, "content": to_gpt2_bytelevel("รา"), "special": false}
        ]
    });
    let q_path = tmp.path().join("qwen_like.json");
    fs::write(&q_path, serde_json::to_vec(&qwen_like)?)?;

    let q_rep = run_thai_reachability(&q_path, &["ที่".to_owned(), "การ".to_owned()])?;
    assert_eq!(q_rep.reachability.merge_format, "legacy_string");
    assert!(q_rep.reachability.byte_level_decoder);
    assert_eq!(q_rep.reachability.unreachable_pre_tokenizer_split_count, 1);
    assert_eq!(q_rep.reachability.unreachable_merge_shadowed_count, 1);
    assert_eq!(q_rep.reachability.unreachable_no_merge_rule_count, 2);
    assert_eq!(q_rep.reachability.unreachable_incomplete_utf8_count, 1);
    assert!(q_rep.reachability.directly_reachable_count >= 1);
    assert_eq!(
        q_rep.reachability.sample_unreachable_pre_tokenizer_split[0].token_id,
        thi_id
    );
    assert!(
        q_rep.reachability.sample_unreachable_pre_tokenizer_split[0]
            .raw_bpe_without_pretokenizer_reaches_self
    );
    assert_eq!(
        q_rep.reachability.sample_unreachable_merge_shadowed[0].status,
        TokenReachabilityStatus::UnreachableMergeShadowed
    );
    assert_eq!(
        q_rep.reachability.sample_unreachable_merge_shadowed[0].token_id,
        shadowed_id
    );
    assert!(
        q_rep.reachability.sample_unreachable_merge_shadowed[0]
            .shadow_winning_rank
            .is_some()
    );
    assert_eq!(
        q_rep.reachability.sample_unreachable_incomplete_utf8[0].token_id,
        partial_utf8_id
    );
    assert_eq!(q_rep.custom_traces[0].emitted_tokens.len(), 2);
    assert_eq!(q_rep.custom_traces[1].emitted_tokens[0].token_id, kar_id);
    let _ = no_merge_id;

    // 2. Metaspace + ByteFallback + newer `[["a", "b"], ...]` pair_array merges:
    let meta_like = serde_json::json!({
        "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
        "pre_tokenizer": {"type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious", "invert": false},
        "decoder": {"type": "Sequence", "decoders": [
            {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
            {"type": "ByteFallback"},
            {"type": "Fuse"}
        ]},
        "model": {
            "type": "BPE",
            "byte_fallback": true,
            "vocab": {
                "▁": 0, "ท": 1, "ี": 2, "่": 3, "ที": 4, "ที่": 5, "▁ที่": 6, "ไทย": 7
            },
            "merges": [
                ["ท", "ี"],
                ["ที", "่"],
                ["▁", "ที่"]
            ]
        },
        "added_tokens": []
    });
    let m_path = tmp.path().join("meta_like.json");
    fs::write(&m_path, serde_json::to_vec(&meta_like)?)?;
    let m_rep = run_thai_reachability(&m_path, &["ที่".to_owned(), " ที่".to_owned()])?;
    assert_eq!(m_rep.reachability.merge_format, "pair_array");
    assert_eq!(m_rep.reachability.metaspace_replacement, Some('▁'));
    assert_eq!(m_rep.reachability.directly_reachable_count, 6);
    assert_eq!(m_rep.reachability.unreachable_no_merge_rule_count, 1);
    assert_eq!(m_rep.reachability.sample_unreachable_no_merge_rule[0].token_id, 7);
    assert_eq!(m_rep.custom_traces[0].emitted_tokens[0].token_id, 5);
    assert_eq!(m_rep.custom_traces[1].emitted_tokens[0].token_id, 6);

    // 3. Sequence([Split(\p{L}+), Metaspace(prepend_scheme="always", split=true)]) must NOT
    // misclassify a Split-fragmented Thai token as Metaspace mid-word DirectlyReachable,
    // and must prepend `▁` to non-initial split chunks under `Always` + split on spaces.
    let seq_meta = serde_json::json!({
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": "\\p{L}+"}, "behavior": "Isolated", "invert": false},
                {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true}
            ]
        },
        "decoder": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true},
        "model": {
            "type": "BPE",
            "vocab": {
                "▁": 0, "ท": 1, "ี": 2, "่": 3, "▁ท": 4, "▁ี": 5, "▁่": 6,
                "▁ก": 7, "▁ข": 8, "ที": 9, "ที่": 10
            },
            "merges": [["ท", "ี"], ["ที", "่"]]
        },
        "added_tokens": []
    });
    let s_path = tmp.path().join("seq_meta.json");
    fs::write(&s_path, serde_json::to_vec(&seq_meta)?)?;
    let s_rep = run_thai_reachability(&s_path, &["1ก ข".to_owned()])?;
    assert_eq!(
        s_rep.reachability.sample_unreachable_pre_tokenizer_split[0].token_id,
        9,
        "Sequence([Split, Metaspace]) must classify split-severed 'ที' (9) before 'ที่' (10)"
    );
    assert_eq!(
        s_rep.reachability.sample_unreachable_pre_tokenizer_split[1].token_id,
        10,
        "Sequence([Split, Metaspace]) must classify split-severed 'ที่' (10) as UnreachablePreTokenizerSplit"
    );
    assert_eq!(s_rep.reachability.unreachable_pre_tokenizer_split_count, 2);
    let seq_chunks: Vec<&str> = s_rep.custom_traces[0]
        .pre_tokenizer_chunks
        .iter()
        .map(Box::as_ref)
        .collect();
    assert_eq!(seq_chunks, vec!["▁1", "▁ก", "▁ข"]);

    // 4. Direct ReachabilityConfusionMatrix verification across all 4 quadrants:
    let m_rows = 10_usize;
    let m_cols = 16_usize;
    let mut mat_w = vec![0.0_f32; m_rows * m_cols];
    for r in 0..m_rows {
        for c in 0..m_cols {
            mat_w[r * m_cols + c] = (((r * 17 + c * 5) % 11) as f32 - 5.0) * 0.1;
        }
    }
    for &dead_id in &[2_usize, 7, 9] {
        for c in 0..m_cols {
            mat_w[dead_id * m_cols + c] = 0.0;
        }
    }
    let mat_tok = serde_json::json!({
        "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true},
        "decoder": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true},
        "model": {
            "type": "BPE",
            "vocab": {
                "▁": 0, "en1": 1, "en2_dead": 2, "ก": 3, "ข": 4, "ค": 5, "▁ก": 6, "▁ค": 7,
                "ไม่มี": 8, "ไม่เคย": 9
            },
            "merges": [["▁", "ก"], ["▁", "ค"]]
        }
    });
    let mat_tok_path = tmp.path().join("mat_tok.json");
    fs::write(&mat_tok_path, serde_json::to_vec(&mat_tok)?)?;
    let mat_model_path = tmp.path().join("mat_model.safetensors");
    let mat_bytes: Vec<u8> = mat_w.iter().flat_map(|v| v.to_le_bytes()).collect();
    write_safetensors_fixture(
        &mat_model_path,
        &[("model.embed_tokens.weight", Dtype::F32, &[m_rows, m_cols], &mat_bytes)],
        &BTreeMap::new(),
    )?;
    // id 3..6 ('ก', 'ข', 'ค', '▁ก'): active & reachable (4); id 7 ('▁ค'): dead & reachable (1);
    // id 8 ('ไม่มี'): active & unreachable (1); id 9 ('ไม่เคย'): dead & unreachable (1).
    let mat_rep = run_thai_xray_with_traces(&mat_model_path, &mat_tok_path, &["ก ค".to_owned()])?;
    assert_eq!(mat_rep.reachability_matrix.active_reachable, 4);
    assert_eq!(mat_rep.reachability_matrix.active_unreachable, 1);
    assert_eq!(mat_rep.reachability_matrix.dead_reachable, 1);
    assert_eq!(mat_rep.reachability_matrix.dead_unreachable, 1);
    assert_eq!(mat_rep.custom_traces[0].emitted_tokens.len(), 2);
    Ok(())
}

fn to_gpt2_bytelevel_byte(b: u8) -> char {
    let direct = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
    if direct {
        return char::from(b);
    }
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
}
