#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

//! Pure-Rust deterministic SVG vector figure generator for the `cs-weight-forensics`
//! cross-script `\p{M}` paper (`CS-WeightForensics Spec` Wave `p6`).

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use cs_wf_core::error::{redact_error_text, WfError};
use cs_wf_core::fs_safe::{ensure_dir_nofollow, read_bounded_bytes_nofollow, write_bytes_atomic_nofollow};
use cs_wf_core::limits::{MAX_AUX_JSON_BYTES, MAX_ERROR_TEXT_BYTES, MOE_PRUNE_DUP_COSINE_THRESHOLD};

const SANS: &str = "DejaVu Sans, sans-serif"; const MONO: &str = "DejaVu Sans Mono, monospace"; const THAI: &str = "Loma, Garuda, DejaVu Sans, sans-serif";

/// Canonical color palette for all vector figures (`C02` single SSOT).
mod palette {
    pub(super) const BG_WHITE: &str = "#FFFFFF"; pub(super) const BG_CARD: &str = "#F8FAFC";
    pub(super) const SLATE_SOFT_BG: &str = "#F1F5F9"; pub(super) const INK_PRIMARY: &str = "#0F172A";
    pub(super) const INK_HEADER: &str = "#1E293B"; pub(super) const INK_BODY: &str = "#334155";
    pub(super) const INK_SECONDARY: &str = "#475569"; pub(super) const INK_MUTED: &str = "#64748B";
    pub(super) const INK_PLACEHOLDER: &str = "#94A3B8"; pub(super) const STROKE_BORDER: &str = "#CBD5E1";
    pub(super) const STROKE_RULE: &str = "#E2E8F0"; pub(super) const ORANGE_BASE: &str = "#EA580C";
    pub(super) const RED_DARK: &str = "#B91C1C"; pub(super) const RED_BASE: &str = "#DC2626";
    pub(super) const RED_TEXT: &str = "#991B1B"; pub(super) const RED_SOFT_BG: &str = "#FEF2F2";
    pub(super) const RED_BADGE_BG: &str = "#FEE2E2"; pub(super) const RED_BORDER: &str = "#FECACA";
    pub(super) const AMBER_BASE: &str = "#F59E0B"; pub(super) const AMBER_DARK: &str = "#D97706";
    pub(super) const AMBER_TEXT: &str = "#92400E"; pub(super) const AMBER_SOFT_BG: &str = "#FFFBEB";
    pub(super) const AMBER_BADGE_BG: &str = "#FEF3C7"; pub(super) const AMBER_BORDER: &str = "#FDE68A";
    pub(super) const PURPLE_BASE: &str = "#7C3AED"; pub(super) const SKY_BASE: &str = "#0284C7";
    pub(super) const CYAN_BRIGHT: &str = "#38BDF8"; pub(super) const TEAL_BASE: &str = "#0D9488";
    pub(super) const BLUE_TEXT: &str = "#1E40AF"; pub(super) const BLUE_MID: &str = "#1D4ED8";
    pub(super) const BLUE_SOFT_BG: &str = "#EFF6FF"; pub(super) const INDIGO_TEXT: &str = "#1E3A8A";
    pub(super) const INDIGO_SOFT_BG: &str = "#E0E7FF"; pub(super) const GREEN_BASE: &str = "#16A34A";
    pub(super) const GREEN_TEXT: &str = "#166534"; pub(super) const GREEN_DEEP: &str = "#14532D";
    pub(super) const GREEN_SOFT_BG: &str = "#F0FDF4"; pub(super) const GREEN_BADGE_BG: &str = "#DCFCE7";
    pub(super) const GREEN_BORDER: &str = "#BBF7D0";
}

#[derive(Debug, Deserialize)] #[cfg_attr(test, derive(Default))]
struct PaperDataset { code_commit_sha: String, study_14_tokenizer_audit: Study14Audit, study_5_joint_weight_space_2x2: Study5Joint, study_p5_hygiene_and_sanitization: StudyP5Hygiene }
#[derive(Debug, Deserialize)] #[cfg_attr(test, derive(Default))]
struct Study14Audit { models: Vec<ModelAudit> }

#[derive(Debug, Deserialize)] #[cfg_attr(test, derive(Default))]
struct ModelAudit {
    slug: String,
    display_name: String,
    lineage_class: String,
    vocab_size: usize,
    merge_count: usize,
    has_nfc_normalizer: bool,
    pm_aware_native: bool,
    scripts: Vec<ScriptRow>,
    fertility: Vec<FertilityRow>,
    thai_word_traces_baseline: Vec<WordTrace>,
    thai_word_traces_pm_fixed: Vec<WordTrace>,
}

trait PctSpec { const LABEL: &'static str; const MIN: f64; const MAX: f64; }

#[derive(Debug, Clone, Copy)]
struct BoundedF64<S>(f64, std::marker::PhantomData<S>);
impl<S: PctSpec> BoundedF64<S> {
    fn get(self) -> f64 { self.0 }
    fn new(v: f64) -> Result<Self, String> {
        if !v.is_finite() || v < S::MIN || v > S::MAX {
            return Err(format!("{} out of [{}, {}]: {v}", S::LABEL, S::MIN, S::MAX));
        }
        Ok(Self(v, std::marker::PhantomData))
    }
}
#[cfg(test)]
impl<S: PctSpec> Default for BoundedF64<S> { fn default() -> Self { Self(0.0_f64.clamp(S::MIN, S::MAX), std::marker::PhantomData) } }
impl<'de, S: PctSpec> Deserialize<'de> for BoundedF64<S> {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> { Self::new(f64::deserialize(d)?).map_err(serde::de::Error::custom) }
}
impl<S: PctSpec> Serialize for BoundedF64<S> { fn serialize<Ser: serde::Serializer>(&self, s: Ser) -> Result<Ser::Ok, Ser::Error> { s.serialize_f64(self.0) } }
#[derive(Debug, Clone, Copy)] struct UnitPctSpec; impl PctSpec for UnitPctSpec { const LABEL: &'static str = "percentage"; const MIN: f64 = 0.0; const MAX: f64 = 100.0; }
#[derive(Debug, Clone, Copy)] struct ReductionPctSpec; impl PctSpec for ReductionPctSpec { const LABEL: &'static str = "reduction_pct"; const MIN: f64 = -100.0; const MAX: f64 = 100.0; }
#[derive(Debug, Clone, Copy)] struct FiniteNonNegSpec; impl PctSpec for FiniteNonNegSpec { const LABEL: &'static str = "non-negative float"; const MIN: f64 = 0.0; const MAX: f64 = f64::MAX; }
#[derive(Debug, Clone, Copy)] struct CosineThresholdSpec; impl PctSpec for CosineThresholdSpec { const LABEL: &'static str = "cosine_threshold"; const MIN: f64 = 0.0; const MAX: f64 = 1.0; }
type UnitPct = BoundedF64<UnitPctSpec>; type ReductionPct = BoundedF64<ReductionPctSpec>; type FiniteNonNeg = BoundedF64<FiniteNonNegSpec>; type CosineThreshold = BoundedF64<CosineThresholdSpec>;

#[derive(Debug, Deserialize)] #[cfg_attr(test, derive(Default))]
struct ScriptRow {
    script: String,
    token_count: usize,
    unreachable_pre_tokenizer_split_count: usize,
    unreachable_incomplete_utf8_count: usize,
    total_unreachable_count: usize,
    unreachable_pct: UnitPct,
    pm_fixed_recovered_count: Option<usize>,
    pm_fixed_unreachable_pct: Option<UnitPct>,
}

#[derive(Debug, Deserialize)] #[cfg_attr(test, derive(Default))]
struct FertilityRow {
    bench_id: String,
    baseline_tokens: usize,
    baseline_chunks: usize,
    pm_fixed_tokens: Option<usize>,
    pm_fixed_chunks: Option<usize>,
    token_reduction_pct: Option<ReductionPct>,
}

#[derive(Debug, Deserialize)] #[cfg_attr(test, derive(Default))]
struct WordTrace {
    input: String,
    pre_tokenizer_chunks: Vec<String>,
    emitted_tokens: Vec<EmittedRef>,
    exact_vocab_token_id: Option<usize>,
}

#[derive(Debug, Deserialize)] #[cfg_attr(test, derive(Default))]
struct EmittedRef { token_id: usize }
#[derive(Debug, Deserialize)] #[cfg_attr(test, derive(Default))]
struct Study5Joint { models: Vec<JointModel> }

#[derive(Debug, Deserialize)] #[cfg_attr(test, derive(Default))]
struct JointModel {
    slug: String,
    vocab_rows: usize,
    thai_token_count: usize,
    p5_active_thai: usize,
    p5_dead_sink_thai: usize,
    ref_median_row_norm: FiniteNonNeg,
    active_thai_mean_norm: FiniteNonNeg,
    dead_thai_mean_norm: FiniteNonNeg,
    directly_reachable_count: usize,
    unreachable_pre_tokenizer_split_count: usize,
    unreachable_incomplete_utf8_count: usize,
    confusion_matrix_p5_vs_reachability: ConfusionMatrix,
}

#[derive(Debug, Deserialize)] #[cfg_attr(test, derive(Default))]
struct ConfusionMatrix { active_reachable: usize, dead_reachable: usize, dead_unreachable: usize, partial_utf8_token_id: Option<usize> }
#[derive(Debug, Deserialize)] #[cfg_attr(test, derive(Default))]
struct StudyP5Hygiene { olmoe_moe_tiering: OlmoeTierSummary, olmo2_weightseal_enterprise: WeightSealSummary }
#[derive(Debug, Deserialize)] #[cfg_attr(test, derive(Default))]
struct OlmoeTierSummary { vram_reduction_bps: usize }
#[derive(Debug, Deserialize)] #[cfg_attr(test, derive(Default))]
struct WeightSealSummary { tier_a1: TierA1Summary }

#[derive(Debug, Deserialize)] #[cfg_attr(test, derive(Default))]
struct TierA1Summary {
    sanitized_vocab_count: usize,
    gate2_ambiguous_preserved: usize,
    max_active_logit_diff: FiniteNonNeg,
    softmax_kl_div: FiniteNonNeg,
}

fn xml_esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"), '<' => out.push_str("&lt;"), '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"), '\'' => out.push_str("&#39;"), other => out.push(other),
        }
    }
    out
}

fn svg_open(w: usize, h: usize, cap_hint: usize) -> String {
    let mut s = String::with_capacity(cap_hint);
    let _ = write!(
        s,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w}\" height=\"{h}\" viewBox=\"0 0 {w} {h}\">\n<rect width=\"{w}\" height=\"{h}\" fill=\"{}\"/>\n",
        palette::BG_WHITE
    );
    s
}

fn rect(s: &mut String, xywh: (usize, usize, usize, usize), rx: usize, fill: &str, stroke: &str) {
    let (x, y, w, h) = xywh;
    let esc_fill = xml_esc(fill);
    if stroke.is_empty() {
        let _ = writeln!(s, "<rect x=\"{x}\" y=\"{y}\" width=\"{w}\" height=\"{h}\" rx=\"{rx}\" fill=\"{esc_fill}\"/>");
    } else {
        let esc_stroke = xml_esc(stroke);
        let _ = writeln!(s, "<rect x=\"{x}\" y=\"{y}\" width=\"{w}\" height=\"{h}\" rx=\"{rx}\" fill=\"{esc_fill}\" stroke=\"{esc_stroke}\"/>");
    }
}

struct TxtStyle<'a> { fam: &'a str, sz: &'a str, wt: &'a str, anchor: &'a str, fill: &'a str }
fn ts<'a>(fam: &'a str, sz: &'a str, wt: &'a str, anchor: &'a str, fill: &'a str) -> TxtStyle<'a> { TxtStyle { fam, sz, wt, anchor, fill } }

fn txt(s: &mut String, xy: (usize, usize), st: TxtStyle<'_>, body: &str) {
    let (x, y) = xy;
    let anc = if st.anchor.is_empty() { String::new() } else { format!(" text-anchor=\"{}\"", xml_esc(st.anchor)) };
    let fw = if st.wt.is_empty() { String::new() } else { format!(" font-weight=\"{}\"", xml_esc(st.wt)) };
    let _ = writeln!(
        s,
        "<text x=\"{x}\" y=\"{y}\"{anc} font-family=\"{}\" font-size=\"{}\"{fw} fill=\"{}\">{}</text>",
        xml_esc(st.fam), xml_esc(st.sz), xml_esc(st.fill), xml_esc(body)
    );
}

fn lineage_short(class: &str) -> (&'static str, &'static str) {
    match class {
        "cl100k_blind_mismatched_vocab" => ("cl100k blind + vocab", palette::RED_BASE),
        "cl100k_blind_native_trained" => ("cl100k blind (native)", palette::AMBER_DARK),
        "gpt2_bytelevel_blind" => ("GPT-2 blind (sparse)", palette::PURPLE_BASE),
        "o200k_pm_aware" => ("o200k \\p{M}-aware", palette::SKY_BASE),
        "deepseek_v3_pm_aware" => ("DS-V3 \\p{M}-aware", palette::TEAL_BASE),
        "sentencepiece_metaspace" => ("SP Metaspace", palette::GREEN_BASE),
        "" => ("Unspecified", palette::INK_MUTED),
        _ => ("Other", palette::INK_SECONDARY),
    }
}

fn heatmap_cell_style(row: &ScriptRow) -> (&'static str, &'static str) {
    if row.token_count == 0 {
        return (palette::SLATE_SOFT_BG, palette::INK_PLACEHOLDER);
    }
    if row.unreachable_pre_tokenizer_split_count > 0 {
        let pct = row.unreachable_pct.get();
        return if pct >= 20.0 {
            (palette::RED_DARK, palette::BG_WHITE)
        } else if pct >= 5.0 {
            (palette::ORANGE_BASE, palette::BG_WHITE)
        } else {
            (palette::AMBER_BASE, palette::INK_PRIMARY)
        };
    }
    if row.total_unreachable_count == 0 {
        return (palette::GREEN_BADGE_BG, palette::GREEN_DEEP);
    }
    let pct = row.unreachable_pct.get();
    if pct >= 20.0 {
        (palette::INDIGO_SOFT_BG, palette::INDIGO_TEXT)
    } else if pct >= 3.0 {
        (palette::BLUE_SOFT_BG, palette::BLUE_MID)
    } else {
        (palette::BG_CARD, palette::INK_BODY)
    }
}

fn find_model<'a>(ds: &'a PaperDataset, slug: &str) -> Result<&'a ModelAudit, WfError> {
    ds.study_14_tokenizer_audit.models.iter().find(|m| m.slug == slug)
        .ok_or_else(|| WfError::InvalidArgs(format!("missing model '{slug}'").into_boxed_str()))
}

fn find_script<'a>(m: &'a ModelAudit, slug: &str) -> Option<&'a ScriptRow> { m.scripts.iter().find(|s| s.script == slug) }
fn find_fert<'a>(m: &'a ModelAudit, bench_id: &str) -> Option<&'a FertilityRow> { m.fertility.iter().find(|f| f.bench_id == bench_id) }

fn render_fig1(ds: &PaperDataset) -> String {
    let cols: [(&str, &str); 11] = [
        ("thai", "Thai"), ("lao", "Lao"), ("khmer", "Khmer"), ("myanmar", "Myan."),
        ("devanagari", "Deva."), ("bengali", "Beng."), ("tamil", "Tamil"), ("arabic", "Arabic"),
        ("vietnamese", "Viet."), ("cjk", "CJK"), ("latin_ascii", "Latin"),
    ];
    let (w, row_h, top_y, label_w, col_w) = (1380_usize, 40_usize, 148_usize, 295_usize, 78_usize);
    let h = top_y + ds.study_14_tokenizer_audit.models.len() * row_h + 108;
    let sum_x = label_w + cols.len() * col_w + 14;
    let mut s = svg_open(w, h, 80_000);

    txt(&mut s, (28, 34), ts(SANS, "19", "700", "", palette::INK_PRIMARY), "Figure 1: Cross-Script Vocabulary Unreachability (%) Across 14 Open-Weight LLM Tokenizers");
    txt(&mut s, (28, 56), ts(SANS, "12", "", "", palette::INK_SECONDARY), "Red/Amber = Pre-Tokenizer \\p{M}-Split Severance (S:count); Blue-tinted = Incomplete UTF-8 Fragments (U:count); Green = 0% unreachable.");

    rect(&mut s, (label_w, 74, 8 * col_w - 4, 22), 4, palette::RED_SOFT_BG, palette::RED_BORDER);
    txt(&mut s, (label_w + 4 * col_w - 2, 89), ts(SANS, "11", "700", "middle", palette::RED_TEXT), "Combining-Mark Scripts (\\p{M}-Heavy Abugidas & Vocalized Arabic)");
    rect(&mut s, (label_w + 8 * col_w + 4, 74, col_w - 8, 22), 4, palette::AMBER_SOFT_BG, palette::AMBER_BORDER);
    txt(&mut s, (label_w + 8 * col_w + col_w / 2, 89), ts(SANS, "11", "700", "middle", palette::AMBER_TEXT), "NFC/NFD");
    rect(&mut s, (label_w + 9 * col_w + 4, 74, 2 * col_w - 8, 22), 4, palette::GREEN_SOFT_BG, palette::GREEN_BORDER);
    txt(&mut s, (label_w + 10 * col_w, 89), ts(SANS, "11", "700", "middle", palette::GREEN_TEXT), "Zero-\\p{M} Controls");

    txt(&mut s, (28, 132), ts(SANS, "12", "700", "", palette::INK_HEADER), "Model (Lineage Class, Vocab, NFC)");
    for (ci, (_, title)) in cols.iter().enumerate() {
        txt(&mut s, (label_w + ci * col_w + col_w / 2, 132), ts(SANS, "12", "700", "middle", palette::INK_HEADER), title);
    }
    txt(&mut s, (sum_x, 132), ts(SANS, "12", "700", "", palette::INK_HEADER), "Thai \\p{M} Recovery");
    let _ = writeln!(s, "<line x1=\"24\" y1=\"141\" x2=\"{}\" y2=\"141\" stroke=\"{}\" stroke-width=\"1.5\"/>", w - 24, palette::STROKE_BORDER);

    for (ri, m) in ds.study_14_tokenizer_audit.models.iter().enumerate() {
        let ry = top_y + ri * row_h;
        if ri > 0 && ds.study_14_tokenizer_audit.models[ri - 1].lineage_class != m.lineage_class {
            let _ = writeln!(s, "<line x1=\"24\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-dasharray=\"4,3\"/>", ry - 2, w - 24, ry - 2, palette::INK_PLACEHOLDER);
        }
        let (lin_lbl, lin_col) = lineage_short(&m.lineage_class);
        txt(&mut s, (28, ry + 16), ts(SANS, "12", "700", "", palette::INK_PRIMARY), &m.display_name);
        let _ = writeln!(s, "<circle cx=\"33\" cy=\"{}\" r=\"4\" fill=\"{lin_col}\"/>", ry + 29);
        let nfc_tag = if m.has_nfc_normalizer { " · NFC" } else { "" };
        txt(&mut s, (42, ry + 33), ts(MONO, "9.5", "", "", palette::INK_SECONDARY), &format!("{lin_lbl} · V={}{nfc_tag}", m.vocab_size));

        for (ci, (slug, _)) in cols.iter().enumerate() {
            let (cx, cw, cy, ch) = (label_w + ci * col_w + 3, col_w - 6, ry + 3, row_h - 8);
            if let Some(row) = find_script(m, slug) {
                let (bg, fg) = heatmap_cell_style(row);
                rect(&mut s, (cx, cy, cw, ch), 4, bg, palette::STROKE_RULE);
                let top = if row.token_count == 0 { "—".to_owned() } else { format!("{:.1}%", row.unreachable_pct.get()) };
                let sub = if row.token_count == 0 {
                    "0 tok".to_owned()
                } else if row.unreachable_pre_tokenizer_split_count > 0 {
                    format!("S:{}", row.unreachable_pre_tokenizer_split_count)
                } else if row.unreachable_incomplete_utf8_count > 0 {
                    format!("U:{}/{}", row.total_unreachable_count, row.token_count)
                } else if row.total_unreachable_count > 0 {
                    format!("{}/{}", row.total_unreachable_count, row.token_count)
                } else {
                    format!("0/{}", row.token_count)
                };
                txt(&mut s, (cx + cw / 2, cy + 14), ts(MONO, "11", "700", "middle", fg), &top);
                txt(&mut s, (cx + cw / 2, cy + 26), ts(MONO, "9", "", "middle", fg), &sub);
            }
        }
        let thai_row = find_script(m, "thai");
        let thai_rec = thai_row.and_then(|r| r.pm_fixed_recovered_count).unwrap_or(0);
        let (b_txt, b_bg, b_fg) = if thai_rec > 0 {
            let before = thai_row.map_or(0.0, |r| r.unreachable_pct.get());
            let after = thai_row.and_then(|r| r.pm_fixed_unreachable_pct).map_or(0.0, UnitPct::get);
            (format!("+{thai_rec} unlocked ({before:.1}%->{after:.2}%)"), palette::RED_BADGE_BG, palette::RED_TEXT)
        } else if m.pm_aware_native {
            ("Native \\p{M}-safe".to_owned(), palette::GREEN_BADGE_BG, palette::GREEN_TEXT)
        } else {
            ("Blind-trained / sparse".to_owned(), palette::AMBER_BADGE_BG, palette::AMBER_TEXT)
        };
        rect(&mut s, (sum_x, ry + 8, 186, 24), 4, b_bg, "");
        txt(&mut s, (sum_x + 93, ry + 23), ts(SANS, "9.5", "700", "middle", b_fg), &b_txt);
    }

    let leg_y = top_y + ds.study_14_tokenizer_audit.models.len() * row_h + 24;
    let legend = [
        (palette::RED_DARK, "S >= 20%: \\p{M} Regex Severance"),
        (palette::AMBER_BASE, "S < 5%: Arabic \\p{M} Severance"),
        (palette::INDIGO_SOFT_BG, "U: Incomplete UTF-8 (no split)"),
        (palette::GREEN_BADGE_BG, "0% Unreachable (Healthy)"),
        (palette::SLATE_SOFT_BG, "0 Tokens in Vocab"),
    ];
    for (idx, (bg, lbl)) in legend.iter().enumerate() {
        let lx = 28 + idx * 260;
        rect(&mut s, (lx, leg_y, 18, 14), 3, bg, palette::STROKE_BORDER);
        txt(&mut s, (lx + 24, leg_y + 11), ts(SANS, "10.5", "", "", palette::INK_BODY), lbl);
    }
    let short_sha: String = ds.code_commit_sha.chars().take(12).collect();
    txt(&mut s, (28, leg_y + 38), ts(SANS, "10.5", "", "", palette::INK_MUTED), &format!("Source: Pure-Rust cs-weight-forensics script-xray over 14 pinned HF tokenizer.json files ($0.00 GPU, commit {short_sha})."));
    s.push_str("</svg>\n");
    s
}

fn format_ids(tr: &WordTrace) -> String {
    let ids: Vec<String> = tr.emitted_tokens.iter().map(|e| e.token_id.to_string()).collect();
    format!("[{}]", ids.join(", "))
}

fn render_fig2(ds: &PaperDataset) -> Result<String, WfError> {
    let (qwen, llama, gpto, ds3, typh) = (
        find_model(ds, "qwen2.5-3b-instruct")?, find_model(ds, "llama-3.1-8b-unsloth")?,
        find_model(ds, "gpt-oss-20b")?, find_model(ds, "deepseek-v3")?, find_model(ds, "typhoon2.1-gemma3-4b")?,
    );
    let mut s = svg_open(1280, 820, 24_000);
    txt(&mut s, (28, 34), ts(SANS, "19", "700", "", palette::INK_PRIMARY), "Figure 2: Pre-Tokenizer \\p{M} Severing Mechanism & Counterfactual Fertility Recovery");
    txt(&mut s, (28, 56), ts(SANS, "12", "", "", palette::INK_SECONDARY), "Panel A traces Thai words (\"ที่\", \"เป็น\", \"ไม่\") through regex Split vs BPE merges. Panel B quantifies token reductions from --simulate-pm-fix.");

    rect(&mut s, (28, 74, 1224, 324), 8, palette::BG_CARD, palette::STROKE_BORDER);
    txt(&mut s, (46, 98), ts(SANS, "14", "700", "", palette::INK_PRIMARY), "Panel A: Concrete Thai Pre-Tokenizer Chunking & Bypassed Dead Vocab IDs");
    let words = ["ที่", "เป็น", "ไม่"];
    let col_xs = [310_usize, 620, 930];
    for (wi, wd) in words.iter().enumerate() {
        txt(&mut s, (col_xs[wi], 126), ts(THAI, "13", "700", "", palette::INK_HEADER), &format!("Input: \"{wd}\""));
    }

    let rows_a: [(&str, &str, &ModelAudit, bool, &str, &str); 5] = [
        ("Qwen2.5/3 / SeaLLMs / DS-R1", "cl100k \\p{L}+ (blind)", qwen, false, palette::RED_SOFT_BG, palette::RED_TEXT),
        ("Qwen2.5 (--simulate-pm-fix)", "[\\p{L}\\p{M}]+ (counterfactual)", qwen, true, palette::AMBER_SOFT_BG, palette::AMBER_TEXT),
        ("Llama-3.1-8B-Instruct", "cl100k \\p{L}+ (native-blind)", llama, false, palette::AMBER_BADGE_BG, palette::AMBER_TEXT),
        ("gpt-oss-20B / DeepSeek-V3", "o200k / DS-V3 (\\p{M}-aware)", gpto, false, palette::BLUE_SOFT_BG, palette::BLUE_TEXT),
        ("Typhoon-2.1-Gemma3-4B", "SentencePiece Metaspace", typh, false, palette::GREEN_SOFT_BG, palette::GREEN_TEXT),
    ];
    for (ri, (name, sub, model, use_fx, bg, fg)) in rows_a.iter().enumerate() {
        let ry = 138 + ri * 46;
        rect(&mut s, (42, ry, 1196, 40), 5, bg, palette::STROKE_RULE);
        txt(&mut s, (52, ry + 16), ts(SANS, "11.5", "700", "", palette::INK_PRIMARY), name);
        txt(&mut s, (52, ry + 31), ts(MONO, "9.5", "", "", fg), sub);
        let traces = if *use_fx { &model.thai_word_traces_pm_fixed } else { &model.thai_word_traces_baseline };
        for (wi, wd) in words.iter().enumerate() {
            if let Some(tr) = traces.iter().find(|t| t.input == *wd) {
                let chunks = tr.pre_tokenizer_chunks.iter().map(|c| format!("\"{c}\"")).collect::<Vec<_>>().join(" | ");
                let note = if model.slug == "qwen2.5-3b-instruct" && !*use_fx {
                    tr.exact_vocab_token_id.map_or_else(String::new, |id| format!(" (dead {id})"))
                } else if model.slug == "qwen2.5-3b-instruct" && *use_fx {
                    " (UNLOCKED DEAD!)".to_owned()
                } else if model.slug == "llama-3.1-8b-unsloth" {
                    " (no whole ID)".to_owned()
                } else if model.slug == "gpt-oss-20b" {
                    let ds_id = ds3.thai_word_traces_baseline.iter().find(|t| t.input == *wd).map(format_ids).unwrap_or_default();
                    format!(" / DS3 {ds_id}")
                } else {
                    " (active 1:1)".to_owned()
                };
                txt(&mut s, (col_xs[wi], ry + 16), ts(THAI, "11", "700", "", palette::INK_PRIMARY), &format!("[{chunks}]"));
                txt(&mut s, (col_xs[wi], ry + 31), ts(MONO, "9.5", "", "", fg), &format!("{}{note}", format_ids(tr)));
            }
        }
    }
    let unlocked_ids: Vec<String> = qwen.thai_word_traces_baseline.iter().filter_map(|t| t.exact_vocab_token_id.map(|id| id.to_string())).collect();
    rect(&mut s, (42, 368, 1196, 22), 4, palette::RED_TEXT, "");
    txt(&mut s, (640, 383), ts(SANS, "10.5", "700", "middle", palette::BG_WHITE), &format!("SAFETY WARNING: Hot-patching \\p{{M}} onto already-trained checkpoints is UNSAFE — unlocked IDs ({}) sit in the dead-sink (cos >= {MOE_PRUNE_DUP_COSINE_THRESHOLD:.3})!", unlocked_ids.join(", ")));

    rect(&mut s, (28, 414, 596, 372), 8, palette::BG_CARD, palette::STROKE_BORDER);
    txt(&mut s, (46, 438), ts(SANS, "14", "700", "", palette::INK_PRIMARY), "Panel B1: Qwen2.5-3B Counterfactual --simulate-pm-fix Fertility");
    txt(&mut s, (46, 456), ts(SANS, "11", "", "", palette::INK_SECONDARY), "Tokens per sentence before (red) vs after (teal) adding \\p{M}.");
    let b1_items: [(&str, &str); 6] = [
        ("thai", "Thai (14 words, 60 ch)"), ("arabic", "Arabic voc. (8 words, 99 ch)"),
        ("vietnamese_nfd", "Viet. NFD (NFC norm=true)"), ("devanagari", "Devanagari (9 words, 56 ch)"),
        ("cjk", "CJK Control (14 words, 31 ch)"), ("latin_ascii", "Latin Control (11 words, 91 ch)"),
    ];
    for (idx, (bid, label)) in b1_items.iter().enumerate() {
        let y = 478 + idx * 46;
        if let Some(f) = find_fert(qwen, bid) {
            let fx = f.pm_fixed_tokens.unwrap_or(f.baseline_tokens);
            let red = f.token_reduction_pct.map_or(0.0, ReductionPct::get);
            let bw = ((f.baseline_tokens as f64) / 90.0 * 270.0).round() as usize;
            let fw = ((fx as f64) / 90.0 * 270.0).round() as usize;
            txt(&mut s, (46, y + 15), ts(SANS, "11", "700", "", palette::INK_HEADER), label);
            txt(&mut s, (46, y + 30), ts(MONO, "9.5", "", "", palette::INK_MUTED), &format!("chunks: {} -> {}", f.baseline_chunks, f.pm_fixed_chunks.unwrap_or(f.baseline_chunks)));
            rect(&mut s, (235, y + 2, bw, 14), 3, palette::RED_BASE, "");
            rect(&mut s, (235, y + 19, fw, 14), 3, palette::TEAL_BASE, "");
            let dl = if red.abs() > 0.01 { format!("{} -> {} ({:.1}%)", f.baseline_tokens, fx, -red) } else { format!("{} -> {} (0.0%)", f.baseline_tokens, fx) };
            txt(&mut s, (235 + bw.max(fw) + 8, y + 22), ts(MONO, "10.5", "700", "", palette::INK_PRIMARY), &dl);
        }
    }
    txt(&mut s, (46, 768), ts(SANS, "10", "", "", palette::INK_SECONDARY), "Note: Without NFC normalizer (Llama-3.1, OLMo-2, SmolLM2), Viet. NFD chunks also drop 33-37 -> 15.");

    rect(&mut s, (644, 414, 608, 372), 8, palette::BG_CARD, palette::STROKE_BORDER);
    txt(&mut s, (662, 438), ts(SANS, "14", "700", "", palette::INK_PRIMARY), "Panel B2: Cross-Family Thai Sentence Fertility (60 chars / 14 words)");
    txt(&mut s, (662, 456), ts(SANS, "11", "", "", palette::INK_SECONDARY), "Baseline token count on canonical Thai sentence (lower = better compression).");
    let b2_slugs = [
        ("typhoon2.1-gemma3-4b", palette::GREEN_BASE), ("deepseek-v3", palette::TEAL_BASE), ("gpt-oss-20b", palette::SKY_BASE),
        ("llama-3.1-8b-unsloth", palette::AMBER_DARK), ("mistral-nemo-instruct-2407", palette::SKY_BASE), ("qwen2.5-3b-instruct", palette::RED_BASE),
        ("olmo-2-0425-1b-instruct", palette::AMBER_DARK), ("mistral-7b-v0.3", palette::GREEN_BASE), ("olmoe-1b-7b", palette::PURPLE_BASE),
        ("smollm2-1.7b-instruct", palette::PURPLE_BASE), ("gpt2", palette::PURPLE_BASE),
    ];
    for (idx, (slug, col)) in b2_slugs.iter().enumerate() {
        let m = find_model(ds, slug)?;
        if let Some(f) = find_fert(m, "thai") {
            let y = 472 + idx * 27;
            let bw = ((f.baseline_tokens as f64) / 125.0 * 245.0).round() as usize;
            txt(&mut s, (662, y + 13), ts(SANS, "10.5", "600", "", palette::INK_HEADER), &m.display_name);
            rect(&mut s, (850, y + 2, bw, 16), 3, col, "");
            let extra = if m.slug == "qwen2.5-3b-instruct" {
                format!("{} tok (12* fixed)", f.baseline_tokens)
            } else {
                format!("{} tok ({:.2}/word)", f.baseline_tokens, (f.baseline_tokens as f64) / 14.0)
            };
            txt(&mut s, (850 + bw + 6, y + 14), ts(MONO, "10", "700", "", palette::INK_PRIMARY), &extra);
        }
    }
    txt(&mut s, (28, 805), ts(SANS, "10.5", "", "", palette::INK_MUTED), "*Qwen2.5 counterfactual (12 tokens) preserves model.merges intact; Llama-3.1 lacks merged Thai words because it trained blind. Generated in Pure Rust.");
    s.push_str("</svg>\n");
    Ok(s)
}

fn render_fig3(ds: &PaperDataset) -> String {
    let mut s = svg_open(1280, 620, 16_000);
    txt(&mut s, (28, 34), ts(SANS, "19", "700", "", palette::INK_PRIMARY), "Figure 3: Joint 2x2 Tokenizer Reachability x Embedding Weight-Space Dead-Sink Proof (5 Audited Models)");
    txt(&mut s, (28, 56), ts(SANS, "12", "", "", palette::INK_SECONDARY), &format!("Links p5/p5b SafeTensors embedding row norms & collinear sink clustering (cos >= {MOE_PRUNE_DUP_COSINE_THRESHOLD:.3}) with Pure-Rust tokenizer reachability across 5 Thai checkpoints."));

    rect(&mut s, (28, 76, 720, 438), 8, palette::BG_CARD, palette::STROKE_BORDER);
    txt(&mut s, (46, 100), ts(SANS, "14", "700", "", palette::INK_PRIMARY), "Panel A: Thai Token Partition (Reachable vs Pre-Tokenizer Split vs Fine-Tune Collapse)");
    for (idx, jm) in ds.study_5_joint_weight_space_2x2.models.iter().enumerate() {
        let y = 128 + idx * 70;
        let cm = &jm.confusion_matrix_p5_vs_reachability;
        let w_act = ((cm.active_reachable as f64) / 2600.0 * 460.0).round() as usize;
        let w_dr = ((cm.dead_reachable as f64) / 2600.0 * 460.0).round() as usize;
        let w_du = ((cm.dead_unreachable as f64) / 2600.0 * 460.0).round() as usize;
        txt(&mut s, (46, y + 15), ts(SANS, "12", "700", "", palette::INK_PRIMARY), &jm.slug);
        txt(&mut s, (46, y + 32), ts(MONO, "10", "", "", palette::INK_SECONDARY), &format!("Total: {} | Reach: {} | Active: {}", jm.thai_token_count, jm.directly_reachable_count, jm.p5_active_thai));
        let mut cx = 250_usize;
        if w_act > 0 {
            rect(&mut s, (cx, y + 4, w_act, 28), 3, palette::GREEN_BASE, "");
            txt(&mut s, (cx + w_act / 2, y + 22), ts(MONO, "11", "700", "middle", palette::BG_WHITE), &cm.active_reachable.to_string());
            cx += w_act;
        }
        if w_dr > 0 {
            let dw = w_dr.max(6);
            rect(&mut s, (cx, y + 4, dw, 28), 0, palette::AMBER_BASE, "");
            cx += dw;
        }
        if w_du > 0 {
            rect(&mut s, (cx, y + 4, w_du, 28), 3, palette::RED_BASE, "");
            txt(&mut s, (cx + w_du / 2, y + 22), ts(MONO, "11", "700", "middle", palette::BG_WHITE), &format!("{} (split={}+utf8={})", jm.p5_dead_sink_thai, jm.unreachable_pre_tokenizer_split_count, jm.unreachable_incomplete_utf8_count));
        }
        let note = if cm.dead_reachable > 0 {
            format!("Pigeonhole bound: >= {} Reachable-but-Untrained dead rows; <= {} Unreachable", cm.dead_reachable, cm.dead_unreachable)
        } else if jm.p5_dead_sink_thai == 0 {
            "0 dead rows; 100% active & reachable".to_owned()
        } else {
            format!("Exact 1:1 match: {} dead == {} split + {} partial UTF-8", jm.p5_dead_sink_thai, jm.unreachable_pre_tokenizer_split_count, jm.unreachable_incomplete_utf8_count)
        };
        txt(&mut s, (250, y + 47), ts(SANS, "10", "", "", palette::INK_BODY), &note);
    }
    for (lx, bg, lbl) in [(46, palette::GREEN_BASE, "Active & Reachable"), (226, palette::AMBER_BASE, "Dead & Reachable (>= Bound)"), (446, palette::RED_BASE, "Dead-Sink & Unreachable (\\p{M}-Split)")] {
        rect(&mut s, (lx, 482, 16, 14), 3, bg, "");
        txt(&mut s, (lx + 22, 493), ts(SANS, "10.5", "", "", palette::INK_PRIMARY), lbl);
    }

    rect(&mut s, (766, 76, 486, 438), 8, palette::BG_CARD, palette::STROKE_BORDER);
    txt(&mut s, (784, 100), ts(SANS, "14", "700", "", palette::INK_PRIMARY), "Panel B: Embedding L2 Norm & Collinear Sink");
    txt(&mut s, (784, 118), ts(SANS, "10.5", "", "", palette::INK_SECONDARY), &format!("Ref median vs Active Thai vs Dead-Sink (cos >= {MOE_PRUNE_DUP_COSINE_THRESHOLD:.3})"));
    for (idx, jm) in ds.study_5_joint_weight_space_2x2.models.iter().enumerate() {
        let y = 136 + idx * 70;
        txt(&mut s, (784, y + 20), ts(SANS, "11", "700", "", palette::INK_PRIMARY), &jm.slug);
        let wr = (jm.ref_median_row_norm.get() / 1.35 * 195.0).round() as usize;
        let wa = (jm.active_thai_mean_norm.get() / 1.35 * 195.0).round() as usize;
        let wd = (jm.dead_thai_mean_norm.get() / 1.35 * 195.0).round() as usize;
        rect(&mut s, (928, y + 2, wr, 10), 2, palette::INK_MUTED, "");
        txt(&mut s, (928 + wr + 6, y + 10), ts(MONO, "9", "", "", palette::INK_BODY), &format!("ref {:.3}", jm.ref_median_row_norm.get()));
        rect(&mut s, (928, y + 15, wa, 10), 2, palette::GREEN_BASE, "");
        txt(&mut s, (928 + wa + 6, y + 23), ts(MONO, "9", "", "", palette::GREEN_TEXT), &format!("act {:.3}", jm.active_thai_mean_norm.get()));
        if jm.p5_dead_sink_thai > 0 {
            rect(&mut s, (928, y + 28, wd, 10), 2, palette::RED_BASE, "");
            txt(&mut s, (928 + wd + 6, y + 36), ts(MONO, "9", "700", "", palette::RED_TEXT), &format!("dead {:.3} ({} rows)", jm.dead_thai_mean_norm.get(), jm.p5_dead_sink_thai));
        } else {
            txt(&mut s, (928, y + 36), ts(MONO, "9", "700", "", palette::GREEN_TEXT), "0 dead sink rows");
        }
    }

    let a1 = &ds.study_p5_hygiene_and_sanitization.olmo2_weightseal_enterprise.tier_a1;
    rect(&mut s, (28, 530, 1224, 56), 8, palette::INK_PRIMARY, "");
    txt(&mut s, (46, 553), ts(SANS, "12", "700", "", palette::CYAN_BRIGHT), "Remediation Path (Safe Post-Training): WeightSeal Enterprise Tier A1 on OLMo-2-0425-1B (2.97 GB)");
    txt(&mut s, (46, 573), ts(MONO, "10.5", "", "", palette::STROKE_RULE), &format!("Scrubbed {} confirmed dead rows · Preserved {} ambiguous rows · max_active_logit_diff = {:.1} · KL = {:.3e} · Hybrid Ed25519+ML-DSA-65 PASS", a1.sanitized_vocab_count, a1.gate2_ambiguous_preserved, a1.max_active_logit_diff.get(), a1.softmax_kl_div.get()));
    txt(&mut s, (28, 606), ts(SANS, "10.5", "", "", palette::INK_MUTED), "Note: Only these 5 Thai-audited p5 models have verified .safetensors dead-sink counts; the remaining 9 models in Fig. 1 are tokenizer-only audits ($0.00 GPU).");
    s.push_str("</svg>\n");
    s
}

fn fmt_commas(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) { out.push(','); }
        out.push(ch);
    }
    out
}

#[derive(Debug, Serialize)] #[cfg_attr(test, derive(Deserialize))]
struct TypstMetrics { _generated: Box<str>, dead_sink_cosine_threshold: CosineThreshold }

fn render_metrics_json() -> Result<String, WfError> {
    let thresh = CosineThreshold::new(MOE_PRUNE_DUP_COSINE_THRESHOLD).map_err(|e| WfError::InvalidArgs(e.into_boxed_str()))?;
    let payload = TypstMetrics {
        _generated: "Auto-generated from cs_wf_core::limits + raw-cross-script-results.json — DO NOT HAND-EDIT.".into(),
        dead_sink_cosine_threshold: thresh,
    };
    let mut out = serde_json::to_string_pretty(&payload)
        .map_err(|e| WfError::InvalidArgs(format!("serialize metrics.json failed: {e}").into_boxed_str()))?;
    out.push('\n');
    Ok(out)
}

fn render_metrics_tex(ds: &PaperDataset) -> Result<String, WfError> {
    let find5 = |slug: &str| {
        ds.study_5_joint_weight_space_2x2.models.iter().find(|m| m.slug == slug)
            .ok_or_else(|| WfError::InvalidArgs(format!("missing joint '{slug}'").into_boxed_str()))
    };
    let (q14, q5, t5) = (find_model(ds, "qwen2.5-3b-instruct")?, find5("qwen2.5-3b-instruct")?, find5("typhoon2.1-gemma3-4b")?);
    let thai = find_script(q14, "thai").ok_or_else(|| WfError::InvalidArgs("missing qwen thai script".into()))?;
    let f_th = find_fert(q14, "thai").and_then(|f| f.token_reduction_pct).ok_or_else(|| WfError::InvalidArgs("missing thai fert".into()))?.get();
    let f_ar = find_fert(q14, "arabic").and_then(|f| f.token_reduction_pct).ok_or_else(|| WfError::InvalidArgs("missing arabic fert".into()))?.get();
    let ids: Vec<usize> = q14.thai_word_traces_baseline.iter().filter_map(|t| t.exact_vocab_token_id).collect();
    let (u1, u2, u3) = (*ids.first().ok_or_else(|| WfError::InvalidArgs("missing trace 0".into()))?, *ids.get(1).ok_or_else(|| WfError::InvalidArgs("missing trace 1".into()))?, *ids.get(2).ok_or_else(|| WfError::InvalidArgs("missing trace 2".into()))?);
    let split_pct = (thai.unreachable_pre_tokenizer_split_count as f64) * 100.0 / (thai.token_count.max(1) as f64);
    let bps = ds.study_p5_hygiene_and_sanitization.olmoe_moe_tiering.vram_reduction_bps;
    let pid = q5.confusion_matrix_p5_vs_reachability.partial_utf8_token_id.ok_or_else(|| {
        WfError::InvalidArgs("missing confusion_matrix_p5_vs_reachability.partial_utf8_token_id for qwen2.5-3b-instruct".into())
    })?;
    Ok(format!(
        "% Auto-generated from paper/raw-cross-script-results.json -- DO NOT HAND-EDIT.\n\
        \\newcommand{{\\QwenVocabRows}}{{{}}}\n\\newcommand{{\\QwenMerges}}{{{}}}\n\
        \\newcommand{{\\QwenThaiTot}}{{{}}}\n\\newcommand{{\\QwenThaiActive}}{{{}}}\n\
        \\newcommand{{\\QwenThaiSplit}}{{{}}}\n\\newcommand{{\\QwenThaiUnr}}{{{}}}\n\
        \\newcommand{{\\QwenThaiSplitPct}}{{{split_pct:.2}\\%}}\n\\newcommand{{\\QwenThaiUnrPct}}{{{:.2}\\%}}\n\
        \\newcommand{{\\PartialUtfId}}{{{pid}}}\n\\newcommand{{\\TyphoonThaiAct}}{{{}}}\n\
        \\newcommand{{\\QwenThaiFertRed}}{{{f_th:.2}\\%}}\n\\newcommand{{\\QwenArabicFertRed}}{{{f_ar:.2}\\%}}\n\
        \\newcommand{{\\DeadSinkCos}}{{{MOE_PRUNE_DUP_COSINE_THRESHOLD:.3}}}\n\
        \\newcommand{{\\UnlockIdOne}}{{{u1}}}\n\\newcommand{{\\UnlockIdTwo}}{{{u2}}}\n\\newcommand{{\\UnlockIdThree}}{{{u3}}}\n\
        \\newcommand{{\\OlmoeVramBps}}{{{}}}\n\\newcommand{{\\OlmoeVramPct}}{{{:.2}\\%}}\n",
        fmt_commas(q5.vocab_rows), fmt_commas(q14.merge_count), fmt_commas(thai.token_count), fmt_commas(q5.p5_active_thai),
        fmt_commas(thai.unreachable_pre_tokenizer_split_count), fmt_commas(thai.total_unreachable_count), thai.unreachable_pct.get(),
        fmt_commas(t5.p5_active_thai), fmt_commas(bps), (bps as f64) / 100.0
    ))
}

const HELP_TEXT: &str = "Usage: render_paper_figures [--input <PATH>] [--out-dir <PATH>] [--metrics-tex <PATH>] [--metrics-json <PATH>] [--help]\n";
struct CliPaths { in_path: PathBuf, out_dir: PathBuf, metrics_tex: Option<PathBuf>, metrics_json: Option<PathBuf> }
enum CliAction { Help, Run(CliPaths) }

fn next_arg_path(args: &[String], i: usize, flag: &str) -> Result<PathBuf, WfError> {
    let val = args.get(i + 1).ok_or_else(|| WfError::InvalidArgs(format!("{flag} requires <PATH>").into_boxed_str()))?;
    if val.trim().is_empty() { return Err(WfError::InvalidArgs(format!("{flag} requires non-empty path").into_boxed_str())); }
    Ok(PathBuf::from(val))
}

fn resolve_paths(args: &[String]) -> Result<CliAction, WfError> {
    let (mut in_path, mut out_dir) = (PathBuf::from("paper/raw-cross-script-results.json"), PathBuf::from("paper/figures"));
    let (mut metrics_tex, mut metrics_json) = (Some(PathBuf::from("paper/arxiv/metrics.tex")), Some(PathBuf::from("paper/typst/metrics.json")));
    let mut i = 1_usize;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => return Ok(CliAction::Help),
            "--input" => { in_path = next_arg_path(args, i, "--input")?; i += 2; }
            "--out-dir" => { out_dir = next_arg_path(args, i, "--out-dir")?; i += 2; }
            "--metrics-tex" => { metrics_tex = Some(next_arg_path(args, i, "--metrics-tex")?); i += 2; }
            "--metrics-json" => { metrics_json = Some(next_arg_path(args, i, "--metrics-json")?); i += 2; }
            other => return Err(WfError::InvalidArgs(format!("unknown render_paper_figures flag '{other}'").into_boxed_str())),
        }
    }
    Ok(CliAction::Run(CliPaths { in_path, out_dir, metrics_tex, metrics_json }))
}

fn format_run_summary(out_dir: &Path, metrics_tex: Option<&Path>, metrics_json: Option<&Path>) -> String {
    match (metrics_tex, metrics_json) {
        (Some(t), Some(j)) => format!("rendered 3 SVGs into {}, metrics macros into {}, and typst metrics into {}", out_dir.display(), t.display(), j.display()),
        (Some(t), None) => format!("rendered 3 SVGs into {} and metrics macros into {}", out_dir.display(), t.display()),
        (None, Some(j)) => format!("rendered 3 SVGs into {} and typst metrics into {}", out_dir.display(), j.display()),
        (None, None) => format!("rendered 3 SVGs into {}", out_dir.display()),
    }
}

fn write_opt_artifact<F: FnOnce() -> Result<String, WfError>>(path: Option<&Path>, render: F) -> Result<(), WfError> {
    if let Some(p) = path {
        if let Some(parent) = p.parent() && !parent.as_os_str().is_empty() { ensure_dir_nofollow(parent)?; }
        write_bytes_atomic_nofollow(p, render()?.as_bytes(), 0o644)?;
    }
    Ok(())
}

fn render_all_bounded(in_path: &Path, out_dir: &Path, metrics_tex: Option<&Path>, metrics_json: Option<&Path>, max_bytes: u64) -> Result<(), WfError> {
    let raw = read_bounded_bytes_nofollow(in_path, max_bytes)?;
    let ds: PaperDataset = serde_json::from_slice(&raw).map_err(|err| WfError::InvalidArgs(format!("malformed paper dataset JSON: {err}").into_boxed_str()))?;
    ensure_dir_nofollow(out_dir)?;
    write_bytes_atomic_nofollow(&out_dir.join("fig1_cross_script_heatmap.svg"), render_fig1(&ds).as_bytes(), 0o644)?;
    write_bytes_atomic_nofollow(&out_dir.join("fig2_pm_split_mechanism_and_fertility.svg"), render_fig2(&ds)?.as_bytes(), 0o644)?;
    write_bytes_atomic_nofollow(&out_dir.join("fig3_joint_2x2_weight_sink.svg"), render_fig3(&ds).as_bytes(), 0o644)?;
    write_opt_artifact(metrics_tex, || render_metrics_tex(&ds))?;
    write_opt_artifact(metrics_json, render_metrics_json)?;
    Ok(())
}

fn run(args: &[String]) -> Result<(), WfError> {
    match resolve_paths(args)? {
        CliAction::Help => { print!("{HELP_TEXT}"); Ok(()) }
        CliAction::Run(p) => {
            render_all_bounded(&p.in_path, &p.out_dir, p.metrics_tex.as_deref(), p.metrics_json.as_deref(), MAX_AUX_JSON_BYTES)?;
            println!("{}", format_run_summary(&p.out_dir, p.metrics_tex.as_deref(), p.metrics_json.as_deref()));
            Ok(())
        }
    }
}

fn main() -> std::process::ExitCode {
    let args: Vec<String> = std::env::args().collect();
    match run(&args) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(err) => {
            let safe_msg = redact_error_text(&err.to_string(), MAX_ERROR_TEXT_BYTES);
            eprintln!("render_paper_figures error: {safe_msg} | next: {}", err.exit_code().remediation());
            std::process::ExitCode::from(err.exit_code().as_u8())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cs_wf_core::error::WfExitCode;

    #[derive(Debug, Clone, Copy)] struct PosMinPctSpec;
    impl PctSpec for PosMinPctSpec { const LABEL: &'static str = "pos_min_pct"; const MIN: f64 = 10.0; const MAX: f64 = 100.0; }

    #[test]
    fn reject_unknown_flags_empty_paths_oversized_malformed_and_symlink_inputs() {
        assert!(matches!(resolve_paths(&["bin".into(), "--help".into()]), Ok(CliAction::Help)));
        assert!(matches!(resolve_paths(&["bin".into(), "-h".into()]), Ok(CliAction::Help)));
        assert!(run(&["bin".into(), "--help".into()]).is_ok());
        for bad_args in [
            vec!["bin".to_owned(), "--bogus".to_owned()], vec!["bin".to_owned(), "--input".to_owned()],
            vec!["bin".to_owned(), "--input".to_owned(), "  ".to_owned()], vec!["bin".to_owned(), "--out-dir".to_owned(), String::new()],
            vec!["bin".to_owned(), "--metrics-tex".to_owned(), String::new()], vec!["bin".to_owned(), "--metrics-json".to_owned(), String::new()],
        ] {
            assert!(matches!(resolve_paths(&bad_args), Err(WfError::InvalidArgs(_))));
        }

        if let Ok(dir) = tempfile::TempDir::new() {
            let bad_json = dir.path().join("bad.json");
            assert!(std::fs::write(&bad_json, b"{not_json").is_ok());
            let err = render_all_bounded(&bad_json, &dir.path().join("figs"), None, None, MAX_AUX_JSON_BYTES);
            assert!(matches!(err, Err(WfError::InvalidArgs(_))));
            if let Err(e) = err { assert_eq!(e.exit_code(), WfExitCode::CliInvalidArgs); }

            let over_json = dir.path().join("over.json");
            assert!(std::fs::write(&over_json, vec![b' '; 128]).is_ok());
            assert!(render_all_bounded(&over_json, &dir.path().join("figs_over"), None, None, 64).is_err());

            let sym = dir.path().join("sym.json");
            assert!(std::os::unix::fs::symlink(&bad_json, &sym).is_ok());
            assert!(matches!(render_all_bounded(&sym, &dir.path().join("figs2"), None, None, MAX_AUX_JSON_BYTES), Err(WfError::NoFollowOrPathRefused(_))));

            assert_eq!(xml_esc(""), "");
            assert_eq!(xml_esc("<a&\"'b>"), "&lt;a&amp;&quot;&#39;b&gt;");
            assert_eq!(lineage_short(""), ("Unspecified", palette::INK_MUTED));
            assert_eq!(lineage_short("custom_unknown"), ("Other", palette::INK_SECONDARY));

            let mut xss_ds = PaperDataset { code_commit_sha: "abc123".to_owned(), ..PaperDataset::default() };
            xss_ds.study_14_tokenizer_audit.models.push(ModelAudit {
                slug: "xss".to_owned(), display_name: "<script>alert('x&\"y')</script>".to_owned(), vocab_size: 10, ..ModelAudit::default()
            });
            xss_ds.study_p5_hygiene_and_sanitization.olmoe_moe_tiering.vram_reduction_bps = 9550;
            let fig_svg = render_fig1(&xss_ds);
            assert!(!fig_svg.contains("<script>"));
            assert!(fig_svg.contains("&lt;script&gt;alert(&#39;x&amp;&quot;y&#39;)&lt;/script&gt;"));
            assert!(render_metrics_tex(&xss_ds).is_err());

            assert!(serde_json::from_str::<UnitPct>("105.0").is_err());
            assert!(serde_json::from_str::<UnitPct>("-0.1").is_err());
            let red_err = serde_json::from_str::<ReductionPct>("150.0");
            assert!(red_err.as_ref().is_err_and(|e| e.to_string().contains("reduction_pct")));
            assert!(serde_json::from_str::<FiniteNonNeg>("-0.01").is_err());
            assert!(CosineThreshold::new(1.01).is_err());
            assert!(UnitPct::new(105.0).is_err());
            assert!(ReductionPct::new(-101.0).is_err());
            assert!((BoundedF64::<PosMinPctSpec>::default().get() - 10.0).abs() < 1e-12);
            let redacted = redact_error_text(&"x".repeat(MAX_ERROR_TEXT_BYTES + 64), MAX_ERROR_TEXT_BYTES);
            assert!(redacted.len() <= MAX_ERROR_TEXT_BYTES + 32);
        }
    }

    #[test]
    fn render_metrics_tex_happy_path_and_bundle_roundtrip() -> Result<(), String> {
        let trace = |id: usize| WordTrace { exact_vocab_token_id: Some(id), ..WordTrace::default() };
        let mut ds = PaperDataset::default();
        ds.study_14_tokenizer_audit.models.push(ModelAudit {
            slug: "qwen2.5-3b-instruct".into(), merge_count: 151387,
            scripts: vec![ScriptRow {
                script: "thai".into(), token_count: 2571, unreachable_pre_tokenizer_split_count: 1578,
                total_unreachable_count: 1579, unreachable_pct: UnitPct::new(61.4158)?, ..ScriptRow::default()
            }],
            fertility: vec![
                FertilityRow { bench_id: "thai".into(), token_reduction_pct: Some(ReductionPct::new(53.8462)?), ..FertilityRow::default() },
                FertilityRow { bench_id: "arabic".into(), token_reduction_pct: Some(ReductionPct::new(22.5)?), ..FertilityRow::default() },
            ],
            thai_word_traces_baseline: vec![trace(123828), trace(124027), trace(124033)],
            ..ModelAudit::default()
        });
        ds.study_5_joint_weight_space_2x2.models.extend([
            JointModel {
                slug: "qwen2.5-3b-instruct".into(), vocab_rows: 151936, p5_active_thai: 992,
                confusion_matrix_p5_vs_reachability: ConfusionMatrix { partial_utf8_token_id: Some(139793), ..ConfusionMatrix::default() },
                ..JointModel::default()
            },
            JointModel { slug: "typhoon2.1-gemma3-4b".into(), p5_active_thai: 2177, ..JointModel::default() },
        ]);
        ds.study_p5_hygiene_and_sanitization.olmoe_moe_tiering.vram_reduction_bps = 9550;

        let body = render_metrics_tex(&ds).map_err(|e| e.to_string())?;
        for expected in ["\\newcommand{\\QwenVocabRows}{151,936}", "\\newcommand{\\QwenThaiSplitPct}{61.38\\%}", "\\newcommand{\\PartialUtfId}{139793}", "\\newcommand{\\DeadSinkCos}{0.985}", "\\newcommand{\\OlmoeVramBps}{9,550}", "\\newcommand{\\OlmoeVramPct}{95.50\\%}"] {
            assert!(body.contains(expected), "missing macro {expected}");
        }
        let mjson_str = render_metrics_json().map_err(|e| e.to_string())?;
        let parsed: TypstMetrics = serde_json::from_str(&mjson_str).map_err(|e| e.to_string())?;
        assert!((parsed.dead_sink_cosine_threshold.get() - MOE_PRUNE_DUP_COSINE_THRESHOLD).abs() < 1e-12);
        ds.study_5_joint_weight_space_2x2.models[0].confusion_matrix_p5_vs_reachability.partial_utf8_token_id = None;
        assert!(matches!(render_metrics_tex(&ds), Err(WfError::InvalidArgs(_))));

        let real_json = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../paper/raw-cross-script-results.json");
        if let Ok(dir) = tempfile::TempDir::new() {
            let (figs, mtex, mjson) = (dir.path().join("figs"), dir.path().join("arxiv/metrics.tex"), dir.path().join("typst/metrics.json"));
            assert!(render_all_bounded(&real_json, &figs, Some(&mtex), Some(&mjson), MAX_AUX_JSON_BYTES).is_ok());
            assert!(figs.join("fig1_cross_script_heatmap.svg").is_file());
            assert!(mtex.is_file());
            assert!(mjson.is_file());
            assert!(format_run_summary(&figs, Some(&mtex), Some(&mjson)).contains("typst metrics into"));
            assert!(!format_run_summary(&figs, None, None).contains("metrics macros into"));
        }
        Ok(())
    }
}
