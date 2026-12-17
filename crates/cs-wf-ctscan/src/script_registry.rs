//! Cross-script Unicode registry, combining-mark (`\p{M}`) membership, and deterministic
//! multi-script benchmark corpus for fertility measurement (`CS-WeightForensics Spec` Wave `p6`).

use serde::Serialize;

use crate::unicode_tables::is_unicode_mark;

/// Supported Unicode scripts and negative-control token sets for `script-xray`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ScriptId {
    Thai,
    Lao,
    Khmer,
    Myanmar,
    Devanagari,
    Bengali,
    Tamil,
    Arabic,
    Vietnamese,
    Cjk,
    LatinAscii,
}

/// Functional group of a script with respect to Unicode combining marks (`\p{M}`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ScriptCategory {
    CombiningMark,
    DiacriticContrast,
    NegativeControlZeroPm,
}

impl ScriptId {
    /// Complete ordered list of all 11 supported scripts.
    pub const ALL: &'static [ScriptId] = &[
        ScriptId::Thai,
        ScriptId::Lao,
        ScriptId::Khmer,
        ScriptId::Myanmar,
        ScriptId::Devanagari,
        ScriptId::Bengali,
        ScriptId::Tamil,
        ScriptId::Arabic,
        ScriptId::Vietnamese,
        ScriptId::Cjk,
        ScriptId::LatinAscii,
    ];

    /// Stable CLI / JSON slug for the script.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Thai => "thai",
            Self::Lao => "lao",
            Self::Khmer => "khmer",
            Self::Myanmar => "myanmar",
            Self::Devanagari => "devanagari",
            Self::Bengali => "bengali",
            Self::Tamil => "tamil",
            Self::Arabic => "arabic",
            Self::Vietnamese => "vietnamese",
            Self::Cjk => "cjk",
            Self::LatinAscii => "latin_ascii",
        }
    }

    /// Human-readable label for tables and figures.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Thai => "Thai",
            Self::Lao => "Lao",
            Self::Khmer => "Khmer",
            Self::Myanmar => "Myanmar",
            Self::Devanagari => "Devanagari",
            Self::Bengali => "Bengali",
            Self::Tamil => "Tamil",
            Self::Arabic => "Arabic",
            Self::Vietnamese => "Vietnamese",
            Self::Cjk => "CJK (Han)",
            Self::LatinAscii => "Latin ASCII",
        }
    }

    /// Canonical Unicode codepoint block range label.
    #[must_use]
    pub const fn unicode_block(self) -> &'static str {
        match self {
            Self::Thai => "U+0E00..=U+0E7F",
            Self::Lao => "U+0E80..=U+0EFF",
            Self::Khmer => "U+1780..=U+17FF",
            Self::Myanmar => "U+1000..=U+109F",
            Self::Devanagari => "U+0900..=U+097F",
            Self::Bengali => "U+0980..=U+09FF",
            Self::Tamil => "U+0B80..=U+0BFF",
            Self::Arabic => "U+0600..=U+06FF",
            Self::Vietnamese => "Latin Ext + U+0300..=U+036F",
            Self::Cjk => "U+4E00..=U+9FFF",
            Self::LatinAscii => "ASCII [A-Za-z]",
        }
    }

    /// Scientific role of the script in cross-script `\p{M}` analysis.
    #[must_use]
    pub const fn category(self) -> ScriptCategory {
        match self {
            Self::Vietnamese => ScriptCategory::DiacriticContrast,
            Self::Cjk | Self::LatinAscii => ScriptCategory::NegativeControlZeroPm,
            _ => ScriptCategory::CombiningMark,
        }
    }

    /// Parses a comma-separated `--scripts` CLI argument (`all` or script slugs).
    pub fn parse_list(raw: &str) -> Result<Vec<Self>, String> {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case("all") {
            return Ok(Self::ALL.to_vec());
        }
        let mut out = Vec::new();
        for part in trimmed.split(',') {
            let p = part.trim().to_ascii_lowercase();
            if p.is_empty() {
                continue;
            }
            let id = match p.as_str() {
                "thai" => Self::Thai,
                "lao" => Self::Lao,
                "khmer" => Self::Khmer,
                "myanmar" => Self::Myanmar,
                "devanagari" => Self::Devanagari,
                "bengali" => Self::Bengali,
                "tamil" => Self::Tamil,
                "arabic" => Self::Arabic,
                "vietnamese" | "viet" => Self::Vietnamese,
                "cjk" | "han" => Self::Cjk,
                "latin_ascii" | "latin-ascii" | "latin" | "ascii" => Self::LatinAscii,
                other => {
                    return Err(format!(
                        "unknown script '{other}' (expected all or thai,lao,khmer,myanmar,devanagari,bengali,tamil,arabic,vietnamese,cjk,latin_ascii)"
                    ));
                }
            };
            if !out.contains(&id) {
                out.push(id);
            }
        }
        if out.is_empty() {
            return Err("empty --scripts specification".to_owned());
        }
        Ok(out)
    }

    /// Returns `true` when `decoded` belongs to this script's natural-language vocabulary set.
    #[must_use]
    pub fn matches_decoded_token(self, decoded: &str) -> bool {
        if decoded.is_empty() {
            return false;
        }
        match self {
            Self::Thai => decoded.chars().any(|c| ('\u{0E00}'..='\u{0E7F}').contains(&c)),
            Self::Lao => decoded.chars().any(|c| ('\u{0E80}'..='\u{0EFF}').contains(&c)),
            Self::Khmer => decoded.chars().any(|c| ('\u{1780}'..='\u{17FF}').contains(&c)),
            Self::Myanmar => decoded.chars().any(|c| ('\u{1000}'..='\u{109F}').contains(&c)),
            Self::Devanagari => decoded.chars().any(|c| ('\u{0900}'..='\u{097F}').contains(&c)),
            Self::Bengali => decoded.chars().any(|c| ('\u{0980}'..='\u{09FF}').contains(&c)),
            Self::Tamil => decoded.chars().any(|c| ('\u{0B80}'..='\u{0BFF}').contains(&c)),
            Self::Arabic => decoded.chars().any(|c| ('\u{0600}'..='\u{06FF}').contains(&c)),
            Self::Vietnamese => is_vietnamese_token(decoded),
            Self::Cjk => decoded.chars().any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c)),
            Self::LatinAscii => is_latin_ascii_token(decoded),
        }
    }
}

#[inline]
fn is_vietnamese_distinct_precomposed(ch: char) -> bool {
    matches!(
        ch,
        '\u{0102}'..='\u{0103}'
            | '\u{0110}'..='\u{0111}'
            | '\u{0128}'..='\u{0129}'
            | '\u{0168}'..='\u{0169}'
            | '\u{01A0}'..='\u{01A1}'
            | '\u{01AF}'..='\u{01B0}'
            | '\u{1EA0}'..='\u{1EF9}'
    )
}

fn is_vietnamese_token(decoded: &str) -> bool {
    if decoded.chars().any(is_vietnamese_distinct_precomposed) {
        return true;
    }
    let has_latin = decoded
        .chars()
        .any(|c| c.is_ascii_alphabetic() || ('\u{00C0}'..='\u{024F}').contains(&c));
    let has_comb = decoded
        .chars()
        .any(|c| ('\u{0300}'..='\u{036F}').contains(&c));
    has_latin && has_comb
}

fn is_latin_ascii_token(decoded: &str) -> bool {
    let mut has_ascii_alpha = false;
    for ch in decoded.chars() {
        if ch.is_ascii_alphabetic() {
            has_ascii_alpha = true;
        } else if ch != ' ' {
            return false;
        }
    }
    has_ascii_alpha
}

/// Returns `true` if `decoded` contains at least one Unicode combining mark (`\p{M}`).
#[must_use]
pub(crate) fn contains_unicode_mark(decoded: &str) -> bool {
    decoded.chars().any(is_unicode_mark)
}

/// Deterministic embedded benchmark sentence for tokenization fertility measurement.
#[derive(Debug, Clone, Copy)]
pub struct ScriptBenchmarkSentence {
    pub bench_id: &'static str,
    pub script: ScriptId,
    pub variant: &'static str,
    pub word_count: usize,
    pub text: &'static str,
}

/// 12 deterministic benchmark sentences covering all 11 scripts plus Vietnamese NFC vs NFD.
pub const SCRIPT_BENCHMARK_CORPUS: &[ScriptBenchmarkSentence] = &[
    ScriptBenchmarkSentence {
        bench_id: "thai",
        script: ScriptId::Thai,
        variant: "standard",
        word_count: 14,
        text: "ประเทศไทยเป็นที่ที่มีคนไทยเป็นส่วนมากและไม่ได้มีปัญหาอะไรเลย",
    },
    ScriptBenchmarkSentence {
        bench_id: "lao",
        script: ScriptId::Lao,
        variant: "standard",
        word_count: 8,
        text: "ປະເທດລາວມີພາສາແລະວັດທະນະທຳທີ່ສວຍງາມຫຼາຍ",
    },
    ScriptBenchmarkSentence {
        bench_id: "khmer",
        script: ScriptId::Khmer,
        variant: "standard",
        word_count: 8,
        text: "ប្រទេសកម្ពុជាមានប្រាសាទអង្គរវត្តដ៏ល្បីល្បាញនៅលើពិភពលោក",
    },
    ScriptBenchmarkSentence {
        bench_id: "myanmar",
        script: ScriptId::Myanmar,
        variant: "standard",
        word_count: 8,
        text: "မြန်မာနိုင်ငံတွင်လှပသောယဉ်ကျေးမှုနှင့်သမိုင်းကြောင်းများရှိသည်",
    },
    ScriptBenchmarkSentence {
        bench_id: "devanagari",
        script: ScriptId::Devanagari,
        variant: "standard",
        word_count: 9,
        text: "भारत में विविध भाषाएँ और समृद्ध सांस्कृतिक परंपराएँ हैं।",
    },
    ScriptBenchmarkSentence {
        bench_id: "bengali",
        script: ScriptId::Bengali,
        variant: "standard",
        word_count: 9,
        text: "বাংলাদেশ এবং পশ্চিমবঙ্গে বাংলা ভাষা অত্যন্ত সমৃদ্ধ ও জনপ্রিয়।",
    },
    ScriptBenchmarkSentence {
        bench_id: "tamil",
        script: ScriptId::Tamil,
        variant: "standard",
        word_count: 8,
        text: "தமிழ் மொழி மிகவும் பழமையானதும் வளமான இலக்கியமும் கொண்டதாகும்.",
    },
    ScriptBenchmarkSentence {
        bench_id: "arabic",
        script: ScriptId::Arabic,
        variant: "standard",
        word_count: 8,
        text: "اللُّغَةُ الْعَرَبِيَّةُ تَسْتَعْمِلُ الْحَرَكَاتِ التَّشْكِيلِيَّةَ فِي النُّصُوصِ الْمَضْبُوطَةِ.",
    },
    ScriptBenchmarkSentence {
        bench_id: "vietnamese_nfc",
        script: ScriptId::Vietnamese,
        variant: "nfc",
        word_count: 15,
        text: "Tiếng Việt hiện đại sử dụng bảng chữ cái Latinh với nhiều dấu thanh.",
    },
    ScriptBenchmarkSentence {
        bench_id: "vietnamese_nfd",
        script: ScriptId::Vietnamese,
        variant: "nfd",
        word_count: 15,
        text: "Tie\u{0302}\u{0301}ng Vie\u{0323}\u{0302}t hie\u{0323}\u{0302}n \u{0111}a\u{0323}i su\u{031B}\u{0309} du\u{0323}ng ba\u{0309}ng chu\u{031B}\u{0303} ca\u{0301}i Latinh vo\u{031B}\u{0301}i nhie\u{0302}\u{0300}u da\u{0302}\u{0301}u thanh.",
    },
    ScriptBenchmarkSentence {
        bench_id: "cjk",
        script: ScriptId::Cjk,
        variant: "control",
        word_count: 14,
        text: "现代大语言模型在处理多语言文本时需要保持词表与分词器的一致性。",
    },
    ScriptBenchmarkSentence {
        bench_id: "latin_ascii",
        script: ScriptId::LatinAscii,
        variant: "control",
        word_count: 11,
        text: "Modern open-weight language models require consistent pre-tokenizers and embedding hygiene.",
    },
];
