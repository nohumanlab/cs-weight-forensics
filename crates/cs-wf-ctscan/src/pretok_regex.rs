//! Pure-Rust implementations of HuggingFace `Split` & `ByteLevel` pre-tokenizer regex families
//! (`cl100k`, `gpt2`, `o200k`, `deepseek_v3`, and counterfactual `\p{M}`-aware variants).

use crate::unicode_tables::{
    is_unicode_letter, is_unicode_lower_letter, is_unicode_mark, is_unicode_number,
    is_unicode_punct, is_unicode_symbol, is_unicode_upper_title_mod_other_letter,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RegexSplitKind {
    Gpt4Cl100k { max_num_digits: usize },
    O200k { contractions: bool, max_num_digits: usize },
    DeepSeekV3PunctWords,
    NumberRun { max_digits: usize },
    CjkBlock,
}

impl RegexSplitKind {
    #[must_use]
    pub(crate) const fn is_pm_blind(self) -> bool {
        matches!(self, Self::Gpt4Cl100k { .. })
    }
}

#[inline]
fn is_non_ws_non_letter_non_number(ch: char, exclude_marks: bool) -> bool {
    !ch.is_whitespace()
        && !is_unicode_letter(ch)
        && !is_unicode_number(ch)
        && (!exclude_marks || !is_unicode_mark(ch))
}

#[inline]
fn is_letter_body(ch: char, pm_fix: bool) -> bool {
    is_unicode_letter(ch) || (pm_fix && is_unicode_mark(ch))
}

fn match_ascii_contraction(rest: &str, case_insensitive: bool) -> Option<usize> {
    if !rest.starts_with('\'') {
        return None;
    }
    for cand in ["'re", "'ve", "'ll", "'s", "'t", "'m", "'d"] {
        if rest.len() >= cand.len() && rest.is_char_boundary(cand.len()) {
            let slice = &rest[..cand.len()];
            let hit = if case_insensitive {
                slice.eq_ignore_ascii_case(cand)
            } else {
                slice == cand
            };
            if hit {
                return Some(cand.len());
            }
        }
    }
    None
}

fn consume_whitespace_match(input: &str, i: usize) -> usize {
    let len = input.len();
    let mut ws_end = i;
    let mut last_nl_end = None;
    let mut last_ws_start = i;
    let mut ws_count = 0_usize;
    while ws_end < len {
        let Some(wch) = input[ws_end..].chars().next() else {
            break;
        };
        if !wch.is_whitespace() {
            break;
        }
        last_ws_start = ws_end;
        ws_end += wch.len_utf8();
        ws_count += 1;
        if wch == '\r' || wch == '\n' {
            last_nl_end = Some(ws_end);
        }
    }
    if ws_end == i {
        let step = input[i..].chars().next().map_or(1, char::len_utf8);
        return i + step;
    }
    if let Some(nl_end) = last_nl_end {
        nl_end
    } else if ws_end < len && ws_count > 1 {
        last_ws_start
    } else {
        ws_end
    }
}

/// Runs GPT-4 / `cl100k` regex (`pm_fix=false`) or counterfactual `[\p{L}\p{M}]+` (`pm_fix=true`).
pub(crate) fn split_gpt4_cl100k(input: &str, max_num_digits: usize, pm_fix: bool) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = input.as_bytes();
    let len = input.len();
    let mut i = 0_usize;

    while i < len {
        let rest = &input[i..];
        let mut chars = rest.char_indices();
        let Some((_, ch0)) = chars.next() else {
            break;
        };

        if let Some(clen) = match_ascii_contraction(rest, true) {
            out.push(input[i..i + clen].to_owned());
            i += clen;
            continue;
        }

        if is_letter_body(ch0, pm_fix) {
            let mut end = i + ch0.len_utf8();
            while end < len {
                let Some(next_ch) = input[end..].chars().next() else {
                    break;
                };
                if !is_letter_body(next_ch, pm_fix) {
                    break;
                }
                end += next_ch.len_utf8();
            }
            out.push(input[i..end].to_owned());
            i = end;
            continue;
        }

        if ch0 != '\r'
            && ch0 != '\n'
            && !is_unicode_number(ch0)
            && let Some((_, ch1)) = chars.next()
            && is_letter_body(ch1, pm_fix)
        {
            let mut end = i + ch0.len_utf8() + ch1.len_utf8();
            while end < len {
                let Some(next_ch) = input[end..].chars().next() else {
                    break;
                };
                if !is_letter_body(next_ch, pm_fix) {
                    break;
                }
                end += next_ch.len_utf8();
            }
            out.push(input[i..end].to_owned());
            i = end;
            continue;
        }

        if is_unicode_number(ch0) {
            let mut end = i + ch0.len_utf8();
            let mut digits = 1_usize;
            while digits < max_num_digits && end < len {
                let Some(next_ch) = input[end..].chars().next() else {
                    break;
                };
                if !is_unicode_number(next_ch) {
                    break;
                }
                end += next_ch.len_utf8();
                digits += 1;
            }
            out.push(input[i..end].to_owned());
            i = end;
            continue;
        }

        let starts_punct = is_non_ws_non_letter_non_number(ch0, pm_fix);
        let space_then_punct = ch0 == ' '
            && rest[ch0.len_utf8()..]
                .chars()
                .next()
                .is_some_and(|c| is_non_ws_non_letter_non_number(c, pm_fix));
        if starts_punct || space_then_punct {
            let mut end = if space_then_punct {
                i + 1
            } else {
                i + ch0.len_utf8()
            };
            while end < len {
                let Some(next_ch) = input[end..].chars().next() else {
                    break;
                };
                if !is_non_ws_non_letter_non_number(next_ch, pm_fix) {
                    break;
                }
                end += next_ch.len_utf8();
            }
            while end < len && (bytes[end] == b'\r' || bytes[end] == b'\n') {
                end += 1;
            }
            out.push(input[i..end].to_owned());
            i = end;
            continue;
        }

        let end = consume_whitespace_match(input, i);
        out.push(input[i..end].to_owned());
        i = end;
    }
    out
}

/// Runs GPT-2 `ByteLevel(use_regex=true)` regex (or counterfactual `\p{M}`-aware variant).
pub(crate) fn split_gpt2_bytelevel(input: &str, pm_fix: bool) -> Vec<String> {
    let mut out = Vec::new();
    let len = input.len();
    let mut i = 0_usize;

    while i < len {
        let rest = &input[i..];
        let Some(ch0) = rest.chars().next() else {
            break;
        };

        if let Some(clen) = match_ascii_contraction(rest, false) {
            out.push(input[i..i + clen].to_owned());
            i += clen;
            continue;
        }

        let space_then_letter = ch0 == ' '
            && rest[1..]
                .chars()
                .next()
                .is_some_and(|c| is_letter_body(c, pm_fix));
        if is_letter_body(ch0, pm_fix) || space_then_letter {
            let mut end = if space_then_letter {
                i + 1
            } else {
                i + ch0.len_utf8()
            };
            while end < len {
                let Some(next_ch) = input[end..].chars().next() else {
                    break;
                };
                if !is_letter_body(next_ch, pm_fix) {
                    break;
                }
                end += next_ch.len_utf8();
            }
            out.push(input[i..end].to_owned());
            i = end;
            continue;
        }

        let space_then_num = ch0 == ' '
            && rest[1..].chars().next().is_some_and(is_unicode_number);
        if is_unicode_number(ch0) || space_then_num {
            let mut end = if space_then_num {
                i + 1
            } else {
                i + ch0.len_utf8()
            };
            while end < len {
                let Some(next_ch) = input[end..].chars().next() else {
                    break;
                };
                if !is_unicode_number(next_ch) {
                    break;
                }
                end += next_ch.len_utf8();
            }
            out.push(input[i..end].to_owned());
            i = end;
            continue;
        }

        let starts_punct = is_non_ws_non_letter_non_number(ch0, pm_fix);
        let space_then_punct = ch0 == ' '
            && rest[1..]
                .chars()
                .next()
                .is_some_and(|c| is_non_ws_non_letter_non_number(c, pm_fix));
        if starts_punct || space_then_punct {
            let mut end = if space_then_punct {
                i + 1
            } else {
                i + ch0.len_utf8()
            };
            while end < len {
                let Some(next_ch) = input[end..].chars().next() else {
                    break;
                };
                if !is_non_ws_non_letter_non_number(next_ch, pm_fix) {
                    break;
                }
                end += next_ch.len_utf8();
            }
            out.push(input[i..end].to_owned());
            i = end;
            continue;
        }

        let end = consume_whitespace_match(input, i);
        out.push(input[i..end].to_owned());
        i = end;
    }
    out
}

fn match_o200k_word_body(s: &str, start: usize, contractions: bool) -> Option<usize> {
    let mut p = start;
    let mut saw_any_letter = false;
    let mut saw_tail = false;

    // Exact greedy scan for:
    // Branch 1: [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]* [\p{Ll}\p{Lm}\p{Lo}\p{M}]+
    // Branch 2: [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+ [\p{Ll}\p{Lm}\p{Lo}\p{M}]*
    // Because \p{Lm}, \p{Lo}, \p{M} belong to both classes, any sequence of (\p{L}|\p{M}) splits
    // only on a (\p{Ll} -> \p{Lu}|\p{Lt}) boundary; Lu|Lt followed by Ll stays together!
    while p < s.len() {
        let Some(ch) = s[p..].chars().next() else {
            break;
        };
        if !(is_unicode_letter(ch) || is_unicode_mark(ch)) {
            break;
        }
        let is_lower = is_unicode_lower_letter(ch);
        let is_upper_only = is_unicode_upper_title_mod_other_letter(ch)
            && !is_non_cased_letter_lo_lm(ch);
        if saw_tail && is_upper_only {
            break;
        }
        if is_lower {
            saw_tail = true;
        }
        saw_any_letter = true;
        p += ch.len_utf8();
    }
    if !saw_any_letter {
        return None;
    }
    if contractions && let Some(clen) = match_ascii_contraction(&s[p..], true) {
        p += clen;
    }
    Some(p)
}

#[inline]
fn is_non_cased_letter_lo_lm(ch: char) -> bool {
    // Non-ASCII letters without case mapping (e.g. Thai/Lao/Khmer/Myanmar/Indic/Arabic/CJK Lo|Lm)
    // have lowercase == uppercase in Rust std::char, whereas Lu/Lt have to_lowercase != ch!
    // Wait: check if any non-Lu/Lt Lm/Lo changes under to_lowercase: Lu/Lt always change OR
    // have to_lowercase != ch (with rare exceptions like titlecase/eszett). Even simpler:
    // check `!ch.is_uppercase()` for Lu/Lt! Wait: in Rust std::char, `ch.is_uppercase()` IS Lu!
    !ch.is_uppercase() && is_unicode_upper_title_mod_other_letter(ch) && !is_titlecase_cp(ch)
}

#[inline]
fn is_titlecase_cp(ch: char) -> bool {
    matches!(
        ch as u32,
        0x01C5 | 0x01C8 | 0x01CB | 0x01F2 | 0x1F88..=0x1F8F | 0x1F98..=0x1F9F | 0x1FA8..=0x1FAF | 0x1FBC | 0x1FCC | 0x1FFC
    )
}

/// Runs `o200k` (`gpt-oss-20b`, `Mistral-Nemo` Tekken) regex.
pub(crate) fn split_o200k(input: &str, contractions: bool, max_num_digits: usize) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = input.as_bytes();
    let len = input.len();
    let mut i = 0_usize;

    while i < len {
        let rest = &input[i..];
        let Some(ch0) = rest.chars().next() else {
            break;
        };

        if (is_unicode_letter(ch0) || is_unicode_mark(ch0))
            && let Some(end) = match_o200k_word_body(input, i, contractions)
        {
            out.push(input[i..end].to_owned());
            i = end;
            continue;
        }

        if ch0 != '\r'
            && ch0 != '\n'
            && !is_unicode_letter(ch0)
            && !is_unicode_number(ch0)
        {
            let p1 = i + ch0.len_utf8();
            if let Some(ch1) = input[p1..].chars().next()
                && (is_unicode_letter(ch1) || is_unicode_mark(ch1))
                && let Some(end) = match_o200k_word_body(input, p1, contractions)
            {
                out.push(input[i..end].to_owned());
                i = end;
                continue;
            }
        }

        if is_unicode_number(ch0) {
            let mut end = i + ch0.len_utf8();
            let mut digits = 1_usize;
            while digits < max_num_digits && end < len {
                let Some(next_ch) = input[end..].chars().next() else {
                    break;
                };
                if !is_unicode_number(next_ch) {
                    break;
                }
                end += next_ch.len_utf8();
                digits += 1;
            }
            out.push(input[i..end].to_owned());
            i = end;
            continue;
        }

        let starts_punct = is_non_ws_non_letter_non_number(ch0, true);
        let space_then_punct = ch0 == ' '
            && rest[1..]
                .chars()
                .next()
                .is_some_and(|c| is_non_ws_non_letter_non_number(c, true));
        if starts_punct || space_then_punct {
            let mut end = if space_then_punct {
                i + 1
            } else {
                i + ch0.len_utf8()
            };
            while end < len {
                let Some(next_ch) = input[end..].chars().next() else {
                    break;
                };
                if !is_non_ws_non_letter_non_number(next_ch, true) {
                    break;
                }
                end += next_ch.len_utf8();
            }
            while end < len && (bytes[end] == b'\r' || bytes[end] == b'\n' || bytes[end] == b'/') {
                end += 1;
            }
            out.push(input[i..end].to_owned());
            i = end;
            continue;
        }

        let end = consume_whitespace_match(input, i);
        out.push(input[i..end].to_owned());
        i = end;
    }
    out
}

#[inline]
fn is_ds3_ascii_punct_word_prefix(ch: char) -> bool {
    matches!(
        ch,
        '!' | '"'
            | '#'
            | '$'
            | '%'
            | '&'
            | '\''
            | '('
            | ')'
            | '*'
            | '+'
            | ','
            | '-'
            | '.'
            | '/'
            | ':'
            | ';'
            | '<'
            | '='
            | '>'
            | '?'
            | '@'
            | '['
            | '\\'
            | ']'
            | '^'
            | '_'
            | '`'
            | '{'
            | '|'
            | '}'
            | '~'
    )
}

/// Runs `DeepSeek-V3` Stage 3 `\p{M}`-aware regex (`Isolated` split keeps contiguous unmatched spans intact).
pub(crate) fn split_deepseek_v3_punct_words(input: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = input.as_bytes();
    let len = input.len();
    let mut i = 0_usize;
    let mut gap_start: Option<usize> = None;

    while i < len {
        let rest = &input[i..];
        let Some(ch0) = rest.chars().next() else {
            break;
        };

        let matched_end = if is_ds3_ascii_punct_word_prefix(ch0)
            && rest[1..]
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_alphabetic())
        {
            let mut end = i + 1;
            while end < len && input.as_bytes()[end].is_ascii_alphabetic() {
                end += 1;
            }
            Some(end)
        } else if is_unicode_letter(ch0) || is_unicode_mark(ch0) {
            let mut end = i + ch0.len_utf8();
            while end < len {
                let Some(next_ch) = input[end..].chars().next() else {
                    break;
                };
                if !(is_unicode_letter(next_ch) || is_unicode_mark(next_ch)) {
                    break;
                }
                end += next_ch.len_utf8();
            }
            Some(end)
        } else if ch0 != '\r'
            && ch0 != '\n'
            && !is_unicode_punct(ch0)
            && !is_unicode_symbol(ch0)
            && let Some(ch1) = rest[ch0.len_utf8()..].chars().next()
            && (is_unicode_letter(ch1) || is_unicode_mark(ch1))
        {
            let mut end = i + ch0.len_utf8() + ch1.len_utf8();
            while end < len {
                let Some(next_ch) = input[end..].chars().next() else {
                    break;
                };
                if !(is_unicode_letter(next_ch) || is_unicode_mark(next_ch)) {
                    break;
                }
                end += next_ch.len_utf8();
            }
            Some(end)
        } else {
            let is_ps = |c: char| is_unicode_punct(c) || is_unicode_symbol(c);
            let space_then_ps = ch0 == ' ' && rest[1..].chars().next().is_some_and(is_ps);
            if is_ps(ch0) || space_then_ps {
                let mut end = if space_then_ps {
                    i + 1
                } else {
                    i + ch0.len_utf8()
                };
                while end < len {
                    let Some(next_ch) = input[end..].chars().next() else {
                        break;
                    };
                    if !is_ps(next_ch) {
                        break;
                    }
                    end += next_ch.len_utf8();
                }
                while end < len && (bytes[end] == b'\r' || bytes[end] == b'\n') {
                    end += 1;
                }
                Some(end)
            } else if ch0.is_whitespace() {
                Some(consume_whitespace_match(input, i))
            } else {
                None
            }
        };

        if let Some(end) = matched_end {
            if let Some(gs) = gap_start.take() {
                out.push(input[gs..i].to_owned());
            }
            out.push(input[i..end].to_owned());
            i = end;
        } else {
            if gap_start.is_none() {
                gap_start = Some(i);
            }
            i += ch0.len_utf8();
        }
    }
    if let Some(gs) = gap_start {
        out.push(input[gs..].to_owned());
    }
    out
}

/// Runs `Isolated` split on `\p{N}{1,max_digits}` or `[一-龥぀-ゟ゠-ヿ]+`.
pub(crate) fn split_isolated_pattern(input: &str, kind: RegexSplitKind) -> Vec<String> {
    let mut out = Vec::new();
    let mut gap_start = 0_usize;
    let mut i = 0_usize;
    while i < input.len() {
        let Some(ch) = input[i..].chars().next() else {
            break;
        };
        let match_end = match kind {
            RegexSplitKind::NumberRun { max_digits } if is_unicode_number(ch) => {
                let mut end = i + ch.len_utf8();
                let mut count = 1_usize;
                while count < max_digits && end < input.len() {
                    let Some(nx) = input[end..].chars().next() else {
                        break;
                    };
                    if !is_unicode_number(nx) {
                        break;
                    }
                    end += nx.len_utf8();
                    count += 1;
                }
                Some(end)
            }
            RegexSplitKind::CjkBlock if is_ds3_cjk_kana(ch) => {
                let mut end = i + ch.len_utf8();
                while end < input.len() {
                    let Some(nx) = input[end..].chars().next() else {
                        break;
                    };
                    if !is_ds3_cjk_kana(nx) {
                        break;
                    }
                    end += nx.len_utf8();
                }
                Some(end)
            }
            _ => None,
        };
        if let Some(end) = match_end {
            if i > gap_start {
                out.push(input[gap_start..i].to_owned());
            }
            out.push(input[i..end].to_owned());
            gap_start = end;
            i = end;
        } else {
            i += ch.len_utf8();
        }
    }
    if gap_start < input.len() {
        out.push(input[gap_start..].to_owned());
    }
    out
}

#[inline]
fn is_ds3_cjk_kana(ch: char) -> bool {
    matches!(ch, '\u{4E00}'..='\u{9FA5}' | '\u{3040}'..='\u{309F}' | '\u{30A0}'..='\u{30FF}')
}
