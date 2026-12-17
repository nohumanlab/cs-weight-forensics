//! Pure-Rust Unicode 15.0.0 UAX #15 Canonical Normalization (`NFC`) without external crates.

use crate::unicode_nfc_tables::{
    NFC_CCC_RANGES, NFC_COMP_PAIRS, NFC_DECOMP_PAIRS, NFC_SINGLETONS,
};

const HANGUL_S_BASE: u32 = 0xAC00;
const HANGUL_L_BASE: u32 = 0x1100;
const HANGUL_V_BASE: u32 = 0x1161;
const HANGUL_T_BASE: u32 = 0x11A7;
const HANGUL_L_COUNT: u32 = 19;
const HANGUL_V_COUNT: u32 = 21;
const HANGUL_T_COUNT: u32 = 28;
const HANGUL_N_COUNT: u32 = HANGUL_V_COUNT * HANGUL_T_COUNT; // 588
const HANGUL_S_COUNT: u32 = HANGUL_L_COUNT * HANGUL_N_COUNT; // 11172

#[inline]
fn combining_class(cp: u32) -> u8 {
    match NFC_CCC_RANGES.binary_search_by(|&(lo, hi, _)| {
        if cp < lo {
            std::cmp::Ordering::Greater
        } else if cp > hi {
            std::cmp::Ordering::Less
        } else {
            std::cmp::Ordering::Equal
        }
    }) {
        Ok(idx) => NFC_CCC_RANGES[idx].2,
        Err(_) => 0,
    }
}

fn decompose_cp_recursive(cp: u32, depth: u8, out: &mut Vec<(u32, u8)>) {
    if depth >= 8 {
        out.push((cp, combining_class(cp)));
        return;
    }
    if (HANGUL_S_BASE..HANGUL_S_BASE + HANGUL_S_COUNT).contains(&cp) {
        let s_idx = cp - HANGUL_S_BASE;
        let l = HANGUL_L_BASE + s_idx / HANGUL_N_COUNT;
        let v = HANGUL_V_BASE + (s_idx % HANGUL_N_COUNT) / HANGUL_T_COUNT;
        let t = s_idx % HANGUL_T_COUNT;
        out.push((l, 0));
        out.push((v, 0));
        if t > 0 {
            out.push((HANGUL_T_BASE + t, 0));
        }
        return;
    }
    if let Ok(idx) = NFC_SINGLETONS.binary_search_by_key(&cp, |&(k, _)| k) {
        decompose_cp_recursive(NFC_SINGLETONS[idx].1, depth + 1, out);
        return;
    }
    if let Ok(idx) = NFC_DECOMP_PAIRS.binary_search_by_key(&cp, |&(k, _, _)| k) {
        let (_, a, b) = NFC_DECOMP_PAIRS[idx];
        decompose_cp_recursive(a, depth + 1, out);
        decompose_cp_recursive(b, depth + 1, out);
        return;
    }
    out.push((cp, combining_class(cp)));
}

#[inline]
fn compose_pair(starter: u32, ch: u32) -> Option<u32> {
    if (HANGUL_L_BASE..HANGUL_L_BASE + HANGUL_L_COUNT).contains(&starter)
        && (HANGUL_V_BASE..HANGUL_V_BASE + HANGUL_V_COUNT).contains(&ch)
    {
        let l_idx = starter - HANGUL_L_BASE;
        let v_idx = ch - HANGUL_V_BASE;
        return Some(HANGUL_S_BASE + (l_idx * HANGUL_V_COUNT + v_idx) * HANGUL_T_COUNT);
    }
    if (HANGUL_S_BASE..HANGUL_S_BASE + HANGUL_S_COUNT).contains(&starter)
        && (starter - HANGUL_S_BASE).is_multiple_of(HANGUL_T_COUNT)
        && (HANGUL_T_BASE + 1..HANGUL_T_BASE + HANGUL_T_COUNT).contains(&ch)
    {
        return Some(starter + (ch - HANGUL_T_BASE));
    }
    NFC_COMP_PAIRS
        .binary_search_by_key(&(starter, ch), |&(a, b, _)| (a, b))
        .ok()
        .map(|idx| NFC_COMP_PAIRS[idx].2)
}

/// Normalizes a UTF-8 string into Unicode Normalization Form C (`NFC`, UAX #15).
#[must_use]
pub(crate) fn normalize_nfc(input: &str) -> String {
    if input.is_ascii() {
        return input.to_owned();
    }

    let mut nfd: Vec<(u32, u8)> = Vec::with_capacity(input.len());
    for ch in input.chars() {
        decompose_cp_recursive(ch as u32, 0, &mut nfd);
    }

    // Canonical Ordering Algorithm: stably sort runs of non-starters (`ccc > 0`) ascending.
    let mut i = 0_usize;
    while i < nfd.len() {
        if nfd[i].1 == 0 {
            i += 1;
            continue;
        }
        let start = i;
        while i < nfd.len() && nfd[i].1 != 0 {
            i += 1;
        }
        nfd[start..i].sort_by_key(|&(_, cc)| cc);
    }

    // Canonical Composition Algorithm (UAX #15 §1.3).
    let mut composed: Vec<u32> = Vec::with_capacity(nfd.len());
    let mut starter_pos: Option<usize> = None;
    let mut last_cc: u8 = 0;

    for (cp, cc) in nfd {
        if let Some(s_idx) = starter_pos
            && (last_cc == 0 || last_cc < cc)
            && let Some(merged) = compose_pair(composed[s_idx], cp)
        {
            composed[s_idx] = merged;
            continue;
        }
        if cc == 0 {
            starter_pos = Some(composed.len());
            last_cc = 0;
        } else {
            last_cc = cc;
        }
        composed.push(cp);
    }

    let mut out = String::with_capacity(input.len());
    for cp in composed {
        if let Some(ch) = char::from_u32(cp) {
            out.push(ch);
        }
    }
    out
}
