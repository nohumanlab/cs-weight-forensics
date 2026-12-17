//! Pure-Rust SafeTensors dtype definitions, lossless bit-level decoders (`F64`/`F32`/`F16`/
//! `BF16`/`F8_E4M3`/`F8_E5M2`/ints/bool), and IEEE-754 anomaly classification.

use serde::{Deserialize, Serialize};

use crate::error::WfError;

/// Supported SafeTensors wire dtypes (`CS-WeightForensics Spec §1.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Dtype {
    F64,
    F32,
    F16,
    BF16,
    #[serde(rename = "F8_E4M3")]
    F8E4M3,
    #[serde(rename = "F8_E5M2")]
    F8E5M2,
    I64,
    I32,
    I16,
    I8,
    U64,
    U32,
    U16,
    U8,
    BOOL,
}

impl Dtype {
    /// Parses a canonical SafeTensors dtype string (`ExitCode 7` on unknown dtype).
    pub fn from_wire(s: &str) -> Result<Self, WfError> {
        match s {
            "F64" => Ok(Self::F64),
            "F32" => Ok(Self::F32),
            "F16" => Ok(Self::F16),
            "BF16" => Ok(Self::BF16),
            "F8_E4M3" => Ok(Self::F8E4M3),
            "F8_E5M2" => Ok(Self::F8E5M2),
            "I64" => Ok(Self::I64),
            "I32" => Ok(Self::I32),
            "I16" => Ok(Self::I16),
            "I8" => Ok(Self::I8),
            "U64" => Ok(Self::U64),
            "U32" => Ok(Self::U32),
            "U16" => Ok(Self::U16),
            "U8" => Ok(Self::U8),
            "BOOL" => Ok(Self::BOOL),
            other => Err(WfError::MalformedSafeTensors(
                format!("unsupported safetensors dtype '{other}'").into_boxed_str(),
            )),
        }
    }

    /// Canonical wire label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F64 => "F64",
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::F8E4M3 => "F8_E4M3",
            Self::F8E5M2 => "F8_E5M2",
            Self::I64 => "I64",
            Self::I32 => "I32",
            Self::I16 => "I16",
            Self::I8 => "I8",
            Self::U64 => "U64",
            Self::U32 => "U32",
            Self::U16 => "U16",
            Self::U8 => "U8",
            Self::BOOL => "BOOL",
        }
    }

    /// Element byte width on disk.
    #[must_use]
    pub const fn byte_size(self) -> usize {
        match self {
            Self::F64 | Self::I64 | Self::U64 => 8,
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::F16 | Self::BF16 | Self::I16 | Self::U16 => 2,
            Self::F8E4M3 | Self::F8E5M2 | Self::I8 | Self::U8 | Self::BOOL => 1,
        }
    }

    /// Returns `true` for floating-point dtypes capable of representing NaN/Inf/subnormals.
    #[must_use]
    pub const fn is_float(self) -> bool {
        matches!(
            self,
            Self::F64 | Self::F32 | Self::F16 | Self::BF16 | Self::F8E4M3 | Self::F8E5M2
        )
    }
}

/// Summary counters accumulated while decoding a bounded tensor slab.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SlabElementStats {
    pub total: u64,
    pub nan_count: u64,
    pub inf_count: u64,
    pub subnormal_count: u64,
    pub zero_count: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FloatKind {
    Normal,
    Zero,
    Subnormal,
    Inf,
    NaN,
}

fn classify_f64_bits(v: f64) -> FloatKind {
    if v.is_nan() {
        FloatKind::NaN
    } else if v.is_infinite() {
        FloatKind::Inf
    } else if v == 0.0 {
        FloatKind::Zero
    } else if v.is_subnormal() {
        FloatKind::Subnormal
    } else {
        FloatKind::Normal
    }
}

fn classify_f32_bits(v: f32) -> FloatKind {
    if v.is_nan() {
        FloatKind::NaN
    } else if v.is_infinite() {
        FloatKind::Inf
    } else if v == 0.0 {
        FloatKind::Zero
    } else if v.is_subnormal() {
        FloatKind::Subnormal
    } else {
        FloatKind::Normal
    }
}

/// Decodes IEEE-754 `F16` bits to `(f64, is_nan, is_inf, is_subnormal)`.
#[must_use]
pub fn decode_f16(bits: u16) -> f64 {
    let sign = if (bits & 0x8000) != 0 { -1.0_f64 } else { 1.0_f64 };
    let exp = (bits >> 10) & 0x1f;
    let frac = bits & 0x03ff;
    if exp == 0x1f {
        if frac == 0 {
            sign * f64::INFINITY
        } else {
            f64::NAN
        }
    } else if exp == 0 {
        if frac == 0 {
            sign * 0.0
        } else {
            sign * f64::from(frac) * (2.0_f64).powi(-24)
        }
    } else {
        let mant = 1.0_f64 + f64::from(frac) / 1024.0_f64;
        sign * mant * (2.0_f64).powi(i32::from(exp) - 15)
    }
}

fn classify_f16_bits(bits: u16) -> (f64, FloatKind) {
    let val = decode_f16(bits);
    let exp = (bits >> 10) & 0x1f;
    let frac = bits & 0x03ff;
    let kind = if exp == 0x1f {
        if frac == 0 {
            FloatKind::Inf
        } else {
            FloatKind::NaN
        }
    } else if exp == 0 {
        if frac == 0 {
            FloatKind::Zero
        } else {
            FloatKind::Subnormal
        }
    } else {
        FloatKind::Normal
    };
    (val, kind)
}

/// Decodes `BF16` bits cleanly into `f64` via exact zero-extended `f32` bits.
#[must_use]
pub fn decode_bf16(bits: u16) -> f64 {
    f64::from(f32::from_bits(u32::from(bits) << 16))
}

/// Encodes `f32` to nearest-even `BF16` bits (deterministic test fixture helper).
#[must_use]
pub fn encode_bf16_rne(val: f32) -> u16 {
    let bits = val.to_bits();
    if (bits & 0x7f80_0000) == 0x7f80_0000 && (bits & 0x007f_ffff) != 0 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let lsb = (bits >> 16) & 1;
    let round_bias = 0x7fff_u32.wrapping_add(lsb);
    (bits.wrapping_add(round_bias) >> 16) as u16
}

/// Encodes `f32` to IEEE-754 `F16` bits cleanly for multi-dtype tests.
#[must_use]
pub fn encode_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 0xff {
        if frac == 0 {
            return sign | 0x7c00;
        }
        return sign | 0x7e00 | ((frac >> 13) as u16).max(1);
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7c00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let mant = (frac | 0x0080_0000) >> (14 - new_exp);
        return sign | (mant as u16);
    }
    sign | ((new_exp as u16) << 10) | ((frac >> 13) as u16)
}

fn classify_f8_e4m3(b: u8) -> (f64, FloatKind) {
    let sign = if (b & 0x80) != 0 { -1.0_f64 } else { 1.0_f64 };
    let exp = (b >> 3) & 0x0f;
    let frac = b & 0x07;
    if exp == 0x0f && frac == 0x07 {
        return (f64::NAN, FloatKind::NaN);
    }
    if exp == 0 {
        if frac == 0 {
            return (sign * 0.0, FloatKind::Zero);
        }
        return (
            sign * f64::from(frac) * (2.0_f64).powi(-9),
            FloatKind::Subnormal,
        );
    }
    let mant = 1.0_f64 + f64::from(frac) / 8.0_f64;
    (
        sign * mant * (2.0_f64).powi(i32::from(exp) - 7),
        FloatKind::Normal,
    )
}

fn classify_f8_e5m2(b: u8) -> (f64, FloatKind) {
    let sign = if (b & 0x80) != 0 { -1.0_f64 } else { 1.0_f64 };
    let exp = (b >> 2) & 0x1f;
    let frac = b & 0x03;
    if exp == 0x1f {
        if frac == 0 {
            return (sign * f64::INFINITY, FloatKind::Inf);
        }
        return (f64::NAN, FloatKind::NaN);
    }
    if exp == 0 {
        if frac == 0 {
            return (sign * 0.0, FloatKind::Zero);
        }
        return (
            sign * f64::from(frac) * (2.0_f64).powi(-16),
            FloatKind::Subnormal,
        );
    }
    let mant = 1.0_f64 + f64::from(frac) / 4.0_f64;
    (
        sign * mant * (2.0_f64).powi(i32::from(exp) - 15),
        FloatKind::Normal,
    )
}

fn record_kind(stats: &mut SlabElementStats, kind: FloatKind) {
    stats.total += 1;
    match kind {
        FloatKind::Normal => {}
        FloatKind::Zero => stats.zero_count += 1,
        FloatKind::Subnormal => stats.subnormal_count += 1,
        FloatKind::Inf => stats.inf_count += 1,
        FloatKind::NaN => stats.nan_count += 1,
    }
}

/// Decodes a raw byte slab (`raw.len() % dtype.byte_size() == 0`) into `f64` values and
/// returns exact IEEE-754 element anomaly statistics.
pub fn decode_slab_to_f64(
    dtype: Dtype,
    raw: &[u8],
    out: &mut Vec<f64>,
) -> Result<SlabElementStats, WfError> {
    let width = dtype.byte_size();
    if !raw.len().is_multiple_of(width) {
        return Err(WfError::MalformedSafeTensors(
            format!(
                "slab byte length {} not aligned to dtype {} ({width}B)",
                raw.len(),
                dtype.as_str()
            )
            .into_boxed_str(),
        ));
    }
    let count = raw.len() / width;
    out.clear();
    out.reserve(count);
    let mut stats = SlabElementStats::default();

    match dtype {
        Dtype::F64 => {
            for &arr in raw.as_chunks::<8>().0 {
                let v = f64::from_le_bytes(arr);
                record_kind(&mut stats, classify_f64_bits(v));
                out.push(v);
            }
        }
        Dtype::F32 => {
            for &arr in raw.as_chunks::<4>().0 {
                let v32 = f32::from_le_bytes(arr);
                record_kind(&mut stats, classify_f32_bits(v32));
                out.push(f64::from(v32));
            }
        }
        Dtype::F16 => {
            for &chunk in raw.as_chunks::<2>().0 {
                let bits = u16::from_le_bytes(chunk);
                let (v, kind) = classify_f16_bits(bits);
                record_kind(&mut stats, kind);
                out.push(v);
            }
        }
        Dtype::BF16 => {
            for &chunk in raw.as_chunks::<2>().0 {
                let bits = u16::from_le_bytes(chunk);
                let v32 = f32::from_bits(u32::from(bits) << 16);
                record_kind(&mut stats, classify_f32_bits(v32));
                out.push(f64::from(v32));
            }
        }
        Dtype::F8E4M3 => {
            for &b in raw {
                let (v, kind) = classify_f8_e4m3(b);
                record_kind(&mut stats, kind);
                out.push(v);
            }
        }
        Dtype::F8E5M2 => {
            for &b in raw {
                let (v, kind) = classify_f8_e5m2(b);
                record_kind(&mut stats, kind);
                out.push(v);
            }
        }
        Dtype::I64 => decode_int_chunks(raw, 8, out, &mut stats, |c| {
            let mut a = [0_u8; 8];
            a.copy_from_slice(c);
            i64::from_le_bytes(a) as f64
        }),
        Dtype::I32 => decode_int_chunks(raw, 4, out, &mut stats, |c| {
            let mut a = [0_u8; 4];
            a.copy_from_slice(c);
            f64::from(i32::from_le_bytes(a))
        }),
        Dtype::I16 => decode_int_chunks(raw, 2, out, &mut stats, |c| {
            f64::from(i16::from_le_bytes([c[0], c[1]]))
        }),
        Dtype::I8 => decode_int_chunks(raw, 1, out, &mut stats, |c| f64::from(c[0] as i8)),
        Dtype::U64 => decode_int_chunks(raw, 8, out, &mut stats, |c| {
            let mut a = [0_u8; 8];
            a.copy_from_slice(c);
            u64::from_le_bytes(a) as f64
        }),
        Dtype::U32 => decode_int_chunks(raw, 4, out, &mut stats, |c| {
            let mut a = [0_u8; 4];
            a.copy_from_slice(c);
            f64::from(u32::from_le_bytes(a))
        }),
        Dtype::U16 => decode_int_chunks(raw, 2, out, &mut stats, |c| {
            f64::from(u16::from_le_bytes([c[0], c[1]]))
        }),
        Dtype::U8 | Dtype::BOOL => {
            decode_int_chunks(raw, 1, out, &mut stats, |c| f64::from(c[0]))
        }
    }
    Ok(stats)
}

fn decode_int_chunks<F>(
    raw: &[u8],
    width: usize,
    out: &mut Vec<f64>,
    stats: &mut SlabElementStats,
    f: F,
) where
    F: Fn(&[u8]) -> f64,
{
    for chunk in raw.chunks_exact(width) {
        let v = f(chunk);
        stats.total += 1;
        if v == 0.0 {
            stats.zero_count += 1;
        }
        out.push(v);
    }
}

/// Encodes finite `f64` values back into native SafeTensors little-endian bytes for
/// float weight mutation (`F64`, `F32`, `BF16`, `F16`). Fails closed on non-finite values
/// or unsupported/quantized dtypes (`ExitCode 4`).
pub fn encode_f64_slice_to_dtype(
    dtype: Dtype,
    vals: &[f64],
    out: &mut Vec<u8>,
) -> Result<(), WfError> {
    if let Some((idx, v)) = vals.iter().copied().enumerate().find(|(_, x)| !x.is_finite()) {
        return Err(WfError::PolicyBlocked(
            format!("refusing to encode non-finite weight value {v} at element {idx}")
                .into_boxed_str(),
        ));
    }
    let need = vals.len().saturating_mul(dtype.byte_size());
    out.clear();
    out.reserve(need);
    match dtype {
        Dtype::F64 => {
            for &v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        Dtype::F32 => {
            for &v in vals {
                let f = v as f32;
                if !f.is_finite() {
                    return Err(WfError::PolicyBlocked(
                        "f32 overflow during weight encoding".into(),
                    ));
                }
                out.extend_from_slice(&f.to_le_bytes());
            }
        }
        Dtype::BF16 => {
            for &v in vals {
                let bits = encode_bf16_rne(v as f32);
                if (bits & 0x7f80) == 0x7f80 {
                    return Err(WfError::PolicyBlocked(
                        "bf16 overflow/non-finite during weight encoding".into(),
                    ));
                }
                out.extend_from_slice(&bits.to_le_bytes());
            }
        }
        Dtype::F16 => {
            for &v in vals {
                let bits = encode_f16(v as f32);
                if (bits & 0x7c00) == 0x7c00 {
                    return Err(WfError::PolicyBlocked(
                        "f16 overflow/non-finite during weight encoding".into(),
                    ));
                }
                out.extend_from_slice(&bits.to_le_bytes());
            }
        }
        other => {
            return Err(WfError::PolicyBlocked(
                format!(
                    "weight mutation unsupported for dtype {}; use --metadata-only",
                    other.as_str()
                )
                .into_boxed_str(),
            ));
        }
    }
    Ok(())
}
