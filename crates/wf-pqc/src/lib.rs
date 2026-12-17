#![forbid(unsafe_code)]
#![deny(clippy::all, clippy::unwrap_used, clippy::expect_used, clippy::panic)]

//! Non-separable Hybrid `Ed25519 + ML-DSA-65` (`FIPS 204`) release provenance.

pub mod error;
pub mod provenance;
