# CS-WeightForensics (`v0.1.0`)

**Pure-Rust Zero-Copy / Bounded-Slab Model Weight Forensics, Clean-Room Hygiene & Zero-Logit-Drift Certification Suite**

`CS-WeightForensics` (`cs-weight-forensics`) is a `#![forbid(unsafe_code)]`, air-gapped Pure-Rust toolkit for auditing `.safetensors` checkpoints, scanning dead/Thai vocabulary rows, enforcing zero-drift clean-room release hygiene (`WeightSeal Enterprise`), optimizing MoE expert memory tiers, and verifying live GPU/API integrity.

- **Zero Network & Zero Telemetry in Air-Gapped Cores:** Zero `libcurl`, `libssl`, `libcrypto`, or `tokio` dependencies.
- **Constant Bounded Memory:** Streams `<= 16 MiB` slabs (`O_NOFOLLOW | O_NONBLOCK`, `SLAB_IO_TIMEOUT_SECS = 30`) so multi-hundred-GB models stay under `512 MiB` host RSS.
- **Post-Quantum Signed Receipts:** Emits Hybrid `Ed25519 + ML-DSA-65` (`FIPS 204`) `SanitizerCertV1` and `ReleaseManifestV1` proofs enforcing explicit human-in-the-loop deployment gates.

---

## 1. Ten-Pillar Capability Portfolio

| # | Pillar | Subcommand | Edition Tier | Purpose |
| :---: | :--- | :--- | :---: | :--- |
| 1 | **B2B Weight Sanitizer & PQC Cert** | `sanitize`, `keygen`, `verify-cert` | `WeightSeal Enterprise` (`verify-cert` Open-Core) | Strips `__metadata__`/padding leaks, scrubs verified dead vocab rows via `ChaCha20`, verifies active `0` ULP / Softmax `KL <= 1e-7`, and seals `SanitizerCertV1` |
| 2 | **Pre-Ingest Weight Safety Gate** | `audit-safety` | `Community` (Apache-2.0) | Blocks pickle/ZIP masquerades, NaN/Inf/subnormals, header path leaks, row-norm spikes, and rank-1 trojan anomalies |
| 3 | **Weight CT-Scan, Thai & Script X-Ray** | `ct-scan`, `thai-xray`, `script-xray` | `Community` (Apache-2.0) | Disk-only HTSR spectral `alpha`, effective rank, Thai `U+0E00..=U+0E7F` dead-token census (`93.93%` I/O skip on 7B adapters), and 11-script `\p{M}` BPE reachability & counterfactual fertility simulation |
| 4 | **Init-RNG Forensics & Lineage Diff** | `inspect-init`, `lineage-diff` | `Community` (Apache-2.0) | Detects `cuRAND` Philox4x32-10 SM grids (`132/148/152`) vs CPU `ChaCha20` null control; computes cosine, relative L2, and centered Linear CKA |
| 5 | **MoE Fossil Surgery & Tier Planner** | `moe-audit` | `WeightSeal Enterprise` | Classifies unfused/fused-3D MoE experts into `hbm_hot`, `host_ram_warm`, `nvme_cold`, and `prune_candidates` (`SglangTierPlan`) |
| 6 | **Live API Silent-Quant Lie Detector** | `probe-api` | `Sovereign Pack` | Pure-`std` `TcpStream` forced-choice micro-probe (`<= 5` prompts) + fail-open `ProbeCircuitBreaker` detecting silent `BF16 -> INT4` downgrades |
| 7 | **Cloud GPU 5s Preflight Attestation** | `gpu-attest` | `Sovereign Pack` | Canonical `nvidia-smi` hardware/MIG preflight (`PROBE_TIMEOUT_SECS = 5`, `ExitCode 6`) + optional `--probe-json` BF16/FP16/Philox verification |
| 8 | **RSI Weight Hygiene Preset** | `sanitize --preset rsi-hygiene` | `WeightSeal Enterprise` | Deterministic post-training dead-row hygiene and clean-room serialization for iterative model generations |
| 9 | **Neural Nullspace Merkle Lineage** | `sanitize --nullspace-seal --parent-merkle-root` | `WeightSeal Enterprise` | Keyed `(I - U_k U_k^T)` nullspace watermark bound to parent `merkle_root` (`Frobenius >= 9,990 bps`) |
| 10 | **Checkpoint Spectral Early Warning** | `rsi-watch`, `ct-scan --baseline` | `WeightSeal Enterprise` | Compares consecutive checkpoints for alpha spikes, rank collapse, norm explosion, NaNs, and dead-row drift (`ExitCode 4` on `AbortCollapse`) |

---

## 2. Dual-Edition Feature Matrix

| Edition | Cargo Feature Flags | License | Included Capabilities |
| :--- | :--- | :--- | :--- |
| **Community** | `--no-default-features --features community` | `Apache-2.0` | `inspect-init`, `audit-safety`, `ct-scan`, `thai-xray`, `script-xray`, `lineage-diff`, `verify-cert`, `license-inspect`, `license-verify` |
| **WeightSeal Enterprise** | `--no-default-features --features commercial-licensed` | Commercial (`LicenseV1`) | All Community + `sanitize`, `keygen`, `moe-audit`, `rsi-watch` (`ct-scan --baseline`) |
| **Sovereign Pack** | `--no-default-features --features commercial-licensed` | Commercial + Hybrid PQC | All WeightSeal Enterprise + `probe-api`, `gpu-attest` (enforces Hybrid `Ed25519 + ML-DSA-65` by default) |

> **Commercial Licensing:** Contact `hello@nohumanlab.com` or visit `https://nohumanlab.com` for air-gapped `WeightSeal Enterprise` and `Sovereign Pack` licensing.

---

## 3. Quickstart

```bash
# 1. Inspect compiled edition & capabilities
cs-weight-forensics --json license-inspect

# 2. Community open-core pre-ingest safety gate & CT-scan (no license needed)
cs-weight-forensics --json audit-safety /path/to/checkpoint
cs-weight-forensics --threads 4 --json ct-scan /path/to/checkpoint
cs-weight-forensics --json thai-xray /path/to/checkpoint --tokenizer /path/to/tokenizer.json
cs-weight-forensics --json script-xray /path/to/tokenizer.json --scripts all --simulate-pm-fix

# 3. Commercial WeightSeal Enterprise air-gapped sanitization + Hybrid PQC cert
cs-weight-forensics --license enterprise.license.json --license-vk cswrld-issuer.pub \
  --json sanitize /path/to/checkpoint --apply --out-dir /path/to/clean-checkpoint \
  --mode strict-active --scrub-mask dead_tokens.json --key customer.key --scheme hybrid

# 4. Offline verification (Open-Core, zero private keys required)
cs-weight-forensics --json verify-cert /path/to/clean-checkpoint \
  --cert /path/to/clean-checkpoint/weightseal.cert.v1.json --vk customer.key.pub --require-pqc
```

---

## 4. Documentation Index

- [`SECURITY.md`](SECURITY.md) — Threat model, `O_NOFOLLOW`, bounded slab streaming, and Hybrid PQC invariants.
- [`paper/The_pM_Blind_Spot_CS_WeightForensics_2026.pdf`](paper/The_pM_Blind_Spot_CS_WeightForensics_2026.pdf) — Research paper (*The `\p{M}` Blind Spot: How Unicode Combining-Mark Pre-Tokenizer Splits Create Untrained Weight Sinks in Multilingual LLMs*).
- [`paper/ARTIFACT-REPRODUCE.md`](paper/ARTIFACT-REPRODUCE.md) — Reproducibility guide for the 14-model cross-script audit, vector SVGs, and Typst/LaTeX artifacts.
- [`https://nohumanlab.com`](https://nohumanlab.com) — Research lab dossiers, benchmark summaries, and air-gapped enterprise licensing (`hello@nohumanlab.com`).

## 5. Contacts & Repository

- **Website:** `https://nohumanlab.com`
- **Source Repository:** `https://github.com/nohumanlab/cs-weight-forensics`
- **Research Contact:** `hello@nohumanlab.com`
- **Commercial Licensing:** `hello@nohumanlab.com`
- **Security Advisories:** `security@nohumanlab.com`
