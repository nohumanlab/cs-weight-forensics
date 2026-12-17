# Artifact Reproducibility Guide (`cs-weight-forensics` v0.1.0)

This guide reproduces the 14-model cross-script `\p{M}` audit, Pure-Rust vector SVGs, compiled Typst PDF, and LaTeX bundle without Python, shell scripts in the repo, GPU spend (`$0.00`), or automated remote pushes.

---

## 1. Environment and Zero-Unsafe Build Verification

- **Language & Toolchain:** 100% Pure Rust (`#![forbid(unsafe_code)]`, `#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]`).
- **Typst Compiler (Optional for PDF rebuild):** `typst 0.15.1` using system fonts `Libertinus Serif`, `Loma` (Thai), and `DejaVu Sans Mono`.

Run offline checks across all three feature profiles:

```bash
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-./target}"
for feat in enterprise-full community commercial-licensed; do
  cargo clippy --offline --workspace --all-targets --no-default-features --features "$feat" -- -D warnings || \
    cargo clippy --offline -p cs-wf-cli --no-default-features --features "$feat" --all-targets -- -D warnings
done
cargo clippy --offline --workspace --all-targets -- -D warnings
cargo test --offline --workspace --all-targets -- --test-threads=4
cargo test --offline -p cs-wf-cli --no-default-features --features community --all-targets -- --test-threads=4
cargo test --offline -p cs-wf-cli --no-default-features --features commercial-licensed --all-targets -- --test-threads=4
cargo build --offline --release -p cs-wf-cli
ldd "$CARGO_TARGET_DIR/release/cs-weight-forensics"
```

---

## 2. Regenerate Pure-Rust Figures and Audit Any Pinned `tokenizer.json`

Regenerate all three SVG figures deterministically from `paper/raw-cross-script-results.json`:

```bash
cargo run --offline -p cs-wf-ctscan --example render_paper_figures -- \
  --input paper/raw-cross-script-results.json \
  --out-dir paper/figures
```

Audit any pinned HuggingFace `tokenizer.json` across all 11 Unicode script sets with counterfactual `\p{M}` simulation:

```bash
"$CARGO_TARGET_DIR/release/cs-weight-forensics" --json script-xray \
  /path/to/tokenizer.json --scripts all --simulate-pm-fix \
  --trace "ที่" --trace "เป็น" --trace "ไม่"
```

Rebuild the Typst PDF locally:

```bash
typst compile --root paper paper/typst/main.typ paper/The_pM_Blind_Spot_CS_WeightForensics_2026.pdf
```

---

## 3. Pinned 14-Model Tokenizer Provenance

Every number in the paper comes from [`raw-cross-script-results.json`](raw-cross-script-results.json) (whose 14-model tokenizer audit is strictly separated from the 5-model `p5` `.safetensors` joint `2x2` matrix archived in the companion 5-checkpoint weight-space summary):

| Slug | HuggingFace Repository | Pinned Commit SHA-1 | `tokenizer.json` SHA-256 (16-hex) | Lineage Class |
| :--- | :--- | :--- | :---: | :--- |
| `qwen2.5-3b-instruct` | `Qwen/Qwen2.5-3B-Instruct` | `aa8e72537993ba99e69dfaafa59ed015b17504d1` | `c0382117ea329cdf` | `cl100k_blind_mismatched_vocab` |
| `qwen3-4b` | `Qwen/Qwen3-4B` | `1cfa9a7208912126459214e8b04321603b3df60c` | `aeb13307a71acd8f` | `cl100k_blind_mismatched_vocab` |
| `seallms-v3-1.5b-chat` | `SeaLLMs/SeaLLMs-v3-1.5B-Chat` | `560ccd5b29391001dcd28ae9e5b3ead80ac76114` | `250cd9ded45fd75c` | `cl100k_blind_mismatched_vocab` |
| `deepseek-r1-distill-qwen-1.5b` | `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` | `ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562` | `88145e3c3249adc2` | `cl100k_blind_mismatched_vocab` |
| `llama-3.1-8b-unsloth` | `unsloth/Meta-Llama-3.1-8B-Instruct` | `a2856192dd7c25b842431f39c179a6c2c2f627d1` | `6b9e4e7fb171f92f` | `cl100k_blind_native_trained` |
| `olmo-2-0425-1b-instruct` | `allenai/OLMo-2-0425-1B-Instruct` | `48d788eca847d4d7548f375ad03d3c9312f6139e` | `73fd5254624f39a8` | `cl100k_blind_native_trained` |
| `gpt2` | `openai-community/gpt2` | `607a30d783dfa663caf39e06633721c8d4cfcd7e` | `8414cab924d8b9b3` | `gpt2_bytelevel_blind` |
| `olmoe-1b-7b` | `allenai/OLMoE-1B-7B-0924-Instruct` | `7f1c97f440f06ce36705e4f2b843edb5925f4498` | `b1fb1517c84c6d51` | `gpt2_bytelevel_blind` |
| `smollm2-1.7b-instruct` | `HuggingFaceTB/SmolLM2-1.7B-Instruct` | `31b70e2e869a7173562077fd711b654946d38674` | `9ca9acddb6525a19` | `gpt2_bytelevel_blind` |
| `gpt-oss-20b` | `openai/gpt-oss-20b` | `6cee5e81ee83917806bbde320786a8fb61efebee` | `0614fe83cadab421` | `o200k_pm_aware` |
| `mistral-nemo-instruct-2407` | `mistralai/Mistral-Nemo-Instruct-2407` | `04d8a90549d23fc6bd7f642064003592df51e9b3` | `e11c71726323d33d` | `o200k_pm_aware` |
| `deepseek-v3` | `deepseek-ai/DeepSeek-V3` | `e815299b0bcbac849fa540c768ef21845365c9eb` | `621ac2e32d0dba65` | `deepseek_v3_pm_aware` |
| `typhoon2.1-gemma3-4b` | `scb10x/typhoon2.1-gemma3-4b` | `449413dcc824fe759a59033c3f3cf5af741991c1` | `a872e3bb510a751b` | `sentencepiece_metaspace` |
| `mistral-7b-v0.3` | `mistralai/Mistral-7B-v0.3` | `caa1feb0e54d415e2df31207e5f4e273e33509b1` | `e553af6fff7d7ad7` | `sentencepiece_metaspace` |

---

## 4. Safety Warning and Kill-Switch

- Hot-patching `\p{M}` into `pre_tokenizer.Split` on an already-trained checkpoint without retraining is unsafe (`UNSAFE_TO_HOTPATCH_TRAINED_WEIGHTS`). Use `script-xray` before pre-training, and `WeightSeal Tier A1` (`sanitize --mode strict-active`) for already-trained checkpoints.
- Setting `export CS_WF_MODE=off` immediately disables CLI execution (`ExitCode 3`).
