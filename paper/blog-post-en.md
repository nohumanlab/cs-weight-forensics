# The `\p{M}` Blind Spot: How One Missing Unicode Class Silences 61% of Thai Tokens in Open-Weight LLMs

> **Author:** Pond (`NoHuman Lab`, `hello@nohumanlab.com`) · **Website:** [`nohumanlab.com`](https://nohumanlab.com) · **Dataset:** [`paper/raw-cross-script-results.json`](raw-cross-script-results.json) · **Code:** [`github.com/nohumanlab/cs-weight-forensics`](https://github.com/nohumanlab/cs-weight-forensics) · **`$0.00` GPU Spend**

When an LLM has `1,579` dead Thai embedding rows clustered along a single untrained vector direction (`cos >= 0.985`) — leaving only `992` active out of `2,571` Thai tokens — the natural guess is training-data scarcity. Even Southeast-Asian fine-tunes such as `SeaLLMs-v3-1.5B-Chat` (`1,585` dead Thai rows) and `DeepSeek-R1-Distill-Qwen-1.5B` (`1,614` dead rows) fail to wake those embeddings up.

To find out why, we built a zero-unsafe, Pure-Rust BPE reachability auditor (`cs-weight-forensics script-xray`) and tested **14 real open-weight tokenizers** across **11 Unicode script sets** — then cross-checked the **5 Thai-audited SafeTensors checkpoints** in weight space.

## What Actually Happened Inside `tokenizer.json`

Every single one of the `2,571` Thai tokens in the `151,936`-token Qwen family (`Qwen2.5-3B-Instruct`, `Qwen3-4B`, `SeaLLMs-v3-1.5B-Chat`, `DeepSeek-R1-Distill-Qwen-1.5B`) has a complete, valid BPE merge derivation in `model.merges` (`151,387` rules). Rank `123,572` literally defines `"ท" + "ี่" -> "ที่"` (`ID 123828`).

Yet the shipped `pre_tokenizer.Split` regex uses GPT-style `\p{L}+` **without** `\p{M}` (`Nonspacing_Mark`, `Spacing_Mark`, `Enclosing_Mark`). In Thai, every above/below vowel and tone mark belongs to `\p{M}`. Before BPE runs, the pre-tokenizer cuts `"ที่"`, `"เป็น"`, and `"ไม่"` into `["ท", "ี่"]`, `["เป", "็น"]`, and `["ไม", "่"]`. Because merges never cross pre-tokenizer chunks, **`1,578` multi-mark Thai tokens (`61.38%`) — plus `1` incomplete UTF-8 entry (`ID 139793`) — are mathematically unreachable**.

## Five Tokenizer Lineages Across 14 Models

Auditing 14 pinned HuggingFace `tokenizer.json` releases revealed clear architectural differences:

1. **Mismatched `cl100k` Blind Regex (`Qwen2.5`, `Qwen3`, `SeaLLMs-v3`, `DeepSeek-R1-Distill`):** `1,578/2,571` Thai and `75/3,635` vocalized Arabic tokens severed. Counterfactual `--simulate-pm-fix` (`[\p{L}\p{M}]+`) recovers **`1,578` Thai** and **`73` Arabic** tokens, cutting sentence fertility by **`53.85%`** (`26 -> 12` tokens) and **`22.50%`** (`80 -> 62` tokens).
2. **Native-Blind `cl100k` (`Llama-3.1-8B`, `OLMo-2-1B`):** Trained directly under the `\p{M}`-blind regex, `Llama-3.1` never merged whole Thai words (`exact_vocab_token_id = null`), instead absorbing cross-boundary artifacts gluing marks onto subsequent consonants (`"็นท"`, `"่ได"`, `"้ม"`) or Devanagari danda punctuation (`U+0948 U+0902 U+0964`). Without `NFC` normalization, NFD Vietnamese shatters from `15` chunks into `33` chunks (`18 -> 52` tokens).
3. **Legacy `GPT-2` Blind (`GPT-2`, `OLMoE-1B-7B`, `SmolLM2-1.7B`):** With `0–30` Thai tokens, Thai and Myanmar collapse toward raw UTF-8 bytes (`116–120` Thai tokens; `186` Myanmar tokens = `3.00` tok/char).
4. **Modern `\p{M}`-Aware Regex (`gpt-oss-20B`, `Mistral-Nemo-2407`, `DeepSeek-V3`):** `0` pre-tokenizer splits across all 11 scripts, though byte-merge fragmentation still leaves `IncompleteUtf8` tokens (`107/234 = 45.73%` Myanmar in `Mistral-Nemo-2407`; `33/61 = 54.10%` in `DeepSeek-V3`).
5. **SentencePiece Metaspace (`Typhoon-2.1-Gemma3-4B`, `Mistral-7B-v0.3`):** `0` regex `\p{M}` splitting; `Typhoon-2.1` achieves `0.00%` unreachable across all 10 non-Latin/CJK scripts (`2,177/2,177` active Thai tokens) and the lowest fertility (`15` Thai, `12` Devanagari, `10` Bengali).

## Why You Must Not Hot-Patch Trained Models

It is tempting to edit `tokenizer.json` to add `\p{M}` onto a published Qwen checkpoint. **Do not do that without retraining.** Unlocking `ID 123828` (`"ที่"`), `ID 124027` (`"เป็น"`), and `ID 124033` (`"ไม่"`) routes live inference directly into collapsed dead-sink embedding rows (`cos >= 0.985`) that never received training updates.

Instead, run `cs-weight-forensics script-xray` **before pre-training**, and use `WeightSeal Tier A1` **after training** (`18` dead rows scrubbed on `OLMo-2-0425-1B`, `0.0` active logit diff, `KL = 3.235e-12`, Hybrid `Ed25519 + ML-DSA-65` verified).

All code, pinned hashes, Pure-Rust vector figure generators, and the full 14-model JSON dataset live in [`paper/`](./) (`ARTIFACT-REPRODUCE.md`).
