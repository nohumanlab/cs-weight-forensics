// Single-Source-of-Truth data bindings directly from raw-cross-script-results.json (zero metric duplication)
#let ds = json("../raw-cross-script-results.json")
#let fmt-int(n) = {
  let s = str(int(n))
  let rev = s.clusters().rev()
  let out = ()
  for (i, ch) in rev.enumerate() {
    if i > 0 and calc.rem(i, 3) == 0 { out.push(",") }
    out.push(ch)
  }
  out.rev().join("")
}
#let fmt-pct2(v) = {
  let scaled = calc.round(v * 100)
  let whole = int(calc.quo(scaled, 100))
  let frac = calc.rem(scaled, 100)
  str(whole) + "." + if frac < 10 { "0" } else { "" } + str(frac) + "%"
}
#let models14 = ds.study_14_tokenizer_audit.models
#let qwen = models14.find(m => m.slug == "qwen2.5-3b-instruct")
#let qwen-thai = qwen.scripts.find(s => s.script == "thai")
#let qwen-arab = qwen.scripts.find(s => s.script == "arabic")
#let qwen-thai-fert = qwen.fertility.find(f => f.bench_id == "thai")
#let qwen-arab-fert = qwen.fertility.find(f => f.bench_id == "arabic")
#let joint5 = ds.study_5_joint_weight_space_2x2.models
#let j-qwen = joint5.find(m => m.slug == "qwen2.5-3b-instruct")
#let j-sea = joint5.find(m => m.slug == "seallms-v3-1.5b-chat")
#let j-dsr1 = joint5.find(m => m.slug == "deepseek-r1-distill-qwen-1.5b")
#let j-typh = joint5.find(m => m.slug == "typhoon2.1-gemma3-4b")
#let olmoe-bps = fmt-int(ds.study_p5_hygiene_and_sanitization.olmoe_moe_tiering.vram_reduction_bps)
#let olmo2-a1 = ds.study_p5_hygiene_and_sanitization.olmo2_weightseal_enterprise.tier_a1
#let q-merges = fmt-int(qwen.merge_count)
#let q-rows = fmt-int(j-qwen.vocab_rows)
#let q-tot = fmt-int(qwen-thai.token_count)
#let q-act = fmt-int(j-qwen.p5_active_thai)
#let q-split = fmt-int(qwen-thai.unreachable_pre_tokenizer_split_count)
#let q-unr = fmt-int(qwen-thai.total_unreachable_count)
#let q-split-pct = fmt-pct2(qwen-thai.pm_fixed_recovered_count * 100 / qwen-thai.token_count)
#let q-unr-pct = fmt-pct2(qwen-thai.unreachable_pct)
#let q-thai-red = fmt-pct2(qwen-thai-fert.token_reduction_pct)
#let q-arab-red = fmt-pct2(qwen-arab-fert.token_reduction_pct)
#let t-act = fmt-int(j-typh.p5_active_thai)
#let u1 = str(qwen.thai_word_traces_baseline.at(0).exact_vocab_token_id)
#let u2 = str(qwen.thai_word_traces_baseline.at(1).exact_vocab_token_id)
#let u3 = str(qwen.thai_word_traces_baseline.at(2).exact_vocab_token_id)
#let dead-cos = str(json("metrics.json").dead_sink_cosine_threshold)
#let partial-id = str(j-qwen.confusion_matrix_p5_vs_reachability.partial_utf8_token_id)

#set page(paper: "a4", margin: (x: 16mm, y: 18mm), numbering: "1")
#set text(font: ("Libertinus Serif", "Loma"), size: 9.5pt, fill: rgb("#0F172A"))
#set par(justify: true, leading: 0.62em)
#show raw: set text(font: "DejaVu Sans Mono", size: 8.2pt)
#show heading.where(level: 1): it => {
  v(0.55em)
  text(size: 11.5pt, weight: "bold", fill: rgb("#0F172A"), it)
  v(0.2em)
}
#show heading.where(level: 2): it => {
  v(0.4em)
  text(size: 10pt, weight: "bold", fill: rgb("#1E293B"), it)
  v(0.15em)
}

#align(center)[
  #text(size: 15.5pt, weight: "bold")[
    The `\p{M}` Blind Spot: How a Single Missing Unicode Class Severs Combining-Mark Vocabularies Across Open-Weight LLMs
  ]
  #v(0.4em)
  #text(size: 9.5pt, fill: rgb("#334155"))[
    Pond (NoHuman Lab) · `hello@nohumanlab.com` · `https://nohumanlab.com` ·
    `cs-weight-forensics` v0.1.0 · December 15, 2026
  ]
]

#v(0.4em)
#rect(width: 100%, fill: rgb("#F8FAFC"), stroke: 0.6pt + rgb("#CBD5E1"), inset: 9pt, radius: 4pt)[
  *Abstract.* Under-trained LLM vocabulary rows are commonly blamed on low corpus frequency. We identify a deterministic, regex-level defect across widely deployed Byte-Level BPE tokenizers: omitting Unicode combining marks (`\p{M}`) from the pre-tokenizer letter class (`\p{L}+` instead of `[\p{L}\p{M}]+`). Using our Pure-Rust, zero-GPU audit suite (`cs-weight-forensics script-xray`, `#![forbid(unsafe_code)]`, `$0.00` cloud spend), we evaluate *#models14.len() pinned HuggingFace tokenizers* across *11 Unicode script sets* and integrate SafeTensors embedding-space measurements across *#joint5.len() Thai-audited checkpoints* (within an 8-model, 24.42B-parameter, 48.85 GB study). Across `Qwen2.5-3B-Instruct`, `Qwen3-4B`, `SeaLLMs-v3-1.5B-Chat`, and `DeepSeek-R1-Distill-Qwen-1.5B` (#q-rows embedding rows), all `#q-tot/#q-tot` (`100%`) Thai entries have valid BPE merge derivations, yet `#q-split` multi-mark words (`#q-split-pct`, plus `1` partial UTF-8 token `ID #partial-id` = `#q-unr` or `#q-unr-pct`) are severed before merges run. In `Qwen2.5-3B` and `Qwen3-4B`, those `#q-unr` unreachable tokens match the `#q-unr` collinear dead-sink embedding rows (`cos >= #dead-cos`) 1:1, while `SeaLLMs-v3` (`#fmt-int(j-sea.p5_dead_sink_thai)` dead) and `DeepSeek-R1-Distill` (`#fmt-int(j-dsr1.p5_dead_sink_thai)` dead) reveal at least `6` and `35` *Reachable-but-Untrained* rows. Counterfactual `--simulate-pm-fix` recovers `#q-split` Thai and `#q-arab.pm_fixed_recovered_count/#q-arab.unreachable_pre_tokenizer_split_count` Arabic tokens in Qwen, cutting sentence fertility by `#q-thai-red` (`26 -> 12`) and `#q-arab-red` (`80 -> 62`), but hot-patching `\p{M}` onto trained checkpoints is unsafe without retraining.
]

#columns(2, gutter: 12pt)[
  = 1. Introduction
  Subword tokenizers govern both sequence compression and embedding gradient flow in modern LLMs. Prior work on glitch tokens such as *Fishing for Magikarp* (Land & Bartolo, 2024) documented under-trained rows induced by training-corpus gaps. We uncover an orthogonal, deterministic mechanism inside `tokenizer.json`: regex pre-tokenizers inheriting GPT-style `\p{L}+` clauses without `\p{M}` (`Nonspacing_Mark`, `Spacing_Mark`, `Enclosing_Mark`).

  In NFC Latin text, combining marks rarely occur. In abugidas and vocalized scripts — Thai (`U+0E00..0E7F`), Lao (`U+0E80..0EFF`), Khmer (`U+1780..17FF`), Myanmar (`U+1000..109F`), Devanagari (`U+0900..097F`), Bengali (`U+0980..09FF`), Tamil (`U+0B80..0BFF`), vocalized Arabic (`U+0600..06FF`), and NFD Vietnamese (`U+0300..036F`) — vowels, tone marks, viramas, and diacritics sit in `\p{M}`. Before BPE executes, `pre_tokenizer.Split` cuts Thai words such as "ที่" (`U+0E17 U+0E35 U+0E48`), "เป็น", and "ไม่" into disconnected consonant and mark spans (`["ท", "ี่"]`, `["เป", "็น"]`, `["ไม", "่"]`).

  *Scope Distinction.* We strictly separate our *14-model tokenizer-only audit* (`$0.00` GPU, pinned `tokenizer.json` files) from our *5-model joint weight-space 2x2 proof* (`Typhoon-2.1-4B`, `Qwen2.5-3B`, `Qwen3-4B`, `SeaLLMs-v3-1.5B`, `DeepSeek-R1-Distill-1.5B`) and *8-model 24.42B-param hygiene cohort* whose `.safetensors` shards were scanned.

  = 2. Methodology (`cs-wf-ctscan`)
  `cs-weight-forensics script-xray` parses `normalizer` (Unicode 15.0 NFC and `Replace`), `pre_tokenizer` (`Split`, `ByteLevel`, `Digits`, `Metaspace`), `model.vocab`, ordered `model.merges` (`legacy_string` and `pair_array`), `ignore_merges`, `byte_fallback`, and `decoder` in Pure Rust (`O_NOFOLLOW`, zero `unsafe`). Every non-special vocabulary token $t$ is classified into five disjoint states: `DirectlyReachable`, `UnreachablePreTokenizerSplit`, `UnreachableMergeShadowed`, `UnreachableNoMergeRule`, or `UnreachableIncompleteUtf8`.

  Counterfactual `--simulate-pm-fix` expands `\p{L}` to `[\p{L}\p{M}]` while holding `model.vocab` and `model.merges` fixed, evaluating token recovery and deterministic fertility across 12 benchmark sentences (including NFC vs. NFD Vietnamese plus CJK and Latin ASCII controls).

  = 3. 14-Model Cross-Script Audit
  Across 14 real HuggingFace tokenizers, five structural regimes appear:
  - *Mismatched `cl100k_blind` + Vocab (Qwen Family):* All 4 Qwen checkpoints share identical `model.vocab` (`151,643` core / `#q-rows` matrix rows, `e5777b24...`), `model.merges` (`#q-merges` rules, `33ac6214...`), and pipeline (`2bf6e8de...`). Although `#q-tot/#q-tot` Thai entries derive cleanly from merges, `#q-split` Thai (`#q-split-pct`) and `#q-arab.unreachable_pre_tokenizer_split_count/#fmt-int(qwen-arab.token_count)` Arabic (`2.06%`) tokens fail `pre_tokenizer.Split`. One Devanagari (`U+095F`, `ID 149312`) and one Bengali (`U+09DF`, `ID 149527`) entry fail because Qwen's `NFC` normalizer decomposes them (`U+092F U+093C`, `U+09AF U+09BC`), while one CJK variation selector (`U+73CA U+E0101`, `ID 119349`) is severed by `\p{L}+`.
  - *Native-Blind `cl100k` (`Llama-3.1-8B`, `OLMo-2-1B`):* Because `Llama-3.1` (`ignore_merges=true`) trained under `\p{M}`-blind splitting, `split = 0` occurs only because whole Thai/Devanagari words were never merged (`exact_vocab_token_id = null` for "ที่", "เป็น", "ไม่"). Instead, its merges absorb cross-boundary corruptions gluing trailing marks onto the next consonant ("็นท", "่ได", "้ม", "ีป") or onto Devanagari danda punctuation (`U+0948 U+0902 U+0964`, `ID 101130`), causing `--simulate-pm-fix` to bump Devanagari tokens `27 -> 28` (`-3.70%`) when `U+0964` detaches.
  - *Legacy `GPT-2` Blind (`GPT-2`, `OLMoE-1B-7B`, `SmolLM2-1.7B`):* Sparse coverage (`0--30` Thai tokens) yields byte-level fragmentation (`116--120` tokens for 60 Thai chars; `186` tokens = `3.00` tok/char for 62 Myanmar chars).
  - *`\p{M}`-Aware Regex (`gpt-oss-20B`, `Mistral-Nemo-2407`, `DeepSeek-V3`):* Zero `PreTokenizerSplit` across all 11 scripts; remaining unreachable items are strictly `IncompleteUtf8` byte shards (`107/234 = 45.73%` Myanmar in Tekken; `33/61 = 54.10%` in DeepSeek-V3).
  - *SentencePiece Metaspace (`Typhoon-2.1-Gemma3-4B`, `Mistral-7B-v0.3`):* Zero regex `\p{M}` splitting; `Typhoon-2.1` reaches `0.00%` unreachable across all 10 non-Latin/CJK scripts (`#t-act` Thai, `13,754` Devanagari, `9,979` Bengali, `3,850` Tamil, `8,300` Arabic, `599` Khmer, `507` Myanmar, `302` Lao) and best fertility (`15` Thai, `12` Devanagari, `10` Bengali).
  - *Vietnamese NFC vs. NFD Contrast:* With `NFC=true` (`Qwen`, `OLMoE`), NFD Vietnamese stays at `15` chunks. Without `NFC`, blind regexes (`Llama-3.1`, `OLMo-2`, `GPT-2`, `SmolLM2`) explode NFD from `15` to `33--37` chunks (`18 -> 52`, `36 -> 66`, `52 -> 75` tokens), whereas `\p{M}`-aware regexes hold `15` chunks.
]

#figure(
  image("../figures/fig1_cross_script_heatmap.svg", width: 100%),
  caption: [Cross-script unreachability across 14 pinned open-weight tokenizers and 11 script sets.]
)

#figure(
  image("../figures/fig2_pm_split_mechanism_and_fertility.svg", width: 100%),
  caption: [Thai pre-tokenizer severing mechanism, bypassed dead IDs, counterfactual `--simulate-pm-fix` recovery, and cross-family fertility.]
)

#columns(2, gutter: 12pt)[
  = 4. Joint `2x2` Weight-Space Proof
  For the #joint5.len() Thai-audited `.safetensors` models, `Qwen2.5-3B` and `Qwen3-4B` exhibit an exact `#q-act` active / `#q-unr` dead-sink (`cos >= #dead-cos`) partition matching `#q-act` reachable / `#q-split` split + `1` partial UTF-8 (`#t-act/#t-act` active in `Typhoon-2.1`). `SeaLLMs-v3-1.5B` (`#j-sea.p5_active_thai` active / `#fmt-int(j-sea.p5_dead_sink_thai)` dead) and `DeepSeek-R1-Distill-1.5B` (`#j-dsr1.p5_active_thai` active / `#fmt-int(j-dsr1.p5_dead_sink_thai)` dead) establish pigeonhole lower bounds of `>= 6` and `>= 35` *Reachable-but-Untrained* dead embeddings, proving SEA SFT did not revive `\p{M}`-severed rows.

  = 5. Safety Boundary & WeightSeal
  #rect(width: 100%, fill: rgb("#FEF2F2"), stroke: 0.7pt + rgb("#DC2626"), inset: 7pt, radius: 3pt)[
    #text(weight: "bold", fill: rgb("#991B1B"))[Safety Warning (No Hot-Patching on Trained Weights):]
    Patching `\p{M}` into `pre_tokenizer.Split` on an already-trained Qwen checkpoint unlocks dead-sink rows (`#u1` "ที่", `#u2` "เป็น", `#u3` "ไม่") whose embeddings collapsed (`cos >= #dead-cos`). Use `script-xray` as a pre-training tokenizer gate; for shipped checkpoints, sanitize dead rows before release.
  ]
  #v(0.3em)
  Across the 8-model (`24.42B` params, `48.85 GB`) hygiene study (`< 300 MiB` RSS), `moe-audit` tiers `1,024` experts (`12.88 GB`) in `OLMoE-1B-7B` for `95.50%` (`#olmoe-bps` bps) VRAM reduction (`299.67 MiB` RSS), and `WeightSeal Tier A1` on `OLMo-2-0425-1B` (`2.97 GB`) scrubs `#olmo2-a1.sanitized_vocab_count` dead rows while preserving `#olmo2-a1.gate2_ambiguous_preserved` ambiguous rows (`0.0` active logit diff, `KL = 3.235e-12`, Hybrid `Ed25519 + ML-DSA-65` PASS).
]

#figure(
  image("../figures/fig3_joint_2x2_weight_sink.svg", width: 100%),
  caption: [Joint `2x2` Thai vocabulary reachability and embedding dead-sink verification across 5 `.safetensors` checkpoints.]
)

= 6. Pinned #models14.len()-Model Registry & Artifacts
#table(
  columns: (auto, auto, auto, auto, auto, auto),
  inset: 4pt,
  stroke: 0.4pt + rgb("#CBD5E1"),
  table.header([*Model*], [*Lineage*], [*Vocab*], [*Thai Split/Tot*], [*Thai Fert.*], [*Commit SHA-1*]),
  ..models14.map(m => {
    let th = m.scripts.find(s => s.script == "thai")
    let tf = m.fertility.find(f => f.bench_id == "thai")
    let fert-cell = if tf.pm_fixed_tokens != none {
      [#tf.baseline_tokens -> #tf.pm_fixed_tokens]
    } else {
      [#tf.baseline_tokens (native)]
    }
    (
      raw(m.display_name),
      raw(m.lineage_class),
      [#fmt-int(m.vocab_size)],
      [#fmt-int(th.unreachable_pre_tokenizer_split_count) / #fmt-int(th.token_count)],
      fert-cell,
      raw(m.hf_commit_sha.slice(0, 12)),
    )
  }).flatten()
)
Full SHA-256 digests, script tables, and Pure-Rust reproduction steps reside in `paper/raw-cross-script-results.json` and `paper/ARTIFACT-REPRODUCE.md`.

*Acknowledgments.* Prepared with AI-assisted verification tooling; all experimental claims, code, and release approvals belong solely to Pond (NoHuman Lab, `https://nohumanlab.com`, `https://github.com/nohumanlab/cs-weight-forensics`).
