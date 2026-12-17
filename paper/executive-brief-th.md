# บทสรุปผู้บริหาร: ข้อค้นพบ `\p{M}` Blind Spot ข้าม 14 โมเดลระดับโลก

> **ผู้วิจัย:** Pond (`NoHuman Lab`, `hello@nohumanlab.com`) · **เว็บไซต์:** `https://nohumanlab.com` · **ค่าใช้จ่าย Cloud/GPU:** `$0.00` (CPU-Only Offline) · **โค้ดสาธารณะ:** `https://github.com/nohumanlab/cs-weight-forensics`

---

## 1. ประเด็นหลักสำหรับตัดสินใจเชิงยุทธศาสตร์

การตรวจสอบ `tokenizer.json` ของโมเดล Open-Weight ชั้นนำ **14 รุ่น** ข้าม **11 ชุดอักษร Unicode** ด้วยเอนจิน Pure Rust (`cs-weight-forensics script-xray`) ร่วมกับผลสแกน `.safetensors` จริง **5 รุ่น** (`p5`/`p5b`) ยืนยันหลักฐานทางคณิตศาสตร์ดังนี้:

1. **สาเหตุที่คำไทย 1,578 คำ (61.38%) ในตระกูล Qwen ตายคาคลังคำ ไม่ใช่เพราะ BPE Merge ขาด แต่เป็นเพราะ Regex ลืม `\p{M}`:**
   - โมเดลตระกูล Qwen ทั้ง 4 รุ่น (`Qwen2.5-3B-Instruct`, `Qwen3-4B`, `SeaLLMs-v3-1.5B-Chat`, `DeepSeek-R1-Distill-Qwen-1.5B`) ใช้ `vocab` (`151,643` core / `151,936` แถวเวกเตอร์ใน `.safetensors`) และ `merges` (`151,387` กฎ) ชุดเดียวกัน และมีกฎ BPE ครบ `2,571/2,571` คำ (`100%`).
   - ทว่า `pre_tokenizer.Split` ใช้ Regex `[^\r\n\p{L}\p{N}]?\p{L}+` ซึ่งจับเฉพาะ `\p{L}` (พยัญชนะ) แต่ไม่รวม `\p{M}` (สระบน/ล่างและวรรณยุกต์ เช่น `ั ิ ี ึ ื ุ ู ็ ่ ้ ๊ ๋ ์`) ทำให้คำอย่าง `"ที่"`, `"เป็น"`, `"ไม่"` ถูกหั่นขาดเป็น `["ท", "ี่"]`, `["เป", "็น"]`, `["ไม", "่"]` ก่อนเข้า BPE ส่งผลให้ token เต็มคำ **`1,578` ตัว (+ `1` partial UTF-8 `ID 139793` = `1,579`) ไม่สามารถถูกเรียกใช้ได้ตลอดกาล**.
   - **ผลกระทบลามสู่อารบิกและภาษาอื่น:** ภาษาอารบิกแบบใส่สระใน Qwen ถูกหั่นขาด `75 / 3,635` คำ (ลด token จาก `80 -> 62`, `-22.50%` เมื่อจำลอง `--simulate-pm-fix`) และไทยลดจาก `26 -> 12` token (`-53.85%`).
2. **การ Fine-Tune ภาษาเอเชียตะวันออกเฉียงใต้ไม่ช่วยให้ token ที่ถูกหั่นฟื้นคืน:**
   - เมื่อจับคู่กับเวกเตอร์จริงใน `.safetensors`, `Qwen2.5-3B` และ `Qwen3-4B` มีค่าตรงกันแบบ `1:1` (`992` active / `1,579` dead sink ที่ `cos >= 0.985`).
   - `SeaLLMs-v3-1.5B` (`986` active / `1,585` dead) และ `DeepSeek-R1-Distill-1.5B` (`957` active / `1,614` dead) ไม่เพียงปลุก `1,578` คำที่ถูกหั่นไม่ได้ แต่ยังพบ token ที่เรียกถึงได้แต่ตายเพิ่มอีกอย่างน้อย `6` และ `35` ตัว.
3. **ความต่าง 5 สายพันธุ์ Tokenizer ใน 14 โมเดลจริง:**
   - **Native-Blind (`Llama-3.1-8B`, `OLMo-2-1B`):** เทรน BPE บน Regex ที่ไม่มี `\p{M}` มาตั้งแต่ต้น ทำให้ตารางคำเรียนรู้ subword ผิดขอบเขต (เช่น `"็นท"`, `"่ได"`, `"้ม"`, `"ैं।"`) แทนคำสมบูรณ์ จึงมี `split = 0` แต่ขาดประสิทธิภาพและหั่นเวียดนาม NFD แตกเป็น `33` ชิ้นเมื่อไม่มี `NFC` normalizer (`18 -> 52` token).
   - **Modern `\p{M}`-Aware (`gpt-oss-20B` `o200k`, `Mistral-Nemo-2407`, `DeepSeek-V3`):** มี `PreTokenizerSplit = 0` ครบทุกอักษร, แต่ยังพบเศษ UTF-8 ครึ่งไบต์ (`IncompleteUtf8`) สูงในพม่า (`Mistral-Nemo` `107/234 = 45.73%`, `DeepSeek-V3` `33/61 = 54.10%`).
   - **SentencePiece/Metaspace (`Typhoon-2.1-Gemma3-4B`):** ปลอดปัญหาทั้งสองแบบ (`0.00%` unreachable ทุกภาษาเอเชียตะวันออกเฉียงใต้/อินเดีย/อารบิก, `2,177/2,177` ไทย active เต็มร้อย, fertility ต่ำสุด `15` token ไทย).

---

## 2. ข้อควรระวังสำคัญและจุดขายของ `cs-weight-forensics` (`WeightSeal Enterprise`)

- **คำเตือนเชิงวิศวกรรม (ห้าม Hot-Patch โมเดลที่เทรนเสร็จแล้ว):** การแก้ `\p{M}` ใส่ `tokenizer.json` บน Checkpoint ที่เทรนจบแล้วโดยไม่เทรนใหม่จะปลดล็อก ID อย่าง `123828` (`"ที่"`), `124027` (`"เป็น"`), `124033` (`"ไม่"`) ซึ่งนอนตายอยู่ใน Dead-Sink (`cos >= 0.985`) และยังไม่เคยถูกเทรน ส่งผลเสียต่อความแม่นยำการทายคำทันที.
- **บทบาทสองขั้นของชุดเครื่องมือ:**
  1. **ก่อนเทรน (`Community / Open-Core`):** รัน `cs-weight-forensics script-xray <tokenizer.json> --scripts all --simulate-pm-fix` เป็น Pre-Training Audit Gate เพื่อตรวจจับ `\p{M}` blind spot และเศษ UTF-8 ก่อนเสียเงินเทรน GPU.
  2. **หลังเทรน (`WeightSeal Enterprise`):** สำหรับ Checkpoint ที่เทรนเสร็จแล้ว ใช้ `WeightSeal Tier A1` (ที่พิสูจน์แล้วบน `OLMo-2-0425-1B`: ล้าง `18` แถวตาย, รักษา `11` แถวคลุมเครือ, `0.0` active logit diff, `KL = 3.235e-12`, เซ็นรับรอง `Ed25519 + ML-DSA-65`) พร้อม `moe-audit` (`OLMoE-1B-7B` ประหยัด VRAM `95.50%` ภายใต้ RAM `< 300 MiB`).

---

## 3. รายการเอกสารงานวิจัยและการทำซ้ำ (Reproducibility Artifacts)

- `The_pM_Blind_Spot_CS_WeightForensics_2026.pdf` (ฉบับ Typst PDF พร้อมกราฟ SVG 3 รูป)
- `arxiv/main.tex`, `arxiv/metrics.tex`, `arxiv/references.bib` และ `arxiv/figures/fig1..3.pdf` (ต้นฉบับ LaTeX 2 คอลัมน์พร้อมส่ง arXiv)
- `figures/fig1_cross_script_heatmap.svg`, `fig2_pm_split_mechanism_and_fertility.svg`, `fig3_joint_2x2_weight_sink.svg` (กราฟเวกเตอร์สร้างด้วย Pure Rust)
- `raw-cross-script-results.json`, `ARTIFACT-REPRODUCE.md` และ `blog-post-en.md`
