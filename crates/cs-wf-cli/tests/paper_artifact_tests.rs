use std::collections::HashMap;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};

use tempfile::TempDir;

use cs_wf_core::fs_safe::read_bounded_bytes_nofollow;
use cs_wf_core::limits::{
    MAX_AUX_JSON_BYTES, MOE_PRUNE_DUP_COSINE_THRESHOLD, PUBLIC_CONTACT_EMAIL, PUBLIC_ORG_NAME,
    PUBLIC_SECURITY_EMAIL, PUBLIC_WEBSITE_URL,
};

fn repo_root() -> Result<PathBuf, Box<dyn Error>> {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .ok_or("failed to resolve workspace root")?;
    Ok(root.to_path_buf())
}

fn check_regular_non_symlink(path: &Path) -> Result<Vec<u8>, Box<dyn Error>> {
    let meta = fs::symlink_metadata(path)?;
    if meta.file_type().is_symlink() {
        return Err(format!("symlink refused: {}", path.display()).into());
    }
    if !meta.file_type().is_file() {
        return Err(format!("expected regular file: {}", path.display()).into());
    }
    Ok(read_bounded_bytes_nofollow(path, MAX_AUX_JSON_BYTES)?)
}

fn check_latex_balanced(tex: &str) -> Result<(), Box<dyn Error>> {
    let mut stack: Vec<String> = Vec::new();
    let mut rest = tex;
    while let Some(pos) = rest.find('\\') {
        let after = &rest[pos..];
        if let Some(body) = after.strip_prefix("\\begin{")
            && let Some(end_b) = body.find('}')
        {
            stack.push(body[..end_b].to_owned());
            rest = &body[end_b + 1..];
            continue;
        }
        if let Some(body) = after.strip_prefix("\\end{")
            && let Some(end_b) = body.find('}')
        {
            let env = &body[..end_b];
            let popped = stack.pop().ok_or_else(|| format!("unmatched \\end{{{env}}}"))?;
            if popped != env {
                return Err(format!("mismatched LaTeX environment: {popped} vs {env}").into());
            }
            rest = &body[end_b + 1..];
            continue;
        }
        rest = &after[1..];
    }
    if !stack.is_empty() {
        return Err(format!("unclosed LaTeX environments: {stack:?}").into());
    }
    Ok(())
}

fn check_no_placeholders(label: &str, text: &str) -> Result<(), Box<dyn Error>> {
    for forbidden in ["TBD", "TODO", "FIXME", "XXX"] {
        if text.contains(forbidden) {
            return Err(format!("{label} contains placeholder {forbidden}").into());
        }
    }
    Ok(())
}

fn check_pure_ascii(label: &str, raw: &[u8]) -> Result<(), Box<dyn Error>> {
    if let Some((offset, byte)) = raw.iter().enumerate().find(|(_, b)| !b.is_ascii()) {
        return Err(format!("{label} contains non-ASCII byte 0x{byte:02x} at offset {offset}").into());
    }
    Ok(())
}

fn fmt_commas(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (idx, ch) in s.chars().enumerate() {
        if idx > 0 && (s.len() - idx).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

fn check_contains_all(label: &str, text: &str, needles: &[&str]) -> Result<(), Box<dyn Error>> {
    for needle in needles {
        if !text.contains(needle) {
            return Err(format!("{label} missing expected metric '{needle}'").into());
        }
    }
    Ok(())
}

fn check_contains_none(label: &str, text: &str, forbidden: &[&str]) -> Result<(), Box<dyn Error>> {
    for needle in forbidden {
        if text.contains(needle) {
            return Err(format!("{label} contains forbidden marker '{needle}'").into());
        }
    }
    Ok(())
}

fn validate_paper_bundle(paper: &Path) -> Result<(), Box<dyn Error>> {
    let json_bytes = check_regular_non_symlink(&paper.join("raw-cross-script-results.json"))?;
    let raw_json_text = String::from_utf8(json_bytes.clone())?;
    let ds: serde_json::Value = serde_json::from_slice(&json_bytes)?;
    if ds["schema"] != "cswrld.weight_forensics_cross_script_paper.v1" {
        return Err("unexpected paper dataset schema".into());
    }
    if ds["study_14_tokenizer_audit"]["model_count"] != 14 {
        return Err("unexpected study_14 model_count".into());
    }
    let models = ds["study_14_tokenizer_audit"]["models"]
        .as_array()
        .ok_or("missing models array")?;
    if models.len() != 14 {
        return Err("expected 14 models in study_14".into());
    }
    let joint = ds["study_5_joint_weight_space_2x2"]["models"]
        .as_array()
        .ok_or("missing 5-model joint array")?;
    if joint.len() != 5 {
        return Err("expected 5 models in study_5".into());
    }

    let qwen = models
        .iter()
        .find(|m| m["slug"] == "qwen2.5-3b-instruct")
        .ok_or("missing qwen2.5-3b-instruct")?;
    let qwen_scripts: HashMap<&str, &serde_json::Value> = qwen["scripts"]
        .as_array()
        .ok_or("missing qwen scripts")?
        .iter()
        .filter_map(|r| r["script"].as_str().map(|s| (s, r)))
        .collect();
    let thai = qwen_scripts.get("thai").ok_or("missing thai row")?;
    let thai_split = thai["unreachable_pre_tokenizer_split_count"]
        .as_u64()
        .ok_or("missing thai split count")?;
    let thai_total = thai["total_unreachable_count"]
        .as_u64()
        .ok_or("missing thai total unreachable")?;
    if thai["token_count"] != 2571 || thai["pm_fixed_recovered_count"] != thai_split || thai_split + 1 != thai_total {
        return Err("unexpected qwen thai reachability partition".into());
    }

    let arabic = qwen_scripts.get("arabic").ok_or("missing arabic row")?;
    if arabic["unreachable_pre_tokenizer_split_count"] != 75 || arabic["pm_fixed_recovered_count"] != 73 {
        return Err("unexpected qwen arabic counts".into());
    }

    let qwen_merges = qwen["merge_count"].as_u64().ok_or("missing merge_count")?;
    let qwen_joint = joint
        .iter()
        .find(|m| m["slug"] == "qwen2.5-3b-instruct")
        .ok_or("missing joint qwen")?;
    let qwen_vocab_rows = qwen_joint["vocab_rows"].as_u64().ok_or("missing vocab_rows")?;
    let qwen_active_thai = qwen_joint["p5_active_thai"].as_u64().ok_or("missing p5_active_thai")?;
    let partial_utf8_id = qwen_joint["confusion_matrix_p5_vs_reachability"]["partial_utf8_token_id"]
        .as_u64()
        .ok_or("missing confusion_matrix_p5_vs_reachability.partial_utf8_token_id")?
        .to_string();
    let dead_sink_cos = format!("{MOE_PRUNE_DUP_COSINE_THRESHOLD:.3}");
    let bounds_note = qwen_joint["confusion_matrix_p5_vs_reachability"]["bounds_note"]
        .as_str()
        .ok_or("missing bounds_note")?;
    if !bounds_note.contains(&partial_utf8_id) {
        return Err("bounds_note missing partial utf8 token id".into());
    }

    let qwen_fert: HashMap<&str, &serde_json::Value> = qwen["fertility"]
        .as_array()
        .ok_or("missing qwen fertility")?
        .iter()
        .filter_map(|r| r["bench_id"].as_str().map(|s| (s, r)))
        .collect();
    let thai_red_num = format!(
        "{:.2}",
        qwen_fert.get("thai").and_then(|r| r["token_reduction_pct"].as_f64()).ok_or("missing thai reduction")?
    );
    let arabic_red_num = format!(
        "{:.2}",
        qwen_fert.get("arabic").and_then(|r| r["token_reduction_pct"].as_f64()).ok_or("missing arabic reduction")?
    );
    let thai_red_plain = format!("{thai_red_num}%");
    let arabic_red_plain = format!("{arabic_red_num}%");
    let thai_red_tex = format!("{thai_red_num}\\%");
    let arabic_red_tex = format!("{arabic_red_num}\\%");
    let typh_joint = joint
        .iter()
        .find(|m| m["slug"] == "typhoon2.1-gemma3-4b")
        .ok_or("missing joint typhoon")?;
    let typh_active_str = fmt_commas(typh_joint["p5_active_thai"].as_u64().ok_or("missing typhoon active")?);
    let olmoe_bps_str = fmt_commas(
        ds["study_p5_hygiene_and_sanitization"]["olmoe_moe_tiering"]["vram_reduction_bps"]
            .as_u64()
            .ok_or("missing vram_reduction_bps")?,
    );
    let unlocked_ids: Vec<String> = qwen["thai_word_traces_baseline"]
        .as_array()
        .ok_or("missing word traces")?
        .iter()
        .filter_map(|t| t["exact_vocab_token_id"].as_u64().map(|id| id.to_string()))
        .collect();
    if unlocked_ids.len() != 3 {
        return Err("expected 3 word traces".into());
    }

    let split_str = fmt_commas(thai_split);
    let total_str = fmt_commas(thai_total);
    let merges_str = fmt_commas(qwen_merges);
    let rows_str = fmt_commas(qwen_vocab_rows);
    let active_str = fmt_commas(qwen_active_thai);

    let svg_checks: [(&str, &[&str]); 3] = [
        ("fig1_cross_script_heatmap.svg", &["Qwen2.5-3B-Instruct", "Typhoon-2.1-Gemma3-4B", "S:1578"]),
        ("fig2_pm_split_mechanism_and_fertility.svg", &[&unlocked_ids[0], "SAFETY WARNING", "53.8%"]),
        ("fig3_joint_2x2_weight_sink.svg", &[&active_str, "2177", &dead_sink_cos]),
    ];
    for (svg_name, needles) in svg_checks {
        let raw = check_regular_non_symlink(&paper.join("figures").join(svg_name))?;
        let text = String::from_utf8(raw)?;
        if !text.trim_start().starts_with("<svg") || !text.trim_end().ends_with("</svg>") {
            return Err(format!("{svg_name} malformed svg root").into());
        }
        check_contains_all(svg_name, &text, needles)?;
    }

    let common_metrics: [&str; 10] = [
        &merges_str,
        &rows_str,
        &split_str,
        &total_str,
        &active_str,
        &typh_active_str,
        &partial_utf8_id,
        &unlocked_ids[0],
        &unlocked_ids[1],
        &dead_sink_cos,
    ];

    let tex_raw = check_regular_non_symlink(&paper.join("arxiv/main.tex"))?;
    check_pure_ascii("arxiv/main.tex", &tex_raw)?;
    let tex = String::from_utf8(tex_raw)?;
    check_latex_balanced(&tex)?;
    check_no_placeholders("main.tex", &tex)?;
    check_contains_all("main.tex", &tex, &["\\input{metrics}", "\\QwenThaiSplit", "\\DeadSinkCos", "\\OlmoeVramBps"])?;
    if tex.contains("../") || tex.contains(".svg") {
        return Err("arxiv/main.tex must use flat figures/*.pdf paths without ../ or .svg".into());
    }
    for fig_pdf in [
        "arxiv/figures/fig1_cross_script_heatmap.pdf",
        "arxiv/figures/fig2_pm_split_mechanism_and_fertility.pdf",
        "arxiv/figures/fig3_joint_2x2_weight_sink.pdf",
    ] {
        let fbytes = check_regular_non_symlink(&paper.join(fig_pdf))?;
        if !fbytes.starts_with(b"%PDF-") {
            return Err(format!("{fig_pdf} must begin with %PDF-").into());
        }
    }

    let mtex_raw = check_regular_non_symlink(&paper.join("arxiv/metrics.tex"))?;
    check_pure_ascii("arxiv/metrics.tex", &mtex_raw)?;
    let mtex = String::from_utf8(mtex_raw)?;
    check_contains_all("metrics.tex", &mtex, &common_metrics)?;
    check_contains_all(
        "metrics.tex",
        &mtex,
        &[&thai_red_tex, &arabic_red_tex, &olmoe_bps_str, "\\newcommand{\\QwenThaiSplit}"],
    )?;

    let bib_raw = check_regular_non_symlink(&paper.join("arxiv/references.bib"))?;
    check_pure_ascii("arxiv/references.bib", &bib_raw)?;
    let bib = String::from_utf8(bib_raw)?;
    check_contains_all("references.bib", &bib, &["land2024fishing", "sennrich2016neural"])?;

    let typ_mjson_raw = check_regular_non_symlink(&paper.join("typst/metrics.json"))?;
    let typ_mjson: serde_json::Value = serde_json::from_slice(&typ_mjson_raw)?;
    let typ_dead_cos = typ_mjson["dead_sink_cosine_threshold"]
        .as_f64()
        .ok_or("typst/metrics.json dead_sink_cosine_threshold must be JSON number")?;
    if !typ_dead_cos.is_finite() || (typ_dead_cos - MOE_PRUNE_DUP_COSINE_THRESHOLD).abs() >= 1e-12 {
        return Err("typst/metrics.json dead_sink_cosine_threshold mismatch vs MOE_PRUNE_DUP_COSINE_THRESHOLD".into());
    }
    if !typ_mjson["_generated"].as_str().is_some_and(|s| s.contains("DO NOT HAND-EDIT")) {
        return Err("typst/metrics.json missing auto-generated marker".into());
    }

    let typ_raw = check_regular_non_symlink(&paper.join("typst/main.typ"))?;
    let typ = String::from_utf8(typ_raw)?;
    check_no_placeholders("main.typ", &typ)?;
    check_contains_all(
        "main.typ",
        &typ,
        &[
            "json(\"../raw-cross-script-results.json\")",
            "json(\"metrics.json\")",
            "#fmt-int(",
            "dead_sink_cosine_threshold",
            "partial_utf8_token_id",
        ],
    )?;
    if typ.contains(&format!("\"{dead_sink_cos}\"")) {
        return Err("main.typ must bind dead_sink_cosine_threshold from typst/metrics.json instead of hardcoding".into());
    }

    let pdf_raw = check_regular_non_symlink(&paper.join("The_pM_Blind_Spot_CS_WeightForensics_2026.pdf"))?;
    if !pdf_raw.starts_with(b"%PDF-") {
        return Err("Typst PDF must begin with %PDF-".into());
    }

    for md_name in ["executive-brief-th.md", "blog-post-en.md", "ARTIFACT-REPRODUCE.md"] {
        let raw = check_regular_non_symlink(&paper.join(md_name))?;
        let text = String::from_utf8(raw)?;
        check_no_placeholders(md_name, &text)?;
        if md_name != "ARTIFACT-REPRODUCE.md" {
            check_contains_all(md_name, &text, &common_metrics)?;
            check_contains_all(md_name, &text, &[&thai_red_plain, &arabic_red_plain])?;
        }
    }
    let blog = String::from_utf8(check_regular_non_symlink(&paper.join("blog-post-en.md"))?)?;
    let exec_brief = String::from_utf8(check_regular_non_symlink(&paper.join("executive-brief-th.md"))?)?;
    let art_repro = String::from_utf8(check_regular_non_symlink(&paper.join("ARTIFACT-REPRODUCE.md"))?)?;
    let root = paper.parent().ok_or("missing paper parent")?;
    let readme = String::from_utf8(check_regular_non_symlink(&root.join("README.md"))?)?;
    let security = String::from_utf8(check_regular_non_symlink(&root.join("SECURITY.md"))?)?;
    let forbidden_markers = [
        ["z2", "b"].concat(),
        ["ADR-", "0157"].concat(),
        ["Commander ", "Pond"].concat(),
        ["Arn", "old"].concat(),
        ["DRAFT — ", "PENDING"].concat(),
        ["auto_", "deploy"].concat(),
        ["auto\\_", "deploy"].concat(),
    ];
    let forbidden_refs: Vec<&str> = forbidden_markers.iter().map(String::as_str).collect();
    let legacy_brand_markers = [
        ["NoHuman Lab", ".ai"].concat(),
        ["NoHuman Lab ", "Research"].concat(),
    ];
    let legacy_refs: Vec<&str> = legacy_brand_markers.iter().map(String::as_str).collect();

    for (label, text) in [
        ("arxiv/main.tex", tex.as_str()),
        ("typst/main.typ", typ.as_str()),
        ("blog-post-en.md", blog.as_str()),
    ] {
        check_contains_none(label, text, &forbidden_refs)?;
    }
    for (label, text) in [
        ("arxiv/main.tex", tex.as_str()),
        ("arxiv/metrics.tex", mtex.as_str()),
        ("arxiv/references.bib", bib.as_str()),
        ("typst/main.typ", typ.as_str()),
        ("blog-post-en.md", blog.as_str()),
        ("executive-brief-th.md", exec_brief.as_str()),
        ("README.md", readme.as_str()),
        ("SECURITY.md", security.as_str()),
    ] {
        check_contains_none(label, text, &legacy_refs)?;
    }

    let gtm_dir = root.join("docs/gtm");
    let has_gtm = match fs::symlink_metadata(&gtm_dir) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
                return Err(format!("docs/gtm must be a non-symlink directory: {}", gtm_dir.display()).into());
            }
            true
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => false,
        Err(err) => return Err(err.into()),
    };

    if has_gtm {
        let pricing = String::from_utf8(check_regular_non_symlink(&gtm_dir.join("pricing-and-packaging.md"))?)?;
        let compliance = String::from_utf8(check_regular_non_symlink(&gtm_dir.join("compliance-positioning.md"))?)?;
        let one_pager = String::from_utf8(check_regular_non_symlink(&gtm_dir.join("one-pager.md"))?)?;
        let runbook = String::from_utf8(check_regular_non_symlink(&gtm_dir.join("airgapped-deployment-runbook.md"))?)?;
        check_contains_none("docs/gtm/pricing-and-packaging.md", &pricing, &forbidden_refs)?;
        for (label, text) in [
            ("docs/gtm/pricing-and-packaging.md", pricing.as_str()),
            ("docs/gtm/compliance-positioning.md", compliance.as_str()),
            ("docs/gtm/one-pager.md", one_pager.as_str()),
            ("docs/gtm/airgapped-deployment-runbook.md", runbook.as_str()),
        ] {
            check_contains_none(label, text, &legacy_refs)?;
        }
        check_contains_all("pricing-and-packaging.md", &pricing, &["$12,000", "$75,000", PUBLIC_CONTACT_EMAIL, PUBLIC_WEBSITE_URL])?;
        check_contains_all("compliance-positioning.md", &compliance, &[PUBLIC_ORG_NAME, PUBLIC_SECURITY_EMAIL])?;
    } else {
        let community_forbidden = [
            "docs/gtm/",
            "Internal Fleet Build",
            "$12,000",
            "$48,000",
            "$75,000",
            "$150,000",
            "$12k",
            "$48k",
            "$75k",
            "$150k",
        ];
        for (label, text) in [
            ("README.md", readme.as_str()),
            ("SECURITY.md", security.as_str()),
            ("paper/arxiv/main.tex", tex.as_str()),
            ("paper/arxiv/metrics.tex", mtex.as_str()),
            ("paper/arxiv/references.bib", bib.as_str()),
            ("paper/typst/main.typ", typ.as_str()),
            ("paper/blog-post-en.md", blog.as_str()),
            ("paper/executive-brief-th.md", exec_brief.as_str()),
            ("paper/ARTIFACT-REPRODUCE.md", art_repro.as_str()),
            ("paper/raw-cross-script-results.json", raw_json_text.as_str()),
        ] {
            check_contains_none(label, text, &community_forbidden)?;
        }
        check_contains_all(
            "README.md",
            &readme,
            &[
                "SECURITY.md",
                "paper/The_pM_Blind_Spot_CS_WeightForensics_2026.pdf",
                "paper/ARTIFACT-REPRODUCE.md",
            ],
        )?;
    }

    check_contains_all("arxiv/main.tex", &tex, &[PUBLIC_ORG_NAME, PUBLIC_CONTACT_EMAIL, PUBLIC_WEBSITE_URL])?;
    check_contains_all("typst/main.typ", &typ, &[PUBLIC_ORG_NAME, PUBLIC_CONTACT_EMAIL, PUBLIC_WEBSITE_URL])?;
    check_contains_all("README.md", &readme, &[PUBLIC_WEBSITE_URL, PUBLIC_CONTACT_EMAIL, PUBLIC_SECURITY_EMAIL])?;
    check_contains_all("SECURITY.md", &security, &[PUBLIC_SECURITY_EMAIL])?;
    Ok(())
}

#[test]
fn paper_artifacts_exist_have_zero_placeholders_and_match_dataset() -> Result<(), Box<dyn Error>> {
    validate_paper_bundle(&repo_root()?.join("paper"))
}

#[test]
fn latex_balance_checker_rejects_mismatched_or_unclosed_envs() {
    assert!(check_latex_balanced("\\begin{table}\\end{figure}").is_err());
    assert!(check_latex_balanced("\\begin{table}unclosed").is_err());
    assert!(check_latex_balanced("\\end{table}").is_err());
    assert!(check_latex_balanced("\\begin{table}\\end{table}").is_ok());
}

#[test]
fn placeholder_and_symlink_checks_fail_closed() -> Result<(), Box<dyn Error>> {
    assert!(check_no_placeholders("doc", "contains TBD marker").is_err());
    assert!(check_no_placeholders("doc", "contains FIXME item").is_err());
    assert!(check_pure_ascii("ascii", b"hello world\n").is_ok());
    assert!(check_pure_ascii("non_ascii", "em-dash — here".as_bytes()).is_err());
    let tmp = TempDir::new()?;
    let target = tmp.path().join("real.txt");
    fs::write(&target, b"ok")?;
    let link = tmp.path().join("link.txt");
    std::os::unix::fs::symlink(&target, &link)?;
    assert!(check_regular_non_symlink(&link).is_err());
    assert!(check_regular_non_symlink(tmp.path()).is_err());
    Ok(())
}

#[test]
fn adversarial_corrupt_paper_json_and_missing_metrics_fail_closed() -> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;
    let paper = tmp.path().join("paper");
    fs::create_dir_all(&paper)?;
    fs::write(paper.join("raw-cross-script-results.json"), b"{\"schema\":\"bad\"}")?;
    assert!(validate_paper_bundle(&paper).is_err());

    let real_json = check_regular_non_symlink(&repo_root()?.join("paper/raw-cross-script-results.json"))?;
    fs::write(paper.join("raw-cross-script-results.json"), real_json)?;
    fs::create_dir_all(paper.join("figures"))?;
    for name in [
        "fig1_cross_script_heatmap.svg",
        "fig2_pm_split_mechanism_and_fertility.svg",
        "fig3_joint_2x2_weight_sink.svg",
    ] {
        fs::write(paper.join("figures").join(name), b"<svg></svg>")?;
    }
    assert!(validate_paper_bundle(&paper).is_err());
    Ok(())
}
