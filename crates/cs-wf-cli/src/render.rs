//! Human-readable and structured JSON formatters for `cs-weight-forensics`.

use std::io::{self, ErrorKind, Write};

use serde::Serialize;

use cs_wf_audit::{InspectInitReport, SafetyAuditReport};
use cs_wf_cert::VerifiedCertReport;
use cs_wf_core::error::{redact_error_text, CliErrorEnvelope, WfExitCode};
use cs_wf_core::limits::MAX_ERROR_TEXT_BYTES;
use cs_wf_ctscan::{
    CtScanReport, LineageDiffReport, ScriptXrayReport, ThaiTokenizerOnlyReport, ThaiXrayReport,
};

#[cfg(not(feature = "community"))]
use cs_wf_cert::GeneratedKeyInfo;
#[cfg(not(feature = "community"))]
use cs_wf_core::gpu_attest::GpuAttestReport;
#[cfg(not(feature = "community"))]
use cs_wf_ctscan::{RsiEarlyWarningVerdict, RsiWatchReport};
#[cfg(not(feature = "community"))]
use cs_wf_moe::MoeAuditReport;
#[cfg(not(feature = "community"))]
use cs_wf_probe::{ProbeReport, ProbeTraceFile, ProbeVerdict};
#[cfg(not(feature = "community"))]
use cs_wf_sanitize::{NullspaceSealVerifyReport, SanitizeReport};

use crate::edition::{compiled_edition_str, compiled_subcommands};

#[derive(Serialize)]
struct SuccessEnvelope<'a, T: Serialize> {
    ok: bool,
    command: &'a str,
    exit_code: u8,
    report: &'a T,
}

#[derive(Serialize)]
struct BlockedReportEnvelope<'a, T: Serialize> {
    ok: bool,
    command: &'a str,
    exit_code: u8,
    error_code: &'static str,
    error: Box<str>,
    remediation: &'static str,
    report: &'a T,
}

pub(crate) fn write_stdout_line(s: &str) {
    let mut out = io::stdout().lock();
    if let Err(err) = writeln!(out, "{s}")
        && err.kind() != ErrorKind::BrokenPipe
    {
        eprintln!("cs-weight-forensics error (stdout): {err}");
    }
}

pub fn print_usage() {
    let edition = compiled_edition_str();
    let version = env!("CARGO_PKG_VERSION");
    let cmds = compiled_subcommands().join(" | ");
    write_stdout_line(&format!(
        "cs-weight-forensics {version} (edition: {edition})\n\
         Usage: cs-weight-forensics [--threads <N<=16>] [--json] [--license <FILE>] [--license-vk <FILE>] [--require-pqc] [-h|--help] <SUBCOMMAND> [OPTS]\n\
         Compiled Subcommands ({edition}):\n\
           {cmds}\n\
         Options:\n\
           --threads <N<=16>                Bounded Rayon worker threads (default: 4, max: 16)\n\
           --json                           Emit structured JSON output\n\
           --license <FILE>                 Offline LicenseV1 JSON (or env CS_WF_LICENSE)\n\
           --license-vk <FILE>              License issuer verifying key .pub (or env CS_WF_LICENSE_VK)\n\
           --require-pqc                    Enforce Hybrid Ed25519 + ML-DSA-65 signature verification\n\
           --seed <U64>                     Philox probe seed (inspect-init) / ChaCha20 seed (sanitize)\n\
           --tokenizer <FILE>               HuggingFace tokenizer.json (thai-xray, sanitize)\n\
           --tokenizer-only <FILE>          Audit BPE merge-rank & Thai reachability without weights (thai-xray)\n\
           --scripts <all|csv>              Scripts for script-xray (thai,lao,khmer,myanmar,devanagari,bengali,tamil,arabic,vietnamese,cjk,latin_ascii)\n\
           --simulate-pm-fix                Simulate counterfactual [\\p{{L}}\\p{{M}}] pre-tokenizer fix (script-xray)\n\
           --trace <TEXT>                   Trace tokenization through pre-tokenizer & BPE (thai-xray, script-xray)\n\
           --base <PATH> / --target <PATH>  Base & target checkpoints (lineage-diff)\n\
           --baseline <PREV_CKPT>           Compare checkpoint against baseline (ct-scan)\n\
           --prev <A> / --curr <B>          Consecutive checkpoints + optional --dead-mask (rsi-watch)\n\
           --dry-run | --apply              Sanitize preview vs atomic commit (sanitize)\n\
           --out-dir <DIR> | --in-place-atomic  Sanitize target destination (required with --apply)\n\
           --metadata-only                  Tier A0 metadata-only canonicalization (0.0 diff / 0.0 KL)\n\
           --mode <strict-active|bounded-nullspace>  Sanitize tier (Tier A1 default vs Tier B)\n\
           --preset rsi-hygiene             Iterative RSI hygiene preset (sanitize)\n\
           --parent-merkle-root <HEX>       Bind parent Merkle root into Tier B nullspace seal (sanitize, verify-cert)\n\
           --scrub-mask / --active-token-histogram / --preserve-tokens / --zero-reserved\n\
           --nullspace-seal | --scrub-rank1-trojan  Tier B nullspace seal & rank-1 trojan scrub\n\
           --cert / --key / --vk / --scheme <ed25519|hybrid> / --verify-nullspace-seal\n\
           --reference <FILE> --candidate <FILE> | --url <HTTP_URL> --model <ID> [--endpoint-mode completions|chat]\n\
           --sku <SKU> [--device-index N] [--expected-sms N] [--min-vram-mib M] [--probe-json FILE | --mock-probe]\n\
           [--expected-matmul-bf16 HEX] [--expected-matmul-fp16 HEX] [--expected-philox HEX]\n\
           -h, --help                       Show this help message"
    ));
}

pub fn emit_error(command: &str, code: WfExitCode, raw_msg: &str, json: bool) {
    let redacted = redact_error_text(raw_msg, MAX_ERROR_TEXT_BYTES);
    let rem = code.remediation();
    if json {
        let env = CliErrorEnvelope {
            ok: false,
            command,
            exit_code: code.as_u8(),
            error_code: code.error_code(),
            error: redacted.clone(),
            remediation: rem,
        };
        if let Ok(text) = serde_json::to_string(&env) {
            write_stdout_line(&text);
        }
    }
    eprintln!("cs-weight-forensics error ({command}): {redacted} | next: {rem}");
}

pub fn emit_success_json<T: Serialize>(command: &str, report: &T) {
    let env = SuccessEnvelope {
        ok: true,
        command,
        exit_code: 0,
        report,
    };
    if let Ok(text) = serde_json::to_string_pretty(&env) {
        write_stdout_line(&text);
    }
}

fn emit_blocked_with_report<T: Serialize>(
    command: &str,
    code: WfExitCode,
    raw_summary: &str,
    report: &T,
    json: bool,
) -> WfExitCode {
    let redacted = redact_error_text(raw_summary, MAX_ERROR_TEXT_BYTES);
    if json {
        let env = BlockedReportEnvelope {
            ok: false,
            command,
            exit_code: code.as_u8(),
            error_code: code.error_code(),
            error: redacted.clone(),
            remediation: code.remediation(),
            report,
        };
        if let Ok(text) = serde_json::to_string_pretty(&env) {
            write_stdout_line(&text);
        }
    }
    eprintln!(
        "cs-weight-forensics error ({command}): {redacted} | next: {}",
        code.remediation()
    );
    code
}

pub fn print_audit_safety(rep: &SafetyAuditReport, json: bool) -> WfExitCode {
    if rep.policy_passed {
        if json {
            emit_success_json("audit-safety", rep);
        } else {
            write_stdout_line(&format!(
                "audit-safety PASS: shards={} tensors={} params={} nan=0 inf=0 pickles=0 leaks=0 spikes=0 rank1=0 subnormals={}",
                rep.shards_scanned, rep.tensors_scanned, rep.total_params, rep.subnormal_count
            ));
        }
        return WfExitCode::Ok;
    }

    let summary = format!(
        "policy gate blocked: unsafe_pickles={} nan={} inf={} header_leaks={} row_spikes={} rank1_anomalies={}",
        rep.unsafe_pickle_files, rep.nan_count, rep.inf_count, rep.header_leaks, rep.row_norm_spike_count, rep.rank1_trojan_count
    );
    if !json {
        write_stdout_line(&format!(
            "audit-safety FAIL: shards={} tensors={} unsafe_pickles={} nan={} inf={} leaks={} row_spikes={} rank1={}",
            rep.shards_scanned, rep.tensors_scanned, rep.unsafe_pickle_files, rep.nan_count, rep.inf_count, rep.header_leaks, rep.row_norm_spike_count, rep.rank1_trojan_count
        ));
    }
    emit_blocked_with_report("audit-safety", WfExitCode::PolicyGateBlocked, &summary, rep, json)
}

pub fn print_inspect_init(rep: &InspectInitReport, json: bool) {
    if json {
        emit_success_json("inspect-init", rep);
        return;
    }
    write_stdout_line(&format!(
        "inspect-init: signature={:?} max_sm_z_score={:.3} best_sm={:?} matched_seed={:?} scanned={} eligible={} io_skip_ratio={:.4}",
        rep.philox_sm_signature, rep.max_sm_z_score, rep.best_sm_geometry, rep.matched_seed, rep.tensors_scanned, rep.eligible_tensors, rep.io_skip_ratio
    ));
}

pub fn print_ct_scan(rep: &CtScanReport, json: bool) {
    if json {
        emit_success_json("ct-scan", rep);
        return;
    }
    write_stdout_line(&format!(
        "ct-scan: shards={} layers={} params={} threads={} mean_htsr_alpha_x1000={} healthy_2d={}/{} ({} bps) non_finite_layers={}",
        rep.shards_scanned, rep.layers_scanned, rep.total_params, rep.threads_used, rep.mean_htsr_alpha_x1000, rep.healthy_2d_layers, rep.matrix_2d_layers, rep.healthy_layer_bps, rep.non_finite_layers
    ));
}

pub fn print_thai_xray(rep: &ThaiXrayReport, json: bool) {
    if json {
        emit_success_json("thai-xray", rep);
        return;
    }
    write_stdout_line(&format!(
        "thai-xray: tensor={} dtype={} vocab={}x{} thai_tokens={} active={} dead={} (sink={}) ({} bps) reachable={} unreachable={} (split={} shadowed={} no_merge={} utf8={}) custom_traces={} io_skip_ratio={:.4}",
        rep.tensor_analyzed,
        rep.dtype,
        rep.vocab_rows,
        rep.hidden_dim,
        rep.thai_token_count,
        rep.active_thai_count,
        rep.dead_thai_count,
        rep.collinear_sink_dead_count,
        rep.dead_thai_bps,
        rep.reachability.directly_reachable_count,
        rep.reachability.total_unreachable_count,
        rep.reachability.unreachable_pre_tokenizer_split_count,
        rep.reachability.unreachable_merge_shadowed_count,
        rep.reachability.unreachable_no_merge_rule_count,
        rep.reachability.unreachable_incomplete_utf8_count,
        rep.custom_traces.len(),
        rep.io_skip_ratio
    ));
}

pub fn print_thai_reachability(rep: &ThaiTokenizerOnlyReport, json: bool) {
    if json {
        emit_success_json("thai-xray", rep);
        return;
    }
    let r = &rep.reachability;
    write_stdout_line(&format!(
        "thai-xray (tokenizer-only): model={} merges={} ({}) thai_tokens={} reachable={} unreachable={} (split={} shadowed={} no_merge={} utf8={})",
        r.model_type,
        r.merge_count,
        r.merge_format,
        r.thai_token_count,
        r.directly_reachable_count,
        r.total_unreachable_count,
        r.unreachable_pre_tokenizer_split_count,
        r.unreachable_merge_shadowed_count,
        r.unreachable_no_merge_rule_count,
        r.unreachable_incomplete_utf8_count
    ));
}

pub fn print_script_xray(rep: &ScriptXrayReport, json: bool) {
    if json {
        emit_success_json("script-xray", rep);
        return;
    }
    write_stdout_line(&format!(
        "script-xray: taxonomy={} pm_aware={} pm_fix_simulated={} vocab={} merges={} scripts={}",
        rep.pretokenizer_taxonomy,
        rep.pm_aware_native,
        rep.pm_fix_simulated,
        rep.vocab_size,
        rep.merge_count,
        rep.scripts.len()
    ));
    for row in &rep.scripts {
        let fixed_str = match (row.pm_fixed_recovered_count, row.pm_fixed_unreachable_pct) {
            (Some(rec), Some(fpct)) => format!(" -> recovered={rec} pm_fixed_unreach={fpct:.2}%"),
            _ => String::new(),
        };
        write_stdout_line(&format!(
            "  {:<12} total={:<6} pm={:<5} reach={:<6} split={:<5} unreach={:.2}%{}",
            row.script.slug(),
            row.token_count,
            row.tokens_with_pm_count,
            row.directly_reachable_count,
            row.unreachable_pre_tokenizer_split_count,
            row.unreachable_pct,
            fixed_str
        ));
    }
}

pub fn print_lineage_diff(rep: &LineageDiffReport, json: bool) {
    if json {
        emit_success_json("lineage-diff", rep);
        return;
    }
    write_stdout_line(&format!(
        "lineage-diff: verdict={:?} common={} overlap={:.4} mean_cos={:.6} mean_rel_l2={:.6} mean_cka={:.6} max_abs={:.6}",
        rep.verdict, rep.common_tensors, rep.tensor_overlap_ratio, rep.mean_cosine_similarity, rep.mean_relative_l2_diff, rep.mean_linear_cka, rep.max_abs_diff
    ));
}

#[cfg(not(feature = "community"))]
pub fn print_sanitize(rep: &SanitizeReport, json: bool) {
    if json {
        emit_success_json("sanitize", rep);
        return;
    }
    let kl_str = rep
        .certificate
        .as_ref()
        .map_or_else(|| "dry-run".to_owned(), |c| format!("{:.3e}", c.drift_metrics.softmax_kl_div));
    let z_str = rep
        .certificate
        .as_ref()
        .map_or_else(|| "dry-run".to_owned(), |c| format!("{:.3}", c.post_audit.max_sm_z_score));
    write_stdout_line(&format!(
        "sanitize: applied={} tier={:?} shards={} meta_stripped={} vocab_scrubbed={} kl={} post_z={} cert={}",
        rep.applied,
        rep.drift_tier,
        rep.shards_processed,
        rep.metadata_keys_stripped,
        rep.sanitized_vocab_count,
        kl_str,
        z_str,
        rep.cert_path
            .as_ref()
            .map_or_else(|| "none".to_owned(), |p| p.display().to_string())
    ));
}

#[cfg(not(feature = "community"))]
#[derive(Serialize)]
struct VerifyCertCombined<'a> {
    #[serde(flatten)]
    cert_report: &'a VerifiedCertReport,
    #[serde(skip_serializing_if = "Option::is_none")]
    nullspace_seal: Option<&'a NullspaceSealVerifyReport>,
}

#[cfg(not(feature = "community"))]
pub fn print_verify_cert(
    rep: &VerifiedCertReport,
    seal: Option<&NullspaceSealVerifyReport>,
    json: bool,
) {
    if json {
        let combined = VerifyCertCombined {
            cert_report: rep,
            nullspace_seal: seal,
        };
        emit_success_json("verify-cert", &combined);
        return;
    }
    write_stdout_line(&format!(
        "verify-cert PASS: tier={:?} sig={} shards={} bytes={} kl={:.3e} post_z={:.3} merkle={}",
        rep.drift_tier, rep.signature_kind, rep.shards_verified, rep.total_verified_bytes, rep.drift_metrics.softmax_kl_div, rep.post_audit.max_sm_z_score, rep.post_sanitize_merkle_root
    ));
}

#[cfg(feature = "community")]
pub fn print_verify_cert(rep: &VerifiedCertReport, json: bool) {
    if json {
        emit_success_json("verify-cert", rep);
        return;
    }
    write_stdout_line(&format!(
        "verify-cert PASS: tier={:?} sig={} shards={} bytes={} kl={:.3e} post_z={:.3} merkle={}",
        rep.drift_tier, rep.signature_kind, rep.shards_verified, rep.total_verified_bytes, rep.drift_metrics.softmax_kl_div, rep.post_audit.max_sm_z_score, rep.post_sanitize_merkle_root
    ));
}

#[cfg(not(feature = "community"))]
pub fn print_keygen(info: &GeneratedKeyInfo, json: bool) {
    if json {
        emit_success_json("keygen", info);
        return;
    }
    write_stdout_line(&format!(
        "keygen PASS: scheme={:?} key={} vk={} ed25519_fp={} mldsa65_fp={}",
        info.scheme,
        info.private_key_path.display(),
        info.verifying_key_path.display(),
        info.ed25519_fp_16,
        info.ml_dsa_65_fp_16.as_deref().unwrap_or("none")
    ));
}

#[cfg(not(feature = "community"))]
pub fn print_moe_audit(rep: &MoeAuditReport, json: bool) {
    if json {
        emit_success_json("moe-audit", rep);
        return;
    }
    write_stdout_line(&format!(
        "moe-audit: layers={} experts={} hbm_hot={} warm={} cold={} prune={} vram_reduction_bps={} saved_bytes={}",
        rep.moe_layers_found,
        rep.total_experts,
        rep.hbm_hot_experts,
        rep.host_ram_warm_experts,
        rep.nvme_cold_experts,
        rep.prune_candidate_experts,
        rep.vram_reduction_bps,
        rep.offload_or_prune_bytes_saved
    ));
}

#[cfg(not(feature = "community"))]
pub fn print_gpu_attest(rep: &GpuAttestReport, json: bool) {
    if json {
        emit_success_json("gpu-attest", rep);
        return;
    }
    write_stdout_line(&format!(
        "gpu-attest PASS: mode={} sku={} sms={} vram_mib={} cc={} bf16_ok={} fp16_ok={} mig={} elapsed_ms={}",
        rep.mode,
        rep.sku.as_deref().unwrap_or("custom"),
        rep.observed_sms,
        rep.observed_vram_mib,
        rep.compute_capability,
        rep.bf16_checksum_matched,
        rep.fp16_checksum_matched,
        rep.mig_mode.as_deref().unwrap_or("n/a"),
        rep.elapsed_ms
    ));
}

#[cfg(not(feature = "community"))]
pub fn print_probe_capture(trace: &ProbeTraceFile, json: bool) {
    if json {
        emit_success_json("probe-api", trace);
        return;
    }
    write_stdout_line(&format!(
        "probe-api capture PASS: model={} precision={} prompts={}",
        trace.model_id,
        trace.precision_label,
        trace.samples.len()
    ));
}

#[cfg(not(feature = "community"))]
pub fn print_probe_report(rep: &ProbeReport, json: bool) -> WfExitCode {
    if rep.verdict == ProbeVerdict::ConfirmedSilentDowngrade {
        let jsd = rep.metrics.map_or(0.0, |m| m.jsd);
        let top1 = rep.metrics.map_or(0, |m| m.top1_agreement_bps);
        let summary = format!(
            "confirmed silent quantization/model swap: jsd={jsd:.4} top1_bps={top1} advisory={:?}",
            rep.routing_advisory
        );
        if !json {
            write_stdout_line(&format!(
                "probe-api FAIL: verdict={:?} advisory={:?} jsd={jsd:.4} top1_bps={top1}",
                rep.verdict, rep.routing_advisory
            ));
        }
        return emit_blocked_with_report(
            "probe-api",
            WfExitCode::PolicyGateBlocked,
            &summary,
            rep,
            json,
        );
    }

    if json {
        emit_success_json("probe-api", rep);
    } else {
        let jsd = rep.metrics.map_or(0.0, |m| m.jsd);
        let top1 = rep.metrics.map_or(0, |m| m.top1_agreement_bps);
        write_stdout_line(&format!(
            "probe-api: verdict={:?} advisory={:?} prompts={} jsd={jsd:.4} top1_bps={top1} latency_ms={}",
            rep.verdict, rep.routing_advisory, rep.prompts_probed, rep.latency_ms
        ));
    }
    WfExitCode::Ok
}

#[cfg(not(feature = "community"))]
pub fn print_rsi_watch(cmd: &str, rep: &RsiWatchReport, json: bool) -> WfExitCode {
    if rep.verdict == RsiEarlyWarningVerdict::AbortCollapse {
        let summary = format!(
            "RSI collapse detected: rank_collapse_bps={} norm_explosion_bps={} non_finite={} dead_drift={} reasons={}",
            rep.max_rank_collapse_bps,
            rep.max_norm_explosion_bps,
            rep.new_non_finite_layers,
            rep.dead_row_drift_count,
            rep.abort_reasons.join("; ")
        );
        if !json {
            write_stdout_line(&format!(
                "{cmd} FAIL: verdict={:?} layers={} rank_collapse_bps={} norm_explosion_bps={} non_finite={} dead_drift={}",
                rep.verdict,
                rep.overlapping_2d_layers,
                rep.max_rank_collapse_bps,
                rep.max_norm_explosion_bps,
                rep.new_non_finite_layers,
                rep.dead_row_drift_count
            ));
        }
        return emit_blocked_with_report(cmd, WfExitCode::PolicyGateBlocked, &summary, rep, json);
    }

    if json {
        emit_success_json(cmd, rep);
    } else {
        write_stdout_line(&format!(
            "{cmd}: verdict={:?} layers={} mean_alpha_delta_x1000={} max_rank_collapse_bps={} max_norm_explosion_bps={} dead_drift={}",
            rep.verdict,
            rep.overlapping_2d_layers,
            rep.mean_alpha_delta_x1000,
            rep.max_rank_collapse_bps,
            rep.max_norm_explosion_bps,
            rep.dead_row_drift_count
        ));
    }
    WfExitCode::Ok
}
