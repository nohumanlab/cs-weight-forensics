use std::collections::BTreeMap;
use std::error::Error;
use std::fs;
use std::io::Read;
use std::os::unix::fs::symlink;
use std::process::{Command, Stdio};

use cs_wf_core::error::{WfError, WfExitCode};
use cs_wf_core::fs_safe::{
    open_dir_nofollow, open_regular_nofollow, reject_symlink_ancestors, validate_path_privacy,
};
use cs_wf_core::limits::{MAX_ERROR_TEXT_BYTES, MAX_SAFETENSORS_HEADER_BYTES};
use cs_wf_core::safetensors::write_safetensors_fixture;
use cs_wf_core::safetensors_decode::Dtype;
use tempfile::TempDir;

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_cs-weight-forensics")
}

fn run_bin_with_timeout(
    args: &[&std::ffi::OsStr],
    timeout: std::time::Duration,
) -> Result<std::process::Output, Box<dyn Error>> {
    let mut child = Command::new(bin_path())
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    let mut out_pipe = child.stdout.take().ok_or("missing stdout pipe")?;
    let mut err_pipe = child.stderr.take().ok_or("missing stderr pipe")?;
    std::thread::scope(|s| -> Result<std::process::Output, Box<dyn Error>> {
        let out_h = s.spawn(move || -> std::io::Result<Vec<u8>> {
            let mut buf = Vec::new();
            out_pipe.read_to_end(&mut buf)?;
            Ok(buf)
        });
        let err_h = s.spawn(move || -> std::io::Result<Vec<u8>> {
            let mut buf = Vec::new();
            err_pipe.read_to_end(&mut buf)?;
            Ok(buf)
        });
        let start = std::time::Instant::now();
        let status = loop {
            if let Some(st) = child.try_wait()? {
                break st;
            }
            if start.elapsed() >= timeout {
                let _ = child.kill();
                let _ = child.wait();
                let _ = out_h.join();
                let _ = err_h.join();
                return Err(format!("subprocess timed out after {}s", timeout.as_secs()).into());
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        };
        let stdout = out_h
            .join()
            .map_err(|_| std::io::Error::other("stdout reader panicked"))??;
        let stderr = err_h
            .join()
            .map_err(|_| std::io::Error::other("stderr reader panicked"))??;
        Ok(std::process::Output {
            status,
            stdout,
            stderr,
        })
    })
}

fn assert_cli_error_envelope(
    out: &std::process::Output,
    expected_code: WfExitCode,
    expected_substr: &str,
) -> Result<serde_json::Value, Box<dyn Error>> {
    assert_eq!(out.status.code(), Some(i32::from(expected_code.as_u8())));
    let v: serde_json::Value = serde_json::from_slice(&out.stdout)?;
    assert_eq!(v["ok"], false);
    assert_eq!(v["exit_code"], u64::from(expected_code.as_u8()));
    assert_eq!(v["error_code"], expected_code.error_code());
    let err_msg = v["error"].as_str().ok_or("missing string error field")?;
    assert_eq!(v["remediation"], expected_code.remediation());
    assert!(err_msg.len() <= MAX_ERROR_TEXT_BYTES);
    assert!(
        err_msg
            .to_ascii_lowercase()
            .contains(&expected_substr.to_ascii_lowercase()),
        "error {err_msg:?} missing expected cause {expected_substr:?}"
    );
    Ok(v)
}

fn assert_fs_safe_refused<T>(res: Result<T, WfError>, label: &str) -> Result<(), Box<dyn Error>> {
    match res {
        Ok(_) => Err(format!("{label} unexpectedly succeeded").into()),
        Err(err) => {
            assert_eq!(err.exit_code(), WfExitCode::ConfigOrONofollowRefused);
            Ok(())
        }
    }
}

#[test]
fn runtime_binary_refuses_leaf_ancestor_symlinks_and_redacts_fail_closed() -> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;
    let real_root = tmp.path().join("real_root");
    let model_dir = real_root.join("nested").join("model");
    fs::create_dir_all(&model_dir)?;

    let shard = model_dir.join("model.safetensors");
    let raw: Vec<u8> = [0.5_f32, -0.5, 0.25, -0.25, 0.125, -0.125, 0.75, -0.75]
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    write_safetensors_fixture(&shard, &[("w", Dtype::F32, &[2, 4], &raw)], &BTreeMap::new())?;

    let tok = model_dir.join("tokenizer.json");
    fs::write(
        &tok,
        r#"{"model":{"type":"BPE","vocab":{"<s>":0,"ก":1},"merges":[]},"added_tokens":[]}"#,
    )?;

    // Real non-symlink paths succeed (ExitCode 0).
    let out_ok = Command::new(bin_path())
        .args(["--threads", "2", "--json", "audit-safety"])
        .arg(&model_dir)
        .output()?;
    assert_eq!(out_ok.status.code(), Some(i32::from(WfExitCode::Ok.as_u8())));

    // Missing MODEL_DIR fails closed inside fs_safe across editions (ExitCode 1).
    let missing_dir = tmp.path().join("missing_model_dir");
    let out_missing = Command::new(bin_path())
        .args(["--json", "audit-safety"])
        .arg(&missing_dir)
        .output()?;
    assert_cli_error_envelope(
        &out_missing,
        WfExitCode::InternalIoRuntimeErr,
        "missing_model_dir",
    )?;

    // Leaf symlink file refused by O_NOFOLLOW (ExitCode 3) with bounded error envelope.
    let sym_shard = tmp.path().join("leaf.safetensors");
    symlink(&shard, &sym_shard)?;
    let out_leaf_file = Command::new(bin_path())
        .args(["--json", "audit-safety"])
        .arg(&sym_shard)
        .output()?;
    assert_cli_error_envelope(
        &out_leaf_file,
        WfExitCode::ConfigOrONofollowRefused,
        "symlink",
    )?;

    // Leaf symlink directory refused (ExitCode 3).
    let sym_model_dir = tmp.path().join("leaf_model_dir");
    symlink(&model_dir, &sym_model_dir)?;
    let out_leaf_dir = Command::new(bin_path())
        .args(["--json", "ct-scan"])
        .arg(&sym_model_dir)
        .output()?;
    assert_cli_error_envelope(
        &out_leaf_dir,
        WfExitCode::ConfigOrONofollowRefused,
        "symlink",
    )?;

    // Multi-level grandparent symlink ancestor refused (ExitCode 3).
    let grandparent_sym = tmp.path().join("grandparent_sym");
    symlink(&real_root, &grandparent_sym)?;
    let gp_model_dir = grandparent_sym.join("nested").join("model");
    let out_gp_dir = Command::new(bin_path())
        .args(["--json", "inspect-init"])
        .arg(&gp_model_dir)
        .output()?;
    assert_cli_error_envelope(
        &out_gp_dir,
        WfExitCode::ConfigOrONofollowRefused,
        "symlink path refused (O_NOFOLLOW)",
    )?;

    // Oversized SafeTensors header (> MAX_SAFETENSORS_HEADER_BYTES) rejected fail-closed (ExitCode 7).
    let huge_hdr = tmp.path().join("oversized_hdr.safetensors");
    let mut huge_bytes = (MAX_SAFETENSORS_HEADER_BYTES + 8).to_le_bytes().to_vec();
    huge_bytes.extend_from_slice(b"{}");
    fs::write(&huge_hdr, &huge_bytes)?;
    let out_huge = Command::new(bin_path())
        .args(["--json", "audit-safety"])
        .arg(&huge_hdr)
        .output()?;
    assert_cli_error_envelope(
        &out_huge,
        WfExitCode::MalformedSafetensorsInput,
        "header_len",
    )?;

    // Ancestor symlink on --tokenizer refused (ExitCode 3).
    let gp_tok = gp_model_dir.join("tokenizer.json");
    let out_gp_tok = Command::new(bin_path())
        .args(["--json", "thai-xray"])
        .arg(&model_dir)
        .arg("--tokenizer")
        .arg(&gp_tok)
        .output()?;
    assert_cli_error_envelope(
        &out_gp_tok,
        WfExitCode::ConfigOrONofollowRefused,
        "grandparent_sym",
    )?;

    // Section 4 `verify-cert` refuses symlink `--vk` across all editions (ExitCode 3).
    let sym_vk = sym_model_dir.join("ephemeral.pub");
    let out_sym_vk = Command::new(bin_path())
        .args(["--json", "verify-cert"])
        .arg(&model_dir)
        .args(["--cert"])
        .arg(model_dir.join("missing.cert.json"))
        .args(["--vk"])
        .arg(&sym_vk)
        .output()?;
    assert_cli_error_envelope(
        &out_sym_vk,
        WfExitCode::ConfigOrONofollowRefused,
        "leaf_model_dir",
    )?;

    // Direct production fs_safe primitives refuse symlinks, ancestor symlinks, and privacy paths.
    assert!(open_regular_nofollow(&shard).is_ok());
    assert!(open_dir_nofollow(&model_dir).is_ok());
    assert_fs_safe_refused(open_regular_nofollow(&sym_shard), "leaf symlink")?;
    assert_fs_safe_refused(reject_symlink_ancestors(&gp_tok), "ancestor symlink")?;
    assert_fs_safe_refused(open_dir_nofollow(&sym_model_dir), "dir symlink")?;

    // Section 4 `keygen` and `sanitize` refuse symlink/missing paths fail-closed (ExitCode 3) in enterprise-full.
    #[cfg(feature = "enterprise-full")]
    {
        let sym_key_out = sym_model_dir.join("ephemeral.key");
        let out_sym_keygen = Command::new(bin_path())
            .args(["--json", "keygen", "--out"])
            .arg(&sym_key_out)
            .args(["--scheme", "hybrid"])
            .output()?;
        assert_cli_error_envelope(
            &out_sym_keygen,
            WfExitCode::ConfigOrONofollowRefused,
            "leaf_model_dir",
        )?;

        let out_gp_sanitize = Command::new(bin_path())
            .args(["--json", "sanitize"])
            .arg(&gp_model_dir)
            .arg("--dry-run")
            .output()?;
        assert_cli_error_envelope(
            &out_gp_sanitize,
            WfExitCode::ConfigOrONofollowRefused,
            "grandparent_sym",
        )?;

        let out_missing_sanitize = Command::new(bin_path())
            .args(["--json", "sanitize"])
            .arg(&missing_dir)
            .arg("--dry-run")
            .output()?;
        assert_cli_error_envelope(
            &out_missing_sanitize,
            WfExitCode::InternalIoRuntimeErr,
            "missing_model_dir",
        )?;
    }

    // Privacy Firewall path is refused (ExitCode 3) and redacted in both stdout and stderr.
    let priv_path = tmp.path().join("credentials.json");
    fs::write(&priv_path, b"not_touched")?;
    assert_fs_safe_refused(validate_path_privacy(&priv_path), "privacy path")?;
    let out_priv = Command::new(bin_path())
        .args(["--json", "audit-safety"])
        .arg(&priv_path)
        .output()?;
    assert_cli_error_envelope(
        &out_priv,
        WfExitCode::ConfigOrONofollowRefused,
        "[REDACTED_FIREWALL_MARKER]",
    )?;
    let priv_stdout = String::from_utf8_lossy(&out_priv.stdout);
    let priv_stderr = String::from_utf8_lossy(&out_priv.stderr);
    assert!(!priv_stdout.contains("credentials.json"));
    assert!(!priv_stderr.contains("credentials.json"));
    assert!(priv_stdout.contains("[REDACTED_FIREWALL_MARKER]"));

    // Emergency kill-switch fails closed with ExitCode 3.
    let out_kill = Command::new(bin_path())
        .env("CS_WF_MODE", "off")
        .args(["--json", "audit-safety"])
        .arg(&model_dir)
        .output()?;
    assert_cli_error_envelope(
        &out_kill,
        WfExitCode::ConfigOrONofollowRefused,
        "kill-switch",
    )?;

    Ok(())
}

#[test]
fn runtime_binary_truncates_oversized_error_envelope() -> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;
    let long_dir = tmp
        .path()
        .join("a".repeat(200))
        .join("b".repeat(200))
        .join("c".repeat(200));
    assert!(long_dir.to_string_lossy().len() > MAX_ERROR_TEXT_BYTES);
    let out_long = run_bin_with_timeout(
        &[
            std::ffi::OsStr::new("--json"),
            std::ffi::OsStr::new("audit-safety"),
            long_dir.as_os_str(),
        ],
        std::time::Duration::from_secs(10),
    )?;
    let v_long = assert_cli_error_envelope(
        &out_long,
        WfExitCode::InternalIoRuntimeErr,
        &"a".repeat(32),
    )?;
    let long_err = v_long["error"].as_str().ok_or("missing long error")?;
    assert_eq!(long_err.len(), MAX_ERROR_TEXT_BYTES);
    assert!(long_err.ends_with("..."));
    Ok(())
}

#[test]
fn open_regular_nofollow_atomic_swap_race_never_follows_symlink() -> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;
    let shard = tmp.path().join("model.safetensors");
    write_safetensors_fixture(&shard, &[("w", Dtype::F32, &[2, 4], &[0_u8; 32])], &BTreeMap::new())?;

    let race_dir = tmp.path().join("toctou_race");
    fs::create_dir_all(&race_dir)?;
    let race_target = race_dir.join("target.safetensors");
    let race_file_stage = race_dir.join("stage.reg");
    let race_link_stage = race_dir.join("stage.lnk");
    fs::copy(&shard, &race_target)?;

    let barrier = std::sync::Barrier::new(2);
    let stop = std::sync::atomic::AtomicBool::new(false);
    let swaps = std::sync::atomic::AtomicUsize::new(0);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);

    std::thread::scope(|s| -> Result<(), Box<dyn Error>> {
        let h = s.spawn(|| -> std::io::Result<()> {
            barrier.wait();
            let mut toggle = false;
            while !stop.load(std::sync::atomic::Ordering::Acquire)
                && std::time::Instant::now() < deadline
            {
                if toggle {
                    let _ = fs::remove_file(&race_link_stage);
                    symlink(&shard, &race_link_stage)?;
                    fs::rename(&race_link_stage, &race_target)?;
                } else {
                    fs::copy(&shard, &race_file_stage)?;
                    fs::rename(&race_file_stage, &race_target)?;
                }
                toggle = !toggle;
                swaps.fetch_add(1, std::sync::atomic::Ordering::Release);
                std::thread::yield_now();
            }
            Ok(())
        });

        barrier.wait();
        let mut reads = 0_usize;
        while (reads < 32 || swaps.load(std::sync::atomic::Ordering::Acquire) < 8)
            && std::time::Instant::now() < deadline
        {
            match open_regular_nofollow(&race_target) {
                Ok((f, _)) => {
                    let meta = f.metadata()?;
                    assert!(meta.file_type().is_file() && !meta.file_type().is_symlink());
                }
                Err(err) => assert_eq!(err.exit_code(), WfExitCode::ConfigOrONofollowRefused),
            }
            reads += 1;
        }
        stop.store(true, std::sync::atomic::Ordering::Release);
        let res = h
            .join()
            .map_err(|_| std::io::Error::other("toctou swap thread panicked"))?;
        res?;
        assert!(reads >= 32, "expected >= 32 reads, observed {reads}");
        assert!(
            swaps.load(std::sync::atomic::Ordering::Acquire) >= 8,
            "expected >= 8 concurrent swaps"
        );
        Ok(())
    })
}
