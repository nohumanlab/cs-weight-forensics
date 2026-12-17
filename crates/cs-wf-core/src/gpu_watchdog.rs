//! Bounded subprocess stdout reader with hard main-thread wall-clock kill watchdog (`PROBE_TIMEOUT_SECS = 5`).

use std::io::Read;
use std::process::Child;
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use crate::error::WfError;
use crate::gpu_watchdog_stderr::StderrCollector;
use crate::limits::{PROBE_MAX_RESPONSE_BYTES, PROBE_TIMEOUT_SECS};

fn kill_and_reap(child: &mut Child) {
    let _ = child.kill();
    let _ = child.wait();
}

fn append_bounded_chunk(
    out: &mut Vec<u8>,
    n: usize,
    chunk: &[u8; 4096],
    child: Option<&mut Child>,
) -> Result<(), WfError> {
    if out.len().saturating_add(n) > PROBE_MAX_RESPONSE_BYTES {
        if let Some(ch) = child {
            kill_and_reap(ch);
        }
        return Err(WfError::GpuMismatch(
            format!("nvidia-smi stdout exceeded {PROBE_MAX_RESPONSE_BYTES} B limit").into_boxed_str(),
        ));
    }
    out.extend_from_slice(&chunk[..n]);
    Ok(())
}

/// Captures bounded child stdout/stderr up to `PROBE_MAX_RESPONSE_BYTES` under hard `timeout` kill enforcement.
pub(crate) fn wait_and_read_bounded_child(
    mut child: Child,
    timeout: Duration,
) -> Result<Vec<u8>, WfError> {
    let start = Instant::now();
    let Some(mut stdout) = child.stdout.take() else {
        kill_and_reap(&mut child);
        return Err(WfError::GpuMismatch("failed capturing nvidia-smi stdout".into()));
    };
    let stderr = StderrCollector::spawn(child.stderr.take());
    let (tx, rx) = mpsc::sync_channel::<Result<(usize, [u8; 4096]), String>>(4);
    let _reader = thread::spawn(move || {
        let mut buf = [0_u8; 4096];
        let mut read_total: usize = 0;
        loop {
            match stdout.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    read_total = read_total.saturating_add(n);
                    if read_total > PROBE_MAX_RESPONSE_BYTES {
                        let _ = tx.send(Err(format!(
                            "nvidia-smi stdout exceeded {PROBE_MAX_RESPONSE_BYTES} B limit"
                        )));
                        break;
                    }
                    if tx.send(Ok((n, buf))).is_err() {
                        break;
                    }
                }
                Err(e) => {
                    let _ = tx.send(Err(format!("stdout read failed: {e}")));
                    break;
                }
            }
        }
    });

    let mut out = Vec::with_capacity(512);
    let status = loop {
        while let Ok(msg) = rx.try_recv() {
            let (n, chunk) = msg.map_err(|e| {
                kill_and_reap(&mut child);
                WfError::GpuMismatch(e.into_boxed_str())
            })?;
            append_bounded_chunk(&mut out, n, &chunk, Some(&mut child))?;
        }
        if start.elapsed() >= timeout {
            kill_and_reap(&mut child);
            return Err(WfError::GpuMismatch(
                format!("nvidia-smi timed out after {PROBE_TIMEOUT_SECS}s (PROBE_TIMEOUT_SECS={PROBE_TIMEOUT_SECS}, fail-closed before billing)").into_boxed_str(),
            ));
        }
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => thread::sleep(Duration::from_millis(10)),
            Err(e) => {
                kill_and_reap(&mut child);
                return Err(WfError::GpuMismatch(format!("nvidia-smi wait error: {e}").into_boxed_str()));
            }
        }
    };

    loop {
        let Some(rem) = timeout.checked_sub(start.elapsed()) else {
            return Err(WfError::GpuMismatch(format!("nvidia-smi stdout drain exceeded {PROBE_TIMEOUT_SECS}s deadline").into_boxed_str()));
        };
        match rx.recv_timeout(rem) {
            Ok(Ok((n, chunk))) => append_bounded_chunk(&mut out, n, &chunk, None)?,
            Ok(Err(e)) => return Err(WfError::GpuMismatch(e.into_boxed_str())),
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                return Err(WfError::GpuMismatch(format!("nvidia-smi stdout drain timed out after {PROBE_TIMEOUT_SECS}s").into_boxed_str()));
            }
        }
    }
    if !status.success() {
        return Err(stderr.format_nonzero_exit(status, timeout.saturating_sub(start.elapsed())));
    }
    Ok(out)
}
