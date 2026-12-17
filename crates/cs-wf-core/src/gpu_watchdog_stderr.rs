//! Bounded stack-buffer subprocess `stderr` diagnostic capture (`<= 256 B`, fail-closed non-blocking drain).

use std::io::Read;
use std::process::{ChildStderr, ExitStatus};
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

use crate::error::{redact_error_text, WfError};

const STDERR_HEAD_CAP: usize = 256;
const STDERR_DRAIN_WAIT: Duration = Duration::from_millis(50);

pub(crate) struct StderrCollector(Option<mpsc::Receiver<(usize, [u8; STDERR_HEAD_CAP])>>);

impl StderrCollector {
    /// Reads up to `STDERR_HEAD_CAP` bytes on a background reader; child exit/kill closes the write FD (EOF).
    pub(crate) fn spawn(stderr: Option<ChildStderr>) -> Self {
        let Some(err_pipe) = stderr else {
            return Self(None);
        };
        let (tx, rx) = mpsc::sync_channel::<(usize, [u8; STDERR_HEAD_CAP])>(1);
        let _reader = thread::spawn(move || {
            let mut limited = err_pipe.take(STDERR_HEAD_CAP as u64);
            let mut head = [0_u8; STDERR_HEAD_CAP];
            let mut filled = 0_usize;
            while filled < STDERR_HEAD_CAP {
                match limited.read(&mut head[filled..]) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => filled += n,
                }
            }
            let _ = tx.send((filled, head));
        });
        Self(Some(rx))
    }

    pub(crate) fn format_nonzero_exit(&self, status: ExitStatus, remaining: Duration) -> WfError {
        let wait = remaining.min(STDERR_DRAIN_WAIT);
        let diag = self
            .0
            .as_ref()
            .and_then(|rx| rx.recv_timeout(wait).ok())
            .map(|(len, buf)| {
                let clean: String = String::from_utf8_lossy(&buf[..len.min(buf.len())])
                    .chars()
                    .map(|c| if c.is_control() { ' ' } else { c })
                    .collect();
                redact_error_text(clean.trim(), STDERR_HEAD_CAP)
            })
            .unwrap_or_default();
        if diag.is_empty() {
            WfError::GpuMismatch(format!("nvidia-smi exited non-zero ({status})").into_boxed_str())
        } else {
            WfError::GpuMismatch(format!("nvidia-smi exited non-zero ({status}): {diag}").into_boxed_str())
        }
    }
}
