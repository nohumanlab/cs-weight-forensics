# Security Policy & Air-Gapped Threat Model (`CS-WeightForensics`)

## 1. Core Hardening Invariants

All workspace crates (`cs-wf-{core,audit,ctscan,cert,license,sanitize,moe,probe,cli,pack}`) enforce:
- `#![forbid(unsafe_code)]` (`0` `unsafe` blocks, `0` `memmap2` `SIGBUS` exposure).
- `#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]` (fail-closed typed `WfError` -> POSIX `ExitCode 0..=7`).
- Zero `tokio`, `reqwest`, `curl`, `openssl`, `libssl`, or `libcrypto` linkage (`ldd`-verified clean).
- Zero Python `.py` or shell `.sh` dependencies in the repository.

## 2. Filesystem & Streaming Boundaries

- **Symlink & Traversal Immunity (`O_NOFOLLOW | O_NONBLOCK`):** Every model shard, auxiliary JSON (`tokenizer.json`), verifying key, license file, and release artifact rejects ancestor symlinks, leaf symlinks, `..` traversal in `model.safetensors.index.json`, and Privacy Firewall markers (`ExitCode 3`).
- **Bounded Slab Streaming (`SLAB_WINDOW_BYTES = 16 MiB`):** SafeTensors files stream in `<= 16 MiB` windows enforcing `SLAB_IO_TIMEOUT_SECS = 30` (`ExitCode 1` on stall/timeout), keeping host RSS `< 512 MiB` even on multi-hundred-GB checkpoints.
- **Crash-Safe Atomic Staging:** Sanitized shards, SBOMs, licenses, and release bundles write to `.part.<pid>` with advisory `flock`, `flush()`, `sync_data()`, atomic `fs::rename`, and parent directory `sync_all()` with RAII unlink cleanup on failure.
- **Serialization Gate:** `.pt`, `.bin`, `.pkl`, `.pth`, `.ckpt`, `.pickle`, and `.joblib` extensions fail closed (`ExitCode 4`), and `PK\x03\x04` / `0x80` pickle magic bytes or malformed SafeTensors headers (`> 100 MiB`, non-`0x20` padding, overlapping offsets) fail closed (`ExitCode 7`).

## 3. Cryptographic & License Guarantees

- **Post-Quantum Hybrid Signatures:** Certificates (`SanitizerCertV1`), offline licenses (`LicenseV1`), and release manifests (`ReleaseManifestV1`) use domain-separated canonical payloads signed with `Ed25519` plus non-separable FIPS 204 `ML-DSA-65` (`ed25519+ml-dsa-65`), binding `signature.scheme` to block downgrade mutations.
- **File Caps & Skew Limits:** `MAX_LICENSE_FILE_BYTES = 65,536` (`64 KiB`), `LICENSE_CLOCK_SKEW_SECS = 300`, `MAX_BUNDLE_MANIFEST_BYTES = 262,144` (`256 KiB`).
- **Private Key Custody:** Signing keys are generated with `0600` Unix permissions and rejected on read if group/world bits (`0o077`) are set (`ExitCode 3`). Private seeds use `zeroize` and never print to stdout/stderr or `Debug`.
- **Error Redaction:** Every CLI error passes through `redact_error_text(..., 512)`, stripping ANSI escapes, PEM private key blocks, bearer/API token prefixes, and Privacy Firewall paths (`[REDACTED_FIREWALL_MARKER]`).

## 4. Emergency Kill Switch & Vulnerability Reporting

Setting `CS_WF_MODE=off` fails closed across all subcommands in `< 1s` (`ExitCode 3`).

Report security vulnerabilities privately to `security@nohumanlab.com` (see also `https://nohumanlab.com`).
