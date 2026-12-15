# OxDroid Studio — Engineering Issue Documents

This folder preserves source-level defect reports from an earlier review. Their status below was checked against the current implementation on 2026-12-15; the reports are historical records, not a claim that every defect is still open.

## Current status

| ID | Status | Document | Resolution / remaining work |
|---|---|---|---|
| 001 | Resolved | [Process timeout and output deadlock](001-process-timeout-and-output-deadlock.md) | `CommandRunner` drains stdout/stderr concurrently, enforces a monotonic deadline, bounds captured output and handles cancellation. |
| 002 | Resolved | [Safe, complete file I/O](002-safe-complete-file-io.md) | `EngineCore` uses `AtomicFile`, reads until EOF, distinguishes missing files from read failures and blocks run after a failed save. |
| 003 | Resolved in this change | [Rootfs extraction and recovery](003-rootfs-extraction-atomic-recovery.md) | Extraction is staged, bounded, path-validated, verified before promotion and reports initialization failures; Linux commands fail closed when the rootfs is invalid. |
| 004 | Resolved | [Project metadata persistence](004-project-metadata-persistence.md) | `MainActivity` loads and saves the project catalog through app-private SharedPreferences JSON. |
| 005 | Resolved | [Accurate execution results](005-accurate-execution-results.md) | `EngineCore.ExecutionResult` reports unavailable/saved/failed states without inventing successful execution or exit code 0. |

## Scope and verification

The review covers:
- `src/main/java/com/bikash/mobileide/OxLinuxEngine.java`
- `src/main/java/com/bikash/mobileide/CommandRunner.java`
- `src/main/java/com/bikash/mobileide/EngineCore.java`
- `src/main/java/com/bikash/mobileide/MainActivity.java`
- `src/main/java/com/bikash/mobileide/EditorActivity.java`

Regression checks are maintained under `tests/`. CI is responsible for compiling the Android sources and running the test suite; this status page does not claim that emulator/device validation has already been completed for the latest patch.

## Separate product work

The repository's broader open feature requests for a real Android build backend, editor intelligence, low-memory compilation and Logcat are not resolved by these reliability fixes. A visible control or starter screen is not evidence that those capabilities are implemented.
