# OxDroid Studio: Project Status

**Last reviewed:** 2026-12-15  
**Maturity:** Early prototype  
**Default branch:** `main`

OxDroid is a phone-first Android IDE prototype. It is not yet a full Android Studio replacement. The status below distinguishes source editing and project generation from actual compilation, execution, and debugging.

## Verified in the repository

- The Android application targets Android 16 (API 36), with minimum API 24 and enforced edge-to-edge system-bar handling on the dashboard/editor.
- GitHub Actions compiles, packages, aligns, and debug-signs the application APK using JDK 17, Android SDK Platform 36, and Build Tools 36.0.0.
- The editor provides source tabs, line numbers, a language-aware symbol row, Find/Replace, keyword completion chips, debounced syntax highlighting, and a bounded line-range highlighting path for safe single-line edits.
- RUN requests capture the file, language, and source snapshot; duplicate taps are blocked and the request can be cancelled. **Source execution remains disabled** until an OS-enforced sandbox is implemented and verified.
- The workspace uses atomic file writes and complete reads, with canonical-path checks. Main and editor file browsers share a bounded folder/file tree model; project removal from the dashboard is distinct from confirmed deletion of workspace data.
- Java Android, Kotlin/Jetpack Compose, and Android NDK/CMake C++ starter project generators are present. Generated Android projects include the official Gradle Wrapper bootstrap scripts/JAR and a pinned Gradle 8.11.1 distribution URL.
- A beta XML designer supports a limited vertical LinearLayout/widget subset. It refuses to save layouts whose structure or attributes it cannot safely preserve.
- OxDroid stores bounded app-local event/crash diagnostics. This is **not** a system-wide Android Logcat reader.
- Linux rootfs extraction uses bounded staging, traversal checks, validation, recovery promotion, and a versioned readiness marker. Shell commands fail closed when the Linux environment is not valid.

## Current feature assessment

| Feature | Assessment | Notes |
|---|---|---|
| Dashboard and mobile navigation | Present | Empty states, workspace search, project actions, restrained motion; device UX testing continues |
| Source editor | Improved foundation | Tabs, Find/Replace, suggestions, line numbers, symbol row, bounded incremental highlighting |
| Workspace browser | Present | Shared safe tree model; folder-by-folder navigation and bounded enumeration |
| Project generator | Present | Java Android, Kotlin Compose, C++ NDK/CMake templates; scaffold builds still need independent Gradle verification |
| Gradle Wrapper | Present in generated templates | Downloads Gradle 8.11.1 when run in a compatible desktop/CI environment; not an on-device compiler |
| XML visual designer | Beta subset | Simple vertical LinearLayout and common widgets only; unsupported XML is read-only |
| App crash diagnostics | Partial | App-local events and crash traces, not system Logcat |
| Hosted APK CI | Verified | Build, archive integrity, alignment, signature checks |
| On-device Android APK build | Not implemented | AAPT2, D8, packaging and signing are not integrated into the app |
| Kotlin/Java/C++ execution | Disabled | No OS-enforced sandbox/phone runtime is available |
| Debugger/system Logcat | Not implemented | Requires a separate supported device/debug integration |
| Live terminal output | Not implemented for submitted source | No source execution; shell/process capture is bounded but not a streaming IDE terminal |
| Git clone/commit/push | Not implemented | Requires a real Git transport and secure credential handling |

## Remaining priority work

### P0: Security and signing
- Rotate the previously exposed development signing identity using a new protected release key.
- Assess repository history, tags, releases, and forks for historical key material; do not publish keystores or passwords.
- Complete the OS-enforced sandbox design and containment/device tests before enabling Run.

### P1: Build/runtime foundation
- Integrate and validate a complete Android-compatible build toolchain on supported ARM64 phones.
- Add Gradle dependency resolution and SDK/NDK management with explicit memory, CPU, storage, time and cancellation budgets.
- Verify generated Java, Kotlin/Compose and C++/CMake projects by building them in a clean Gradle environment.
- Keep all runtime/compiler status truthful until the corresponding backend is installed and tested.

### P2: Editor and design tools
- Add parser-backed Java/XML/Kotlin completion and diagnostics; current completion chips are keyword snippets, not IntelliSense.
- Extend the XML designer beyond its safe subset, including nested layouts, IDs, styles, resources, and round-trip preservation.
- Add bracket matching, diagnostics navigation, and profiling on large files.

### P3: Developer workflow
- Add a real build-stage progress model once the in-app build backend exists.
- Add a supported device Logcat/debugger workflow.
- Add safe project export/import and Git integration.

## Release policy

- CI artifacts are development/testing builds, not production releases.
- A release must have a documented version, source commit, build result, and signing provenance.
- Never publish private keystores or signing passwords.
- Mark a feature complete only after its behavior is implemented and verified.
