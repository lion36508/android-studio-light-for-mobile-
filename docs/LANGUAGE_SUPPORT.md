# OxDroid Studio language support

Last reviewed: 2026-12-15

## Important distinction

A language being recognized by the editor does not mean OxDroid can compile or execute it, build an Android APK from it, or debug it. The app must never show a successful Run/Build state unless the corresponding toolchain actually ran and returned a verified result.

## Current capability matrix

| Language / format | File editing and detection | Starter workspace | Android app scaffold | On-device compiler/runtime | APK build from this language |
|---|---|---|---|---|---|
| Java | Yes | Android project | Yes | Not integrated | Not integrated |
| Kotlin | Yes | Compose project | Yes | Not integrated | Not integrated |
| C / C++ | Yes | NDK/CMake project | Yes | NDK not integrated | Not integrated |
| Python | Yes | Python source workspace | No | CPython not integrated | Not integrated |
| JavaScript | Yes | Source workspace | No | Not integrated | Not integrated |
| TypeScript | Yes | Source workspace | No | Not integrated | Not integrated |
| Dart | Yes | Source workspace | No | Flutter/Dart SDK not integrated | Not integrated |
| Go | Yes | Source workspace | No | Not integrated | Not integrated |
| Rust | Yes | Source workspace | No | Not integrated | Not integrated |
| C# | Yes | Source workspace | No | .NET SDK not integrated | Not integrated |
| HTML / CSS | Yes | Source workspace | No | Preview/build pipeline not integrated | Not integrated |
| Ruby / PHP / SQL / Shell | Yes | Source workspace | No | Runtime/database/shell execution not integrated | Not integrated |
| XML / JSON / YAML / TOML / Gradle / Markdown | Yes | File editing | Android XML subset only | Not applicable | Not applicable |

The source-workspace templates are honest starter files and README capability notes. They are not compilers or mobile-app packaging backends.

## Android app language strategy

The first native Android build lane should be Java + Android SDK, followed by Kotlin + Compose and C/C++ through Android NDK/CMake. Python-based Android apps require a separately packaged CPython plus a framework/build integration such as Kivy or a supported embedded-Python approach. Dart requires Flutter; JavaScript/TypeScript require a selected React Native or other Android-capable runtime; C# requires a supported .NET Android workload. Go and Rust require Android-target cross-compilation, native library packaging, JNI/FFI integration and ABI validation.

These are distinct toolchain integrations, not file-extension switches. Each lane needs pinned and verifiable toolchain assets, dependency resolution, reproducible builds, cancellation, resource budgets, structured diagnostics, signing, and device/emulator tests.

## Run / Build safety gate

Run remains disabled until a language-specific runtime is integrated behind an OS-enforced sandbox. A shell command running inside the app process, a chroot-like directory, or a UI label is not by itself a security boundary. Build remains unavailable until the complete SDK/NDK/compiler, resource packaging, DEX/native packaging, alignment and signing pipeline is present and tested.

## Release acceptance checklist per language

- [ ] Official compiler/runtime and license/provenance recorded.
- [ ] Supported Android ABIs, API levels, minimum device RAM/storage and version compatibility documented.
- [ ] Offline/online dependency behavior, checksums and update/rollback path implemented.
- [ ] Source project template builds from a clean workspace.
- [ ] Compiler diagnostics map to file/line/column in the editor.
- [ ] Cancellation kills the entire child-process tree and cleans temporary files.
- [ ] Runtime is isolated with OS-enforced least privilege and resource limits.
- [ ] APK/AAB output is installable and signature-verified.
- [ ] Emulator and physical-device smoke tests pass.
- [ ] Failure paths are tested; no fake success or fallback evaluator is present.
