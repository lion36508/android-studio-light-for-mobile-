# Language support and Android project backends

**Scope:** editor modes and project generation for Java, Kotlin, C/C++, and Python.  
**Important:** creating a project is separate from compiling it on the phone. OxDroid's in-app Build and Run buttons remain unavailable until the corresponding on-device build system and OS-enforced execution boundary are implemented and verified.

## Supported Android project templates

| Language | Project output | Android integration | Runtime/build source |
|---|---|---|---|
| Java | Android application module | Android Gradle Plugin; Java Activity and XML resources | Compiled to Android bytecode by a compatible Gradle build |
| Kotlin | Android application with Jetpack Compose | Kotlin Gradle Plugin and Compose compiler plugin | Compiled by a compatible Gradle build |
| C / C++ | Android NDK + CMake native library | CMake, NDK ABI filters, JNI bridge from the Java Activity | Native library compiled and packaged by Android Gradle Plugin + NDK |
| Python | Android application with embedded Python 3.13 | Chaquopy 17.2.0; Java Activity calls a Python module | Python runtime is packaged into the generated app by a compatible Gradle build |

These are real project structures, not claims that OxDroid currently runs their compiler toolchains inside its own Android process.

## Python on Android

The Python Android template uses the Chaquopy Gradle plugin 17.2.0. Its app module applies both the Android application plugin and `com.chaquo.python`, declares Python 3.13, and sets ABI filters to `arm64-v8a` and `x86_64`. The manifest uses `com.chaquo.python.android.PyApplication`; the generated Java Activity calls a function from `app/src/main/python/main.py`.

Chaquopy's documented compatibility includes Android Gradle Plugin 7.3 through 9.5 and minimum Android API 24. It supports Python 3.10 through 3.15 in version 17.2. The Python build version must match the app's Python major/minor version for build features which require build-host Python. The generated template therefore selects Python 3.13 and documents that requirement.

Python is embedded in the **generated user's app**. It does not turn the OxDroid editor's Run button into a safe arbitrary-script runner: Python code in a generated application runs as that application's own code and permissions. It is not an isolated sandbox. The OxDroid Run button remains fail-closed.

Chaquopy supports the Python standard library with documented Android limitations. For example, modules requiring unavailable OS facilities or libraries (including `tkinter`, `curses`, `grp`, and `multiprocessing` APIs that rely on System V IPC) are not fully supported. Third-party packages must provide compatible Android wheels or be supported by Chaquopy's build process. Package support is not universal.

Official references:
- [Chaquopy 17.2 Gradle plugin](https://chaquo.com/chaquopy/doc/current/android.html)
- [Chaquopy 17.2 version summary](https://chaquo.com/chaquopy/doc/current/versions.html)
- [Chaquopy Java API](https://chaquo.com/chaquopy/doc/current/java.html)

## Kotlin and Java

Generated Kotlin Compose projects use Android Gradle Plugin 8.9.2, Gradle Wrapper 8.11.1 and Kotlin Gradle Plugin/Compose plugin 2.4.10. These version choices are aligned with the Kotlin compatibility table: Kotlin Gradle Plugin 2.4.10 supports Gradle 7.6.3–9.5.0 and AGP 8.5.2–9.1.0. A matching plugin/compiler version is required; a Kotlin source file alone is not a compiled Android application.

Generated Java projects use the Android Gradle application plugin and standard Java/Android source layout.

Official reference: [Kotlin Gradle project configuration](https://kotlinlang.org/docs/gradle-configure-project.html).

## C and C++

The C++ template generates:
- `app/src/main/cpp/native-lib.cpp`
- `app/src/main/cpp/CMakeLists.txt`
- Gradle `externalNativeBuild` configuration
- ABI filters and a Java JNI call into the native library

This follows Android's supported NDK/CMake/JNI project model. The generated project needs a compatible Android SDK, NDK and CMake installation on the build host. OxDroid does not currently bundle or run a full on-device NDK build toolchain.

Official reference: [Add C and C++ code to an Android project](https://developer.android.com/studio/projects/add-native-code.html).

## Editor formats versus buildable app languages

The shared `LanguageSupport` registry recognizes Java, Kotlin, Python, C/C++, Gradle/Groovy, shell, XML, JSON, YAML, TOML, properties, Markdown and text for workspace navigation and editor mode selection.

Recognition means that a file can be opened and edited. It does **not** mean that the app contains a compiler, interpreter, parser, debugger or Android project template for that format. Only the four Android project backends in the table above currently have project generators.

Keyword completion and syntax coloring are lightweight editor assistance. They are not compiler-backed diagnostics, AST-based IntelliSense or a language server.

## Current build/run boundary

- The Android app's own CI workflow compiles, packages, aligns and debug-signs OxDroid's APK on a hosted build runner.
- Generated projects include a pinned Gradle Wrapper bootstrap and templates. Those projects still need independent clean Gradle builds for every template before template compatibility can be marked fully verified.
- Running the generated Gradle Wrapper from inside OxDroid on a normal Android phone is not implemented.
- OxDroid's Run button saves source but does not execute it. A user-installed or generated app may include its own runtime, such as the embedded Chaquopy runtime in the Python template; that is separate from executing untrusted source inside OxDroid.
- A universal "any programming language" compiler does not exist. Each new Android language backend needs a supported compiler/runtime, Android-targeted libraries, ABI/package configuration, dependency handling, resource limits, error reporting, cancellation and tests.

## Next implementation gates

1. Build Java, Kotlin, C++ and Python template projects on a clean CI worker and retain artifacts/logs for each backend.
2. Add a build-provider interface which reports supported target, tool versions, stages, errors, cancellation and artifact identity.
3. Integrate a trusted build host or a supported ARM64 Android toolchain. Do not assume desktop Linux binaries run on Android.
4. Design an OS-enforced execution isolation boundary separately from app generation. Until its security tests pass, keep arbitrary source execution disabled.
5. Add parser/language-server-backed completion and diagnostics; keep today's keyword suggestions labelled as basic editor assistance.
