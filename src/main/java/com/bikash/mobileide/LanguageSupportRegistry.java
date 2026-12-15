package com.bikash.mobileide;

import java.util.Locale;

/**
 * Single source of truth for language identification and honest capability reporting.
 * Editor support is not a claim that a compiler, runtime, debugger, or APK packager exists.
 */
public final class LanguageSupportRegistry {
    public enum Capability {
        EDITOR_ONLY,
        SOURCE_PROJECT,
        ANDROID_PROJECT_TEMPLATE,
        COMPILER_AVAILABLE,
        RUNTIME_AVAILABLE,
        ANDROID_PACKAGE_BUILD_AVAILABLE
    }

    public static final class Language {
        public final String id;
        public final String displayName;
        public final String[] extensions;
        public final Capability capability;
        public final String status;
        public final boolean syntaxProfile;

        private Language(String id, String displayName, String[] extensions,
                         Capability capability, String status, boolean syntaxProfile) {
            this.id = id;
            this.displayName = displayName;
            this.extensions = extensions;
            this.capability = capability;
            this.status = status;
            this.syntaxProfile = syntaxProfile;
        }
    }

    private static final Language[] LANGUAGES = {
        new Language("java", "Java", new String[]{".java"}, Capability.ANDROID_PROJECT_TEMPLATE,
            "Android project template available; on-device Gradle/APK build and execution are not integrated.", true),
        new Language("kotlin", "Kotlin", new String[]{".kt", ".kts"}, Capability.ANDROID_PROJECT_TEMPLATE,
            "Jetpack Compose project template available; Kotlin compiler, Gradle build and execution are not integrated on-device.", true),
        new Language("cpp", "C/C++", new String[]{".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh", ".hxx"}, Capability.ANDROID_PROJECT_TEMPLATE,
            "Android NDK/CMake project template available; on-device NDK compiler and APK build are not integrated.", true),
        new Language("python", "Python", new String[]{".py", ".pyw"}, Capability.SOURCE_PROJECT,
            "Python source projects are editable; CPython runtime and Android packaging backend are not integrated.", true),
        new Language("javascript", "JavaScript", new String[]{".js", ".mjs", ".cjs", ".jsx"}, Capability.EDITOR_ONLY,
            "Source editing only; JavaScript runtime and Android app framework are not integrated.", false),
        new Language("typescript", "TypeScript", new String[]{".ts", ".tsx"}, Capability.EDITOR_ONLY,
            "Source editing only; TypeScript compiler and Android app framework are not integrated.", false),
        new Language("dart", "Dart", new String[]{".dart"}, Capability.EDITOR_ONLY,
            "Source editing only; Flutter/Dart SDK and Android packaging are not integrated.", false),
        new Language("go", "Go", new String[]{".go"}, Capability.EDITOR_ONLY,
            "Source editing only; Go compiler and Android packaging are not integrated.", false),
        new Language("rust", "Rust", new String[]{".rs"}, Capability.EDITOR_ONLY,
            "Source editing only; Rust toolchain and Android packaging are not integrated.", false),
        new Language("csharp", "C#", new String[]{".cs"}, Capability.EDITOR_ONLY,
            "Source editing only; .NET SDK and Android app framework are not integrated.", false),
        new Language("swift", "Swift", new String[]{".swift"}, Capability.EDITOR_ONLY,
            "Source editing only; Swift toolchain is not available for this Android target.", false),
        new Language("ruby", "Ruby", new String[]{".rb"}, Capability.EDITOR_ONLY,
            "Source editing only; Ruby runtime and Android packaging are not integrated.", false),
        new Language("php", "PHP", new String[]{".php"}, Capability.EDITOR_ONLY,
            "Source editing only; PHP runtime and Android packaging are not integrated.", false),
        new Language("shell", "Shell", new String[]{".sh", ".bash", ".zsh"}, Capability.EDITOR_ONLY,
            "Source editing only; arbitrary shell execution is disabled.", true),
        new Language("html", "HTML", new String[]{".html", ".htm"}, Capability.EDITOR_ONLY,
            "Markup editing only; web preview/build pipeline is not integrated.", false),
        new Language("css", "CSS", new String[]{".css", ".scss", ".sass", ".less"}, Capability.EDITOR_ONLY,
            "Stylesheet editing only; web build pipeline is not integrated.", false),
        new Language("xml", "XML", new String[]{".xml"}, Capability.EDITOR_ONLY,
            "XML editing; limited safe Android layout designer is available.", false),
        new Language("json", "JSON", new String[]{".json"}, Capability.EDITOR_ONLY,
            "Structured text editing only; schema validation is not integrated.", false),
        new Language("yaml", "YAML", new String[]{".yaml", ".yml"}, Capability.EDITOR_ONLY,
            "Configuration editing only; YAML validation is not integrated.", false),
        new Language("sql", "SQL", new String[]{".sql"}, Capability.EDITOR_ONLY,
            "SQL editing only; database execution is not integrated.", false),
        new Language("gradle", "Gradle", new String[]{".gradle"}, Capability.EDITOR_ONLY,
            "Gradle build-script editing; on-device Gradle execution is not integrated.", false),
        new Language("markdown", "Markdown", new String[]{".md", ".markdown"}, Capability.EDITOR_ONLY,
            "Documentation editing only.", false),
        new Language("toml", "TOML", new String[]{".toml"}, Capability.EDITOR_ONLY,
            "Configuration editing only.", false)
    };

    private LanguageSupportRegistry() {}

    public static Language identify(String fileName) {
        if (fileName == null) return null;
        String lower = fileName.toLowerCase(Locale.ROOT);
        Language match = null;
        int longest = -1;
        for (Language language : LANGUAGES) {
            for (String extension : language.extensions) {
                if (lower.endsWith(extension) && extension.length() > longest) {
                    match = language;
                    longest = extension.length();
                }
            }
        }
        return match;
    }

    public static String languageIdForFile(String fileName) {
        Language language = identify(fileName);
        return language == null ? "text" : language.id;
    }

    public static boolean isEditableSource(String fileName) {
        return identify(fileName) != null;
    }

    public static Language[] all() {
        return LANGUAGES.clone();
    }
}
