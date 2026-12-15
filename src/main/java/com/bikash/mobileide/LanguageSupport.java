package com.bikash.mobileide;

import java.util.Locale;

/**
 * Central source-file registry used by workspace navigation and editor tabs.
 * This identifies editor modes; it does not claim a compiler is installed.
 */
public final class LanguageSupport {
    private LanguageSupport() {}

    public static boolean isEditableFile(String fileName) {
        if (fileName == null) return false;
        String lower = fileName.toLowerCase(Locale.US);
        return lower.endsWith(".java")
            || lower.endsWith(".kt")
            || lower.endsWith(".kts")
            || lower.endsWith(".py")
            || lower.endsWith(".cpp")
            || lower.endsWith(".cc")
            || lower.endsWith(".cxx")
            || lower.endsWith(".hpp")
            || lower.endsWith(".c")
            || lower.endsWith(".h")
            || lower.endsWith(".xml")
            || lower.endsWith(".json")
            || lower.endsWith(".sh")
            || lower.endsWith(".gradle")
            || lower.endsWith(".gradle.kts")
            || lower.endsWith(".md")
            || lower.endsWith(".txt")
            || lower.endsWith(".yaml")
            || lower.endsWith(".yml")
            || lower.endsWith(".toml")
            || lower.endsWith(".properties")
            || lower.endsWith(".pro");
    }

    public static String languageForFile(String fileName) {
        if (fileName == null) return "text";
        String lower = fileName.toLowerCase(Locale.US);
        if (lower.endsWith(".gradle.kts") || lower.endsWith(".kts") || lower.endsWith(".kt")) return "kotlin";
        if (lower.endsWith(".gradle") || lower.endsWith(".groovy")) return "groovy";
        if (lower.endsWith(".py")) return "python";
        if (lower.endsWith(".cpp") || lower.endsWith(".cc") || lower.endsWith(".cxx")
                || lower.endsWith(".hpp") || lower.endsWith(".c") || lower.endsWith(".h")) return "cpp";
        if (lower.endsWith(".sh")) return "shell";
        if (lower.endsWith(".xml")) return "xml";
        if (lower.endsWith(".json")) return "json";
        if (lower.endsWith(".yaml") || lower.endsWith(".yml")) return "yaml";
        if (lower.endsWith(".toml")) return "toml";
        if (lower.endsWith(".properties")) return "properties";
        if (lower.endsWith(".md")) return "markdown";
        if (lower.endsWith(".txt")) return "text";
        return "java";
    }

    public static String displayName(String language) {
        if (language == null) return "Text";
        switch (language.toLowerCase(Locale.US)) {
            case "java": return "Java";
            case "kotlin": return "Kotlin";
            case "python": return "Python";
            case "cpp": return "C / C++";
            case "groovy": return "Gradle / Groovy";
            case "shell": return "Shell";
            case "xml": return "XML";
            case "json": return "JSON";
            case "yaml": return "YAML";
            case "toml": return "TOML";
            case "properties": return "Properties";
            case "markdown": return "Markdown";
            default: return "Text";
        }
    }

    /**
     * The first four entries are supported Android app project types. Python is
     * embedded with Chaquopy; C++ uses NDK/CMake; Java/Kotlin use Android Gradle.
     * Other extensions are editable source/configuration formats.
     */
    public static boolean hasAndroidProjectTemplate(String language) {
        if (language == null) return false;
        String key = language.toLowerCase(Locale.US);
        return "java".equals(key) || "kotlin".equals(key)
            || "python".equals(key) || "cpp".equals(key);
    }
}
