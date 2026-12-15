package com.bikash.mobileide;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

/** Small, allocation-bounded lexer for editor coloring; tokens never overlap. */
public final class SourceSyntaxHighlighter {
    public enum Kind { KEYWORD, STRING, COMMENT }

    public static final class Token {
        public final int start;
        public final int end;
        public final Kind kind;

        private Token(int start, int end, Kind kind) {
            this.start = start;
            this.end = end;
            this.kind = kind;
        }
    }

    private static final Set<String> KEYWORDS = new HashSet<String>(Arrays.asList(
        "public", "private", "protected", "class", "static", "void", "int", "long",
        "double", "float", "String", "boolean", "fun", "val", "var", "def", "for",
        "in", "range", "while", "if", "else", "return", "import", "package",
        "include", "using", "namespace", "std", "cout", "endl", "print", "println",
        "const", "new", "this", "super", "extends", "implements", "try", "catch",
        "finally", "throw", "throws", "async", "await", "let", "enum", "interface",
        "final", "override", "object", "when", "data", "sealed", "suspend"
    ));

    private static final Set<String> PYTHON_KEYWORDS = new HashSet<String>(Arrays.asList(
        "def", "class", "return", "if", "elif", "else", "for", "while", "break",
        "continue", "pass", "raise", "try", "except", "finally", "import", "from",
        "as", "with", "yield", "lambda", "global", "nonlocal", "assert", "del",
        "not", "and", "or", "is", "in", "async", "await", "True", "False", "None"
    ));

    private static final Set<String> CPP_KEYWORDS = new HashSet<String>(Arrays.asList(
        "auto", "bool", "char", "class", "const", "constexpr", "decltype", "double",
        "enum", "explicit", "extern", "float", "int", "long", "namespace", "new",
        "noexcept", "nullptr", "operator", "private", "protected", "public", "return",
        "short", "signed", "sizeof", "static", "struct", "template", "this", "throw",
        "try", "typedef", "typename", "union", "unsigned", "using", "virtual", "void",
        "volatile", "wchar_t", "while", "for", "if", "else", "switch", "case", "break",
        "continue", "include", "define", "std", "string", "vector", "cout", "cin", "endl"
    ));

    private static final Set<String> KOTLIN_KEYWORDS = new HashSet<String>(Arrays.asList(
        "as", "break", "class", "continue", "do", "else", "false", "for", "fun", "if",
        "in", "interface", "is", "null", "object", "package", "return", "super", "this",
        "throw", "true", "try", "typealias", "typeof", "val", "var", "when", "while",
        "by", "catch", "constructor", "delegate", "dynamic", "field", "file", "finally",
        "get", "import", "init", "param", "property", "receiver", "set", "setparam",
        "where", "actual", "abstract", "annotation", "companion", "const", "crossinline",
        "data", "enum", "external", "final", "infix", "inline", "inner", "internal",
        "lateinit", "noinline", "open", "operator", "out", "override", "private",
        "protected", "public", "reified", "sealed", "suspend", "tailrec", "vararg"
    ));

    private SourceSyntaxHighlighter() {}

    public static List<Token> tokenize(CharSequence source, String language) {
        List<Token> tokens = new ArrayList<Token>();
        if (source == null || source.length() == 0) return tokens;

        boolean hashComments = "python".equalsIgnoreCase(language)
            || "shell".equalsIgnoreCase(language)
            || "yaml".equalsIgnoreCase(language)
            || "toml".equalsIgnoreCase(language);
        int length = source.length();
        int i = 0;

        while (i < length) {
            if ((i & 0xFFF) == 0 && Thread.currentThread().isInterrupted()) {
                return tokens;
            }
            char c = source.charAt(i);
            if (c == '"' || c == '\'') {
                int end = scanQuoted(source, i, c);
                tokens.add(new Token(i, end, Kind.STRING));
                i = end;
                continue;
            }

            if (c == '/' && i + 1 < length && source.charAt(i + 1) == '/') {
                int end = scanLine(source, i + 2);
                tokens.add(new Token(i, end, Kind.COMMENT));
                i = end;
                continue;
            }

            if (c == '/' && i + 1 < length && source.charAt(i + 1) == '*') {
                int end = scanBlockComment(source, i + 2);
                tokens.add(new Token(i, end, Kind.COMMENT));
                i = end;
                continue;
            }

            if (hashComments && c == '#') {
                int end = scanLine(source, i + 1);
                tokens.add(new Token(i, end, Kind.COMMENT));
                i = end;
                continue;
            }

            if (isIdentifierStart(c)) {
                int end = i + 1;
                while (end < length && isIdentifierPart(source.charAt(end))) end++;
                String word = source.subSequence(i, end).toString();
                if (isKeyword(word, language)) tokens.add(new Token(i, end, Kind.KEYWORD));
                i = end;
                continue;
            }
            i++;
        }
        return tokens;
    }

    /** Tokenizes one bounded source range and returns absolute document offsets. */
    public static List<Token> tokenizeRange(CharSequence source, String language, int start, int end) {
        List<Token> absolute = new ArrayList<Token>();
        if (source == null || source.length() == 0) return absolute;
        int safeStart = Math.max(0, Math.min(start, source.length()));
        int safeEnd = Math.max(safeStart, Math.min(end, source.length()));
        if (safeStart == safeEnd) return absolute;
        List<Token> local = tokenize(source.subSequence(safeStart, safeEnd), language);
        for (Token token : local) {
            absolute.add(new Token(token.start + safeStart, token.end + safeStart, token.kind));
        }
        return absolute;
    }

    private static boolean isKeyword(String word, String language) {
        if ("python".equalsIgnoreCase(language)) return PYTHON_KEYWORDS.contains(word);
        if ("kotlin".equalsIgnoreCase(language)) return KOTLIN_KEYWORDS.contains(word);
        if ("cpp".equalsIgnoreCase(language) || "c".equalsIgnoreCase(language)) return CPP_KEYWORDS.contains(word);
        return KEYWORDS.contains(word);
    }

    private static int scanQuoted(CharSequence source, int start, char quote) {
        int i = start + 1;
        while (i < source.length()) {
            if ((i & 0xFFF) == 0 && Thread.currentThread().isInterrupted()) return i;
            char c = source.charAt(i++);
            if (c == '\\' && i < source.length()) {
                i++;
            } else if (c == quote) {
                break;
            } else if (c == '\n' || c == '\r') {
                break;
            }
        }
        return i;
    }

    private static int scanLine(CharSequence source, int start) {
        int i = start;
        while (i < source.length() && source.charAt(i) != '\n' && source.charAt(i) != '\r') {
            if ((i & 0xFFF) == 0 && Thread.currentThread().isInterrupted()) return i;
            i++;
        }
        return i;
    }

    private static int scanBlockComment(CharSequence source, int start) {
        int i = start;
        while (i + 1 < source.length()) {
            if ((i & 0xFFF) == 0 && Thread.currentThread().isInterrupted()) return i;
            if (source.charAt(i) == '*' && source.charAt(i + 1) == '/') return i + 2;
            i++;
        }
        return source.length();
    }

    private static boolean isIdentifierStart(char c) {
        return Character.isLetter(c) || c == '_' || c == '$';
    }

    private static boolean isIdentifierPart(char c) {
        return Character.isLetterOrDigit(c) || c == '_' || c == '$';
    }
}
