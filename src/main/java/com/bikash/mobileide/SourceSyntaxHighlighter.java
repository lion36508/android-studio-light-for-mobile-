package com.bikash.mobileide;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/** Bounded lexical highlighter. It colors lexical tokens, not parser diagnostics. */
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

    private static final Set<String> JAVA = words(
        "abstract assert boolean break byte case catch char class const continue default do double else enum extends final finally float for if implements import instanceof int interface long native new package private protected public return short static strictfp super switch synchronized this throw throws transient try void volatile while true false null var record sealed permits yield"
    );
    private static final Set<String> KOTLIN = words(
        "as break class continue do else false for fun if in interface is null object package return super this throw true try typealias typeof val var when while by catch constructor delegate dynamic field file finally get import init param property receiver set setparam where actual abstract annotation companion const crossinline data enum expect external final infix inline inner internal lateinit noinline open operator out override private protected public reified sealed suspend tailrec vararg"
    );
    private static final Set<String> PYTHON = words(
        "False None True and as assert async await break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield"
    );
    private static final Set<String> CPP = words(
        "alignas alignof and asm auto bool break case catch char class const constexpr const_cast continue decltype default delete do double dynamic_cast else enum explicit export extern false float for friend goto if inline int long mutable namespace new noexcept not nullptr operator private protected public register reinterpret_cast return short signed sizeof static_assert static_cast struct switch template this thread_local throw true try typedef typeid typename union unsigned using virtual void volatile wchar_t while"
    );
    private static final Set<String> JAVASCRIPT = words(
        "async await break case catch class const continue debugger default delete do else export extends false finally for function if import in instanceof let new null return static super switch this throw true try typeof var void while with yield"
    );
    private static final Set<String> TYPESCRIPT = words(
        "abstract any as asserts async await bigint boolean break case catch class const constructor continue debugger declare default delete do else enum export extends false finally for from function get if implements import in infer instanceof interface is keyof let module namespace never new null number object package private protected public readonly require global return set static string super switch symbol this throw true try type typeof undefined unique unknown var void while with yield"
    );
    private static final Set<String> DART = words(
        "abstract as assert async await break case catch class const continue covariant default deferred do dynamic else enum export extends extension external factory false final finally for Function get hide if implements import in interface is late library mixin new null of on operator part rethrow return set show static super switch sync this throw true try typedef var void while with yield"
    );
    private static final Set<String> GO = words(
        "break case chan const continue default defer else fallthrough for func go goto if import interface map package range return select struct switch type var"
    );
    private static final Set<String> RUST = words(
        "as async await break const continue crate dyn else enum extern false fn for if impl in let loop match mod move mut pub ref return self Self static struct super trait true type union unsafe use where while"
    );
    private static final Set<String> CSHARP = words(
        "abstract as base bool break byte case catch char checked class const continue decimal default delegate do double else enum event explicit extern false finally fixed float for foreach goto if implicit in int interface internal is lock long namespace new null object operator out override params private protected public readonly ref return sbyte sealed short sizeof stackalloc static string struct switch this throw true try typeof uint ulong unchecked unsafe ushort using virtual void volatile while var"
    );
    private static final Set<String> SWIFT = words(
        "associatedtype class deinit enum extension fileprivate func import init inout internal let open operator private protocol public rethrows static struct subscript typealias var break case continue default defer do else fallthrough for guard if repeat return switch where while as Any catch false is nil super self Self throw throws true try"
    );
    private static final Set<String> RUBY = words(
        "BEGIN END alias and begin break case class def defined do else elsif end ensure false for if in module next nil not or redo rescue retry return self super then true undef unless until when while yield"
    );
    private static final Set<String> PHP = words(
        "abstract and array as break callable case catch class clone const continue declare default die do echo else elseif empty enddeclare endfor endforeach endif endswitch endwhile eval exit extends final finally fn for foreach function global goto if implements include include_once instanceof insteadof interface isset list match namespace new or print private protected public readonly require require_once return static switch throw trait try unset use var while xor yield"
    );
    private static final Set<String> SQL = words(
        "add all alter analyze and any as asc begin between by call cascade case cast check column commit constraint create cross current_date current_time database default delete desc distinct drop else end escape except exists explain false fetch first for foreign from full function grant group having if in index inner insert intersect into is join key left like limit natural not null offset on only or order outer primary procedure references rename restrict right rollback row rows schema select set table then to transaction trigger true truncate union unique update using values view when where with"
    );
    private static final Set<String> SHELL = words(
        "case coproc do done elif else esac fi for function if in select then time until while"
    );
    private static final Set<String> GENERAL = words(
        "public private protected class static void int long double float String boolean fun val var def for in range while if else return import package include using namespace std cout endl print println const new this super extends implements try catch finally throw throws async await let"
    );

    private static final Map<String, Set<String>> LANGUAGE_KEYWORDS = new HashMap<String, Set<String>>();
    static {
        LANGUAGE_KEYWORDS.put("java", JAVA);
        LANGUAGE_KEYWORDS.put("kotlin", KOTLIN);
        LANGUAGE_KEYWORDS.put("python", PYTHON);
        LANGUAGE_KEYWORDS.put("cpp", CPP);
        LANGUAGE_KEYWORDS.put("c", CPP);
        LANGUAGE_KEYWORDS.put("javascript", JAVASCRIPT);
        LANGUAGE_KEYWORDS.put("typescript", TYPESCRIPT);
        LANGUAGE_KEYWORDS.put("dart", DART);
        LANGUAGE_KEYWORDS.put("go", GO);
        LANGUAGE_KEYWORDS.put("rust", RUST);
        LANGUAGE_KEYWORDS.put("csharp", CSHARP);
        LANGUAGE_KEYWORDS.put("swift", SWIFT);
        LANGUAGE_KEYWORDS.put("ruby", RUBY);
        LANGUAGE_KEYWORDS.put("php", PHP);
        LANGUAGE_KEYWORDS.put("sql", SQL);
        LANGUAGE_KEYWORDS.put("shell", SHELL);
        LANGUAGE_KEYWORDS.put("gradle", JAVA);
    }

    private SourceSyntaxHighlighter() {}

    private static Set<String> words(String value) {
        return new HashSet<String>(Arrays.asList(value.split("\\s+")));
    }

    public static List<Token> tokenize(CharSequence source, String language) {
        List<Token> tokens = new ArrayList<Token>();
        if (source == null || source.length() == 0) return tokens;

        String lang = language == null ? "" : language.toLowerCase(Locale.ROOT);
        boolean hashComments = isOneOf(lang, "python", "shell", "ruby", "yaml", "toml", "php");
        boolean sqlComments = "sql".equals(lang);
        boolean markupComments = isOneOf(lang, "html", "xml");
        Set<String> keywords = LANGUAGE_KEYWORDS.containsKey(lang)
            ? LANGUAGE_KEYWORDS.get(lang) : GENERAL;

        int length = source.length();
        int i = 0;
        while (i < length) {
            if ((i & 0xFFF) == 0 && Thread.currentThread().isInterrupted()) return tokens;
            char c = source.charAt(i);

            if (markupComments && startsWith(source, i, "<!--")) {
                int end = scanUntil(source, i + 4, "-->");
                tokens.add(new Token(i, end, Kind.COMMENT));
                i = end;
                continue;
            }

            if (isOneOf(lang, "python", "kotlin", "java") && (startsWith(source, i, "\"\"\"") || startsWith(source, i, "'''"))) {
                int end = scanTripleQuoted(source, i, c);
                tokens.add(new Token(i, end, Kind.STRING));
                i = end;
                continue;
            }

            if (c == '"' || c == '\'' || (c == 96 && isOneOf(lang, "javascript", "typescript", "shell"))) {
                int end = scanQuoted(source, i, c);
                tokens.add(new Token(i, end, Kind.STRING));
                i = end;
                continue;
            }

            if (supportsSlashComments(lang) && c == '/' && i + 1 < length && source.charAt(i + 1) == '/') {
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

            if (sqlComments && c == '-' && i + 1 < length && source.charAt(i + 1) == '-') {
                int end = scanLine(source, i + 2);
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
                String keyword = "sql".equals(lang) ? word.toLowerCase(Locale.ROOT) : word;
                if (keywords.contains(keyword)) tokens.add(new Token(i, end, Kind.KEYWORD));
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

    private static boolean supportsSlashComments(String language) {
        return !isOneOf(language, "html", "xml", "yaml", "toml", "sql", "python", "ruby", "shell");
    }

    private static boolean isOneOf(String value, String... options) {
        for (String option : options) if (option.equals(value)) return true;
        return false;
    }

    private static boolean startsWith(CharSequence source, int offset, String value) {
        if (offset < 0 || offset + value.length() > source.length()) return false;
        for (int i = 0; i < value.length(); i++) {
            if (source.charAt(offset + i) != value.charAt(i)) return false;
        }
        return true;
    }

    private static int scanUntil(CharSequence source, int start, String delimiter) {
        int i = start;
        while (i < source.length()) {
            if ((i & 0xFFF) == 0 && Thread.currentThread().isInterrupted()) return i;
            if (startsWith(source, i, delimiter)) return i + delimiter.length();
            i++;
        }
        return source.length();
    }

    private static int scanTripleQuoted(CharSequence source, int start, char quote) {
        String delimiter = new String(new char[]{quote, quote, quote});
        return scanUntil(source, start + 3, delimiter);
    }

    private static int scanQuoted(CharSequence source, int start, char quote) {
        int i = start + 1;
        while (i < source.length()) {
            if ((i & 0xFFF) == 0 && Thread.currentThread().isInterrupted()) return i;
            char c = source.charAt(i++);
            if (c == '\\' && i < source.length()) i++;
            else if (c == quote) break;
            else if (c == '\n' || c == '\r') break;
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
