package com.bikash.mobileide;

import java.util.List;

public final class SourceSyntaxHighlighterHarness {
    private static void check(boolean ok, String message) {
        if (!ok) throw new AssertionError(message);
    }

    private static boolean containsToken(List<SourceSyntaxHighlighter.Token> tokens,
            CharSequence source, String value, SourceSyntaxHighlighter.Kind kind) {
        for (SourceSyntaxHighlighter.Token token : tokens) {
            if (token.kind == kind && source.subSequence(token.start, token.end).toString().equals(value)) {
                return true;
            }
        }
        return false;
    }

    public static void main(String[] args) {
        String java = "String url = \"https://host/#frag\"; // real comment\n"
            + "String tag = \"#not-comment\";\nint count = 1; /* block comment */";
        List<SourceSyntaxHighlighter.Token> tokens =
            SourceSyntaxHighlighter.tokenize(java, "java");
        check(containsToken(tokens, java, "\"https://host/#frag\"", SourceSyntaxHighlighter.Kind.STRING),
            "URL comment markers inside a string must stay in the string token.");
        check(containsToken(tokens, java, "// real comment", SourceSyntaxHighlighter.Kind.COMMENT),
            "Real line comments must be recognized.");
        check(containsToken(tokens, java, "\"#not-comment\"", SourceSyntaxHighlighter.Kind.STRING),
            "Hash markers inside strings must stay in the string token.");
        check(containsToken(tokens, java, "/* block comment */", SourceSyntaxHighlighter.Kind.COMMENT),
            "Block comments must be recognized.");

        String cpp = "#include <iostream>\nconst char* url = \"https://host/path\";";
        List<SourceSyntaxHighlighter.Token> cppTokens =
            SourceSyntaxHighlighter.tokenize(cpp, "cpp");
        check(!containsToken(cppTokens, cpp, "#include <iostream>", SourceSyntaxHighlighter.Kind.COMMENT),
            "C/C++ preprocessor directives must not be treated as hash comments.");

        String python = "text = \"# not a comment\" # real comment";
        List<SourceSyntaxHighlighter.Token> pythonTokens =
            SourceSyntaxHighlighter.tokenize(python, "python");
        check(containsToken(pythonTokens, python, "# real comment", SourceSyntaxHighlighter.Kind.COMMENT),
            "Python hash comments must be recognized outside strings.");


        String javascript = "const url = `https://example.test/a//b`; // trailing comment\nfunction main() { return true; }";
        List<SourceSyntaxHighlighter.Token> jsTokens =
            SourceSyntaxHighlighter.tokenize(javascript, "javascript");
        check(containsToken(jsTokens, javascript, "const", SourceSyntaxHighlighter.Kind.KEYWORD),
            "JavaScript keyword profile must recognize const.");
        check(containsToken(jsTokens, javascript, "`https://example.test/a//b`", SourceSyntaxHighlighter.Kind.STRING),
            "JavaScript template literals must protect comment markers.");
        check(containsToken(jsTokens, javascript, "// trailing comment", SourceSyntaxHighlighter.Kind.COMMENT),
            "JavaScript line comments must be recognized.");

        String typescript = "interface User { readonly id: number; }";
        List<SourceSyntaxHighlighter.Token> tsTokens =
            SourceSyntaxHighlighter.tokenize(typescript, "typescript");
        check(containsToken(tsTokens, typescript, "interface", SourceSyntaxHighlighter.Kind.KEYWORD),
            "TypeScript-only keywords must be recognized.");

        String sql = "SELECT '/* not comment */' FROM users -- real SQL comment\nWHERE id = 1;";
        List<SourceSyntaxHighlighter.Token> sqlTokens =
            SourceSyntaxHighlighter.tokenize(sql, "sql");
        check(containsToken(sqlTokens, sql, "SELECT", SourceSyntaxHighlighter.Kind.KEYWORD),
            "SQL keywords must be recognized case-insensitively.");
        check(containsToken(sqlTokens, sql, "'/* not comment */'", SourceSyntaxHighlighter.Kind.STRING),
            "SQL comment markers inside quoted strings must remain strings.");
        check(containsToken(sqlTokens, sql, "-- real SQL comment", SourceSyntaxHighlighter.Kind.COMMENT),
            "SQL -- comments must be recognized.");

        String html = "<!-- markup comment -->\n<h1>Title</h1>";
        List<SourceSyntaxHighlighter.Token> htmlTokens =
            SourceSyntaxHighlighter.tokenize(html, "html");
        check(containsToken(htmlTokens, html, "<!-- markup comment -->", SourceSyntaxHighlighter.Kind.COMMENT),
            "HTML/XML comments must be recognized.");

        String ruby = "message = \"# inside string\" # trailing Ruby comment";
        List<SourceSyntaxHighlighter.Token> rubyTokens =
            SourceSyntaxHighlighter.tokenize(ruby, "ruby");
        check(containsToken(rubyTokens, ruby, "\"# inside string\"", SourceSyntaxHighlighter.Kind.STRING),
            "Ruby comment markers inside strings must remain strings.");
        check(containsToken(rubyTokens, ruby, "# trailing Ruby comment", SourceSyntaxHighlighter.Kind.COMMENT),
            "Ruby hash comments must be recognized.");

        String pythonTriple = "doc = \"\"\"line one\n# still string\n// still string\"\"\"\n# actual comment";
        List<SourceSyntaxHighlighter.Token> tripleTokens =
            SourceSyntaxHighlighter.tokenize(pythonTriple, "python");
        String tripleQuote = new String(new char[]{'"', '"', '"'});
        String tripleValue = tripleQuote + "line one\n# still string\n// still string" + tripleQuote;
        check(containsToken(tripleTokens, pythonTriple, tripleValue, SourceSyntaxHighlighter.Kind.STRING),
            "Python triple-quoted strings must not be split by comment markers.");
        check(containsToken(tripleTokens, pythonTriple, "# actual comment", SourceSyntaxHighlighter.Kind.COMMENT),
            "Python comments after a triple-quoted string must still be recognized.");

        String kotlinRaw = "val message = \"\"\"https://host//path\"\"\"";
        List<SourceSyntaxHighlighter.Token> kotlinTokens =
            SourceSyntaxHighlighter.tokenize(kotlinRaw, "kotlin");
        check(containsToken(kotlinTokens, kotlinRaw, "\"\"\"https://host//path\"\"\"", SourceSyntaxHighlighter.Kind.STRING),
            "Kotlin raw strings must protect comment markers.");

        String go = "package main\nfunc main() {} // Go comment";
        List<SourceSyntaxHighlighter.Token> goTokens =
            SourceSyntaxHighlighter.tokenize(go, "go");
        check(containsToken(goTokens, go, "func", SourceSyntaxHighlighter.Kind.KEYWORD),
            "Go keyword profile must recognize func.");
        check(containsToken(goTokens, go, "// Go comment", SourceSyntaxHighlighter.Kind.COMMENT),
            "Go line comments must be recognized.");


        String dart = "void main() { print('hello'); } // Dart comment";
        List<SourceSyntaxHighlighter.Token> dartTokens =
            SourceSyntaxHighlighter.tokenize(dart, "dart");
        check(containsToken(dartTokens, dart, "void", SourceSyntaxHighlighter.Kind.KEYWORD),
            "Dart keyword profile must recognize void.");

        String rust = "fn main() { let ready = true; } // Rust comment";
        List<SourceSyntaxHighlighter.Token> rustTokens =
            SourceSyntaxHighlighter.tokenize(rust, "rust");
        check(containsToken(rustTokens, rust, "fn", SourceSyntaxHighlighter.Kind.KEYWORD),
            "Rust keyword profile must recognize fn.");

        String csharp = "namespace Demo { public class Program {} } // C# comment";
        List<SourceSyntaxHighlighter.Token> csharpTokens =
            SourceSyntaxHighlighter.tokenize(csharp, "csharp");
        check(containsToken(csharpTokens, csharp, "namespace", SourceSyntaxHighlighter.Kind.KEYWORD),
            "C# keyword profile must recognize namespace.");

        String swift = "func greet() { return } // Swift comment";
        List<SourceSyntaxHighlighter.Token> swiftTokens =
            SourceSyntaxHighlighter.tokenize(swift, "swift");
        check(containsToken(swiftTokens, swift, "func", SourceSyntaxHighlighter.Kind.KEYWORD),
            "Swift keyword profile must recognize func.");

        String php = "<?php echo \"not # comment\"; # PHP comment";
        List<SourceSyntaxHighlighter.Token> phpTokens =
            SourceSyntaxHighlighter.tokenize(php, "php");
        check(containsToken(phpTokens, php, "echo", SourceSyntaxHighlighter.Kind.KEYWORD),
            "PHP keyword profile must recognize echo.");
        check(containsToken(phpTokens, php, "# PHP comment", SourceSyntaxHighlighter.Kind.COMMENT),
            "PHP hash comments must be recognized outside strings.");

        String css = "body { color: red; } /* CSS comment */";
        List<SourceSyntaxHighlighter.Token> cssTokens =
            SourceSyntaxHighlighter.tokenize(css, "css");
        check(containsToken(cssTokens, css, "/* CSS comment */", SourceSyntaxHighlighter.Kind.COMMENT),
            "CSS block comments must be recognized.");

        String yaml = "name: value # YAML comment";
        List<SourceSyntaxHighlighter.Token> yamlTokens =
            SourceSyntaxHighlighter.tokenize(yaml, "yaml");
        check(containsToken(yamlTokens, yaml, "# YAML comment", SourceSyntaxHighlighter.Kind.COMMENT),
            "YAML hash comments must be recognized.");

        String toml = "name = \"value\" # TOML comment";
        List<SourceSyntaxHighlighter.Token> tomlTokens =
            SourceSyntaxHighlighter.tokenize(toml, "toml");
        check(containsToken(tomlTokens, toml, "# TOML comment", SourceSyntaxHighlighter.Kind.COMMENT),
            "TOML hash comments must be recognized.");

        System.out.println("SourceSyntaxHighlighter runtime harness: all checks passed.");
    }
}
