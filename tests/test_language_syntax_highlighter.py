"""Regression checks for language-specific keyword lexing."""

import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
HIGHLIGHTER = ROOT / "src/main/java/com/bikash/mobileide/SourceSyntaxHighlighter.java"


class LanguageSyntaxHighlighterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = HIGHLIGHTER.read_text(encoding="utf-8")

    def test_python_keywords_are_separate_and_include_control_flow(self):
        self.assertIn("PYTHON_KEYWORDS", self.source)
        for keyword in ('"elif"', '"except"', '"finally"', '"yield"', '"lambda"', '"True"', '"False"', '"None"'):
            self.assertIn(keyword, self.source)
        self.assertIn('if ("python".equalsIgnoreCase(language)) return PYTHON_KEYWORDS.contains(word)', self.source)

    def test_cpp_and_kotlin_have_language_specific_keyword_sets(self):
        self.assertIn("CPP_KEYWORDS", self.source)
        self.assertIn("KOTLIN_KEYWORDS", self.source)
        for keyword in ('"nullptr"', '"constexpr"', '"template"', '"suspend"', '"sealed"', '"companion"'):
            self.assertIn(keyword, self.source)

    def test_hash_comments_cover_python_shell_yaml_and_toml(self):
        self.assertIn('"python".equalsIgnoreCase(language)', self.source)
        self.assertIn('"shell".equalsIgnoreCase(language)', self.source)
        self.assertIn('"yaml".equalsIgnoreCase(language)', self.source)
        self.assertIn('"toml".equalsIgnoreCase(language)', self.source)


if __name__ == "__main__":
    unittest.main()
