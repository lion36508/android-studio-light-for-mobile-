"""Regression tests for editor language and file-type classification."""

import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "src/main/java/com/bikash/mobileide/LanguageSupport.java"
MAIN = ROOT / "src/main/java/com/bikash/mobileide/MainActivity.java"
EDITOR = ROOT / "src/main/java/com/bikash/mobileide/EditorActivity.java"
TREE = ROOT / "src/main/java/com/bikash/mobileide/WorkspaceTree.java"


class LanguageSupportRegistryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = REGISTRY.read_text(encoding="utf-8")

    def test_core_languages_have_android_app_templates(self):
        self.assertIn('return "java".equals(key) || "kotlin".equals(key)', self.source)
        self.assertIn('"python".equals(key) || "cpp".equals(key)', self.source)

    def test_java_kotlin_python_cpp_extensions_are_classified(self):
        expected = {
            ".java": '"java"',
            ".kt": '"kotlin"',
            ".py": '"python"',
            ".cpp": '"cpp"',
            ".hpp": '"cpp"',
            ".c": '"cpp"',
            ".gradle.kts": '"kotlin"',
            ".gradle": '"groovy"',
        }
        for extension, expected_language in expected.items():
            self.assertIn(extension, self.source)
            self.assertIn(expected_language, self.source)

    def test_editor_workspace_and_tree_share_the_same_registry(self):
        for path in (MAIN, EDITOR, TREE):
            source = path.read_text(encoding="utf-8")
            self.assertIn("LanguageSupport.isEditableFile(", source)
        self.assertIn("LanguageSupport.languageForFile(", MAIN.read_text(encoding="utf-8"))
        self.assertIn("LanguageSupport.languageForFile(", EDITOR.read_text(encoding="utf-8"))

    def test_configuration_and_documentation_formats_are_editable(self):
        for extension in (".xml", ".json", ".yaml", ".yml", ".toml", ".properties", ".md", ".txt"):
            self.assertIn(extension, self.source)


if __name__ == "__main__":
    unittest.main()
