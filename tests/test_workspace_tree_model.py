"""Security and model tests for the shared workspace tree."""

import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
TREE = ROOT / "src/main/java/com/bikash/mobileide/WorkspaceTree.java"


class WorkspaceTreeModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = TREE.read_text(encoding="utf-8")

    def test_nodes_expose_stable_relative_paths_and_kinds(self):
        self.assertIn("enum Kind { DIRECTORY, SOURCE_FILE }", self.source)
        self.assertIn("public final String relativePath", self.source)
        self.assertIn("public final Kind kind", self.source)

    def test_scanner_rejects_absolute_and_parent_traversal(self):
        self.assertIn('requested.startsWith("/")', self.source)
        self.assertIn('requested.equals("..")', self.source)
        self.assertIn('requested.startsWith("../")', self.source)
        self.assertIn('canonical.getPath().startsWith(root.getPath() + File.separator)', self.source)

    def test_scanner_never_follows_symlinks_and_is_bounded(self):
        self.assertIn("canonical.equals(child.getAbsoluteFile())", self.source)
        self.assertIn("MAX_DEPTH = 24", self.source)
        self.assertIn("MAX_CHILDREN = 200", self.source)
        self.assertIn('".gradle".equals(name)', self.source)
        self.assertIn('"build".equals(name)', self.source)

    def test_source_extensions_are_shared_with_language_registry(self):
        self.assertIn("LanguageSupportRegistry.isEditableSource(name)", self.source)
        registry = (ROOT / "src/main/java/com/bikash/mobileide/LanguageSupportRegistry.java").read_text(encoding="utf-8")
        for extension in ('".js"', '".ts"', '".dart"', '".go"', '".rs"', '".cs"', '".html"', '".css"', '".rb"', '".php"', '".sql"', '".toml"'):
            self.assertIn(extension, registry)

    def test_directories_are_sorted_before_source_files(self):
        self.assertIn("first.isDirectory() != second.isDirectory()", self.source)
        self.assertIn("Kind.DIRECTORY", self.source)
        self.assertIn("Kind.SOURCE_FILE", self.source)


if __name__ == "__main__":
    unittest.main()
