"""Contract tests for truthful multi-language editor and project capabilities."""

import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "src/main/java/com/bikash/mobileide/LanguageSupportRegistry.java"
EDITOR = ROOT / "src/main/java/com/bikash/mobileide/EditorActivity.java"
MAIN = ROOT / "src/main/java/com/bikash/mobileide/MainActivity.java"
SCAFFOLD = ROOT / "src/main/java/com/bikash/mobileide/ProjectScaffold.java"
ENGINE = ROOT / "src/main/java/com/bikash/mobileide/EngineCore.java"


class MultiLanguageSupportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = REGISTRY.read_text(encoding="utf-8")
        cls.editor = EDITOR.read_text(encoding="utf-8")
        cls.main = MAIN.read_text(encoding="utf-8")
        cls.scaffold = SCAFFOLD.read_text(encoding="utf-8")
        cls.engine = ENGINE.read_text(encoding="utf-8")

    def test_registry_covers_common_languages_and_precise_extensions(self):
        for language in (
            '"java"', '"kotlin"', '"cpp"', '"python"', '"javascript"',
            '"typescript"', '"dart"', '"go"', '"rust"', '"csharp"',
            '"swift"', '"ruby"', '"php"', '"shell"', '"html"', '"css"',
            '"xml"', '"json"', '"yaml"', '"sql"', '"gradle"', '"markdown"', '"toml"'
        ):
            self.assertIn(language, self.registry)
        self.assertIn('".tsx"', self.registry)
        self.assertIn('".kts"', self.registry)
        self.assertIn('".cxx"', self.registry)

    def test_editor_and_workspace_share_one_language_registry(self):
        self.assertIn("LanguageSupportRegistry.languageIdForFile(fileName)", self.editor)
        self.assertIn("LanguageSupportRegistry.isEditableSource(name)", self.main)
        self.assertIn("LanguageSupportRegistry.languageIdForFile(fileName)", self.main)
        self.assertNotIn('return "java";', self.editor)

    def test_compiler_and_runtime_capabilities_are_not_falsely_claimed(self):
        self.assertIn("EDITOR_ONLY", self.registry)
        self.assertIn("ANDROID_PROJECT_TEMPLATE", self.registry)
        self.assertIn("RUNTIME_AVAILABLE", self.registry)
        self.assertIn("not integrated", self.registry)
        self.assertIn("UNAVAILABLE", self.engine)
        self.assertIn("was NOT executed", self.engine)

    def test_python_scaffold_is_a_real_source_workspace_not_a_fake_runtime(self):
        self.assertIn("createPythonScript(Context context, String rawName)", self.scaffold)
        self.assertIn('root + "main.py"', self.scaffold)
        self.assertIn('root + "README.md"', self.scaffold)
        self.assertIn("CPython runtime", self.scaffold)
        self.assertIn("ProjectScaffold.createPythonScript(MainActivity.this, rawName)", self.main)
        self.assertIn("ProjectScaffold.createSourceWorkspace(", self.main)
        for language in ('"javascript"', '"typescript"', '"dart"', '"go"', '"rust"', '"csharp"', '"html"', '"css"', '"ruby"', '"php"', '"sql"', '"shell"'):
            self.assertIn(language, self.main)
        self.assertIn("Source Editing Only", self.main)

    def test_new_install_does_not_seed_nonexistent_demo_projects(self):
        method = self.main.split("private void initDefaultProjects()", 1)[1].split(
            "private boolean loadProjectCatalog()", 1
        )[0]
        self.assertIn("projectList.clear()", method)
        self.assertNotIn("Native Python 3 Engine", method)
        self.assertNotIn("ARM64 Engine", method)


if __name__ == "__main__":
    unittest.main()
