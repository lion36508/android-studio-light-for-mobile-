"""Regression checks for generated Android project templates."""

import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCAFFOLD = ROOT / "src/main/java/com/bikash/mobileide/ProjectScaffold.java"


class ProjectScaffoldTemplateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = SCAFFOLD.read_text(encoding="utf-8")

    def test_generated_projects_use_api_36(self):
        self.assertIn("compileSdk 36", self.source)
        self.assertIn("targetSdk 36", self.source)
        self.assertNotIn("compileSdk 34", self.source)
        self.assertNotIn("targetSdk 34", self.source)

    def test_generated_gradle_plugin_supports_api_36(self):
        self.assertIn("com.android.application' version '8.9.2'", self.source)

    def test_generated_manifest_uses_gradle_namespace_not_package_attribute(self):
        self.assertIn('xmlns:android=\\"http://schemas.android.com/apk/res/android', self.source)
        self.assertNotIn('package=\\"', self.source)
        self.assertIn('namespace ', self.source)

    def test_generated_projects_include_real_gradle_wrapper(self):
        self.assertIn('templates/gradle-wrapper/gradle-wrapper.jar', self.source)
        self.assertIn('templates/gradle-wrapper/gradlew', self.source)
        self.assertIn('templates/gradle-wrapper/gradlew.bat', self.source)
        self.assertIn('EngineCore.copyBundledAsset(context, wrapper[0], wrapper[1])', self.source)
        self.assertIn('setExecutable(true, true)', self.source)
        properties = (ROOT / "assets/templates/gradle-wrapper/gradle-wrapper.properties").read_text(encoding="utf-8")
        self.assertIn("gradle-8.11.1-bin.zip", properties)
        self.assertTrue((ROOT / "assets/templates/gradle-wrapper/gradle-wrapper.jar").read_bytes().startswith(b"PK\x03\x04"))

    def test_native_cpp_template_generates_ndk_and_cmake_project(self):
        self.assertIn("createCpp(Context context, String rawName)", self.source)
        self.assertIn("externalNativeBuild", self.source)
        self.assertIn("abiFilters 'arm64-v8a'", self.source)
        self.assertIn("CMakeLists.txt", self.source)
        self.assertIn("native-lib.cpp", self.source)
        self.assertIn("JNIEXPORT jstring", self.source)

    def test_kotlin_template_generates_compose_and_escapes_name(self):
        self.assertIn("createKotlinCompose(Context context, String rawName)", self.source)
        self.assertIn("org.jetbrains.kotlin.plugin.compose", self.source)
        self.assertIn("androidx.compose.material3", self.source)
        self.assertIn("ProjectName.javaStringContent(rawName)", self.source)

    def test_python_android_template_embeds_a_real_python_runtime(self):
        self.assertIn("createPythonAndroid(Context context, String rawName)", self.source)
        self.assertIn("com.chaquo.python", self.source)
        self.assertIn("17.2.0", self.source)
        self.assertIn("version = '3.13'", self.source)
        self.assertIn("abiFilters 'arm64-v8a', 'x86_64'", self.source)
        self.assertIn("com.chaquo.python.android.PyApplication", self.source)
        self.assertIn('Python.getInstance().getModule(\\"main\\")', self.source)
        self.assertIn('callAttr(\\"get_message\\")', self.source)
        self.assertIn("app/src/main/python/main.py", self.source)
        self.assertIn("install '-r', 'requirements.txt'", self.source)

    def test_kotlin_plugin_version_is_compatible_with_generated_gradle_wrapper(self):
        self.assertIn("org.jetbrains.kotlin.android' version '2.4.10'", self.source)
        self.assertIn("org.jetbrains.kotlin.plugin.compose' version '2.4.10'", self.source)
        self.assertNotIn("version '2.0.21'", self.source)
        properties = (ROOT / "assets/templates/gradle-wrapper/gradle-wrapper.properties").read_text(encoding="utf-8")
        self.assertIn("gradle-8.11.1-bin.zip", properties)

    def test_scaffold_remains_atomic_on_partial_write_failure(self):
        self.assertIn("if (!EngineCore.saveFile(context, generatedFile[0], generatedFile[1]))", self.source)
        self.assertIn("EngineCore.deleteWorkspaceTree(context, root)", self.source)


if __name__ == "__main__":
    unittest.main()
