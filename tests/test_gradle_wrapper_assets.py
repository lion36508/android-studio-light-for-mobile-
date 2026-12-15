"""Checks that new project scaffolds ship a real, version-pinned Gradle wrapper."""

import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets/templates/gradle-wrapper"
SCAFFOLD = ROOT / "src/main/java/com/bikash/mobileide/ProjectScaffold.java"
ENGINE = ROOT / "src/main/java/com/bikash/mobileide/EngineCore.java"


class GradleWrapperAssetTests(unittest.TestCase):
    def test_official_wrapper_assets_are_packaged(self):
        jar = ASSETS / "gradle-wrapper.jar"
        self.assertTrue(jar.is_file())
        self.assertTrue(jar.read_bytes().startswith(b"PK\x03\x04"))
        self.assertIn("Gradle start up script", (ASSETS / "gradlew").read_text(encoding="utf-8"))
        self.assertIn("Gradle startup script for Windows", (ASSETS / "gradlew.bat").read_text(encoding="utf-8"))

    def test_wrapper_distribution_is_pinned(self):
        props = (ASSETS / "gradle-wrapper.properties").read_text(encoding="utf-8")
        self.assertIn("gradle-8.11.1-bin.zip", props)
        self.assertIn("validateDistributionUrl=true", props)
        self.assertIn("networkTimeout=30000", props)

    def test_every_generated_project_copies_wrapper_atomically(self):
        scaffold = SCAFFOLD.read_text(encoding="utf-8")
        engine = ENGINE.read_text(encoding="utf-8")
        self.assertIn("EngineCore.copyBundledAsset(context, wrapper[0], wrapper[1])", scaffold)
        self.assertIn("setExecutable(true, true)", scaffold)
        self.assertIn("AtomicFile atomicFile = null", engine)
        self.assertIn("context.getAssets().open(assetPath)", engine)
        self.assertIn("atomicFile.finishWrite(output)", engine)
        self.assertIn("atomicFile.failWrite(output)", engine)


if __name__ == "__main__":
    unittest.main()
