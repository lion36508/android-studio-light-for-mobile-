"""Regression checks for dashboard empty states, UI motion and rootfs recovery."""
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
MAIN = ROOT / "src/main/java/com/bikash/mobileide/MainActivity.java"
EDITOR = ROOT / "src/main/java/com/bikash/mobileide/EditorActivity.java"
ROOTFS = ROOT / "src/main/java/com/bikash/mobileide/OxLinuxEngine.java"
RUNNER = ROOT / "src/main/java/com/bikash/mobileide/CommandRunner.java"


class DashboardEmptyStateAndMotionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.main = MAIN.read_text(encoding="utf-8")
        cls.editor = EDITOR.read_text(encoding="utf-8")
        cls.rootfs = ROOTFS.read_text(encoding="utf-8")
        cls.runner = RUNNER.read_text(encoding="utf-8")

    def test_empty_catalog_does_not_crash_while_building_dashboard(self):
        self.assertIn("bannerWrapper.setContentDescription(projectList.isEmpty()", self.main)
        self.assertIn('"Create your first project in OxDroid Studio"', self.main)
        self.assertIn("private void openFirstProjectOrCreate()", self.main)
        self.assertIn("if (projectList.isEmpty())", self.main)
        self.assertGreaterEqual(self.main.count("openFirstProjectOrCreate();"), 2)

    def test_dashboard_cards_and_touch_feedback_use_short_animations(self):
        self.assertIn("animateContentIn(bannerWrapper, 20L)", self.main)
        self.assertIn("animateContentIn(actionsGrid, 75L)", self.main)
        self.assertIn("animateContentIn(card, Math.min(shown, 4) * 35L)", self.main)
        self.assertIn("scaleX(0.985f).scaleY(0.985f)", self.main)
        self.assertIn("new DecelerateInterpolator()", self.main)

    def test_editor_console_open_and_close_are_animated(self):
        self.assertIn("showConsoleWithAnimation();", self.editor)
        self.assertIn("hideConsoleWithAnimation();", self.editor)
        self.assertIn("consoleContainer.setTranslationY(dp(14));", self.editor)
        self.assertIn(".withEndAction(new Runnable()", self.editor)

    def test_rootfs_extracts_to_staging_with_bounded_archive_limits(self):
        self.assertIn('"oxlinux.staging"', self.rootfs)
        self.assertIn("MAX_ENTRIES", self.rootfs)
        self.assertIn("MAX_ENTRY_BYTES", self.rootfs)
        self.assertIn("MAX_TOTAL_EXTRACTED_BYTES", self.rootfs)
        self.assertIn("validateEntryName(entryName)", self.rootfs)
        self.assertIn("isValidInstall(stagingDir)", self.rootfs)
        self.assertIn("writeReadyMarker(stagingDir)", self.rootfs)
        self.assertNotIn("catch (Exception ignored) {}", self.rootfs)

    def test_invalid_rootfs_blocks_execution_with_visible_diagnostic(self):
        self.assertIn("if (!isReady())", self.rootfs)
        self.assertIn("return CommandRunner.failure(detail);", self.rootfs)
        self.assertIn("public static Result failure(String diagnostic)", self.runner)

    def test_shell_and_compiler_choices_are_labelled_as_source_only(self):
        self.assertIn("Open Shell Script Editor (execution disabled)", self.main)
        self.assertNotIn("Open Interactive Linux Shell Terminal", self.main)
        self.assertIn("Android NDK C++ (CMake)", self.main)
        self.assertIn("C++ • Android NDK / CMake", self.main)
        self.assertIn("Kotlin + Jetpack Compose", self.main)
        self.assertIn("Kotlin • Jetpack Compose", self.main)
        self.assertIn("Android App (Python + Chaquopy)", self.main)
        self.assertIn("Python 3 Source File (script only)", self.main)
        self.assertIn("ProjectScaffold.createPythonAndroid", self.main)

if __name__ == "__main__":
    unittest.main()
