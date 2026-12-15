"""Checks for bounded local crash diagnostics (not system Logcat)."""

import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
STORE = ROOT / "src/main/java/com/bikash/mobileide/AppLogStore.java"
SCREEN = ROOT / "src/main/java/com/bikash/mobileide/AppDiagnosticsActivity.java"
MAIN = ROOT / "src/main/java/com/bikash/mobileide/MainActivity.java"
MANIFEST = ROOT / "AndroidManifest.xml"


class AppDiagnosticsTests(unittest.TestCase):
    def test_local_log_is_bounded_and_rotated(self):
        source = STORE.read_text(encoding="utf-8")
        self.assertIn("MAX_FILE_BYTES = 256L * 1024L", source)
        self.assertIn("MAX_READ_BYTES = 128L * 1024L", source)
        self.assertIn("oxdroid-app.log.1", source)
        self.assertIn("Thread.setDefaultUncaughtExceptionHandler", source)
        self.assertIn("previous.uncaughtException(thread, error)", source)

    def test_screen_explains_it_is_not_system_wide_logcat(self):
        source = SCREEN.read_text(encoding="utf-8")
        self.assertIn("App Diagnostics", source)
        self.assertIn("Android system-wide Logcat access is not provided", source)
        self.assertIn("AppLogStore.readTail(this)", source)
        self.assertIn("AppLogStore.clear(this)", source)

    def test_main_activity_installs_handler_and_exposes_screen(self):
        main = MAIN.read_text(encoding="utf-8")
        manifest = MANIFEST.read_text(encoding="utf-8")
        self.assertIn("AppLogStore.installCrashHandler(getApplicationContext())", main)
        self.assertIn("AppDiagnosticsActivity.class", main)
        self.assertIn('android:name=".AppDiagnosticsActivity"', manifest)


if __name__ == "__main__":
    unittest.main()
