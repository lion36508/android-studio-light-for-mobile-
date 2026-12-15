"""Build-script memory checks to avoid avoidable ECJ/D8 OOM failures."""

import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
BUILD = ROOT / "build.sh"


class BuildMemoryPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = BUILD.read_text(encoding="utf-8")

    def test_build_fails_early_when_available_memory_is_too_low(self):
        self.assertIn("configure_java_memory()", self.source)
        self.assertIn("/^MemAvailable:/", self.source)
        self.assertIn("available_mb < 640", self.source)
        self.assertIn("avoid an out-of-memory build", self.source)

    def test_java_heap_is_capped_by_available_memory(self):
        self.assertIn("heap_mb=$((available_mb * 60 / 100))", self.source)
        self.assertIn("heap_mb > 2048", self.source)
        self.assertIn("-Xmx${heap_mb}m", self.source)
        self.assertIn("-XX:+UseSerialGC", self.source)
        self.assertIn("-XX:ActiveProcessorCount=2", self.source)
        self.assertIn("existing Xmx is respected", self.source)


if __name__ == "__main__":
    unittest.main()
