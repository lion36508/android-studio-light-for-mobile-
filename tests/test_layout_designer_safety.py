"""Regression checks for the supported-subset Android XML layout designer."""

import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
DESIGNER = ROOT / "src/main/java/com/bikash/mobileide/LayoutDesignerActivity.java"
EDITOR = ROOT / "src/main/java/com/bikash/mobileide/EditorActivity.java"
MANIFEST = ROOT / "AndroidManifest.xml"


class LayoutDesignerSafetyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.designer = DESIGNER.read_text(encoding="utf-8")
        cls.editor = EDITOR.read_text(encoding="utf-8")
        cls.manifest = MANIFEST.read_text(encoding="utf-8")

    def test_designer_is_reachable_from_xml_editor_tabs(self):
        self.assertIn('designBtn.setText("◫ Design")', self.editor)
        self.assertIn("LayoutDesignerActivity.class", self.editor)
        self.assertIn('android:name=".LayoutDesignerActivity"', self.manifest)

    def test_palette_supports_drag_drop_and_basic_controls(self):
        self.assertIn("startDragAndDrop", self.designer)
        self.assertIn("DragEvent.ACTION_DROP", self.designer)
        for widget in ('"TextView"', '"Button"', '"EditText"', '"CheckBox"', '"ImageView"'):
            self.assertIn(widget, self.designer)

    def test_complex_or_unreadable_xml_is_never_overwritten(self):
        self.assertIn("private boolean canSaveLayout = true", self.designer)
        self.assertIn("if (!result.success)", self.designer)
        self.assertIn("hasOnlyAllowedAttributes", self.designer)
        self.assertIn("depth != 2", self.designer)
        save_body = self.designer.split("private void saveLayout()", 1)[1].split(
            "private static String escapeXml", 1
        )[0]
        self.assertIn("if (!canSaveLayout)", save_body)
        self.assertLess(save_body.index("if (!canSaveLayout)"), save_body.index("EngineCore.saveFile"))

    def test_saved_xml_escapes_user_content(self):
        self.assertIn('append(escapeXml(text))', self.designer)
        self.assertIn('replace("&", "&amp;")', self.designer)


if __name__ == "__main__":
    unittest.main()
