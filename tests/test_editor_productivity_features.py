"""Regression checks for mobile editor productivity and bounded highlighting."""

import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
EDITOR = ROOT / "src/main/java/com/bikash/mobileide/EditorActivity.java"
HIGHLIGHTER = ROOT / "src/main/java/com/bikash/mobileide/SourceSyntaxHighlighter.java"


class EditorProductivityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.editor = EDITOR.read_text(encoding="utf-8")
        cls.highlighter = HIGHLIGHTER.read_text(encoding="utf-8")

    def test_find_replace_has_case_toggle_direction_and_replace_all(self):
        self.assertIn("private void showFindReplaceDialog()", self.editor)
        self.assertIn("findInEditor(findInput.getText().toString(), true", self.editor)
        self.assertIn("findInEditor(findInput.getText().toString(), false", self.editor)
        self.assertIn('matchCase.setText("Match case")', self.editor)
        self.assertIn('replaceAll.setText("Replace all")', self.editor)
        self.assertIn("regionMatches(", self.editor)
        self.assertIn("setSelection(found, found + query.length())", self.editor)

    def test_language_aware_completion_chips_are_bounded(self):
        self.assertIn("private void updateCompletionSuggestions(CharSequence text)", self.editor)
        self.assertIn("completionWordsForLanguage(currentLanguage)", self.editor)
        for language in ('"java"', '"kotlin"', '"python"', '"cpp"', '"xml"'):
            self.assertIn(language, self.editor)
        self.assertIn("if (++count >= 5) break", self.editor)
        self.assertIn("prefix.length() < 2", self.editor)

    def test_single_line_highlighting_uses_range_tokenizer_with_safe_fallback(self):
        self.assertIn("SourceSyntaxHighlighter.tokenizeRange(snapshot, language, tokenStart, tokenEnd)", self.editor)
        self.assertIn('snapshot.indexOf("/*") < 0', self.editor)
        self.assertIn("SourceSyntaxHighlighter.tokenize(snapshot, language)", self.editor)
        self.assertIn("applySyntaxHighlighting(currentText, tokens,", self.editor)
        self.assertIn("public static List<Token> tokenizeRange(", self.highlighter)
        self.assertIn("token.start + safeStart", self.highlighter)
        self.assertIn("token.end + safeStart", self.highlighter)

    def test_run_captures_file_language_and_source_before_worker_starts(self):
        body = self.editor.split("private void runCurrentCode()", 1)[1].split(
            "private void cancelCurrentRun()", 1
        )[0]
        for value in ("final String code = codeEditor.getText().toString();",
                      "final String language = currentLanguage;",
                      "final String fileName = currentFileName;"):
            self.assertIn(value, body)
        self.assertIn("if (runInProgress)", body)
        self.assertIn("activeRunThread.start()", body)

    def test_cancel_control_interrupts_worker_and_invalidates_old_callbacks(self):
        self.assertIn("private void cancelCurrentRun()", self.editor)
        self.assertIn("worker.interrupt()", self.editor)
        self.assertIn("runGeneration.incrementAndGet()", self.editor)
        self.assertIn("cancelRunButton.setVisibility(View.VISIBLE)", self.editor)
        self.assertIn("cancelRunButton.setVisibility(View.GONE)", self.editor)
        self.assertIn("runGeneration.incrementAndGet();", self.editor.split("protected void onDestroy()", 1)[1])

    def test_workspace_picker_uses_folder_navigation_and_canonical_paths(self):
        self.assertIn("private void showWorkspaceDirectoryPicker(", self.editor)
        self.assertIn("canonical.getPath().startsWith(canonicalRoot + File.separator)", self.editor)
        self.assertIn("canonical.isDirectory()", self.editor)
        self.assertIn("canonical.isFile() && isEditorFile(name)", self.editor)
        self.assertIn("showWorkspaceDirectoryPicker(selectedPath)", self.editor)


if __name__ == "__main__":
    unittest.main()
