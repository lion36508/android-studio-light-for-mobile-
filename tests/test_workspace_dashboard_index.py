"""Regression checks for workspace indexing, empty state, and folder navigation."""

import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
MAIN = ROOT / "src/main/java/com/bikash/mobileide/MainActivity.java"


class WorkspaceDashboardIndexTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = MAIN.read_text(encoding="utf-8")

    def test_new_install_starts_with_an_empty_catalog(self):
        on_create = self.source.split("protected void onCreate", 1)[1].split(
            "private void initDefaultProjects", 1
        )[0]
        self.assertIn("projectList.clear()", on_create)
        self.assertIn("saveProjectCatalog()", on_create)
        self.assertNotIn("initDefaultProjects()", on_create)

    def test_samples_remain_a_separate_explicit_action(self):
        self.assertIn("showSamplesDialog()", self.source)
        self.assertIn("Recent project list cleared. Workspace files and Samples were kept.", self.source)
        self.assertIn("Clear Recent Projects List", self.source)

    def test_refresh_and_search_rescan_nested_workspace_files(self):
        self.assertIn(
            "collectWorkspaceSourceFiles(workspaceRoot, workspaceRoot, workspaceFiles, 0)",
            self.source,
        )
        self.assertIn(
            'String searchable = (item.name + " " + item.subtitle + " " + item.fileName)',
            self.source,
        )
        self.assertIn('refreshProjectList("")', self.source)

    def test_workspace_scan_is_bounded_and_rejects_redirected_paths(self):
        self.assertIn("depth > 24", self.source)
        self.assertIn("files.size() >= 200", self.source)
        self.assertIn("if (!canonical.equals(child.getAbsoluteFile())) continue;", self.source)
        self.assertIn('".gradle".equals(name)', self.source)
        self.assertIn('"build".equals(name)', self.source)

    def test_open_project_offers_catalog_and_folder_browser(self):
        method = self.source.split("private void showOpenProjectDialog()", 1)[1].split(
            "private void showWorkspaceBrowser", 1
        )[0]
        self.assertIn("Browse workspace folders", method)
        self.assertIn("showWorkspaceBrowser(\"\")", method)
        self.assertIn("projectList.get(which - 1)", method)
        self.assertIn("Create new project", method)

    def test_folder_browser_navigates_directories_and_opens_only_files(self):
        method = self.source.split("private void showWorkspaceBrowser", 1)[1].split(
            "// DIALOG 3: GIT CLONE", 1
        )[0]
        tree = (ROOT / "src/main/java/com/bikash/mobileide/WorkspaceTree.java").read_text(encoding="utf-8")
        self.assertIn("WorkspaceTree.listChildren(this, relativeDirectory)", method)
        self.assertIn("node.isDirectory()", method)
        self.assertIn("showWorkspaceBrowser(selected)", method)
        self.assertIn('showWorkspaceBrowser(slash < 0 ? "" : relativeDirectory.substring(0, slash))', method)
        self.assertIn("Kind.DIRECTORY", tree)
        self.assertIn("Kind.SOURCE_FILE", tree)
        self.assertIn("canonical.equals(child.getAbsoluteFile())", tree)

    def test_empty_workspace_has_real_empty_state_and_safe_actions(self):
        self.assertIn("hasWorkspaceSourceFiles(\"\", 0)", self.source)
        self.assertIn('setTitle("Workspace is empty")', self.source)
        self.assertIn('setPositiveButton("Create project"', self.source)
        self.assertIn('setNeutralButton("Browse folders"', self.source)
        self.assertIn('setNegativeButton("Samples"', self.source)

    def test_dashboard_removal_and_workspace_deletion_are_separate(self):
        self.assertIn("Remove from Dashboard", self.source)
        self.assertIn("Delete workspace files", self.source)
        menu = self.source.split("private void showProjectItemMenu(", 1)[1].split(
            "// DRAWER MENU", 1
        )[0]
        self.assertIn("projectList.remove(item)", menu)
        self.assertIn("EngineCore.deleteWorkspaceTree", menu)
        self.assertIn('setTitle("Delete workspace data?")', menu)
        remove_block = menu.split("} else if (which == 2) {", 1)[1].split(
            "} else if (which == 3) {", 1
        )[0]
        self.assertNotIn("deleteWorkspaceTree", remove_block)
        self.assertIn("saveProjectCatalog()", remove_block)

    def test_dashboard_uses_shared_workspace_tree_model(self):
        self.assertIn("WorkspaceTree.listChildren(this, relativeDirectory)", self.source)
        tree = (ROOT / "src/main/java/com/bikash/mobileide/WorkspaceTree.java").read_text(encoding="utf-8")
        self.assertIn("enum Kind { DIRECTORY, SOURCE_FILE }", tree)
        self.assertIn("MAX_DEPTH = 24", tree)
        self.assertIn("MAX_CHILDREN = 200", tree)
        self.assertIn('nodes.add(new Node(name, relative, Kind.DIRECTORY))', tree)
        self.assertIn('nodes.add(new Node(name, relative, Kind.SOURCE_FILE))', tree)

    def test_workspace_tree_delete_stays_inside_private_workspace(self):
        engine = (ROOT / "src/main/java/com/bikash/mobileide/EngineCore.java").read_text(encoding="utf-8")
        self.assertIn("public static synchronized boolean deleteWorkspaceTree", engine)
        self.assertIn('if (!canonical.getPath().startsWith(root.getPath() + File.separator)) return false;', engine)
        self.assertIn("Do not traverse symbolic links", engine)

    def test_empty_catalog_does_not_break_dashboard_hero_or_editor_action(self):
        self.assertIn("openFirstProjectOrCreate()", self.source)
        self.assertIn("if (projectList.isEmpty())", self.source)


if __name__ == "__main__":
    unittest.main()
