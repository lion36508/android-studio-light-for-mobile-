package com.bikash.mobileide;

import android.content.Context;

import java.io.File;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;

/** Safe, bounded, lazy workspace tree model shared by the dashboard and editor. */
public final class WorkspaceTree {
    public enum Kind { DIRECTORY, SOURCE_FILE }

    public static final class Node {
        public final String name;
        public final String relativePath;
        public final Kind kind;

        private Node(String name, String relativePath, Kind kind) {
            this.name = name;
            this.relativePath = relativePath;
            this.kind = kind;
        }

        public boolean isDirectory() {
            return kind == Kind.DIRECTORY;
        }
    }

    private static final int MAX_DEPTH = 24;
    private static final int MAX_CHILDREN = 200;

    private WorkspaceTree() {}

    /**
     * Lists one directory at a time. It never follows symbolic links and
     * returns paths relative to the app-private workspace root.
     */
    public static List<Node> listChildren(Context context, String relativeDirectory)
        throws IOException {
        if (context == null) throw new IllegalArgumentException("Context must not be null.");
        File root = EngineCore.getWorkspaceDir(context).getCanonicalFile();
        String requested = relativeDirectory == null ? "" : relativeDirectory.replace('\\', '/').trim();
        if (requested.startsWith("/") || requested.equals("..")
                || requested.startsWith("../") || requested.contains("/../")) {
            throw new IOException("Unsafe workspace directory path.");
        }

        int depth = requested.isEmpty() ? 0 : requested.split("/").length;
        if (depth > MAX_DEPTH) throw new IOException("Workspace depth limit reached.");

        File directory = requested.isEmpty()
            ? root
            : new File(root, requested).getCanonicalFile();
        if (!directory.isDirectory()
                || (!directory.equals(root)
                    && !directory.getPath().startsWith(root.getPath() + File.separator))) {
            throw new IOException("Workspace directory is unavailable or outside the workspace.");
        }

        File[] children = directory.listFiles();
        if (children == null) throw new IOException("Workspace directory cannot be read.");

        List<Node> nodes = new ArrayList<Node>();
        for (File child : children) {
            if (nodes.size() >= MAX_CHILDREN) break;
            String name = child.getName();
            if (name.startsWith(".") || "build".equals(name)
                    || ".gradle".equals(name) || "out".equals(name)) continue;
            try {
                File canonical = child.getCanonicalFile();
                if (!canonical.equals(child.getAbsoluteFile())
                        || !canonical.getPath().startsWith(root.getPath() + File.separator)) {
                    continue;
                }
                String relative = canonical.getPath().substring(root.getPath().length() + 1)
                    .replace(File.separatorChar, '/');
                if (canonical.isDirectory()) {
                    nodes.add(new Node(name, relative, Kind.DIRECTORY));
                } else if (canonical.isFile() && isSourceFile(name)) {
                    nodes.add(new Node(name, relative, Kind.SOURCE_FILE));
                }
            } catch (IOException ignored) {
                // Unreadable or redirected entries are not exposed to the UI.
            }
        }

        Collections.sort(nodes, new Comparator<Node>() {
            @Override public int compare(Node first, Node second) {
                if (first.isDirectory() != second.isDirectory()) {
                    return first.isDirectory() ? -1 : 1;
                }
                return first.name.toLowerCase(Locale.US)
                    .compareTo(second.name.toLowerCase(Locale.US));
            }
        });
        return nodes;
    }

    private static boolean isSourceFile(String name) {
        String lower = name.toLowerCase(Locale.US);
        return lower.endsWith(".java") || lower.endsWith(".kt")
            || lower.endsWith(".py") || lower.endsWith(".cpp")
            || lower.endsWith(".c") || lower.endsWith(".h")
            || lower.endsWith(".xml") || lower.endsWith(".json")
            || lower.endsWith(".sh") || lower.endsWith(".gradle")
            || lower.endsWith(".txt") || lower.endsWith(".md")
            || lower.endsWith(".pro");
    }
}
