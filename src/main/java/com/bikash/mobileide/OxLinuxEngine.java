package com.bikash.mobileide;

import android.content.Context;
import java.io.BufferedReader;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.util.Map;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;

public class OxLinuxEngine {
    private static final String ROOTFS_ASSET = "linux_env/oxlinux_rootfs.bin";
    private static final String READY_CONTENT = "oxlinux-rootfs-v1\n";
    private static final int MAX_ENTRIES = 20000;
    private static final long MAX_ENTRY_BYTES = 64L * 1024L * 1024L;
    private static final long MAX_TOTAL_EXTRACTED_BYTES = 256L * 1024L * 1024L;

    private final Context context;
    private final File filesRoot;
    private final File rootDir;
    private String initializationError;

    public OxLinuxEngine(Context ctx) {
        if (ctx == null) throw new IllegalArgumentException("Context must not be null.");
        this.context = ctx.getApplicationContext() == null ? ctx : ctx.getApplicationContext();
        this.filesRoot = this.context.getFilesDir();
        this.rootDir = new File(filesRoot, "oxlinux");
        extractIfNeeded();
    }

    public boolean isReady() {
        return isValidInstall(rootDir);
    }

    public String getInitializationError() {
        return initializationError;
    }

    private boolean extractIfNeeded() {
        File stagingDir = new File(filesRoot, "oxlinux.staging");
        File backupDir = new File(filesRoot, "oxlinux.backup");
        try {
            if (!filesRoot.isDirectory() && !filesRoot.mkdirs() && !filesRoot.isDirectory()) {
                throw new IOException("Unable to create the app-private files directory.");
            }
            if (isValidInstall(rootDir)) {
                initializationError = null;
                return true;
            }

            // Recover a previously validated install if the app stopped during promotion.
            if (isValidInstall(backupDir)) {
                if (rootDir.exists() && !deleteOwnedTree(rootDir, filesRoot)) {
                    throw new IOException("A validated backup exists, but the incomplete rootfs could not be cleared.");
                }
                if (!backupDir.renameTo(rootDir) || !isValidInstall(rootDir)) {
                    throw new IOException("A valid backup exists but could not be restored and revalidated.");
                }
                initializationError = null;
                return true;
            }

            if (backupDir.exists() && !deleteOwnedTree(backupDir, filesRoot)) {
                throw new IOException("Unable to clear an obsolete rootfs backup.");
            }
            if (stagingDir.exists() && !deleteOwnedTree(stagingDir, filesRoot)) {
                throw new IOException("Unable to clear an incomplete staging directory.");
            }
            if (!stagingDir.mkdirs() && !stagingDir.isDirectory()) {
                throw new IOException("Unable to create the rootfs staging directory.");
            }

            extractArchive(stagingDir);
            writeReadyMarker(stagingDir);
            if (!isValidInstall(stagingDir)) {
                throw new IOException("The extracted rootfs did not pass validation.");
            }

            boolean movedExistingInstall = false;
            if (rootDir.exists()) {
                if (!rootDir.renameTo(backupDir)) {
                    throw new IOException("Unable to move the previous rootfs into recovery storage.");
                }
                movedExistingInstall = true;
            }
            if (!stagingDir.renameTo(rootDir)) {
                if (movedExistingInstall && !backupDir.renameTo(rootDir)) {
                    throw new IOException("Rootfs promotion failed and the previous install could not be restored; backup remains at "
                        + backupDir.getAbsolutePath());
                }
                throw new IOException("Unable to promote the validated rootfs.");
            }

            // The new install is already live. Backup cleanup must not invalidate it.
            if (backupDir.exists()) {
                try {
                    deleteOwnedTree(backupDir, filesRoot);
                } catch (IOException cleanupError) {
                    initializationError = "Rootfs installed, but old backup cleanup is incomplete: "
                        + readableMessage(cleanupError);
                    return true;
                }
            }
            initializationError = null;
            return true;
        } catch (Exception error) {
            String detail = readableMessage(error);
            try {
                if (stagingDir.exists()) deleteOwnedTree(stagingDir, filesRoot);
            } catch (Exception cleanupError) {
                detail += " Staging cleanup also failed: " + readableMessage(cleanupError);
            }
            if (!rootDir.exists() && backupDir.exists()) {
                backupDir.renameTo(rootDir);
            }
            initializationError = "Linux environment extraction failed: " + detail;
            return false;
        }
    }

    private void extractArchive(File stagingDir) throws IOException {
        File canonicalRoot = stagingDir.getCanonicalFile();
        byte[] buffer = new byte[8192];
        long totalBytes = 0L;
        int entryCount = 0;

        try (InputStream asset = context.getAssets().open(ROOTFS_ASSET);
             ZipInputStream zip = new ZipInputStream(asset)) {
            ZipEntry entry;
            while ((entry = zip.getNextEntry()) != null) {
                entryCount++;
                if (entryCount > MAX_ENTRIES) {
                    throw new IOException("Rootfs archive exceeds the " + MAX_ENTRIES + " entry limit.");
                }

                String entryName = entry.getName();
                validateEntryName(entryName);
                File outputFile = new File(canonicalRoot, entryName).getCanonicalFile();
                if (!isChildOf(canonicalRoot, outputFile)) {
                    throw new IOException("Unsafe rootfs entry path: " + entryName);
                }

                if (entry.isDirectory()) {
                    if (!outputFile.mkdirs() && !outputFile.isDirectory()) {
                        throw new IOException("Unable to create rootfs directory: " + entryName);
                    }
                } else {
                    long declaredSize = entry.getSize();
                    if (declaredSize > MAX_ENTRY_BYTES) {
                        throw new IOException("Rootfs entry exceeds the per-file size limit: " + entryName);
                    }
                    File parent = outputFile.getParentFile();
                    if (parent == null || (!parent.mkdirs() && !parent.isDirectory())) {
                        throw new IOException("Unable to create parent directory for: " + entryName);
                    }

                    long entryBytes = 0L;
                    try (FileOutputStream output = new FileOutputStream(outputFile)) {
                        int count;
                        while ((count = zip.read(buffer)) != -1) {
                            if (count == 0) continue;
                            entryBytes += count;
                            totalBytes += count;
                            if (entryBytes > MAX_ENTRY_BYTES) {
                                throw new IOException("Rootfs entry expanded beyond the per-file size limit: " + entryName);
                            }
                            if (totalBytes > MAX_TOTAL_EXTRACTED_BYTES) {
                                throw new IOException("Rootfs archive expanded beyond the total extraction limit.");
                            }
                            output.write(buffer, 0, count);
                        }
                        output.flush();
                        output.getFD().sync();
                    }

                    if (isExecutableEntry(outputFile, canonicalRoot)
                            && !outputFile.setExecutable(true, false)) {
                        throw new IOException("Unable to mark rootfs executable: " + entryName);
                    }
                }
                zip.closeEntry();
            }
        }

        if (entryCount == 0) {
            throw new IOException("Rootfs archive is empty or invalid.");
        }
        File binDirectory = new File(stagingDir, "bin");
        File[] binaries = binDirectory.listFiles();
        if (!binDirectory.isDirectory() || binaries == null || binaries.length == 0) {
            throw new IOException("Rootfs validation failed: the bin directory is missing or empty.");
        }
    }

    private static void validateEntryName(String entryName) throws IOException {
        if (entryName == null || entryName.trim().isEmpty()
                || entryName.startsWith("/") || entryName.startsWith("\\")
                || entryName.indexOf('\0') >= 0 || entryName.indexOf(':') >= 0) {
            throw new IOException("Rootfs archive contains an invalid absolute or empty entry path.");
        }
        String normalized = entryName.replace('\\', '/');
        String[] segments = normalized.split("/");
        for (int i = 0; i < segments.length; i++) {
            String segment = segments[i];
            if (".".equals(segment) || "..".equals(segment)
                    || (segment.isEmpty() && i != segments.length - 1)) {
                throw new IOException("Rootfs archive contains an unsafe path segment: " + entryName);
            }
        }
    }

    private static boolean isExecutableEntry(File file, File root) {
        File parent = file.getParentFile();
        return file.getName().endsWith(".sh")
            || (parent != null && parent.equals(new File(root, "bin")));
    }

    private static boolean isChildOf(File root, File child) {
        return child.getPath().startsWith(root.getPath() + File.separator);
    }

    private static void writeReadyMarker(File directory) throws IOException {
        File marker = new File(directory, ".ready");
        try (FileOutputStream output = new FileOutputStream(marker)) {
            output.write(READY_CONTENT.getBytes("UTF-8"));
            output.flush();
            output.getFD().sync();
        }
    }

    private static boolean isValidInstall(File directory) {
        if (directory == null || !directory.isDirectory()) return false;
        File marker = new File(directory, ".ready");
        File bin = new File(directory, "bin");
        if (!marker.isFile() || !bin.isDirectory()) return false;
        File[] contents = bin.listFiles();
        if (contents == null || contents.length == 0) return false;
        try (BufferedReader reader = new BufferedReader(
                new InputStreamReader(new FileInputStream(marker), "UTF-8"))) {
            return READY_CONTENT.trim().equals(reader.readLine());
        } catch (Exception error) {
            return false;
        }
    }

    private static boolean deleteOwnedTree(File target, File allowedRoot) throws IOException {
        File canonicalRoot = allowedRoot.getCanonicalFile();
        File absolute = target.getAbsoluteFile();
        File canonical = target.getCanonicalFile();
        if (!canonical.getPath().startsWith(canonicalRoot.getPath() + File.separator)) {
            throw new IOException("Refusing to delete a path outside app storage: " + target);
        }
        // Do not follow symlinks when cleaning failed/stale extraction directories.
        if (!canonical.equals(absolute)) {
            return !absolute.exists() || absolute.delete();
        }
        if (target.isDirectory()) {
            File[] children = target.listFiles();
            if (children == null) return false;
            for (File child : children) {
                if (!deleteOwnedTree(child, allowedRoot)) return false;
            }
        }
        return !target.exists() || target.delete();
    }

    private static String readableMessage(Exception error) {
        String message = error.getMessage();
        return message == null || message.trim().isEmpty()
            ? error.getClass().getSimpleName()
            : message;
    }

    public CommandRunner.Result execResult(String cmd, long timeoutMillis, int maxOutputChars) {
        if (!isReady()) {
            String detail = initializationError == null
                ? "Linux rootfs is not installed or did not pass validation."
                : initializationError;
            return CommandRunner.failure(detail);
        }
        ProcessBuilder builder = new ProcessBuilder(
            "/system/bin/sh", "-c", cmd == null ? "" : cmd
        );
        builder.directory(rootDir);
        Map<String, String> env = builder.environment();
        env.put("HOME", rootDir.getAbsolutePath());
        env.put("PATH", new File(rootDir, "bin").getAbsolutePath() + ":/system/bin:/system/xbin");
        return CommandRunner.run(builder, timeoutMillis, maxOutputChars);
    }

    public String exec(String cmd) {
        return execResult(
            cmd,
            CommandRunner.DEFAULT_TIMEOUT_MS,
            CommandRunner.DEFAULT_MAX_OUTPUT_CHARS
        ).toDisplayString();
    }
}
