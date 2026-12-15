package com.bikash.mobileide;

import android.content.Context;
import android.util.AtomicFile;
import org.json.JSONObject;
import java.io.BufferedReader;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileNotFoundException;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

@SuppressWarnings("unchecked")
public class EngineCore {

    public static File getWorkspaceDir(Context context) {
        File dir = new File(context.getFilesDir(), "workspace");
        if (!dir.exists() && !dir.mkdirs() && !dir.isDirectory()) {
            throw new IllegalStateException("Unable to create workspace directory: " + dir.getAbsolutePath());
        }
        if (!dir.isDirectory()) {
            throw new IllegalStateException("Workspace path is not a directory: " + dir.getAbsolutePath());
        }
        return dir;
    }

    private static File resolveWorkspaceEntry(Context context, String fileName) throws Exception {
        if (fileName == null || fileName.trim().isEmpty()) throw new Exception("File name is empty");
        String normalized = fileName.replace('\\', '/');
        while (normalized.length() > 1 && normalized.endsWith("/")) {
            normalized = normalized.substring(0, normalized.length() - 1);
        }
        if (normalized.startsWith("/") || normalized.equals("..") || normalized.startsWith("../") || normalized.contains("/../")) {
            throw new Exception("Unsafe workspace path");
        }
        File root = getWorkspaceDir(context).getCanonicalFile();
        File entry = new File(root, normalized).getCanonicalFile();
        if (entry.getPath().equals(root.getPath()) ||
            !entry.getPath().startsWith(root.getPath() + File.separator)) {
            throw new Exception("Unsafe workspace path");
        }
        return entry;
    }

    private static File workspaceFile(Context context, String fileName) throws Exception {
        File file = resolveWorkspaceEntry(context, fileName);
        File parent = file.getParentFile();
        if (parent != null && !parent.exists() && !parent.mkdirs() && !parent.isDirectory()) {
            throw new Exception("Unable to create workspace directory: " + parent.getAbsolutePath());
        }
        if (parent != null && !parent.isDirectory()) {
            throw new Exception("Workspace parent is not a directory: " + parent.getAbsolutePath());
        }
        if (file.exists() && !file.isFile()) {
            throw new Exception("Workspace path is not a regular file: " + file.getAbsolutePath());
        }
        return file;
    }

    /**
     * Checks whether a workspace file or directory already exists.
     * Invalid paths fail closed so callers never overwrite an unknown target.
     */
    public static synchronized boolean workspaceEntryExists(Context context, String relativePath) {
        try {
            return resolveWorkspaceEntry(context, relativePath).exists();
        } catch (Exception error) {
            return true;
        }
    }

    /**
     * Removes a workspace subtree after a failed multi-file creation.
     * Canonical-path checks prevent deleting outside the private workspace.
     */
    public static synchronized boolean deleteWorkspaceTree(Context context, String relativePath) {
        try {
            File root = getWorkspaceDir(context).getCanonicalFile();
            File entry = resolveWorkspaceEntry(context, relativePath);
            return deleteWorkspaceEntry(entry, root);
        } catch (Exception error) {
            return false;
        }
    }

    private static boolean deleteWorkspaceEntry(File entry, File root) throws Exception {
        File absolute = entry.getAbsoluteFile();
        File canonical = entry.getCanonicalFile();
        if (!canonical.getPath().startsWith(root.getPath() + File.separator)) return false;

        // Do not traverse symbolic links. Delete the link itself, not its target.
        if (!canonical.equals(absolute)) return absolute.delete();

        if (entry.isDirectory()) {
            File[] children = entry.listFiles();
            if (children == null) return false;
            for (File child : children) {
                if (!deleteWorkspaceEntry(child, root)) return false;
            }
        }
        return entry.delete();
    }

    /**
     * Result of loading a workspace file. A missing file is initialized from
     * starter content; unreadable files are reported as errors and are never
     * silently replaced with starter code.
     */
    public static final class WorkspaceReadResult {
        public final boolean success;
        public final String content;
        public final String error;

        private WorkspaceReadResult(boolean success, String content, String error) {
            this.success = success;
            this.content = content;
            this.error = error;
        }

        private static WorkspaceReadResult success(String content) {
            return new WorkspaceReadResult(true, content, null);
        }

        private static WorkspaceReadResult failure(String error) {
            return new WorkspaceReadResult(false, null, error);
        }
    }

    /**
     * Copies a packaged binary/text asset into app-private workspace storage
     * using AtomicFile, retaining the previous file if extraction fails.
     */
    public static synchronized boolean copyBundledAsset(
        Context context, String assetPath, String workspaceRelativePath
    ) {
        if (context == null || assetPath == null || assetPath.trim().isEmpty()) return false;
        FileOutputStream output = null;
        AtomicFile atomicFile = null;
        InputStream input = null;
        try {
            File destination = workspaceFile(context, workspaceRelativePath);
            atomicFile = new AtomicFile(destination);
            input = context.getAssets().open(assetPath);
            output = atomicFile.startWrite();
            byte[] buffer = new byte[8192];
            int count;
            while ((count = input.read(buffer)) != -1) {
                if (count > 0) output.write(buffer, 0, count);
            }
            output.flush();
            output.getFD().sync();
            atomicFile.finishWrite(output);
            output = null;
            return true;
        } catch (Exception error) {
            if (atomicFile != null && output != null) {
                try { atomicFile.failWrite(output); } catch (Exception ignored) {}
            }
            return false;
        } finally {
            if (input != null) {
                try { input.close(); } catch (Exception ignored) {}
            }
        }
    }

    public static synchronized boolean saveFile(Context context, String fileName, String content) {
        if (content == null) return false;
        FileOutputStream output = null;
        AtomicFile atomicFile = null;
        try {
            File file = workspaceFile(context, fileName);
            atomicFile = new AtomicFile(file);
            output = atomicFile.startWrite();
            output.write(content.getBytes("UTF-8"));
            output.flush();
            output.getFD().sync();
            atomicFile.finishWrite(output);
            return true;
        } catch (Exception e) {
            if (atomicFile != null && output != null) {
                try {
                    atomicFile.failWrite(output);
                } catch (Exception ignored) {
                    // AtomicFile retains its backup for recovery on the next read.
                }
            }
            return false;
        }
    }

    public static synchronized WorkspaceReadResult loadWorkspaceFile(
        Context context, String fileName, String defaultContent
    ) {
        FileInputStream input = null;
        try {
            File file = workspaceFile(context, fileName);
            AtomicFile atomicFile = new AtomicFile(file);
            try {
                input = atomicFile.openRead();
            } catch (FileNotFoundException missing) {
                String starter = defaultContent == null ? "" : defaultContent;
                if (saveFile(context, fileName, starter)) {
                    return WorkspaceReadResult.success(starter);
                }
                return WorkspaceReadResult.failure("The file is missing and starter content could not be saved.");
            }

            ByteArrayOutputStream bytes = new ByteArrayOutputStream();
            byte[] buffer = new byte[8192];
            int count;
            while ((count = input.read(buffer)) != -1) {
                bytes.write(buffer, 0, count);
            }
            return WorkspaceReadResult.success(new String(bytes.toByteArray(), "UTF-8"));
        } catch (Exception e) {
            String message = e.getMessage();
            if (message == null || message.trim().isEmpty()) message = e.getClass().getSimpleName();
            return WorkspaceReadResult.failure("Unable to read workspace file: " + message);
        } finally {
            if (input != null) {
                try { input.close(); } catch (Exception ignored) {}
            }
        }
    }

    /**
     * Compatibility wrapper for older internal callers. Read errors are
     * deliberately raised instead of being mistaken for missing files.
     */
    public static String loadFile(Context context, String fileName, String defaultContent) {
        WorkspaceReadResult result = loadWorkspaceFile(context, fileName, defaultContent);
        if (!result.success) throw new IllegalStateException(result.error);
        return result.content;
    }

    public static CommandRunner.Result runShellCommandResult(String cmd) {
        return runShellCommandResult(cmd, 5000L, 8 * 1024);
    }

    public static CommandRunner.Result runShellCommandResult(
        String cmd,
        long timeoutMillis,
        int maxOutputChars
    ) {
        ProcessBuilder builder = new ProcessBuilder(
            "/system/bin/sh", "-c", cmd == null ? "" : cmd
        );
        return CommandRunner.run(builder, timeoutMillis, maxOutputChars);
    }

    public static String runShellCommand(String cmd) {
        return runShellCommandResult(cmd).toDisplayString();
    }

    public static String buildToolStatus(Context context) {
        StringBuilder status = new StringBuilder();
        status.append("On-device Android build toolchain\n");
        status.append("AAPT2/AAPT: unavailable in the bundled runtime\n");
        status.append("D8: unavailable in the bundled runtime\n");
        status.append("ApkSigner: unavailable in the bundled runtime\n");
        status.append("ECJ: bundled only for future integration\n");
        status.append("Result: BUILD NOT AVAILABLE — no APK was produced.\n");
        status.append("Install a complete ARM64 Android toolchain before enabling APK builds.");
        return status.toString();
    }

    private static final int MAX_DAEMON_REQUEST_BYTES = 64 * 1024;
    private static final int MAX_DAEMON_RESPONSE_CHARS = 256 * 1024;

    /**
     * Reads a bounded UTF-8 daemon response. The input stream is always closed.
     */
    private static String readDaemonResponse(InputStream stream) throws Exception {
        if (stream == null) return "";
        try (BufferedReader reader = new BufferedReader(new InputStreamReader(stream, "UTF-8"))) {
            StringBuilder body = new StringBuilder();
            char[] buffer = new char[4096];
            int count;
            while ((count = reader.read(buffer)) != -1) {
                if (body.length() + count > MAX_DAEMON_RESPONSE_CHARS) {
                    throw new Exception("Daemon response exceeded the 256 KiB safety limit.");
                }
                body.append(buffer, 0, count);
            }
            return body.toString();
        }
    }

    /**
     * Calls the local daemon protocol without enabling source execution.
     *
     * The app's public executeCode entry point intentionally remains fail-closed
     * until an OS-enforced sandbox is implemented and verified.
     */
    private static String tryIndustrialDaemon(String language, String fileName, String code) {
        HttpURLConnection connection = null;
        try {
            JSONObject request = new JSONObject();
            request.put("language", language == null ? "" : language);
            request.put("filename", fileName == null ? "" : fileName);
            request.put("code", code == null ? "" : code);
            byte[] payload = request.toString().getBytes("UTF-8");
            if (payload.length > MAX_DAEMON_REQUEST_BYTES) {
                return "Daemon request not sent: JSON payload exceeds the 64 KiB safety limit.";
            }

            URL url = new URL("http://localhost:49152/execute");
            connection = (HttpURLConnection) url.openConnection();
            connection.setConnectTimeout(800);
            connection.setReadTimeout(16000);
            connection.setRequestMethod("POST");
            connection.setRequestProperty("Content-Type", "application/json; charset=UTF-8");
            connection.setRequestProperty("Accept", "application/json");
            connection.setFixedLengthStreamingMode(payload.length);
            connection.setDoOutput(true);

            try (OutputStream output = connection.getOutputStream()) {
                output.write(payload);
                output.flush();
            }

            int responseCode = connection.getResponseCode();
            InputStream responseStream = (responseCode >= 200 && responseCode < 300)
                ? connection.getInputStream()
                : connection.getErrorStream();
            String responseBody = readDaemonResponse(responseStream);
            if (responseBody.trim().isEmpty()) {
                return "Daemon returned HTTP " + responseCode + " with an empty response body.";
            }

            JSONObject response = new JSONObject(responseBody);
            Object rawStatus = response.opt("status");
            Object rawOutput = response.opt("output");
            if (!(rawStatus instanceof String) || ((String) rawStatus).trim().isEmpty()) {
                return "Daemon response rejected: missing or invalid string 'status' field.";
            }
            String status = ((String) rawStatus).trim();
            String output = rawOutput instanceof String ? (String) rawOutput : "";

            if (responseCode < 200 || responseCode >= 300) {
                String detail = output.trim().isEmpty()
                    ? "The daemon did not provide an error message."
                    : output;
                return "Daemon HTTP " + responseCode + " (" + status + "): " + detail;
            }

            if ("ok".equalsIgnoreCase(status) || "success".equalsIgnoreCase(status)) {
                if (!(rawOutput instanceof String)) {
                    return "Daemon response rejected: successful status has no string 'output' field.";
                }
                return output;
            }
            if ("unsupported".equalsIgnoreCase(status)) {
                return "Daemon execution unavailable: " + (
                    output.trim().isEmpty() ? "The requested operation is not supported." : output
                );
            }
            if ("error".equalsIgnoreCase(status)) {
                return "Daemon error: " + (
                    output.trim().isEmpty() ? "The daemon reported an unspecified error." : output
                );
            }
            return "Daemon response rejected: unexpected status '" + status + "'.";
        } catch (org.json.JSONException e) {
            return "Daemon response rejected: invalid JSON (" + e.getMessage() + ").";
        } catch (Exception e) {
            String detail = e.getMessage();
            if (detail == null || detail.trim().isEmpty()) detail = e.getClass().getSimpleName();
            return "Daemon communication failed: " + detail;
        } finally {
            if (connection != null) {
                connection.disconnect();
            }
        }
    }

    /** Structured result for one run request. A null exitCode means no process executed. */
    public static final class ExecutionResult {
        public final String status;
        public final String backend;
        public final String stdout;
        public final String stderr;
        public final Integer exitCode;
        public final long durationMillis;
        public final boolean timedOut;
        public final boolean cancelled;
        public final String launchError;

        private ExecutionResult(
            String status, String backend, String stdout, String stderr,
            Integer exitCode, long durationMillis, boolean timedOut,
            boolean cancelled, String launchError
        ) {
            this.status = status;
            this.backend = backend;
            this.stdout = stdout == null ? "" : stdout;
            this.stderr = stderr == null ? "" : stderr;
            this.exitCode = exitCode;
            this.durationMillis = Math.max(0L, durationMillis);
            this.timedOut = timedOut;
            this.cancelled = cancelled;
            this.launchError = launchError;
        }

        public String toDisplayText() {
            StringBuilder text = new StringBuilder();
            text.append("Run status: ").append(status).append("\n");
            text.append("Backend: ").append(backend).append("\n");
            text.append("Exit code: ")
                .append(exitCode == null ? "unavailable (no process executed)" : exitCode)
                .append("\n");
            text.append("Duration: ").append(durationMillis).append(" ms\n");
            if (timedOut) text.append("Timed out: yes\n");
            if (cancelled) text.append("Cancelled: yes\n");
            if (!stdout.isEmpty()) text.append("\nSTDOUT\n").append(stdout);
            if (!stderr.isEmpty()) text.append("\nSTDERR / DIAGNOSTIC\n").append(stderr);
            if (launchError != null && !launchError.isEmpty()) {
                text.append("\nLaunch error: ").append(launchError);
            }
            return text.toString();
        }
    }

    private static long elapsedMillis(long startedAtNanos) {
        return Math.max(0L, (System.nanoTime() - startedAtNanos) / 1000000L);
    }

    /**
     * Execution stays disabled until the OS-enforced sandbox and resource limits
     * have been verified on supported Android devices.
     */
    public static ExecutionResult executeCodeResult(
        Context context, String language, String fileName, String code
    ) {
        final long startedAt = System.nanoTime();
        if (Thread.currentThread().isInterrupted()) {
            return new ExecutionResult(
                "CANCELLED", "none", "",
                "Run request was cancelled before the source was saved.",
                null, elapsedMillis(startedAt), false, true, null
            );
        }
        if (!saveFile(context, fileName, code)) {
            String diagnostic =
                "Execution not started: source file could not be saved. Check the file name and workspace permissions.";
            return new ExecutionResult(
                "FAILED", "workspace-storage", "", diagnostic,
                null, elapsedMillis(startedAt), false, false,
                "Workspace save failed."
            );
        }
        if (Thread.currentThread().isInterrupted()) {
            return new ExecutionResult(
                "CANCELLED", "none", "",
                "Source was saved, but the request was cancelled before any code execution.",
                null, elapsedMillis(startedAt), false, true, null
            );
        }
        return new ExecutionResult(
            "UNAVAILABLE", "none", "",
            "Source file was saved, but it was NOT executed. "
                + "Reason: an isolated execution sandbox is not available yet. "
                + "Python, C/C++, Java/Kotlin and Shell execution remain disabled until "
                + "sandbox isolation and resource limits are verified.",
            null, elapsedMillis(startedAt), false, false, null
        );
    }

    /** Compatibility wrapper; new callers should consume ExecutionResult. */
    public static String executeCode(Context context, String language, String fileName, String code) {
        return executeCodeResult(context, language, fileName, code).toDisplayText();
    }

}
